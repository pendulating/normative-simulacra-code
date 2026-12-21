"""make_dagspace (image-forward's public API) on this repo's shared run loop,
and pipeline.stage_runners (stage_registry_for).

The tests build a throwaway orchestrator module in sys.modules, so they need no
dagspace on disk, no GPU and no SLURM: every node runs in the test process.
"""

from __future__ import annotations

import json
import pickle
import sys
import types

import pandas as pd
import pytest
from omegaconf import OmegaConf

from dagspaces.common.config_schema import load_pipeline_graph
from dagspaces.common.dagspace_factory import DEFAULT_SETTINGS, make_dagspace
from dagspaces.common.orchestrator import StageResult, serialize_context_data, stage_registry_for
from dagspaces.common.runners.base import DataFrameStageRunner, StageRunner

MODULE = "tf_factory_demo.orchestrator"


def _upper(df: pd.DataFrame, cfg) -> pd.DataFrame:
    return df.assign(text=df["text"].str.upper())


class EchoRunner(StageRunner):
    """A project runner, named in a pipeline config by import path."""

    stage_name = "echo"

    def run(self, context):
        src = pd.read_parquet(context.inputs["dataset"])
        out = context.output_paths["dataset"]
        src.assign(echoed=True).to_parquet(out, index=False)
        return StageResult(outputs={"dataset": out}, metadata={"rows": len(src)})


NOT_A_RUNNER = object()


@pytest.fixture
def demo(tmp_path, monkeypatch):
    """A module that binds the three functions as a dagspace orchestrator does."""
    # run_experiment and execute_stage_job call ensure_dotenv; loading the
    # checkout's server.env here would leak JUDGE_SERVER_URL and the rest into
    # later tests (test_judge_export). Same guard as test_generic_launchers.
    from dagspaces.common import stage_utils
    monkeypatch.setattr(stage_utils, "_DOTENV_LOADED", True)
    (tmp_path / "conf").mkdir()
    package = types.ModuleType(MODULE.split(".")[0])
    package.__path__ = []  # a package with no wandb_logger: the generic W&B shim
    monkeypatch.setitem(sys.modules, package.__name__, package)
    mod = types.ModuleType(MODULE)
    mod.__file__ = str(tmp_path / "orchestrator.py")
    monkeypatch.setitem(sys.modules, MODULE, mod)
    ds = make_dagspace(MODULE, name="demo", stages={"upper": DataFrameStageRunner("upper", _upper)})
    mod.get_stage_registry = ds.get_stage_registry
    mod.execute_stage_job = ds.execute_stage_job
    mod.run_experiment = ds.run_experiment
    return ds


def _cfg(tmp_path, nodes, **pipeline):
    data = tmp_path / "in.parquet"
    pd.DataFrame({"text": ["a", "b", "c"]}).to_parquet(data, index=False)
    return OmegaConf.create({
        "experiment": {"name": "demo"},
        "runtime": {"debug": False, "sample_n": None},
        "wandb": {"enabled": False},
        "pipeline": {
            "output_root": str(tmp_path / "out"),
            "sources": {"passages": str(data)},
            "graph": {"nodes": nodes},
            **pipeline,
        },
    })


UPPER_NODE = {"upper": {"stage": "upper", "inputs": {"dataset": "passages"},
                        "outputs": {"dataset": "outputs/upper/results.parquet"}}}


def test_settings_follow_image_forward_defaults(demo, tmp_path):
    s = demo.settings
    assert (s.dagspace_module, s.dagspace_name, s.job_prefix) == (MODULE, "demo", "DEMO")
    assert s.config_dir == str(tmp_path / "conf")
    assert s.output_subdir == "demo"
    assert s.wandb_dagspace(None) == "demo"
    assert s.use_srun is DEFAULT_SETTINGS["use_srun"] is False


def test_settings_change_the_hooks(tmp_path, monkeypatch):
    mod = types.ModuleType(MODULE)
    mod.__file__ = str(tmp_path / "orchestrator.py")
    monkeypatch.setitem(sys.modules, MODULE, mod)
    ds = make_dagspace(MODULE, name="demo", stages={}, conf_dir="/c", job_prefix="X",
                       output_subdir="sub", use_srun=True)
    assert (ds.settings.config_dir, ds.settings.job_prefix) == ("/c", "X")
    assert (ds.settings.output_subdir, ds.settings.use_srun) == ("sub", True)


def test_unknown_settings_are_refused():
    with pytest.raises(TypeError, match="gpu_preflight"):
        make_dagspace(MODULE, name="demo", stages={}, conf_dir="/c", gpu_preflight=True)


def test_the_registry_is_a_copy(demo):
    reg = demo.get_stage_registry()
    reg.clear()
    assert set(demo.get_stage_registry()) == {"upper"}


def test_execute_stage_job_pickles_by_reference(demo):
    # Submitit sends this function to each SLURM job. A reference keeps the job small.
    assert pickle.loads(pickle.dumps(demo.execute_stage_job)) is demo.execute_stage_job


def test_run_experiment_refuses_an_unbound_execute_stage_job(demo, tmp_path):
    sys.modules[MODULE].execute_stage_job = lambda ctx: ctx
    with pytest.raises(RuntimeError, match="execute_stage_job"):
        demo.run_experiment(_cfg(tmp_path, UPPER_NODE))


def test_run_experiment_runs_the_pipeline_in_process(demo, tmp_path):
    demo.run_experiment(_cfg(tmp_path, UPPER_NODE))
    out = pd.read_parquet(tmp_path / "out" / "outputs" / "upper" / "results.parquet")
    assert out["text"].tolist() == ["A", "B", "C"]
    manifest = json.loads((tmp_path / "out" / "pipeline_manifest.json").read_text())
    assert manifest["nodes"]["upper"]["metadata"]["rows"] == 3


def test_a_pipeline_names_a_project_runner(demo, tmp_path):
    nodes = {**UPPER_NODE,
             "echo": {"stage": "echo", "depends_on": ["upper"], "inputs": {"dataset": "upper.dataset"},
                      "outputs": {"dataset": "outputs/echo/results.parquet"}}}
    cfg = _cfg(tmp_path, nodes, stage_runners={"echo": f"{__name__}:EchoRunner"})
    demo.run_experiment(cfg)
    out = pd.read_parquet(tmp_path / "out" / "outputs" / "echo" / "results.parquet")
    assert out["echoed"].all() and out["text"].tolist() == ["A", "B", "C"]


def test_execute_stage_job_runs_a_node_as_a_slurm_job_would(demo, tmp_path):
    cfg = _cfg(tmp_path, UPPER_NODE)
    node = load_pipeline_graph(cfg).nodes["upper"]
    out_path = str(tmp_path / "job" / "results.parquet")
    (tmp_path / "job").mkdir()
    ctx = serialize_context_data(cfg, node, {"dataset": cfg.pipeline.sources.passages},
                                 {"dataset": out_path}, str(tmp_path / "job"), str(tmp_path), MODULE)
    result = demo.execute_stage_job(ctx)
    assert result["metadata"]["rows"] == 3
    assert pd.read_parquet(out_path)["text"].tolist() == ["A", "B", "C"]


class TestStageRegistryFor:
    def test_no_stage_runners_returns_a_copy(self):
        reg = {"a": EchoRunner()}
        out = stage_registry_for(reg, OmegaConf.create({}))
        assert out == reg and out is not reg

    def test_a_class_is_instantiated_and_replaces_the_same_name(self):
        reg = {"echo": DataFrameStageRunner("echo", _upper)}
        cfg = OmegaConf.create({"pipeline": {"stage_runners": {"echo": f"{__name__}:EchoRunner"}}})
        out = stage_registry_for(reg, cfg)
        assert isinstance(out["echo"], EchoRunner)
        assert isinstance(reg["echo"], DataFrameStageRunner)  # the input is not changed

    def test_an_instance_is_used_as_is(self):
        cfg = OmegaConf.create({"pipeline": {"stage_runners": {"x": f"{__name__}:_INSTANCE"}}})
        assert stage_registry_for({}, cfg)["x"] is _INSTANCE

    def test_a_path_without_a_colon_is_refused(self):
        cfg = OmegaConf.create({"pipeline": {"stage_runners": {"x": f"{__name__}.EchoRunner"}}})
        with pytest.raises(ValueError, match="package.module:ClassName"):
            stage_registry_for({}, cfg)

    def test_an_object_that_is_not_a_runner_is_refused(self):
        cfg = OmegaConf.create({"pipeline": {"stage_runners": {"x": f"{__name__}:NOT_A_RUNNER"}}})
        with pytest.raises(TypeError, match="not a StageRunner"):
            stage_registry_for({}, cfg)


_INSTANCE = EchoRunner()
