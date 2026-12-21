"""run_vllm_inference as a library: a plain OmegaConf config, no Hydra, no orchestrator.

Split plan, "Lessons from lfpw" (first row): lfpw, the first downstream
project, wanted the inference library without the DAG engine. It loads
OmegaConf files in argparse scripts and runs them in a plain sbatch. So
``vllm_inference`` (with ``reasoning``, ``json_extraction`` and the framework
model configs) must work from a config built by ``OmegaConf.load``/``create``,
with Hydra never initialized and neither the orchestrator nor the CLI
importable.

Only the GPU engine (``vllm.LLM``) is faked. The engine kwargs come from a
real framework model config through the real builder (model registry, GPU
tuning, kwarg filter against vLLM's EngineArgs), and the streaming shards go
to ``runtime.output_dir``.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from omegaconf import OmegaConf

vllm = pytest.importorskip("vllm")

from dagspaces.common import vllm_inference as vi  # noqa: E402
from dagspaces.common.json_extraction import extract_json_from_text  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MODEL_CONFIG = REPO / "dagspaces" / "common" / "conf" / "model" / "llama3.1-8b" / "instruct.yaml"
#: Modules a library caller does not load. Blocked while the inference runs.
BLOCKED = ("hydra", "dagspaces.common.orchestrator", "dagspaces.common.cli",
           "dagspaces.common.dagspace_factory")


class _Tokenizer:
    model_max_length = 4096

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def encode(self, text, add_special_tokens=False):
        return text.split()


class _FakeLLM:
    """Answers each prompt with a JSON object that names the passage's first word."""

    engine_kwargs: dict = {}

    def __init__(self, **kwargs):
        type(self).engine_kwargs = kwargs
        self.llm_engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096))

    def get_tokenizer(self):
        return _Tokenizer()

    def generate(self, prompts, sampling_params, lora_request=None):
        outs = []
        for prompt in prompts:
            first = prompt.split("PASSAGE:", 1)[1].split()[0]
            text = f'Sure. {{"first_word": "{first}"}}'
            outs.append(SimpleNamespace(
                prompt_token_ids=prompt.split(),
                outputs=[SimpleNamespace(text=text, token_ids=text.split(), finish_reason="stop")],
            ))
        return outs


@pytest.fixture
def library_env(monkeypatch, tmp_path):
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    monkeypatch.setattr(vllm, "LLM", _FakeLLM)
    monkeypatch.setenv("TEXT_FORWARD_MODEL_ZOO", str(tmp_path / "zoo"))
    for key in ("VLLM_SERVER_URL", "TEXT_FORWARD_MODEL_REGISTRY", "TEXT_FORWARD_VLLM_STREAMING_DISABLE",
                "TEXT_FORWARD_VLLM_STREAMING_DIR_OVERRIDE"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def _block_framework_modules(monkeypatch):
    """Make ``import hydra`` (or the orchestrator, or the CLI) fail from here on."""
    for name in list(sys.modules):
        if any(name == b or name.startswith(b + ".") for b in BLOCKED):
            monkeypatch.setitem(sys.modules, name, None)
    for name in BLOCKED:
        monkeypatch.setitem(sys.modules, name, None)


def test_run_vllm_inference_with_a_plain_omegaconf_config(library_env, monkeypatch):
    tmp_path = library_env
    cfg = OmegaConf.merge(
        OmegaConf.load(MODEL_CONFIG),  # a framework model config, read as a plain file
        {
            "model": {"engine_kwargs": {"tensor_parallel_size": 1}},
            "runtime": {"output_dir": str(tmp_path / "run")},
        },
    )
    df = pd.DataFrame({
        "sample_id": ["pg2701", "pg98"],
        "text": ["Call me Ishmael.", "It was the best of times."],
    })

    def preprocess(row):
        row = dict(row)
        row["messages"] = [{"role": "user", "content": f"PASSAGE: {row['text']}"}]
        row["sampling_params"] = {"max_tokens": 32, "temperature": 0.0}
        return row

    def postprocess(row):
        parsed, _err = extract_json_from_text(row["generated_text"])
        return {"sample_id": row["sample_id"], "first_word": (parsed or {}).get("first_word"),
                "finish_reason": row.get("finish_reason")}

    _block_framework_modules(monkeypatch)
    out = vi.run_vllm_inference(df, cfg, preprocess, postprocess, stage_name="library")

    assert out.to_dict("records") == [
        {"sample_id": "pg2701", "first_word": "Call", "finish_reason": "stop"},
        {"sample_id": "pg98", "first_word": "It", "finish_reason": "stop"},
    ]
    # The engine got the model config's values through the real kwarg builder.
    ek = _FakeLLM.engine_kwargs
    assert ek["model"] == str(tmp_path / "zoo" / "Llama-3.1-8B-Instruct")
    assert (ek["max_model_len"], ek["max_num_seqs"], ek["tensor_parallel_size"]) == (16384, 16, 1)
    # Resumable shards went to runtime.output_dir, not to a Hydra run dir.
    shards = glob.glob(str(tmp_path / "run" / "_streaming" / "library" / "sp" / "chunk_*.parquet"))
    assert shards, "no streaming shard written under runtime.output_dir"


def test_hydra_stays_uninitialized(library_env, monkeypatch):
    from hydra.core.global_hydra import GlobalHydra

    cfg = OmegaConf.create({"model": {"model_source": "/zoo/Llama-3.1-8B-Instruct",
                                      "engine_kwargs": {"tensor_parallel_size": 1}}})
    df = pd.DataFrame({"text": ["Call me Ishmael."]})

    def preprocess(row):
        return {**row, "messages": [{"role": "user", "content": f"PASSAGE: {row['text']}"}],
                "sampling_params": {"max_tokens": 8}}

    out = vi.run_vllm_inference(df, cfg, preprocess, lambda r: r, stage_name="library")
    assert json.loads(out.loc[0, "generated_text"].split("Sure. ", 1)[1]) == {"first_word": "Call"}
    assert not GlobalHydra.instance().is_initialized()
