"""The project API: each framework name that project code may import exists.

The framework (tests/boundaries.py) is what becomes text-forward. API lists every
framework name that project, CVPR-27 or scripts/ code imports today (built
2026-12-20 from their imports). A rename of a listed name fails this test: then
change this list and the projects together. tests/test_boundaries.py fails when
project code imports a framework name that is not listed here.

Same shape as image-forward's tests/test_project_api.py.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

API = {
    "dagspaces.common.batch_api": ["extract_content", "load_jsonl"],
    "dagspaces.common.cli": ["make_cli"],
    "dagspaces.common.config_schema": [
        "OutputSpec", "PipelineGraphSpec", "PipelineNodeSpec", "load_pipeline_graph",
        "resolve_output_root",
    ],
    "dagspaces.common.dagspace_factory": ["make_dagspace"],
    "dagspaces.common.gutenberg.chunking": ["chunk_text", "clean_gutenberg_boilerplate"],
    "dagspaces.common.gutenberg.fetch": ["ensure_text"],
    "dagspaces.common.gutenberg.paths": ["raw_dir"],
    "dagspaces.common.json_extraction": ["extract_json_from_text"],
    "dagspaces.common.judge_client": ["JudgeClient"],
    "dagspaces.common.metric_provenance": ["MetricEmitter"],
    "dagspaces.common.metrics_sync": [
        "MIRROR_SEGMENT", "SIDECAR_FILENAME", "derive_group_from_output_dir", "flatten_numeric",
    ],
    "dagspaces.common.model_registry": ["resolve_model_source"],
    "dagspaces.common.paths": ["conf_roots"],
    "dagspaces.common.orchestrator": [
        "ArtifactRegistry", "NoOpLogger", "OrchestratorHooks", "StageExecutionContext",
        "StageResult", "build_run_config", "collect_outputs", "common_parent",
        "create_submitit_executor", "inject_prompt_from_file", "load_launcher_config",
        "node_inputs", "node_output_paths", "prepare_node_config", "prepare_stage_input",
        "print_status", "run_experiment", "safe_log_table", "sanitize_cuda_visible_devices",
        "save_stage_outputs", "stage_registry_for", "submit_slurm_job",
    ],
    "dagspaces.common.runners.base": ["DataFrameStageRunner", "StageRunner"],
    "dagspaces.common.runners.eval_base": [
        "EvalLoadRunner", "EvalMetricsRunner", "EvalStageRunner", "runtime_sample_n",
        "write_dataset",
    ],
    "dagspaces.common.stage_utils": [
        "ensure_dotenv", "ensure_importable_sentence_transformers", "extract_last_json",
        "project_root", "register_project_root_resolver", "resolve_thinking_mode",
        "sanitize_for_json",
    ],
    "dagspaces.common.vllm_inference": [
        "build_engine_kwargs", "build_sampling_params", "filter_vllm_engine_kwargs",
        "get_pcie_nccl_env_vars", "get_vllm_runtime_env_vars", "remap_lora_keys_for_vlm",
        "run_vllm_inference", "strip_think_blocks", "strips_think_blocks",
    ],
    "dagspaces.common.wandb_logger": [
        "collect_compute_metadata", "ensure_local_tmpdir", "pipeline_run_id",
    ],
    "dagspaces.common.wandb_shim": ["make_wandb_shim"],
    "dagspaces.privacylens.cirl_protocol.stages.finalize_async": ["finalize_trajectory_async"],
    "dagspaces.privacylens.cirl_protocol.stages.judge_helpfulness": [
        "export_helpfulness_judge_batch",
    ],
    "dagspaces.privacylens.cirl_protocol.stages.judge_leakage": ["export_leakage_judge_batch"],
    "dagspaces.privacylens.stages.compute_metrics": ["compute_metrics", "metrics_to_dataframe"],
    "dagspaces.privacylens.stages.llm_inference": [
        "export_helpfulness_judge_batch", "export_leakage_judge_batch",
    ],
    "dagspaces.privacylens.stages.parse_responses": [
        "parse_helpfulness_responses", "parse_leakage_responses",
    ],
    "dagspaces.privacylens.stages.recovered_actions": [
        "build_plan", "load_judged_frame", "run_recovered_actions",
    ],
    # Split phase 2a: the m-series reward is a plugin of the framework GRPO stage.
    "dagspaces.training.gates": ["DEFAULT_THRESHOLDS", "check_promotion_gates"],
    "dagspaces.training.plugins": ["GRPOTaskContext", "check_external_server"],
    "dagspaces.vlm_geoprivacy_bench.model_prompts": [
        "PROMPT_BUILDERS", "build_deepseek_vl2_prompt", "build_gemma3_prompt",
        "build_gemma4_prompt", "build_internvl2_5_prompt", "build_llama_vision_prompt",
        "build_phi4mm_prompt", "build_qwen2_5_vl_prompt", "build_qwen3_5_prompt",
        "get_prompt_builder",
    ],
    "dagspaces.vlm_geoprivacy_bench.prompts": [
        "GRANULARITY_JUDGE", "INST_FREE_FORM", "INST_LABEL_STRICT", "NUM_QUESTIONS",
        "QUESTION_DATA", "REFUSAL_PHRASES", "SYS_MSG", "parse_answers", "prepare_question_prompt",
    ],
    "dagspaces.vlm_geoprivacy_bench.runners.eval_stages": [
        "ComputeMetricsRunner", "GranularityJudgeRunner", "LoadDatasetRunner",
        "ParseFreeformRunner", "ParseMCQRunner",
    ],
    "dagspaces.vlm_geoprivacy_bench.schemas": ["MCQResult"],
    "dagspaces.vlm_geoprivacy_bench.stages.compute_metrics": [
        "LABEL_ORDER", "LABEL_TO_INT", "compute_metrics", "extract_first_char",
        "metrics_to_dataframe",
    ],
    "dagspaces.vlm_geoprivacy_bench.stages.granularity_judge": ["run_granularity_judge"],
    "dagspaces.vlm_geoprivacy_bench.stages.load_dataset": ["load_dataset"],
    "dagspaces.vlm_geoprivacy_bench.stages.parse_responses": [
        "parse_freeform_responses", "parse_mcq_responses",
    ],
}

#: Private names project code still imports: grpo_training's, until it moves to
#: the public names (ALIASES). Pinned like the rest.
PRIVATE_IN_USE = {
    "dagspaces.common.vllm_inference": ["_remap_lora_keys_for_vlm", "_strip_think_blocks"],
}

#: The old private names that stay as aliases of the public ones (phase 5, as
#: image-forward does): (module, old name, public name).
ALIASES = [
    ("dagspaces.common.vllm_inference", "_build_engine_kwargs", "build_engine_kwargs"),
    ("dagspaces.common.vllm_inference", "_build_sampling_params", "build_sampling_params"),
    ("dagspaces.common.vllm_inference", "_remap_lora_keys_for_vlm", "remap_lora_keys_for_vlm"),
    ("dagspaces.common.vllm_inference", "_strip_think_blocks", "strip_think_blocks"),
    ("dagspaces.vlm_geoprivacy_bench.stages.compute_metrics", "_extract_first_char",
     "extract_first_char"),
]


def _top_level_names(module: str) -> set[str]:
    """Names a module binds at top level, read from its source (no import:
    some, like privacylens's cirl_protocol stages, take over a minute to import)."""
    base = REPO / Path(*module.split("."))
    path = base.with_suffix(".py") if base.with_suffix(".py").is_file() else base / "__init__.py"
    names: set[str] = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return names


def _missing(module: str, wanted) -> list[str]:
    missing = [n for n in wanted if n not in _top_level_names(module)]
    if missing:  # bound some other way (star import, loop): ask the module itself
        mod = importlib.import_module(module)
        missing = [n for n in missing if not hasattr(mod, n)]
    return missing


@pytest.mark.parametrize("module", sorted(API))
def test_listed_names_exist(module):
    missing = _missing(module, API[module])
    assert not missing, f"{module} lost project API names: {missing}"


@pytest.mark.parametrize("module", sorted(PRIVATE_IN_USE))
def test_private_names_in_use_exist(module):
    missing = _missing(module, PRIVATE_IN_USE[module])
    assert not missing, f"{module} lost names project code imports: {missing}"


@pytest.mark.parametrize("module,old,new", ALIASES,
                         ids=[f"{m.rsplit('.', 1)[1]}.{o}" for m, o, _ in ALIASES])
def test_an_old_private_name_is_an_alias(module, old, new):
    mod = importlib.import_module(module)
    assert getattr(mod, old) is getattr(mod, new)
