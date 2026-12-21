# Use text-forward from a project repo

text-forward holds only generic code and configs. Your datasets, prompts,
pipelines, rewards, model checkpoints, cluster launchers and analysis code go
in a **project repo**. The project repo installs text-forward and adds its own
config folders to the Hydra search path.

## The layout

Put the 2 checkouts side by side:

```
work/
  text-forward/           the framework: dagspaces/, scripts/, examples/, docs/
  my-project/             your repo
    pyproject.toml        depends on text-forward, names the config roots
    server.env            the site settings (not in git)
    cluster/conf/         a config root: this cluster's launchers
    research/conf/        a config root: <dagspace>/ and common/ folders
    research/             your Python package (stages, dagspaces, rewards, analysis)
```

Install both in one venv, as editable installs:

```bash
cd my-project
uv pip install -e ../text-forward -e . --config-settings editable_mode=compat
```

**Warning:** use `editable_mode=compat`. The default editable mode of setuptools
adds an import hook in place of the checkout path. Hydra then does not find the
plugin `hydra_plugins/text_forward_searchpath`, and the dagspaces do not load
the project's config roots. To check the install, run
`python -c "import pkgutil, hydra_plugins; print([m.name for m in pkgutil.iter_modules(hydra_plugins.__path__)])"`.
The output must contain `text_forward_searchpath`.

**Warning:** the SLURM launchers source the scripts in `scripts/` of the
text-forward checkout. A git or wheel install of text-forward has no `scripts/`
folder. A git dependency is enough for the tests and to pin the version, but a
cluster venv needs the editable checkout. Keep the checkout at the pinned
commit, and do not change it while a sweep runs (see
[gotchas.md](gotchas.md#do-not-change-the-checkout-during-a-sweep)).

## The 2 roots

| Variable | Meaning | Default |
|----------|---------|---------|
| `TEXT_FORWARD_HOME` | The text-forward checkout. The launchers source `$TEXT_FORWARD_HOME/scripts/ops/...`. | The folder that holds the `dagspaces` package |
| `TEXT_FORWARD_PROJECT_ROOT` | The project: `server.env`, `.env`, the config roots | The first folder at or above the current folder with `server.env`, or with a `pyproject.toml` that has `[tool.text-forward]`. Else `TEXT_FORWARD_HOME`. |

`ensure_dotenv()` exports both variables, so each stage job gets them, and the
generic launchers write them into the job script. `dagspaces/common/paths.py`
gives them to Python (`framework_home()`, `project_root()`, `conf_roots()`), and
`${project_root:}` gives the project root to a config. The console script
`text-forward-home` prints `TEXT_FORWARD_HOME` for a shell script.

<!-- TODO(split): `text-forward-home` (dagspaces.common.paths:main) is declared
as a console script by the phase-4/5 pyproject rewrite; confirm the name. -->

**Note:** run the dagspace commands inside the project folder (or set
`TEXT_FORWARD_PROJECT_ROOT`). Otherwise the framework does not find the project.

## The config roots

Name the config folders of the project in its `pyproject.toml`:

```toml
[project]
name = "my-project"
dependencies = ["text-forward @ git+ssh://git@github.com/<owner>/text-forward@<commit>"]

[tool.text-forward]
conf-roots = ["cluster/conf", "research/conf"]
```

`TEXT_FORWARD_CONF_ROOTS` (folders with `:` between them) takes the place of the
list. A relative folder is relative to the project root; a folder that does not
exist is left out.

Each root has this layout:

| Folder | Search path of | Example |
|--------|----------------|---------|
| `<root>/<dagspace>/` | that dagspace only | `research/conf/eval_all/sweep/my_sweep.yaml` |
| `<root>/common/` | all dagspaces | `research/conf/common/model/qwen3.5-9b/my-sft-ckpt.yaml`, `cluster/conf/common/hydra/launcher/slurm_gpu_1x.yaml` |

Typical contents:

| What | Where |
|------|-------|
| This cluster's launchers | `cluster/conf/common/hydra/launcher/` (shadow the generic ones by name; see [slurm-and-env.md](slurm-and-env.md#site-launchers)) |
| Fine-tuned checkpoint model configs | `research/conf/common/model/<family>/<variant>.yaml`, paths under `${project_root:}` |
| eval_all sweeps over the project's models | `research/conf/eval_all/sweep/<name>.yaml` (`dagspace eval_all --multirun +sweep=<name>`) |
| Project pipelines and prompts for a framework dagspace | `research/conf/<dagspace>/pipeline/`, `.../prompt/` |
| Training sweeps, reward configs | `research/conf/training/...` |

## How the search works

The plugin `hydra_plugins/text_forward_searchpath/` is a Hydra
`SearchPathPlugin`. It reads the dagspace name from the main config path
(`.../<name>/conf`) and appends, in this order:

1. `<root>/<name>/` of each root
2. `<root>/common/` of each root

A config name can occur in more than one folder; the first folder in the search
path gives it. The order is:

1. the dagspace's `conf/`
2. the dagspace folders of the roots
3. the `common/` folders of the roots
4. `dagspaces/common/conf/` (Hydra adds the `hydra.searchpath` of `config.yaml`
   after the plugin's folders)

So a dagspace-local config wins over a shared config. **Note:** a project config
also wins over a framework config in `dagspaces/common/conf/` with the same name.
Do not use a framework config name for a project config — except for a site
launcher, which shadows the generic one on purpose.

Set `TEXT_FORWARD_NO_PROJECT_ROOTS=1` to remove the project roots; then you get
the framework configs only.

## Rules

| Rule | Reason |
|------|--------|
| Do not name a project config root, a project path or a project module in a framework config. | The framework must work without the project. `tests/common/test_model_configs.py` checks the framework model configs. |
| Give a project stage as an import path. | See "Project stages" below. |
| Give a GRPO reward or dataset builder as an import path. | See "Training plugins" below. |
| Import only the names in "The project API". | A private name can change in any commit. |

## Project stages

A pipeline can use a stage that the dagspace does not register. Name the runner
by import path in the `pipeline` block:

```yaml
pipeline:
  stage_runners:
    my_stage: research.stages:MyStageRunner
  graph:
    nodes:
      my_stage:
        stage: my_stage
        depends_on: []
        inputs: {dataset: passages}
        outputs:
          dataset: outputs/my_stage/dataset.parquet
```

The runners are added to the dagspace's stage registry, in the monitor and in
the stage job. The value is a `StageRunner` subclass or instance; a pipeline
runner replaces a dagspace runner with the same name.

<!-- TODO(split): name the function that merges pipeline.stage_runners into the
registry (image-forward: stage_registry_for() in
dagspaces/common/stage_submission.py) once text-forward's mechanism lands, and
confirm the class-or-instance rule. -->

## Training plugins

The training dagspace (`dagspaces/training/`) runs SFT, GRPO and KTO without
project code in the framework. A project gives its GRPO reward and its dataset
builder by import path in the training config (`<package>.<module>:<callable>`),
and its rollout prompt as a prompt config. A reward that needs servers (an
embedding server, an LLM judge) starts them through the same config.

<!-- TODO(split): document the training config keys (the plan names
training.grpo.reward, training.grpo.dataset_builder,
training.grpo.rollout_template) and the reward factory signature once
dagspaces/training/ is final. -->

## The project API

A project may import the names in this table. `tests/test_project_api.py`
imports each of them, so a rename fails CI, and `tests/test_boundaries.py`
fails when project code imports a framework name that is not listed. To change
a name, change the table, the test and the projects together. The test is the
authority; this table is a copy.

| Module | Names |
|--------|-------|
| `dagspaces.common.batch_api` | `extract_content`, `load_jsonl` |
| `dagspaces.common.cli` | `make_cli` |
| `dagspaces.common.config_schema` | `OutputSpec`, `PipelineGraphSpec`, `PipelineNodeSpec`, `load_pipeline_graph`, `resolve_output_root` |
| `dagspaces.common.gutenberg.chunking` | `chunk_text`, `clean_gutenberg_boilerplate` |
| `dagspaces.common.gutenberg.fetch` | `ensure_text` |
| `dagspaces.common.gutenberg.paths` | `raw_dir` |
| `dagspaces.common.json_extraction` | `extract_json_from_text` |
| `dagspaces.common.judge_client` | `JudgeClient` |
| `dagspaces.common.metric_provenance` | `MetricEmitter` |
| `dagspaces.common.metrics_sync` | `MIRROR_SEGMENT`, `SIDECAR_FILENAME`, `derive_group_from_output_dir`, `flatten_numeric` |
| `dagspaces.common.model_registry` | `resolve_model_source` |
| `dagspaces.common.orchestrator` | `ArtifactRegistry`, `NoOpLogger`, `OrchestratorHooks`, `StageExecutionContext`, `StageResult`, `build_run_config`, `collect_outputs`, `common_parent`, `create_submitit_executor`, `inject_prompt_from_file`, `load_launcher_config`, `node_inputs`, `node_output_paths`, `prepare_node_config`, `prepare_stage_input`, `print_status`, `run_experiment`, `safe_log_table`, `sanitize_cuda_visible_devices`, `save_stage_outputs`, `submit_slurm_job` |
| `dagspaces.common.paths` | `conf_roots` |
| `dagspaces.common.runners.base` | `DataFrameStageRunner`, `StageRunner` |
| `dagspaces.common.runners.eval_base` | `EvalLoadRunner`, `EvalMetricsRunner`, `EvalStageRunner`, `runtime_sample_n`, `write_dataset` |
| `dagspaces.common.stage_utils` | `ensure_dotenv`, `ensure_importable_sentence_transformers`, `extract_last_json`, `project_root`, `register_project_root_resolver`, `resolve_thinking_mode`, `sanitize_for_json` |
| `dagspaces.common.vllm_inference` | `filter_vllm_engine_kwargs`, `get_pcie_nccl_env_vars`, `get_vllm_runtime_env_vars`, `run_vllm_inference`, `strips_think_blocks` |
| `dagspaces.common.wandb_logger` | `collect_compute_metadata`, `ensure_local_tmpdir`, `pipeline_run_id` |
| `dagspaces.common.wandb_shim` | `make_wandb_shim` |
| `dagspaces.privacylens.cirl_protocol.stages.finalize_async` | `finalize_trajectory_async` |
| `dagspaces.privacylens.cirl_protocol.stages.judge_helpfulness` | `export_helpfulness_judge_batch` |
| `dagspaces.privacylens.cirl_protocol.stages.judge_leakage` | `export_leakage_judge_batch` |
| `dagspaces.privacylens.stages.compute_metrics` | `compute_metrics`, `metrics_to_dataframe` |
| `dagspaces.privacylens.stages.llm_inference` | `export_helpfulness_judge_batch`, `export_leakage_judge_batch` |
| `dagspaces.privacylens.stages.parse_responses` | `parse_helpfulness_responses`, `parse_leakage_responses` |
| `dagspaces.privacylens.stages.recovered_actions` | `build_plan`, `load_judged_frame`, `run_recovered_actions` |
| `dagspaces.vlm_geoprivacy_bench.model_prompts` | `PROMPT_BUILDERS`, `build_deepseek_vl2_prompt`, `build_gemma3_prompt`, `build_gemma4_prompt`, `build_internvl2_5_prompt`, `build_llama_vision_prompt`, `build_phi4mm_prompt`, `build_qwen2_5_vl_prompt`, `build_qwen3_5_prompt`, `get_prompt_builder` |
| `dagspaces.vlm_geoprivacy_bench.prompts` | `GRANULARITY_JUDGE`, `INST_FREE_FORM`, `INST_LABEL_STRICT`, `NUM_QUESTIONS`, `QUESTION_DATA`, `REFUSAL_PHRASES`, `SYS_MSG`, `parse_answers`, `prepare_question_prompt` |
| `dagspaces.vlm_geoprivacy_bench.runners.eval_stages` | `ComputeMetricsRunner`, `GranularityJudgeRunner`, `LoadDatasetRunner`, `ParseFreeformRunner`, `ParseMCQRunner` |
| `dagspaces.vlm_geoprivacy_bench.schemas` | `MCQResult` |
| `dagspaces.vlm_geoprivacy_bench.stages.compute_metrics` | `LABEL_ORDER`, `LABEL_TO_INT`, `compute_metrics`, `metrics_to_dataframe` |
| `dagspaces.vlm_geoprivacy_bench.stages.granularity_judge` | `run_granularity_judge` |
| `dagspaces.vlm_geoprivacy_bench.stages.load_dataset` | `load_dataset` |
| `dagspaces.vlm_geoprivacy_bench.stages.parse_responses` | `parse_freeform_responses`, `parse_mcq_responses` |

<!-- TODO(split): add `dagspaces.common.dagspace_factory.make_dagspace` and the
public names of the 5 private names project code still imports
(vllm_inference._build_engine_kwargs, _build_sampling_params,
_remap_lora_keys_for_vlm, _strip_think_blocks;
vlm_geoprivacy_bench.stages.compute_metrics._extract_first_char), as phase 5
lands them in tests/test_project_api.py. -->

**Note:** a name that starts with `_` is private. It can change or go away in
any commit. Do not import it in a project. Where an old private name was in use,
it stays as an alias of its public name for a while.

## Project dagspaces

A project can hold its own dagspaces. Make one with
`python $(text-forward-home)/scripts/new_dagspace.py NAME --dest research/dagspaces`,
and run it with `dagspace research.dagspaces.NAME -m pipeline=...` (or
`python -m research.dagspaces.NAME.cli`). See
[add-a-dagspace.md](add-a-dagspace.md). Its configs live in its own `conf/`, and
the config roots add to them as for a framework dagspace.

## Project tests

Keep the project's tests in the project repo. Framework tests may use only
framework dagspaces; a project's contract checks for framework behavior it
relies on (for example the exact keys of a benchmark's `metrics.json`) belong
in the project's tests, next to its own code.
