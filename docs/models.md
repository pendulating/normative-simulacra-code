# Model configs

This page is the mechanics: where model configs live, their YAML schema, the
model zoo and the node-local mirror. To add a model, see
[add-a-model.md](add-a-model.md).

## Layout

Shared across all dagspaces: `dagspaces/common/conf/model/<family>/<variant>.yaml`,
for example `qwen3.5-9b/base.yaml`. Pick one with `model=<family>/<variant>`
on the command line.

Hydra searches the dagspace's own `conf/` first, then the project config roots,
then `dagspaces/common/conf/` (see [architecture.md](architecture.md#the-configs)).
So:

- **A dagspace-local config** (`dagspaces/<name>/conf/model/...`) takes
  precedence over the shared one with the same name. The two VLM dagspaces name
  their local configs with a `-vlm` suffix (`qwen3.5-9b/instruct-vlm`, ...) so
  that they do not shadow the shared config of the same name.
- **A project's configs** (fine-tuned checkpoints, models only the project uses)
  go in a project config root: `<root>/common/model/<family>/<variant>.yaml`
  for every dagspace, or `<root>/<dagspace>/model/...` for one. Give them names
  that no framework config uses, because a project config wins over a framework
  config of the same name. See [project-repos.md](project-repos.md).

Framework model configs contain no checkpoint paths and no site paths:
`tests/common/test_model_configs.py` checks that each one reads its weights from
the zoo.

## The model zoo

Weights live at `$TEXT_FORWARD_MODEL_ZOO/<ModelName>/` (set the folder in
`server.env`). Framework configs write
`model_source: ${oc.env:TEXT_FORWARD_MODEL_ZOO}/<ModelName>`, where
`<ModelName>` matches the Hugging Face repo leaf (`Qwen3.5-9B`, `Phi-4`,
`Gemma-4-31B-it`, ...).

## YAML format

Model configs use `# @package _global_`, so the `model:` key merges into the
top level.

A base model:

```yaml
# @package _global_
model:
  model_source: ${oc.env:TEXT_FORWARD_MODEL_ZOO}/Qwen3.5-9B
  model_family: qwen3.5
  thinking_mode: off
  chat_template_kwargs:
    enable_thinking: false
  engine_kwargs:
    max_model_len: 8192
    max_num_seqs: 32
    tensor_parallel_size: 1
    trust_remote_code: true
  batch_size: 0
  concurrency: 1
```

A LoRA checkpoint (vLLM native LoRA; a project config, with its path under the
project root):

```yaml
# @package _global_
model:
  model_source: ${oc.env:TEXT_FORWARD_MODEL_ZOO}/Qwen3.5-9B
  model_family: qwen3.5
  lora_path: ${project_root:}/outputs/<run>/sft/checkpoint
  thinking_mode: off
  chat_template_kwargs:
    enable_thinking: false
  engine_kwargs:
    max_model_len: 8192
    max_num_seqs: 16
    tensor_parallel_size: 1
    trust_remote_code: true
    enforce_eager: true
    enable_lora: true
    max_lora_rank: 64
  batch_size: 0
  concurrency: 1
```

## Key fields

| Field | Purpose |
|---|---|
| `model_source` | The Hugging Face model folder |
| `model_family` | The W&B `family:<x>` tag; also selects template handling |
| `thinking_mode` | `on` / `off`: the single source of the thinking flag (see [thinking-modes.md](thinking-modes.md)) |
| `chat_template_kwargs.enable_thinking` | The older form of the same flag |
| `reasoning_parser` | `auto` (default), a vLLM parser name, or null |
| `lora_path` | A LoRA adapter to serve on top of `model_source` |
| `engine_kwargs.tensor_parallel_size` | Must match the launcher's GPU count |
| `engine_kwargs.enable_lora`, `max_lora_rank` | LoRA serving |
| `engine_kwargs.enforce_eager` | Turns off CUDA graphs (often needed with LoRA on Qwen3.5) |
| `batch_size: 0` | vLLM manages the batching |

`engine_kwargs` go to the vLLM `LLM(...)` constructor after
`filter_vllm_engine_kwargs` drops the keys the installed vLLM does not know.

## Node-local mirror

The zoo usually lives on a network disk, and every engine start reads the
weights again. `scripts/ops/sync_model_registry_to_scratch.sh` mirrors models to
node-local disk; set `TEXT_FORWARD_MODEL_REGISTRY` in `server.env` to the mirror
root. `resolve_model_source` (`dagspaces/common/model_registry.py`) then swaps
the path at the load boundary only, and only when the mirror's
`.sync_complete` marker names the same source path; otherwise it returns the
zoo path. Configs, W&B records and metadata keep the zoo path, and the mirror
keeps the zoo folder name, so path-based detection (harmony, reasoning parser,
AWQ) behaves the same.

## Special cases

- **Qwen3.5 LoRA on the VLM architecture.** An adapter trained with
  `AutoModelForCausalLM` has CausalLM key prefixes. `vllm_inference` remaps them
  into a fresh temporary folder per call (an older version cached the remap
  inside the adapter folder and served a stale remap after a retrain).
- **QLoRA (models ≥ 12B in 4-bit)**: train on one GPU; quantized parameters
  cannot be synced across DDP ranks. `training/sft=sft_27b` is the QLoRA SFT
  config (`training.sft.quantization.load_in_4bit: true`, nf4; written for
  Qwen3.5-27B on one 48 GB GPU).
- **Large dequantized models** (for example gpt-oss-20b, MXFP4 → bf16, about
  40 GB): train on 2 GPUs with FSDP, which shards the model (DDP copies it to
  each GPU and runs out of memory). `training/sft=gpt_oss` sets
  `training.sft.fsdp`; give the node a 2-GPU launcher:
  `pipeline.graph.nodes.sft_training.launcher=slurm_train_2x`. The SFT stage
  starts one process per GPU of its job (`accelerate launch`).
- **gpt-oss** returns a harmony `analysis` and `final` channel; the answer is
  the `final` channel (see [thinking-modes.md](thinking-modes.md)).


## Version pins

The core install pins vLLM (0.25, CUDA 12.9 wheel) and torch, and constrains
the CUDA-linked packages (FlashInfer, triton, transformers, ...) to the versions
the vLLM wheel was built against. A model family that needs a newer vLLM needs
its own venv (see [gotchas.md](gotchas.md#one-venv-per-launcher)).

The pins are in `pyproject.toml`: vLLM and torch in `[project] dependencies`,
the cu129 index in `[tool.uv.sources]`, and the CUDA-linked versions in
`[tool.uv] constraint-dependencies` (triton, FlashInfer, transformers,
tokenizers, huggingface-hub, safetensors, compressed-tensors, xgrammar,
numpy).
