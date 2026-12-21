# Add a model

## 1. Download it to the zoo

```bash
huggingface-cli download <org>/<ModelName> \
  --local-dir $TEXT_FORWARD_MODEL_ZOO/<ModelName>

# A gated model: huggingface-cli login first.
```

By convention `<ModelName>` is the Hugging Face repo leaf (`Qwen3.5-9B`,
`Phi-4`, `Gemma-3-12B-IT`).

## 2. Write the model config

Path: `dagspaces/common/conf/model/<family>/<variant>.yaml` for a model from the
zoo. A checkpoint you trained, or a model only your project uses, is a project
config: `<project conf root>/common/model/<family>/<variant>.yaml`, with its
paths under `${project_root:}` (see [project-repos.md](project-repos.md)).

Naming: `<family>` is the model family and size (`qwen3.5-9b`, `gemma-3-12b`);
`<variant>` is `base`, `instruct`, `it`, `awq`, or a checkpoint name.

```yaml
# @package _global_
model:
  model_source: ${oc.env:TEXT_FORWARD_MODEL_ZOO}/<ModelName>
  model_family: <family_tag>           # the W&B family:<x> tag
  thinking_mode: off                   # on only if the model reasons natively and you want it
  chat_template_kwargs:
    enable_thinking: false
  engine_kwargs:
    max_model_len: 8192
    max_num_seqs: 32
    tensor_parallel_size: 1            # match the launcher's GPU count
    trust_remote_code: true
  batch_size: 0
  concurrency: 1
```

- **Tensor parallelism:** for 13B–30B dense models try TP=2 first; for 70B+
  use TP=4, or an AWQ variant on TP=2. Pick the launcher with the same GPU count
  (`slurm_gpu_2x`, ...).
- **A LoRA checkpoint:** add `lora_path`, and set `enable_lora: true`,
  `max_lora_rank: 64` (or your rank) and `enforce_eager: true`.
- **AWQ:** usually no extra kwargs; vLLM detects the quantization.

The schema and the key fields are in [models.md](models.md).

## 3. Smoke-test with an eval

```bash
dagspace goldcoin_hipaa -m hydra/launcher=local pipeline=full_eval \
  model=<family>/<variant> runtime.debug=true runtime.sample_n=5
```

The inference nodes go to `slurm_gpu_1x` (`TEXT_FORWARD_EVAL_INFER_LAUNCHER`);
see [slurm-and-env.md](slurm-and-env.md#3-run) to run them on your own GPU.

## 4. Fine-tune it (optional)

Train SFT or GRPO with the training dagspace, with `model=<family>/<variant>`
as the base:

```bash
SFT_DATASET_PATH=<parquet> dagspace training -m pipeline=sft model=<family>/<variant>
```

Then write a sibling config that adds `lora_path` pointing at the checkpoint
(`<run dir>/sft/outputs/sft/checkpoint`), and evaluate that config. GRPO and
its reward plugins are in [project-repos.md](project-repos.md#training-plugins).

For a large model, pick an SFT config and a launcher with more GPUs:

| Case | Overrides |
|------|-----------|
| QLoRA, one GPU (for example a 27B model) | `training/sft=sft_27b` |
| A dequantized model that needs FSDP on 2 GPUs (gpt-oss-20b) | `training/sft=gpt_oss pipeline.graph.nodes.sft_training.launcher=slurm_train_2x` |
| DDP over N GPUs | `pipeline.graph.nodes.sft_training.launcher=slurm_train_<N>x` |

The SFT stage starts one process per GPU of its job. See
[models.md](models.md#special-cases).

## Gotchas

- **Qwen3.5 LoRA on the VLM architecture:** the key remap happens on load (see
  [models.md](models.md#special-cases)).
- **VLMs:** a dagspace-local config (`dagspaces/vlm_geoprivacy_bench/conf/model/<family>/<variant>-vlm.yaml`)
  when image handling differs; keep the `-vlm` suffix so it does not shadow the
  shared config.
- **Chat template:** check that `<model_source>/tokenizer_config.json` has a
  `chat_template` (Gemma-4 keeps it in the processor). Otherwise vLLM falls back
  to a generic template and the prompts misalign.
- **Reasoning models:** check the reasoning parser picked for the model path, or
  set `model.reasoning_parser` (see [thinking-modes.md](thinking-modes.md)).
