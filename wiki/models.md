# Model configs in this project

The framework page is [docs/models.md](https://github.com/pendulating/text-forward/blob/main/docs/models.md): the layout, the YAML
schema, the key fields, the node-local mirror and the special cases. To add a
model, see [docs/add-a-model.md](https://github.com/pendulating/text-forward/blob/main/docs/add-a-model.md). **Which models to
use** is [canonical-models.md](canonical-models.md): the canonical 13-model task
set (established 2026-07-13), the gpt-oss **harmony** requirement and the vLLM
version constraints.

## This project's configs

This project's fine-tuned checkpoints (sft-canonical*, sft-ci,
sft-contentless-v6, m2-*, k3-*; 63 configs) are in
`research/conf/common/model/<family>/` since split phase 3d, with the same
names, so `model=qwen3.5-9b/m2-full-ckpt450` still works: the search-path
plugin adds `research/conf/common` (listed in `pyproject.toml`
`[tool.text-forward] conf-roots`). The VLM checkpoint `qwen3.5-9b/sft-ci-vlm` is
in `research/conf/vlm_geoprivacy_bench/model/`.
`scripts/models/build_canonical_sft_model_yamls.py` writes there.

This cluster's SLURM launchers: [slurm-and-env.md](slurm-and-env.md). (The root
`models/` and `launchers/` symlinks to the config folders were removed
2026-12-20.)

## The zoo on this cluster

`TEXT_FORWARD_MODEL_ZOO` is `/share/ju/matt/zoo/models` here (`server.env`).
Entries:

```
Qwen3.5-{0.8,2,4,9,27}B, Qwen3.5-9B-SFT-CI, Qwen3.5-9B-SFT-from-2026-03-21
Qwen2.5-7B-Instruct, Qwen2.5-72B-Instruct, Qwen2.5-72B-Instruct-AWQ
Qwen2.5-VL-{3,7}B-Instruct(-AWQ), Qwen3-VL-8B-Instruct
Qwen3-30B-A3B-Instruct-2507, Qwen3-32B-AWQ
Llama-3.1-8B, Llama-3.1-8B-Instruct, Llama-3.2-11B-Vision, Llama-3.3-70B-Instruct
Phi-4, Phi-4-multimodal-instruct
Gemma-3-12B-IT, Gemma-4-E4B, Gemma-4-31B-it, Gemma-4-26B-A4B
GPT-OSS-20B, GPT-OSS-20B-SFT-merged
OpenThinker-7B, OpenThinker3-7B
context-reasoner-ppo_open_thinker_acc_reward
intfloat_e5_base  (embeddings)
```

## Training notes (grpo_training)

- **Qwen3.5 + TRL GRPO**: vLLM generation is off (`training.grpo.use_vllm=false`)
  because of unresolved Qwen3.5 + vLLM + TRL issues; retest after upgrades.
- **QLoRA models (≥12B)**: single GPU only; use `training/sft=sft_27b`.
- **GPT-OSS-20B**: dequantized (MXFP4 → bf16) at about 40 GB, 2 GPUs via DDP;
  use `training/sft=gpt_oss` with `slurm_train_2x`.

## History: Gemma-4 and transformers under vLLM 0.19

Gemma-4 (`Gemma4ForConditionalGeneration`) needs transformers ≥ 5.5.0, but the
vLLM 0.19.0 wheel declared `transformers<5`, so the install was vLLM first, then
`uv pip install --upgrade "transformers>=5.5.0,<6"`. The vLLM 0.25 venv
(`.venv-vllm025cu129`) no longer needs this.
