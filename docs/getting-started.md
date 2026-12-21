# Getting started

Seven steps from a clone to your own task. Each step names the page with the
details.

You need Linux x86_64, an NVIDIA GPU with a CUDA 12.9 driver for steps 3–6,
Python 3.12 and [uv](https://docs.astral.sh/uv/).

## 1. Clone and install

```bash
git clone git@github.com:<owner>/text-forward.git
cd text-forward
uv sync                       # the core: vLLM, torch, Hydra, submitit, pandas, W&B
source .venv/bin/activate
```

Add extras for what you need:

| Extra | For |
|-------|-----|
| `train` | SFT and GRPO (TRL, pinned to 1.8.0; PEFT, accelerate, datasets) |
| `kernels` | Fast attention and the Qwen3.5 kernels for training (flash-attn, causal-conv1d, flash-linear-attention). uv builds the first two from source, which takes about an hour. |
| `judge` | The LLM-judge client and the batch API (openai) |
| `embed` | sentence-transformers |
| `vision` | The VLM benchmarks (Pillow) |
| `wandb` | W&B logging. wandb is in the core for now, so this extra changes nothing yet. |
| `notebooks` | marimo, matplotlib, scipy, scikit-learn, umap-learn |
| `dev` | pytest, ruff |

```bash
uv sync --extra train --extra judge --extra dev
```

The lists are `[project.optional-dependencies]` in `pyproject.toml`.

<!-- TODO(split): whether a scripts/build_venv.sh wraps `uv sync` for cluster
venvs, as in image-forward (see the TODO in slurm-and-env.md). -->

Check the install with the tests that need no GPU, SLURM or local data:

```bash
pytest -m "not gpu and not slurm and not data"
```

CI (`.github/workflows/ci.yml`) runs the same selection and `ruff check .`.

## 2. Write server.env

```bash
cp server.env.example server.env
```

Set at least `TEXT_FORWARD_MODEL_ZOO` (your model weights) and, on a cluster,
`TEXT_FORWARD_VENV_ACTIVATE` and the `TEXT_FORWARD_SLURM_*` keys of your
partition. Put API keys in `.env`. See [slurm-and-env.md](slurm-and-env.md).

## 3. Run the example pipeline on one local GPU

The `_template` dagspace runs one generate stage over a text column. Its default
data is `examples/passages/`: 10 public-domain passages.

```bash
dagspace _template pipeline=generate_passages runtime.sample_n=3
```

The default model is `qwen3.5-2b/instruct` (from `TEXT_FORWARD_MODEL_ZOO`);
give another with `model=<family>/<variant>`. `runtime.sample_n=3` runs 3 of
the 10 passages. The output is
`outputs/<date>_TEMPLATE/<time>/template/outputs/generate/results.parquet`: one
row per passage, with the model's answer in `answer`.

## 4. Run the same pipeline on SLURM

Change only the launcher of the stage. The template's node takes its launcher
from `runtime.stage_launcher` (null: the stage runs in the CLI process):

```bash
dagspace _template pipeline=generate_passages runtime.stage_launcher=slurm_gpu_1x
```

The CLI stays in your shell as the monitor and waits for the stage job. The
launchers read the partition and the venv from `server.env`. See
[slurm-and-env.md](slurm-and-env.md#3-run).

## 5. Run a benchmark on any model

```bash
dagspace goldcoin_hipaa -m pipeline=full_eval model=<family>/<variant>
```

`model=` takes any config under `dagspaces/common/conf/model/` or in your
project's config roots, a LoRA checkpoint included (a config with
`lora_path`; see [models.md](models.md)). For a model set over every benchmark,
use `eval_all` (see [benchmarks/eval_all.md](benchmarks/eval_all.md)). The
judged benchmarks need a judge endpoint (`JUDGE_SERVER_URL`; see
[benchmarks/README.md](benchmarks/README.md#judges)).

## 6. Train SFT, or GRPO with your own reward

The training dagspace runs SFT and GRPO, each on a LoRA adapter:

```bash
# SFT on a parquet with a `messages` column (chat messages)
SFT_DATASET_PATH=<parquet> dagspace training -m pipeline=sft model=<family>/<variant>

# GRPO from the SFT adapter, over a parquet with a `text` column
GRPO_PROMPTS_PATH=<parquet> dagspace training -m pipeline=grpo \
    model=<family>/<variant> +model.lora_path=<SFT adapter> training/grpo=my_task
```

GRPO has no built-in reward. Your reward and dataset builder are functions in
your project, named by import path in a `training/grpo` config (`my_task`
above), so the framework code does not change. See
[project-repos.md](project-repos.md#training-plugins) for the plugin keys and a
minimal reward.

## 7. Add a stage or a dagspace

```bash
python scripts/new_dagspace.py notes          # dagspaces/notes/ and its tests
pytest tests/test_notes_dagspace.py           # no GPU necessary
```

Then change the prompt and the stage. See [add-a-dagspace.md](add-a-dagspace.md)
and [add-a-stage.md](add-a-stage.md). To keep your work out of the framework
checkout, make the dagspace in your project repo (`--dest`; see
[project-repos.md](project-repos.md)).

Before a large run, read [gotchas.md](gotchas.md).
