# Getting started

Seven steps from a clone to your own task. Each step names the page with the
details.

You need Linux x86_64, an NVIDIA GPU with a CUDA 12.9 driver for steps 3–6,
Python 3.12 and [uv](https://docs.astral.sh/uv/).

## 1. Clone and install

```bash
git clone git@github.com:<owner>/text-forward.git
cd text-forward
uv sync                       # the core: vLLM, torch, Hydra, submitit, pandas
source .venv/bin/activate
```

Add extras for what you need:

| Extra | For |
|-------|-----|
| `train` | SFT, GRPO, KTO (TRL, PEFT, accelerate, datasets) |
| `judge` | The LLM-judge client (OpenAI-compatible APIs) |
| `embed` | sentence-transformers |
| `vision` | The VLM benchmarks (Pillow) |
| `wandb` | W&B logging |
| `notebooks` | marimo, matplotlib |
| `dev` | pytest, ruff |

```bash
uv sync --extra train --extra judge --extra wandb
```

<!-- TODO(split): confirm the extras names and contents against the
core + extras pyproject rewrite, and whether a scripts/build_venv.sh wraps
`uv sync` for cluster venvs as in image-forward. -->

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
dagspace _template -m hydra/launcher=local pipeline=<example pipeline>
```

The output is a parquet table under `multirun/<date>_<name>/<time>/0/outputs/`,
one row per passage with the model's answer.

<!-- TODO(split): give the template's pipeline name and output path once
dagspaces/_template/ and examples/passages/ land. -->

## 4. Run the same pipeline on SLURM

Change only the launcher of the stage: give its node a SLURM launcher (for
example `slurm_gpu_1x`) in place of null. The monitor stays in your shell
(`hydra/launcher=local`) or becomes a small CPU job (`hydra/launcher=slurm_monitor`).
The launchers read the partition and the venv from `server.env`. See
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

The training dagspace runs SFT, GRPO and KTO. Your GRPO reward and dataset
builder are named by import path in the training config, so they live in your
project and the framework code does not change. See
[project-repos.md](project-repos.md#training-plugins).

<!-- TODO(split): add the SFT and GRPO commands and a minimal reward plugin
example once dagspaces/training/ is final. -->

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
