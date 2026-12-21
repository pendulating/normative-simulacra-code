# SLURM and the site environment

A site is one cluster: its SLURM partitions, its paths, its CUDA and its GPU
interconnect. The framework reads the site settings from `server.env`. It
needs no change to the code.

## 1. Write server.env

```bash
cp server.env.example server.env
```

Set the keys for your cluster. Keep `server.env` out of git. Put API keys
(`OPENAI_API_KEY`, `HF_TOKEN`, ...) in `.env`, not in `server.env`.

`ensure_dotenv()` (`dagspaces/common/stage_utils.py`) loads `server.env` and
`.env` from the project root. The dagspace CLI (`make_cli`) calls it before
Hydra composes, because Hydra resolves some `${oc.env:...}` early (the
launcher in a multirun, `--cfg job --resolve`, `model_source`); each stage job
calls it again. A variable that the shell already sets does not change.

| Key | Content | Necessary |
|-----|---------|-----------|
| `TEXT_FORWARD_VENV_ACTIVATE` | The `activate` script of the venv. Each job sources it. | On SLURM |
| `TEXT_FORWARD_MODEL_ZOO` | The folder of local model weights. Every framework model config reads `${oc.env:TEXT_FORWARD_MODEL_ZOO}/<ModelName>`. | For a `model=` config |
| `TEXT_FORWARD_SLURM_PARTITION` | The partition of the jobs | No |
| `TEXT_FORWARD_SLURM_ACCOUNT`, `_QOS`, `_CONSTRAINT`, `_EXCLUDE` | More sbatch options. An unset key leaves the option out. | No |
| `TEXT_FORWARD_SLURM_WCKEY` | The sbatch wckey. Empty (the default) leaves the option out. | No |
| `TEXT_FORWARD_SLURM_BIN` | The folder of the SLURM client, when a node does not have it on `PATH` | No |
| `TEXT_FORWARD_JOB_PREFIX` | The first part of each job name. The default is `$USER`. | No |
| `TEXT_FORWARD_SITE_SETUP` | A shell script that each job sources after `server.env` (module loads, cache folders, an `LD_PRELOAD`) | No |
| `TEXT_FORWARD_PROJECT_ROOT` | The project root. The default is the first folder at or above the current one with `server.env` (see [project-repos.md](project-repos.md)). | No |
| `TEXT_FORWARD_HOME` | The text-forward checkout. The default is the folder of the installed `dagspaces` package. | No |
| `TEXT_FORWARD_CONF_ROOTS` | The project config folders, with `:` between them. The default is the project `pyproject.toml` list. | No |
| `TEXT_FORWARD_SERVER_ENV` | Another site file in place of `<project root>/server.env` | No |
| `TEXT_FORWARD_MODEL_REGISTRY` | A node-local mirror of the zoo (see [models.md](models.md#node-local-mirror)) | No |
| `TEXT_FORWARD_FFMPEG_LIBDIR` | FFmpeg 4–7 libraries for torchcodec (vLLM imports it) | When the nodes lack them |
| `TEXT_FORWARD_EVAL_INFER_LAUNCHER` | The launcher of the benchmark inference nodes. The default is `slurm_gpu_1x`. | No |
| `TEXT_FORWARD_SKIP_GPU_SANITIZE` | `1` skips the GPU probe before a stage | No |
| `JUDGE_SERVER_URL` | The OpenAI-compatible endpoint of the LLM judge (see [benchmarks/README.md](benchmarks/README.md#judges)) | For the judged benchmarks |
| `GUTENBERG_CACHE_ROOT` | The Gutenberg corpus cache (see [build-gutenberg-corpus.md](build-gutenberg-corpus.md)). The default is `<project root>/data/gutenberg_cache`. | No |
| `WANDB_DIR` | Where W&B writes its local run folders. Keep it outside the repo. | No |
| `NCCL_P2P_DISABLE`, `NCCL_IB_DISABLE`, `NCCL_SHM_DISABLE` | The GPU interconnect (see [NCCL](#nccl)) | Set them |

The framework sets `TEXT_FORWARD_DRIVER_VENV` and `TEXT_FORWARD_STAGE_PYTHON`
itself (see [the venv mirror](#node-local-venv-mirror)). Keys renamed in 2026
keep their old names readable for one release (`dagspaces/common/env_names.py`
lists them).

**Note:** do not use the names `SLURM_PARTITION` and so on. SLURM sets
`SLURM_*` variables in each job.

<!-- TODO(split): the generic GPU launchers do not set CUDA_HOME yet; only the
project's cluster launchers read TEXT_FORWARD_CUDA_HOME. Until they do, set
CUDA_HOME in TEXT_FORWARD_SITE_SETUP (see gotchas.md). -->

## 2. Check the config

```bash
dagspace goldcoin_hipaa pipeline=full_eval model=<family>/<variant> --cfg job | head -40
```

`dagspace <name>` runs `python -m dagspaces.<name>.cli`.

## 3. Run

The pipelines set `override /hydra/launcher: slurm_monitor`. With `-m`
(multirun), the monitor itself is a small CPU job that submits the stage
jobs. **The SLURM launchers work only in multirun mode.**

```bash
# Monitor as a SLURM job, stages as SLURM jobs
dagspace goldcoin_hipaa -m pipeline=full_eval model=<family>/<variant>

# Monitor in this shell, stages as SLURM jobs
dagspace goldcoin_hipaa -m hydra/launcher=local pipeline=full_eval model=<family>/<variant>

# A debug run: 5 rows
dagspace goldcoin_hipaa -m hydra/launcher=local pipeline=full_eval \
    model=<family>/<variant> runtime.debug=true runtime.sample_n=5
```

A node whose `launcher:` is set goes to SLURM; a node whose launcher is null
runs in the monitor's process. To run a node on the GPU of your own machine,
set its launcher to null:
`pipeline.graph.nodes.<node>.launcher=null`.

A pipeline can also take a node's launcher from a config key. The template
dagspace does (`launcher: ${runtime.stage_launcher}`, null by default), so
`runtime.stage_launcher=slurm_gpu_1x` sends its stage to a GPU job.

<!-- TODO(split): image-forward has one switch for this
(runtime.stage_launcher). The template dagspace reads runtime.stage_launcher;
text-forward's benchmark pipelines read TEXT_FORWARD_EVAL_INFER_LAUNCHER per
node instead. Decide whether the benchmarks adopt runtime.stage_launcher. -->

The job logs are in `<run dir>/.slurm_jobs/<node>/`. A real submitit SLURM
job leaves a `*_submission.sh` there, and its id is in `sacct`.

## The generic launchers

The framework has these launchers in `dagspaces/common/conf/hydra/launcher/`:

| Launcher | Job |
|----------|-----|
| `local` | No SLURM: the run stays in this process |
| `slurm_monitor` | A small CPU job for the monitor |
| `slurm_cpu` | A CPU stage (data preparation, metrics) |
| `slurm_gpu_1x`, `slurm_gpu_2x`, `slurm_gpu_4x` | An inference stage with 1, 2 or 4 GPUs |
| `slurm_train_1x` … `slurm_train_4x` | A training stage with 1 to 4 GPUs |

Each launcher reads the partition and the other sbatch options from
`server.env`; a key that is not set is null, and submitit leaves the option
out. Its `setup` lines export the 2 roots and the `server.env` path (written in
at compose time, because a job does not always get the submitter's
environment), then source `scripts/ops/load_server_env.sh`, the site setup
script, the venv and `scripts/ops/activate_stage_venv.sh`, in that order.

A node names its launcher with `launcher:`. Override one node from the command
line with `pipeline.graph.nodes.<node>.launcher=slurm_gpu_2x`. The per-node
loader (`load_launcher_config`) searches the same folders as Hydra, in the same
order, so a site launcher shadows a generic one for the nodes too.

Match the GPU count to the model: `model.engine_kwargs.tensor_parallel_size`
must equal the launcher's GPUs.

## Site launchers

A cluster that needs more than `server.env` puts its own launchers in a config
root of the project repo, for example `cluster/conf/common/hydra/launcher/`. A
launcher there takes the place of the generic launcher with the same name. Add
`cluster/conf` to `[tool.text-forward] conf-roots` (see
[project-repos.md](project-repos.md)). Start a site launcher from a generic one
and keep its `setup` lines: they source
`${oc.env:TEXT_FORWARD_HOME}/scripts/ops/...`.

Things a site launcher typically adds: a QOS per GPU count, a time limit
(`timeout_min`), `CUDA_HOME` for the node's toolkit, the node's own SLURM
client on `PATH`, `--requeue`, or a second venv for a stage with conflicting
dependencies (see [gotchas.md](gotchas.md#one-venv-per-launcher)).

## Running a driver under sbatch: the `srun` trap

If you submit the monitor yourself as an `sbatch` job, check `PATH` in the job.
submitit's SLURM backend is chosen only if `srun` is on `PATH`:

```python
# submitit/slurm/slurm.py
def affinity(cls) -> int:
    return -1 if shutil.which("srun") is None else 2
```

With no `srun`, `AutoExecutor` falls back to its LOCAL executor and runs the
stage as a subprocess on the monitor's node — a GPU stage on a CPU node, with no
error. `create_submitit_executor()` in `dagspaces/common/orchestrator.py`
raises when `srun` is missing; do not remove that check. Put the SLURM client
folder on `PATH` in the driver script (`TEXT_FORWARD_SLURM_BIN`). `srun` only
needs to exist; the launchers set `slurm_use_srun=False`.

## NCCL

NCCL's intra-node transports are P2P (GPU to GPU), SHM (shared host memory)
and NET (sockets). The transport keys come from `server.env` only: no
launcher, server script or vLLM helper sets them (`get_pcie_nccl_env_vars` sets
only `NCCL_DEBUG` and `VLLM_WORKER_MULTIPROC_METHOD`), and a key left unset is
NCCL's own choice. Set them for the node type:

| Node | `NCCL_P2P_DISABLE` | `NCCL_IB_DISABLE` | `NCCL_SHM_DISABLE` |
|------|-----|-----|-----|
| NVLink / SXM GPUs | 0 | 0 (or as the fabric needs) | 0 |
| PCIe-only GPUs | 1 | 1 | **0** |

**Do not turn off SHM.** With P2P and SHM both off, every tensor-parallel
all-reduce goes over TCP. Measured on an 8×A6000 PCIe node: a decode-shaped
all-reduce took 0.245 ms with SHM off and 0.069 ms with SHM on (3.5×); a
prefill-shaped one 33.2 ms against 16.9 ms; end-to-end vLLM throughput rose by
21–29%. On that node, P2P on made a 4-rank all-reduce hang (TP=2 survived),
so keep P2P off on PCIe.

## GPU sanitization

Before a stage, the orchestrator probes each allocated GPU in a subprocess,
removes broken ones from the visible set and lowers tensor parallelism to fit.
`TEXT_FORWARD_SKIP_GPU_SANITIZE=1` skips it.

## Node-local venv mirror

A vLLM venv holds about 80k mostly small files. On NFS, per-file round trips
make a cold `torch` + `vllm` + `flashinfer` import take minutes per process,
and a vLLM stage starts three processes (parent, EngineCore, worker). A copy
of the venv on node-local disk removes this cost.

```bash
scripts/ops/sync_venv_to_scratch.sh                 # mirror the venv to /scratch/$USER/venvs/<name>
scripts/ops/sync_venv_to_scratch.sh --make-tarball  # a tarball that later nodes deploy in one stream
```

- The sync writes a `.sync_complete` marker last, with the source venv path.
  A mirror without the marker is never used, so an interrupted sync is
  harmless. Run the script again after you change the venv; it is
  incremental.
- `create_submitit_executor` exports `TEXT_FORWARD_DRIVER_VENV=<sys.prefix>`
  into the job and sets the job's interpreter to
  `${TEXT_FORWARD_STAGE_PYTHON:-<driver python>}`.
- `scripts/ops/activate_stage_venv.sh` (sourced by every GPU and training
  launcher) activates the mirror and exports `TEXT_FORWARD_STAGE_PYTHON` only
  when the marker names the same venv as `TEXT_FORWARD_DRIVER_VENV`. Otherwise
  the stage runs from the NFS venv, slowly but correctly. The stage log says
  which:

```
[stage_venv] node-local venv on <node>: ...
[stage_venv] no matching scratch mirror on <node> (driver venv: ...); stage runs from NFS
```

A venv holds its own absolute path in many files (shebangs, `activate`, the
editable-install finder). Do not move a venv; build it again.

<!-- TODO(split): image-forward builds venvs with scripts/build_venv.sh and
syncs the mirror inside the job under a flock. The plan lists build_venv and
venv_stamp for text-forward's scripts/; document them here when they land. -->

## W&B

`dagspaces/common/wandb_logger.py` tags each run with `bench:<dagspace>`,
`family:<model>`, `finetuned` or `base`, and `task:<eval_task>`. A pipeline
logs one run per stage, or one run for all its stages (`wandb.single_run`).
Each eval `metrics.json` is mirrored to W&B under the same keys (see
[integrations/wandb-parity.md](integrations/wandb-parity.md)).

```python
api.runs("goldcoin-hipaa", filters={"tags": {"$in": ["family:qwen3.5", "finetuned"]}})
```
