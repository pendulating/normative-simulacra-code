# SLURM & Environment

## `server.env`

Site-specific settings. Copy `server.env.example` → `server.env` and edit. Loaded automatically by `ensure_dotenv()` before Hydra resolves configs.

```bash
TEXT_FORWARD_SLURM_QOS=nissenbaum            # 1-GPU and CPU jobs (g3)
TEXT_FORWARD_SLURM_QOS_MULTI_GPU=g3          # multi-GPU jobs (nissenbaum is capped at 1 GPU)
TEXT_FORWARD_PROJECT_ROOT=/share/ju/matt/normative-simulacra
TEXT_FORWARD_VENV_ACTIVATE=/share/ju/matt/normative-simulacra/.venv-vllm025cu129/bin/activate

# NCCL: g3's B300/B200 nodes have NVLink, so P2P/IB on. The transport keys come
# from server.env only (since split phase 5, nothing else sets them; unset, NCCL
# picks its own). A PCIe-only node sets P2P/IB to 1 here (SHM on, see below).
NCCL_P2P_DISABLE=0
NCCL_IB_DISABLE=0
NCCL_SHM_DISABLE=0
```

### The g3 cluster (since 2026-12-20)

The `pierson` partition on unicorn is gone; runs go to the separate SLURM cluster
`g3` (account `nissenbaum`; nodes of 8× B300, and 2 of 8× B200; SXM with NVLink).
QOS `nissenbaum` gives the group priority on 1 GPU; `g3` is shared and can wait
or be requeued. Both allow at most 1 day, so every cluster launcher sets
`timeout_min: 1440`.

This login node's default cluster is unicorn, and submitit follows jobs with a
plain `sacct -j <id>` (which ignores `SLURM_CLUSTERS` and finds a unicorn job
with the same id). So the driver must run on g3:

```bash
cluster/submit_on_g3.sh dagspaces.goldcoin_hipaa.cli pipeline=full_eval model=qwen3.5-9b/instruct
cluster/submit_on_g3.sh dagspaces.eval_all.cli --multirun +sweep=<name>
G3_DRY_RUN=1 cluster/submit_on_g3.sh ...     # print the job script
```

It submits the driver as a CPU job (`sbatch -M g3`, logs in `outputs/drivers/`).
Inside g3 the stage jobs go to g3. A job's environment is the submitting
shell's (sbatch passes it on; `~/.bashrc` itself returns at once in a batch job),
so two of the login node's settings would follow the driver and its stages
onto g3, and every cluster launcher resets them:

- PATH: the node's own slurm client (`TEXT_FORWARD_SLURM_BIN`, default
  `/usr/local/slurm/current/bin`) goes first, ahead of `~/.local/bin`, whose
  `sbatch`/`sacct`/`squeue`/`scancel` shims ssh to unicorn-login-04.
- `CUDA_HOME` (GPU and training launchers): the node's toolkit
  (`TEXT_FORWARD_CUDA_HOME`, default `/usr/local/cuda`, which is cuda-13.3 on
  g3). FlashInfer JIT-builds its sampling and all-reduce kernels per GPU
  architecture (`~/.cache/flashinfer/<ver>/{100a,103a}`) with
  `$CUDA_HOME/bin/nvcc`; the login node's `CUDA_HOME=/usr/local/cuda-12.8` does
  not exist on g3, and a vLLM engine then fails at start-up (2026-12-21).

Startup on g3 is slow: `/share` is a network mount there, so importing vllm
takes over a minute per process and reading weights straight from the zoo
ran at about 25 MB/s (Qwen3.5-27B: 36 min). A stage reads a model from the
node-local mirror (`TEXT_FORWARD_MODEL_REGISTRY`, `/scratch`) only where
`scripts/ops/sync_model_registry_to_scratch.sh` has already synced it
(`dagspaces/common/model_registry.py`); otherwise from the zoo.

The PCIe NCCL notes below are for klara-style nodes (unicorn). They are
server.env values for such a site: no launcher, `scripts/servers/*` script or
vLLM helper sets an NCCL transport key.

### NCCL: disable P2P, but **not** SHM

NCCL's intra-node transports are P2P (GPU-to-GPU), SHM (shared host memory), and
NET (TCP sockets). Turning off *both* P2P and SHM leaves only TCP — every
tensor-parallel all-reduce then round-trips through the kernel network stack.

Benchmarked on klara (8×A6000, PCIe, no NVLink) on 2026-07-12:

| all-reduce | P2P off + **SHM off** | P2P off + **SHM on** |
|---|---|---|
| decode-shaped (16 tok) | 0.245 ms | **0.069 ms** (3.5× faster) |
| prefill-shaped (8192 tok) | 33.2 ms | **16.9 ms** (2× faster) |
| peak bus bandwidth | 2.5 GB/s | **5.2 GB/s** |

Worth **21–29%** of end-to-end vLLM throughput. `NCCL_SHM_DISABLE=1` was a
long-standing misconfiguration (the launcher comment read "SHM transport can
hang on PCIe").

**P2P, however, genuinely hangs**: with `NCCL_P2P_DISABLE=0`, a 4-rank all-reduce
on klara never returns (TP=2 survives; TP=4 hangs silently until killed). So keep
P2P disabled. Enabling P2P also buys nothing when SHM is on — the topology is
PCIe host-bridge, not NVLink, and the two measure identically at TP=2.

Note the PCIe topology is asymmetric: GPUs 1/2/3 share a switch (`PIX`) while
GPU0 is a bridge hop away (`NODE`). A TP=2 replica on GPUs (0,1) runs ~5% slower
than one on (2,3) — minor, but it makes DP replicas finish out of step.

Plus pipeline input paths (set after running earlier phases):
```
GUTENBERG_CACHE_ROOT=/share/ju/matt/zoo/datasets/gutenberg_cache
FICTION_CHUNKS_PATH=...
CI_REASONING_PATH=...
CI_EXTRACTION_PATH=...
ABSTRACTED_NORMS_PATH=...
SFT_PAIRS_PATH=...
NORM_UNIVERSES_PATH=...
SFT_CHECKPOINT_PATH=...
REWARD_CACHE_PATH=...
JUDGE_SERVER_URL=http://...
```

`GUTENBERG_CACHE_ROOT` is the durable on-disk cache for the Gutenberg corpus
tool (catalog snapshots, raw texts, per-book chunks); unset, it is
`<project root>/data/gutenberg_cache`. `TEXT_FORWARD_MODEL_ZOO` is the model zoo: every framework model config reads its
weights from `${oc.env:TEXT_FORWARD_MODEL_ZOO}/<ModelName>`. See
[howto/build-gutenberg-corpus.md](howto/build-gutenberg-corpus.md).

`JUDGE_SERVER_URL` is the standardized env var across all dagspaces (see commit 474b694).

## SLURM launchers

Override with `hydra/launcher=<name>`. This cluster's SLURM launchers are in `cluster/conf/common/hydra/launcher/` (split phase 3c); they take the place, by name, of the generic set in `dagspaces/common/conf/hydra/launcher/` (`local`, `slurm_cpu`, `slurm_gpu_{1,2,4}x`, `slurm_train_{1..4}x`, `slurm_monitor`; site settings from `server.env`, `TEXT_FORWARD_SLURM_{PARTITION,ACCOUNT,QOS,CONSTRAINT,EXCLUDE}`). `pyproject.toml` `[tool.text-forward] conf-roots` puts `cluster/conf` on every dagspace's search path through `hydra_plugins/text_forward_searchpath`. The per-node loader (`load_launcher_config`) searches the same folders in Hydra's order. Stage job names are `<TEXT_FORWARD_JOB_PREFIX>-<job>` (default prefix `$USER`; this checkout's `server.env` sets `matt`, the old literal).

| Launcher | GPUs | Typical use |
|---|---|---|
| `slurm_monitor` | 0 | Orchestrator itself (submits child jobs) |
| `slurm_cpu` | 0 | Data prep, fetching |
| `slurm_cpu_beefy` | 0 | Heavy CPU (8 cores, 64 GB) |
| `slurm_gpu_1x` | 1 | 9B inference, LoRA serving |
| `slurm_gpu_2x` | 2 | 72B inference |
| `slurm_gpu_4x` | 4 | 4-GPU inference |
| `slurm_train_1x`..`4x` | 1–4 | SFT / GRPO training |
| `slurm_sae_1x` | 1 | `sae_ontology` stages on `.venv-sae-cu129` |

Per-node override inside a pipeline YAML:
```yaml
pipeline.graph.nodes.sft_training.launcher: slurm_train_2x
```

## Node-local venv mirrors (`/scratch`) — cold-import fix

**Problem** (diagnosed 2026-07-17): the vLLM venvs hold ~83k mostly-small files
on NFS. NFS *bandwidth* is fine (~170 MB/s sequential — model weights load in
seconds) but per-file round trips dominate imports: a cold
`torch`+`vllm`+`flashinfer` import chain costs **~13 min per process spawn**,
and a vLLM stage spawns three processes (parent, EngineCore, Worker). Under
vLLM 0.25 (which actively imports FlashInfer — 1.9 GB / 20k files in
`flashinfer_cubin`; 0.19 never loaded it) that put ~29 min of dead boot time in
front of every eval stage, e.g. 45-min ConfAIDE stages doing ~1 min of
inference.

**Fix**: mirror the venv onto node-local `/scratch` and launch stage jobs from
the mirror. A symlink would not help — the bytes must live on local disk.

```bash
# one-time per node (or after any pip install into the shared venv):
scripts/ops/sync_venv_to_scratch.sh                     # default: .venv-vllm025cu129
# then build the fast-deploy tarball for other nodes:
scripts/ops/sync_venv_to_scratch.sh --make-tarball      # → .venv-mirrors/<name>.tar.zst
```

Mechanics (all backward compatible; no behavior change on nodes without a
mirror):

- `scripts/ops/sync_venv_to_scratch.sh` deploys to
  `/scratch/$USER/venvs/<name-without-leading-dot>`. First deploy prefers the
  NFS tarball (one sequential stream, ~2 min); otherwise a 24-way parallel
  rsync fan-out (latency-bound NFS work scales with streams). A final serial
  `rsync --delete` pass enforces 1:1 parity, then a `.sync_complete` marker is
  stamped — **a mirror without the marker is never used**, so interrupted syncs
  are harmless. Re-run the script after changing the shared venv; it's
  incremental.
- `scripts/ops/activate_stage_venv.sh` (sourced from every GPU/train launcher's
  `setup:` block) activates the mirror and exports `TEXT_FORWARD_STAGE_PYTHON` —
  but only when the marker exists **and** records the same source venv as
  `TEXT_FORWARD_DRIVER_VENV`, so a mirror of the wrong venv can never silently swap
  engine versions.
- `_create_submitit_executor` (orchestrator) prepends
  `export TEXT_FORWARD_DRIVER_VENV=<sys.prefix>` to the setup block and sets the
  submitit interpreter to `"${TEXT_FORWARD_STAGE_PYTHON:-<sys.executable>}"` — the
  choice happens *at job runtime on the assigned node*, falling back to
  exactly the old behavior when no valid mirror exists there.

### After the move off `/share/pierson` (2026-10-07)

The repo moved from `/share/pierson/matt/UAIR` to `/share/ju/matt/normative-simulacra`
on 2026-09-29, and `/share/pierson` is being retired. The venvs kept the old
path in their `bin/` scripts (shebangs, `VIRTUAL_ENV` in `activate`) and in the
editable-install finder (`__editable___trawler_0_1_0_finder.py` mapped `dagspaces`
to `/share/pierson/matt/UAIR/dagspaces`, which no longer exists). On 2026-10-07
these paths were rewritten in place in `.venv`, `.venv-vllm025cu129` and
`.venv-sae-cu129` (backup: `/share/ju/matt/.pierson_migration/backups_20261007/`).

- Every `/scratch` mirror synced before the move has a marker with
  `src=/share/pierson/matt/UAIR/...`. `activate_stage_venv.sh` refuses it, so the
  stage silently runs from NFS (slow imports, see above) until the mirror is re-synced.
- `sync_venv_to_scratch.sh` now treats a marker whose path differs only by the move
  (`/share/pierson/matt/UAIR` → `/share/ju/matt/normative-simulacra`) as the same
  venv and re-syncs in place. There is no sync on demand in this repo, so run it
  once per node: `sbatch -p pierson -w <node> -c 8 --mem=16G --wrap "bash scripts/ops/sync_venv_to_scratch.sh"`.
- `.venv-mirrors/venv-vllm025cu129.tar.zst` was rebuilt on 2026-10-07 from the
  rewritten venv (bootstrap 389 s + reconcile, 959 s total for 15 GB on ju-compute-01;
  tarball 136 s, 5.2 GB). The `.venv-sae-cu129` mirror on ju-compute-01 was re-synced
  in place in 313 s (7.9 GB).
- **Name collision on ju-compute-01:** `/scratch/$USER/venvs/venv-vllm025cu129` there
  is an old mllmsci mirror (`src=/share/pierson/matt/mllmsci/.venv-vllm025cu129`).
  The sync refuses it, so this repo gets no mirror on that node until that directory
  is removed. mllmsci no longer uses that name (its venv is `.venv-mllmsci-vllm025cu129`).
- Check a node with `cat /scratch/$USER/venvs/<name>/.sync_complete`; after a re-sync
  it shows `src=/share/ju/matt/normative-simulacra/...`.

## ⚠️ Running a driver under `sbatch`: the `srun` trap

**If you submit a pipeline driver as an `sbatch` job, you must fix `PATH` or the GPU
stages silently run on the CPU.**

```bash
export PATH="$HOME/.local/bin:$PATH:/usr/local/slurm/current/bin"
```

Two independent traps, both hit on 2026-07-13 (in
`scripts/run_resume_top100_norms_extraction_gemma4.sh`, since removed in 83ec18d):

1. **The SLURM clients are ssh-forwarding shims.** Compute nodes have the binaries but
   no `slurm.conf`/munge, so `~/.local/bin/{sacct,sbatch,scancel,sinfo,squeue}` are
   symlinks to `_slurm_ssh_shim`, which forwards to `unicorn-login-04`. An `sbatch` job
   does **not** get `~/.local/bin` on `PATH` — without it the driver dies immediately
   with `FileNotFoundError: 'squeue'`. Loud, at least.

2. **There is no `srun` shim — and this failure is silent.** submitit's backend
   detection is literally:

   ```python
   # submitit/slurm/slurm.py
   def affinity(cls) -> int:
       return -1 if shutil.which("srun") is None else 2
   ```

   With no `srun` on `PATH`, `AutoExecutor` scores SLURM as unavailable and **falls back
   to its LOCAL executor** — running the stage as a plain subprocess on whatever node the
   driver is on. No error, no warning. On 2026-07-13 this quietly launched
   **Gemma-4-31B on a GPU-less CPU node**; the only symptom was
   `CUDA_VISIBLE_DEVICES=''` buried in a stage log, and later a confusing
   `RuntimeError: Device string must not be empty` from deep inside vLLM.

   A login shell has `/usr/local/slurm/current/bin` on `PATH`, which supplies a real
   `srun` — which is why interactive runs work and `sbatch` drivers do not. Append that
   dir **last** so the working shims still win for `sbatch`/`squeue`; `srun` only needs
   to *exist* for the affinity check (the launchers set `slurm_use_srun=False`, so it is
   never executed).

`_create_submitit_executor()` in `dagspaces/common/orchestrator.py` now **raises** if
`srun` is missing, rather than degrading to CPU. Do not remove that check.

Diagnosing it after the fact: a real submitit SLURM job leaves a `*_submission.sh` in
`.slurm_jobs/<node>/` and its `job_id` appears in `sacct`. A local-fallback job leaves
neither — the "job id" is a PID.

## Local execution

Add `hydra/launcher=null` to run without submitit (good for debugging a single node). Combine with `runtime.debug=true runtime.sample_n=N` for sampled runs.

## GPU sanitization

Orchestrator probes each allocated GPU in a subprocess before stage execution:
- Broken GPUs are removed from the visible set
- Tensor parallelism is automatically adjusted

Bypass with `TEXT_FORWARD_SKIP_GPU_SANITIZE=1`.

## W&B integration

- Auto-tags: `bench:<dagspace>`, `family:<model>`, `finetuned` | `base`, `task:<eval_task>`
- Per-stage or single-run mode configurable
- Example queries:

```python
api.runs("goldcoin-hipaa", filters={"tags": {"$in": ["family:qwen3.5", "finetuned"]}})
api.runs("goldcoin-hipaa", filters={"config.checkpoint_name": {"$regex": "grpo"}})
```
