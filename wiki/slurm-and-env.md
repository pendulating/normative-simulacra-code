# SLURM and the environment on this cluster

The framework page is [docs/slurm-and-env.md](https://github.com/pendulating/text-forward/blob/main/docs/slurm-and-env.md):
`server.env` and its keys, the generic launchers, running locally, the `srun`
trap, NCCL (P2P off but **not** SHM on PCIe nodes), GPU sanitization, the
node-local venv mirror and W&B tags. Things that cost time and give no error
are in [docs/gotchas.md](https://github.com/pendulating/text-forward/blob/main/docs/gotchas.md). This page keeps this cluster's
specifics.

## This checkout's `server.env`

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

`JUDGE_SERVER_URL` is the standardized env var across all dagspaces (see commit
474b694). Gutenberg cache: [howto/build-gutenberg-corpus.md](howto/build-gutenberg-corpus.md).

## The g3 cluster (since 2026-12-20)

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

## The cluster launchers

This cluster's launchers are in `cluster/conf/common/hydra/launcher/` (split
phase 3c); they take the place, by name, of the generic set in
`dagspaces/common/conf/hydra/launcher/`, because `pyproject.toml`
`[tool.text-forward] conf-roots` puts `cluster/conf` first. Stage job names are
`<TEXT_FORWARD_JOB_PREFIX>-<job>` (default prefix `$USER`; this checkout's
`server.env` sets `matt`, the old literal).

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

`slurm_cpu_beefy` and `slurm_sae_1x` have no generic counterpart.

## The PCIe measurements (klara)

These are server.env values for a klara-style site: no launcher,
`scripts/servers/*` script or vLLM helper sets an NCCL transport key.

The NCCL guidance in the framework page comes from klara (8×A6000, PCIe, no
NVLink), measured 2026-07-12: SHM on made a decode-shaped all-reduce 3.5×
faster (0.245 → 0.069 ms), a prefill-shaped one 2× (33.2 → 16.9 ms), peak bus
bandwidth 2.5 → 5.2 GB/s, and end-to-end vLLM throughput 21–29% higher.
`NCCL_SHM_DISABLE=1` had been a long-standing misconfiguration (the launcher
comment read "SHM transport can hang on PCIe"). P2P genuinely hangs there: a
4-rank all-reduce with `NCCL_P2P_DISABLE=0` never returns (TP=2 survives).
The PCIe topology is asymmetric: GPUs 1/2/3 share a switch (`PIX`) while GPU0
is a bridge hop away (`NODE`), so a TP=2 replica on GPUs (0,1) runs about 5%
slower than one on (2,3).

## The venv mirror on this cluster

The cold-import problem was diagnosed 2026-07-17: a cold
`torch`+`vllm`+`flashinfer` import chain cost **~13 min per process spawn**
over NFS, and under vLLM 0.25 (which imports FlashInfer — 1.9 GB / 20k files
in `flashinfer_cubin`) that put ~29 min of dead boot time in front of every eval
stage (45-min ConfAIDE stages doing ~1 min of inference). First deploy of a
mirror prefers the NFS tarball (`.venv-mirrors/<name>.tar.zst`, one sequential
stream, ~2 min); otherwise a 24-way parallel rsync fan-out, then a serial
`rsync --delete` pass for 1:1 parity.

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
  stage silently runs from NFS (slow imports) until the mirror is re-synced.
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

## The `srun` trap as it was hit here (2026-07-13)

The framework page explains the trap. Here, two independent problems hit on
2026-07-13 (in `scripts/run_resume_top100_norms_extraction_gemma4.sh`, since
removed in 83ec18d):

1. **The SLURM clients on unicorn compute nodes are ssh-forwarding shims.** The
   nodes have the binaries but no `slurm.conf`/munge, so
   `~/.local/bin/{sacct,sbatch,scancel,sinfo,squeue}` are symlinks to
   `_slurm_ssh_shim`, which forwards to `unicorn-login-04`. An `sbatch` job does
   **not** get `~/.local/bin` on `PATH`; without it the driver dies with
   `FileNotFoundError: 'squeue'`.
2. **There is no `srun` shim**, so submitit fell back to its local executor and
   quietly launched **Gemma-4-31B on a GPU-less CPU node**; the only symptom was
   `CUDA_VISIBLE_DEVICES=''` in a stage log and later
   `RuntimeError: Device string must not be empty` from inside vLLM.

On unicorn the fix was `export PATH="$HOME/.local/bin:$PATH:/usr/local/slurm/current/bin"`
(the real client last, so the shims still win for `sbatch`/`squeue`). On g3 the
cluster launchers and `cluster/submit_on_g3.sh` put the native client first.
