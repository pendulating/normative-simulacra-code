# Gotchas

These problems cost real time. Each one gives a wrong or slow result with no
clear error. Read this page before a large run. Several come from projects that
used this code downstream, where the same edge case behaved differently in
three repos.

## Quick list

| Symptom | Cause | Fix |
|---------|-------|-----|
| Answers shorter than asked, or rows that silently guessed | The default row policies clamp and fall back | [Edge-case policies](#edge-case-policies) |
| Two runs of the same prompts give different outputs | Batching and prefix caching change the numerics | [Determinism](#determinism) |
| A stage needs a newer vLLM (or a package that conflicts with it) | One venv cannot hold both | [One venv per launcher](#one-venv-per-launcher) |
| The vLLM engine dies at start-up while FlashInfer builds kernels | `CUDA_HOME` from the login node does not exist on the compute node | [CUDA_HOME and FlashInfer JIT](#cuda_home-and-flashinfer-jit) |
| Jobs start slowly, or concurrent jobs break each other's compile caches | Caches in `~/.cache` on a network home | [Caches on node-local scratch](#caches-on-node-local-scratch) |
| A GPU stage ran on a CPU node, or `CUDA_VISIBLE_DEVICES=''` in its log | submitit found no `srun` and ran the stage locally | [slurm-and-env.md](slurm-and-env.md#running-a-driver-under-sbatch-the-srun-trap) |
| A stage takes minutes to start | The job imports the venv from NFS, not from the node-local mirror | [The mirror falls back with no error](#the-mirror-falls-back-with-no-error) |
| Tensor-parallel inference far slower than expected on PCIe GPUs | `NCCL_SHM_DISABLE=1` forces all-reduce onto TCP | [slurm-and-env.md](slurm-and-env.md#nccl) |
| A multirun evaluated the default model | `+sweep=<name>` was not found | [Config names that do not resolve](#config-names-that-do-not-resolve) |
| Jobs of a sweep run code you did not intend | Each job imports the code when it starts | [Do not change the checkout during a sweep](#do-not-change-the-checkout-during-a-sweep) |
| A preempted stage starts over | No requeue, or a different output folder | [Preemption and resume](#preemption-and-resume) |
| A headline rate looks too good | Unparseable rows defaulted into the denominator | [metric-trust.md](metric-trust.md) |

## Edge-case policies

The same edge cases used to have one hard-coded answer here, a different one in
image-forward and a third in a downstream project. They are config settings now
(`dagspaces/common/vllm_inference.py`, "Row-failure policies"). **The defaults
keep the historical behavior**, so a benchmark run does not change; set the
strict values for a new extraction task, where a silently shortened or guessed
output is worse than a failed row.

| Setting | Values (default first) | What happens |
|---------|------------------------|--------------|
| `runtime.on_context_overflow` | `clamp` \| `fail_row` | Prompt + `max_tokens` exceeds `max_model_len`. `clamp` lowers `max_tokens` to fit (the answer is shorter). `fail_row` marks the row with `__preprocess_error__` and skips it. A prompt that leaves no usable room fails the row under both. |
| `runtime.on_template_error` | `plain` \| `fail_row` | The chat template raises. `plain` sends "role: content" text instead; `fail_row` marks and skips the row. |
| `runtime.reasoning_fallback` | `regex` \| `raise` | The reasoning parser fails or leaves think tags. `regex` strips with a regex; `raise` marks the row with `__reasoning_error__` and keeps the raw output in `generated_raw_text`. |
| `model.reasoning_parser` | `auto` \| `<vLLM parser name>` \| `null` | `auto` detects the parser from the model path. Name it to stop guessing; `null` means the model emits no reasoning block. |
| JSON repair | `repair=False` in `extract_json_from_text` | `True` falls back to `json_repair` when `json.loads` fails. Repair hides truncation: a reply cut at `max_tokens` can "parse". Keep it off, and treat an unparseable reply as a failed row. |

A failed row stays in the output with its error column, so the stage can count
and report it; do not drop it silently. image-forward drops a row on context
overflow; text-forward has no `drop` value.

<!-- TODO(split): the plan also names a `json.repair` config key; today JSON
repair is the `repair=` argument of extract_json_from_text, chosen per caller.
Update this row if a config key is added. -->

## Determinism

- vLLM's batch-invariant mode (`VLLM_BATCH_INVARIANT=1`) makes outputs
  independent of batch composition, but it does **not** support the Gated
  DeltaNet (GDN) layers of the hybrid Qwen3.5 / Qwen3.8 models. For those
  models, batch invariance is not available.
- A determinism test (same prompts, same seed, same outputs) needs
  `max_num_seqs=1` and prefix caching off (`enable_prefix_caching: false`).
  Without them, batch shape and cache hits change the numerics.
- Pin `temperature=0` (or a seed) for paired comparisons: sampling noise looks
  like an effect.

## One venv per launcher

Do not assume one venv. A model can need a newer vLLM (a CUDA 13 wheel) than
the core pin, and some tools (for example SAELens, which pins
`transformers<6`) cannot share a venv with vLLM at all.

- The venv comes from the launcher: each job sources `TEXT_FORWARD_VENV_ACTIVATE`.
  A site launcher for a stage with other needs sources another venv's
  `activate`, and re-exports `TEXT_FORWARD_DRIVER_VENV` to that venv before it
  sources `scripts/ops/activate_stage_venv.sh`, so that the node-local mirror
  lookup matches.
- Never install a conflicting package into the main venv to make one stage
  work. Build a second venv.
- Code that patches vLLM internals must check the vLLM version and refuse a
  version it was not written for.

## CUDA_HOME and FlashInfer JIT

`sbatch` passes the submitting shell's environment to the job. When the login
node's `CUDA_HOME` points at a toolkit that the compute node does not have (or
an older one), the job inherits it. FlashInfer JIT-builds its sampling and
all-reduce kernels for each GPU architecture with `$CUDA_HOME/bin/nvcc`; with a
missing toolkit the vLLM engine fails at start-up, with no clear message.

- Set `CUDA_HOME` in the job to the node's own toolkit: in a site launcher's
  `setup`, or in the `TEXT_FORWARD_SITE_SETUP` script.
- A new GPU architecture needs a new enough `nvcc` (Blackwell: CUDA ≥ 12.9).
  On an older toolkit FlashInfer can report a misleading
  `FlashInfer requires GPUs with sm75 or higher`.
- Do not `source ~/.bashrc` in a launcher: it carries the login node's
  settings, and it returns at once in a batch shell on many sites anyway.

## Caches on node-local scratch

Triton, TorchInductor, FlashInfer and vLLM write compile caches under
`~/.cache` by default. On a network home this is slow, concurrent jobs race on
the same files, and two vLLM versions share one cache. Put the caches on
node-local disk, with the vLLM version in the folder name, for example in the
`TEXT_FORWARD_SITE_SETUP` script:

```bash
_v=$(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown)
_c=/scratch/$USER/cache/vllm-$_v
export TRITON_CACHE_DIR=$_c/triton
export TORCHINDUCTOR_CACHE_DIR=$_c/inductor
export VLLM_CACHE_ROOT=$_c/vllm
export FLASHINFER_WORKSPACE_BASE=$_c          # FlashInfer uses <base>/.cache/flashinfer
export HF_HUB_OFFLINE=1                       # the weights are local; no hub lookups
```

(Importing vllm to read the version costs a few seconds; write the version in
by hand if that matters.) The generic launchers already put `TMPDIR` on
`/scratch/$USER` when the node has `/scratch`.

<!-- TODO(split): the launchers do not set these cache variables yet; the plan
asks for them. Remove the site-script example once they do. -->

A sync to node-local disk that two jobs start at once must hold a lock:
`scripts/ops/sync_model_registry_to_scratch.sh` takes a `flock`.

## The mirror falls back with no error

When a job cannot use the node-local venv mirror, it uses the NFS venv. The
result is the same, but the start can take 10 minutes or more. Read the stage
log:

```
[stage_venv] node-local venv on <node>: ...                       the mirror is in use
[stage_venv] no matching scratch mirror on <node> ...; stage runs from NFS
```

The usual causes: the node has no mirror yet; the monitor started from another
venv than the mirror's source; the venv was moved (its marker names the old
path). In a SLURM script of your own, `source <mirror>/bin/activate` does not
change the interpreter: source `scripts/ops/activate_stage_venv.sh` and run
`"${TEXT_FORWARD_STAGE_PYTHON:-python}"`. See
[slurm-and-env.md](slurm-and-env.md#node-local-venv-mirror).

## Config names that do not resolve

- `+sweep=<name>`: when no search-path folder has a `sweep/` group, Hydra reads
  it as a new key `sweep: <name>` and composes the defaults, so a multirun
  would evaluate the default model. `make_cli` refuses a string `sweep`
  (`check_sweep_found`). A project sweep is found only when you run inside the
  project (or set `TEXT_FORWARD_PROJECT_ROOT`), and not with
  `TEXT_FORWARD_NO_PROJECT_ROOTS=1`.
- A project config with the same name as a framework config wins. Do not reuse
  framework names (see [project-repos.md](project-repos.md)).
- Hydra resolves some `${oc.env:...}` before `main()` runs (the launcher in a
  multirun, `--cfg job --resolve`, `model_source`). `make_cli` loads
  `server.env` before Hydra composes; an entry point of your own must call
  `ensure_dotenv()` before `hydra.main` too.

## Do not change the checkout during a sweep

A SLURM stage job imports `dagspaces` (and your project code) from the checkouts
when the job starts, not when you submit it. A job that waits in the queue runs
the code of the checkout at its start time.

**Do not edit the code, switch the branch or pull while a sweep runs from a
checkout**, and do not upgrade the venv in place: a run can split across two
engine versions. Develop in a second clone or a `git worktree`.

## Preemption and resume

- On a preemptible QOS, add `--requeue` in the site launcher
  (`additional_parameters`). `--requeue` covers preemption and node failure; it
  does not rerun a job after an error exit or a time-out.
- `run_vllm_inference` writes parquet shards as it generates
  (`<output_dir>/_streaming/<stage>/`, or `TEXT_FORWARD_VLLM_STREAMING_DIR_OVERRIDE`)
  and skips covered rows on a rerun into the **same** output folder. A rerun in a
  new Hydra folder starts over.
- Keep each requeued job's streaming folder its own, so a requeue resumes its
  own shards and not another job's.
