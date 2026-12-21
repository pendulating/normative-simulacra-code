# eval_all: every benchmark for a model set

`eval_all` runs each enabled benchmark as a child process for one model; each
benchmark then submits its own SLURM jobs. A Hydra sweep over `model=` gives a
model set.

```bash
# One model, every enabled benchmark
dagspace eval_all -m model=<family>/<variant>

# A model set (one SLURM job per model, array_parallelism caps concurrency)
dagspace eval_all -m 'model=qwen3.5-9b/base,qwen3.5-9b/instruct' \
  hydra.launcher.array_parallelism=2

# A named sweep from a project config root (<root>/eval_all/sweep/<name>.yaml)
dagspace eval_all --multirun +sweep=<name>
```

A `+sweep=<name>` that Hydra does not find is refused (`check_sweep_found`):
without the check, Hydra would add `sweep` as a plain key and quietly evaluate
the default model.

## The benchmark entries

`dagspaces/eval_all/conf/pipeline/all_benchmarks.yaml` holds one entry per
benchmark under `benchmarks:`. The entry is all eval_all knows about it:

| Key | Meaning |
|---|---|
| `module` | The CLI module, for example `dagspaces.goldcoin_hipaa.cli` |
| `pipeline` | The pipeline to run |
| `finalize_pipeline` | For a judged benchmark in async mode: the parse + metrics pipeline run after the judge drains |
| `enabled` | `false` always wins over filters |
| `vlm_only`, `vlm_families` | A VLM benchmark runs only for these model families; a `vlm_only` entry without them is refused |
| `primary_metrics` | The headline numbers of the summary table: `{name, subdir, path, higher_is_better, format_spec}`, read from `<run>/outputs/<subdir>/metrics.json` at the dotted `path` |

A new benchmark needs only its entry. A project can add or change entries from
its own config root.

Filters: `benchmark_filter.include` / `exclude`, or a named filter
(`+benchmark_filter=ci_only`, `factuality_only`, `knowledge_only`,
`privacylens_only`). `runtime.skip_vlm=true` skips the VLM benchmarks.

## Async judging (the default)

`all_benchmarks.yaml` sets `judge.mode=async` and `judge_sidecar.enabled=true`:

1. A judged benchmark runs its async export pipeline (for example
   `privacylens_async`): it writes `requests.jsonl`, `items.parquet`,
   `pending.parquet` and `manifest.json`, and exits without calling the judge.
2. The eval_all monitor starts a small CPU sidecar
   (`dagspaces/eval_all/judge_sidecar.py`) that watches the benchmark output
   folders for manifests and sends each request to the judge endpoint.
3. The other benchmarks run meanwhile.
4. When every benchmark has dispatched, the monitor waits for every manifest to
   drain, then runs each judged benchmark's `finalize_pipeline` (parse +
   metrics) in the same output folder.

It needs a running judge at `JUDGE_SERVER_URL` (`server.env`). There is no site
default: unset, the sidecar is not started and the judged benchmarks fail at
finalize. `judge_sidecar.max_inflight` caps the simultaneous judge requests of
one cell, so a sweep of several cells does not saturate the judge server.

## Shared-server mode

By default each benchmark loads the model in its own GPU job, so the model loads
once per benchmark. `server_mode.enabled=true` hosts the model in one SLURM GPU
job with vLLM's OpenAI-compatible server, and every benchmark sends its requests
there.

```bash
dagspace eval_all -m model=<family>/<variant> server_mode.enabled=true
```

1. eval_all starts one GPU job (`server_mode.launcher`, default `slurm_gpu_1x`)
   running `vllm.entrypoints.openai.api_server` with the detected reasoning
   parser.
2. The job writes its `host:port` to `vllm_server_logs/address.txt` in the run
   folder; eval_all polls it and `/health`.
3. Each benchmark gets `VLLM_SERVER_URL=http://host:port/v1`;
   `run_vllm_inference` sends its calls there instead of starting an engine. The
   inference nodes then run on `server_mode.infer_launcher` (default
   `slurm_cpu`, through `TEXT_FORWARD_EVAL_INFER_LAUNCHER`), so they hold no idle
   GPU.
4. At exit (normal, exception or SIGTERM) the server job is cancelled;
   `max_runtime_min` caps it if the monitor is killed.

A LoRA checkpoint is served as an adapter (`--enable-lora`), after the key remap
when needed. gpt-oss (harmony) models are refused: their final-channel parsing
needs the in-process path.

| Key (`server_mode.`) | Default | Purpose |
|---|---|---|
| `enabled` | `false` | Master switch |
| `launcher` | `slurm_gpu_1x` | The server job's launcher; match the model's tensor parallelism |
| `port` | `0` | `0` picks a free port (a fixed port collides when two cells share a node) |
| `served_model_name` | `""` | Defaults to `model.model_source` |
| `tensor_parallel_size`, `max_model_len` | `null` | Default to `model.engine_kwargs`. One engine serves every benchmark, so `max_model_len` must cover the longest prompt. |
| `gpu_memory_utilization` | `0.90` | |
| `max_num_seqs` | `null` | vLLM's serve default |
| `enforce_eager` | `null` | Inherit `model.engine_kwargs.enforce_eager` |
| `max_runtime_min` | `720` | Walltime cap of the server job |
| `infer_launcher` | `slurm_cpu` | Launcher of the server-routed inference nodes |
| `reasoning_parser` | `auto` | `auto`, `none`, or a parser name |
| `startup_timeout_s` | `900` | Wait for `/health` |
| `extra_args` | `[]` | Passed to `api_server` as is |

`VLLM_SERVER_CLIENT_CONCURRENCY` (default 32) tunes the client side.

## W&B

eval_all derives a group from the sweep folder and pins it into every child
benchmark and the judge sidecar, so all runs of one sweep share a W&B group and
an `eval_all_run:<group>` tag (see
[../integrations/wandb-parity.md](../integrations/wandb-parity.md)).
