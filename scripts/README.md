# scripts/

Standalone tools that sit beside the dagspaces. Run Python scripts from the repo
root, either by path (`python scripts/models/merge_lora.py ...`) or as a module
(`python -m scripts.inspectors.completion_inspector ...`).

| Folder | What lives there |
|---|---|
| `ops/` | Cluster plumbing: the stage-venv activation every SLURM launcher sources, the /scratch venv and model-registry mirrors, W&B ↔ local metrics sync |
| `servers/` | vLLM judge and embedding servers, the async-judge sidecar, the shared GRPO auxiliary-server launcher |
| `batch_judging/` | Batch API export and finalize steps for PrivacyLens and CIRL-Vignettes, plus the recovered-actions patch |
| `inspectors/` | Static-HTML inspectors for completions, GRPO traces, norms, SFT data and VLM-GeoPrivacy runs; the norms annotator |
| `analysis/` | Camera-ready norm/flow embedding, nearest-norm retrieval, and the grounding-disagreement analyses |
| `models/` | LoRA merge, canonical SFT model-YAML generation, GRPO checkpoint promotion gates |
| `data/` | Novel-summary fetch, the `act_polarity` merge into a norm universe |
| `sae_ontology/` | SAE feature-ontology experiments (see `wiki/sae_ontology/`) |

`new_dagspace.py` (top level) copies `dagspaces/_template` to a new dagspace (`python scripts/new_dagspace.py NAME`).

Local-only, gitignored folders at the repo root hold the rest: one-shot COLM
launchers in `.colm-working-scripts/`, k-series and m-series one-offs in
`.colm-scratch-scripts/`, manuscript tooling in `.manuscript-tooling/`.
