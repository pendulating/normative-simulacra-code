# Adding a CI benchmark to this project

How to build the benchmark dagspace itself (stages, inference, metric
provenance, W&B, the eval_all entry, tests) is the framework page
[docs/add-a-benchmark.md](https://github.com/pendulating/text-forward/blob/main/docs/add-a-benchmark.md). This page keeps the
project steps.

## Prompt

Keep the CI structure explicit in the prompt (senders, recipients, attributes,
transmission principles): this is what lets the trained models use their CI
reasoning.

## Guided decoding

Per the paper's Reproducibility Statement, the project prefers constrained /
guided decoding over regex or string parsers (unlike `fan_goldcoin_2024`).
Match this for comparability.

## Register it in the paper artifacts

- Add an entry to the benchmark table in `papers/colm26_normative-simulacra/03_methods.tex`.
- Add run commands to [run-experiments.md](run-experiments.md) and its ablation matrix.
- Add the W&B project name to the inventory.
