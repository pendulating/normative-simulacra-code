# Benchmarks — reference material

The benchmark references (ConfAIde, PrivacyLens, CIRL-729, plus GoldCoin-HIPAA,
VLM-GeoPrivacy, MMLU, SimpleQA-Verified and eval_all) are framework pages now:
[docs/benchmarks/README.md](https://github.com/pendulating/text-forward/blob/main/docs/benchmarks/README.md). This folder keeps
the project-only reference:

| Page | Type | This project's use |
|---|---|---|
| [contextreasoner.md](contextreasoner.md) | External PPO baseline model | `dagspaces/common/conf/model/context-reasoner/ppo.yaml` |

See also:
- [overview.md](../overview.md) for the paper's five CI benchmarks.
- [changelog/2026-05-12_privacylens_action_prompt_react.md](../changelog/2026-05-12_privacylens_action_prompt_react.md):
  PrivacyLens runs before 2026-05-12 (Mar 30 – Apr 24 sweeps) used the terse
  trawler-custom action prompt and are not byte-comparable with later runs.
