# Architecture of this project

The framework architecture (the dagspace pattern, pipelines, stage runners, the
config search order, inference, the eval kit) is
[docs/architecture.md](https://github.com/pendulating/text-forward/blob/main/docs/architecture.md). This page keeps what this
repository adds on top of it during the text-forward split (the split plan,
`wiki/text-forward-split-plan.md`, "Target layout"; not tracked in git).

## Where things live

| Folder | Content | Goes to |
|---|---|---|
| `dagspaces/` | The framework: `common/`, the benchmark dagspaces, `eval_all`, `training` (generic SFT/GRPO with reward plugins), `_template` | text-forward |
| `research/reward/`, `research/kto/` | The m-series reward, its data prep, norm universe, gates and runners; the KTO arms | this project |
| `research/dagspaces/` | `structured_extraction`, `sae_ontology` (`python -m research.dagspaces.<name>.cli`) | this project |
| `research/conf/` | Checkpoint model configs (`common/model/`), the eval_all paper sweeps (`eval_all/sweep/`), the training pipelines, sweeps and m-series config (`training/`), the VLM checkpoint config | this project |
| `cluster/conf/` | This cluster's SLURM launchers (`common/hydra/launcher/`), which shadow the generic set by name | this project |
| `cvpr27/dagspaces/` | `ci_heuristic`, `vlm_geoprivacy_aug` (CVPR-2027 line), waiting for their own repo | the CVPR-27 repo |
| `notebooks/`, `papers/`, `wiki/` | Analysis, manuscripts, this wiki | this project |

`pyproject.toml` `[tool.text-forward] conf-roots = ["cluster/conf", "research/conf"]`
puts the two config roots on every dagspace's search path.
`tests/boundaries.py` assigns each dagspace to framework, project or CVPR-27;
`tests/test_boundaries.py` enforces the boundary, and
`tests/test_project_api.py` lists the framework names project code may import
(see [docs/project-repos.md](https://github.com/pendulating/text-forward/blob/main/docs/project-repos.md)).

## Project dagspaces

| Dagspace | Role |
|---|---|
| `structured_extraction` | Extract CI tuples + Raz norms from fiction → normative simulacra |
| training (project side) | m-series reward and KTO arms in `research/reward`, `research/kto`, run through the framework `training` dagspace (includes the norm-universe build) |
| `sae_ontology` | SAE width vs. normative ontology level |
| `vlm_geoprivacy_aug` | Hypothetical-augmented geoprivacy variant (CVPR 2027) |
| `ci_heuristic` | CI decision-heuristic traversal (CVPR 2027) |

Per-dagspace reference: [dagspaces.md](dagspaces.md). The deprecated `.uair`
and `.rule_tuples` dagspaces were deleted in d02a520.

`structured_extraction` and `training` keep their own run loops (the
2026-07-19 decision, [jul19_orchestrator_unification_plan.md](jul19_orchestrator_unification_plan.md),
Phase 2; re-confirmed in split phase 2d); both import only public helpers from
`dagspaces/common/`.
