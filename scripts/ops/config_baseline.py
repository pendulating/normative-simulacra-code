"""Snapshot how every Hydra config composes, to diff the text-forward split against.

Phase 0 of wiki/text-forward-split-plan.md. Composes, in-process and with the
same config directory each ``dagspaces/<name>/cli.py`` hands Hydra:

* every pipeline of every dagspace (``pipeline=<name>``);
* every job of every sweep: Hydra's ``--cfg job`` ignores multirun, so each
  sweep's ``hydra.sweeper.params`` are expanded here (comma lists only);
* every model config against two reference dagspaces (an eval and training),
  plus each dagspace's own ``conf/model`` against that dagspace.

Sweeps and models are also listed from the project conf roots
(``[tool.text-forward] conf-roots``), where the search-path plugin finds them.

Each config is written three ways, keys sorted:

* ``*.job.yaml``: unresolved, as ``--cfg job`` prints it;
* ``*.hydra.yaml``: the ``hydra`` node (launcher, sweeper, searchpath), with
  ``hydra.runtime`` cut to its ``choices``;
* ``*.resolved.yaml``: resolved with this machine's environment after
  ``ensure_dotenv()``. ``${now:...}`` is pinned and a missing env var with
  no default prints as ``<unset:NAME>``, so the file is stable between runs
  on one machine. If resolution fails, ``*.resolve_error.txt`` instead.

Usage (repo root, venv python):
    python scripts/ops/config_baseline.py --out outputs/split-baseline/<label>
    diff -r outputs/split-baseline/<before> outputs/split-baseline/<after>
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from dagspaces.common.paths import conf_roots  # noqa: E402
from dagspaces.common.stage_utils import (  # noqa: E402
    ensure_dotenv,
    register_project_root_resolver,
)

MODEL_REFERENCE_DAGSPACES = ("goldcoin_hipaa", "training")
_NO_DEFAULT = object()


def _env(key: str, default=_NO_DEFAULT):
    value = os.environ.get(key)
    if value is not None:
        return value
    return f"<unset:{key}>" if default is _NO_DEFAULT else default


def _install_resolvers() -> None:
    ensure_dotenv()
    register_project_root_resolver()
    OmegaConf.register_new_resolver("oc.env", _env, replace=True, use_cache=False)
    OmegaConf.register_new_resolver("now", lambda fmt="": f"<now:{fmt}>", replace=True)


#: Folders of this repo that hold dagspaces (the CVPR line moved to
#: ci-geoprivacy on 2026-12-21).
DAGSPACE_ROOTS = ("research/dagspaces",)


def dagspaces() -> dict[str, Path]:
    """Each dagspace name and its folder; the name keys the output, so a moved
    dagspace still diffs against an older baseline."""
    # The framework dagspaces are in the text-forward checkout (split phase 6).
    from dagspaces.common.paths import framework_home

    roots = [framework_home() / "dagspaces"] + [REPO / r for r in DAGSPACE_ROOTS]
    return {p.parent.name: p.parent for root in roots
            for p in sorted(root.glob("*/cli.py"))
            if (p.parent / "conf" / "config.yaml").is_file()}


def _yaml_names(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root).with_suffix("")) for p in root.rglob("*.yaml"))


def _group_names(framework_dir: Path, project_sub: str, group: str) -> list[str]:
    """The configs of ``group`` in a framework conf folder and in each project
    conf root's ``<project_sub>/<group>`` (the search-path plugin's folders),
    so a config that moved to ``research/conf`` (split phase 3d) is still listed."""
    names: list[str] = []
    for d in [framework_dir / group, *(r / project_sub / group for r in conf_roots())]:
        if d.is_dir():
            names += [n for n in _yaml_names(d) if n not in names]
    return sorted(names)


def _sweep_jobs(conf_dir: Path, sweep: str) -> list[list[str]]:
    """Each job's overrides; a sweep without params is one job."""
    with initialize_config_dir(config_dir=str(conf_dir), version_base=None):
        cfg = compose(config_name="config", overrides=[f"+sweep={sweep}"], return_hydra_config=True)
    params = OmegaConf.select(cfg, "hydra.sweeper.params") or {}
    axes = []
    for key, value in params.items():
        if not isinstance(value, str) or "(" in value:
            raise ValueError(f"sweep {sweep}: param {key}={value!r} is not a comma list")
        axes.append([f"{key}={v.strip()}" for v in value.split(",") if v.strip()])
    return [[f"+sweep={sweep}", *combo] for combo in itertools.product(*axes)]


def _write(out: Path, cfg: DictConfig) -> str | None:
    out.parent.mkdir(parents=True, exist_ok=True)
    hydra_node = cfg.hydra
    job = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    with open_dict(job):
        del job["hydra"]
    out.with_suffix(".job.yaml").write_text(OmegaConf.to_yaml(job, sort_keys=True))

    hyd = OmegaConf.create(OmegaConf.to_container(hydra_node, resolve=False))
    with open_dict(hyd):
        hyd.runtime = {"choices": hyd.runtime.choices}
    out.with_suffix(".hydra.yaml").write_text(OmegaConf.to_yaml(hyd, sort_keys=True))

    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = "<output_dir>"
    HydraConfig.instance().set_config(cfg)
    try:
        resolved = OmegaConf.to_container(job, resolve=True)
    except Exception as exc:  # noqa: BLE001 - the error IS the record
        msg = f"{type(exc).__name__}: {exc}"
        out.with_suffix(".resolve_error.txt").write_text(msg + "\n")
        return msg
    out.with_suffix(".resolved.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(resolved), sort_keys=True))
    return None


def _case(conf_dir: Path, overrides: list[str], out: Path, record: dict) -> None:
    key = str(out)
    try:
        with initialize_config_dir(config_dir=str(conf_dir), version_base=None):
            cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
            err = _write(out, cfg)
        record["composed"] += 1
        if err:
            record["resolve_errors"][key] = err
    except Exception as exc:  # noqa: BLE001
        out.parent.mkdir(parents=True, exist_ok=True)
        msg = f"{type(exc).__name__}: {exc}"
        out.with_suffix(".compose_error.txt").write_text(msg + "\n")
        record["compose_errors"][key] = msg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; pick a new label")
    _install_resolvers()
    record = {"composed": 0, "compose_errors": {}, "resolve_errors": {}, "cases": {}}
    t0 = time.time()
    from dagspaces.common.paths import framework_home

    common_models = _group_names(framework_home() / "dagspaces/common/conf", "common", "model")

    for ds, ds_dir in sorted(dagspaces().items()):
        conf = ds_dir / "conf"
        base = args.out / ds
        cases: list[tuple[list[str], Path]] = [([], base / "default")]
        for p in _group_names(conf, ds, "pipeline"):
            cases.append(([f"pipeline={p}"], base / "pipeline" / p))
        for s in _group_names(conf, ds, "sweep"):
            try:
                jobs = _sweep_jobs(conf, s)
            except Exception as exc:  # noqa: BLE001
                record["compose_errors"][f"{ds}/sweep/{s}"] = f"{type(exc).__name__}: {exc}"
                continue
            for job in jobs:
                label = ",".join(o.split("=", 1)[1].replace("/", "__") for o in job[1:]) or "single"
                cases.append((job, base / "sweep" / s / label))
        models = list(common_models) if ds in MODEL_REFERENCE_DAGSPACES else []
        models += [m for m in _group_names(conf, ds, "model") if m not in models]
        for m in models:
            cases.append(([f"model={m}"], base / "model" / m))
        record["cases"][ds] = len(cases)
        for overrides, out in cases:
            _case(conf, overrides, out, record)
        print(f"{ds}: {len(cases)} cases", flush=True)

    record["git_head"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                        capture_output=True, text=True).stdout.strip()
    record["git_dirty"] = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain",
                                          "--untracked-files=no"], capture_output=True, text=True
                                         ).stdout.splitlines()
    record["seconds"] = round(time.time() - t0, 1)
    (args.out / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"composed {record['composed']}, compose errors {len(record['compose_errors'])}, "
          f"resolve errors {len(record['resolve_errors'])} in {record['seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
