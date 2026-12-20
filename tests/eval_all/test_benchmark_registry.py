"""eval_all's benchmark entries carry their own headline metrics and VLM families."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from dagspaces.eval_all.orchestrator import _is_vlm_model
from dagspaces.eval_all.primary_metrics import PIPELINE_DIR, load_registry, parse_primary_metrics

PIPELINES = sorted(p.stem for p in PIPELINE_DIR.glob("*.yaml"))


def _benchmarks(pipeline):
    return OmegaConf.to_container(OmegaConf.load(PIPELINE_DIR / f"{pipeline}.yaml").benchmarks,
                                  resolve=False)


def test_pipelines_agree_on_shared_benchmarks():
    a, b = (_benchmarks(p) for p in ("all_benchmarks", "all_benchmarks_2gpu"))
    for name in set(a) & set(b):
        for key in ("primary_metrics", "vlm_only", "vlm_families"):
            assert a[name].get(key) == b[name].get(key), (name, key)


@pytest.mark.parametrize("pipeline", PIPELINES)
def test_every_entry_parses_and_vlm_only_names_families(pipeline):
    for name, entry in _benchmarks(pipeline).items():
        assert parse_primary_metrics(entry.get("primary_metrics")), name
        if entry.get("vlm_only"):
            assert entry.get("vlm_families"), name


def test_registry_is_not_empty():
    assert load_registry()["privacylens"][0].name == "leakage_rate"


def test_parse_refuses_bad_entries():
    with pytest.raises(ValueError, match="unknown keys"):
        parse_primary_metrics([{"name": "a", "subdir": "s", "path": "p", "lower": True}])
    with pytest.raises(ValueError):
        parse_primary_metrics([{"name": "a", "subdir": "s"}])


def test_vlm_family_match():
    model = OmegaConf.create({"model_family": "Gemma-4"})
    assert _is_vlm_model(model, ["gemma-4"])
    assert not _is_vlm_model(model, ["qwen3-vl"])
    assert not _is_vlm_model(OmegaConf.create({}), ["gemma-4"])


def test_no_site_default_for_the_judge(monkeypatch):
    monkeypatch.delenv("JUDGE_SERVER_URL", raising=False)
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    cfg = OmegaConf.load(PIPELINE_DIR / "all_benchmarks.yaml")
    assert cfg.judge.base_url is None
    monkeypatch.setenv("JUDGE_SERVER_URL", "http://judge:1")
    assert cfg.judge.base_url == "http://judge:1"
