"""Abstraction stage (lfpw d-0102 to d-0110): value tables, levels, memo, replicates, runner."""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest
from omegaconf import OmegaConf

from research.dagspaces.structured_extraction.stages import abstraction as ab
from tests.research.structured_extraction._engine import ScriptedEngine


def _linking_table() -> pd.DataFrame:
    base = {"gutenberg_id": "b1", "chunk_id": 0, "ci_extraction_error": None,
            "ci_context": "family", "ci_transmission_principle": "in confidence",
            "ci_information_type": "a  proposal "}
    return pd.DataFrame([
        {**base, "ci_flow_index": 0, "ci_sender": "Elizabeth", "ci_subject": "Jane",
         "ci_recipient": "Mr. Collins",
         "ci_sender_parties_involved": [1], "ci_subject_parties_involved": [2],
         "ci_recipient_parties_involved": [-1],
         "ci_sender_link_status": "linked", "ci_subject_link_status": "linked",
         "ci_recipient_link_status": "no_candidate"},
        {**base, "ci_flow_index": 1, "ci_sender": "Jane", "ci_subject": "Elizabeth",
         "ci_recipient": None, "ci_context": "Family",
         "ci_sender_parties_involved": [2], "ci_subject_parties_involved": [1],
         "ci_recipient_parties_involved": [],
         "ci_sender_link_status": "linked", "ci_subject_link_status": "linked",
         "ci_recipient_link_status": "null"},
        # Carried row and failed row: no values.
        {**base, "ci_flow_index": None, "ci_sender": None, "ci_subject": None, "ci_recipient": None},
        {**base, "ci_flow_index": 2, "ci_extraction_error": "ValidationError", "ci_sender": "X",
         "ci_subject": "Y", "ci_recipient": "Z"},
    ])


def test_value_tables():
    value_map, party_chars, strings = ab.build_value_tables(_linking_table())
    # Whitespace collapsed, case kept, deduplicated across fields; failed/carried rows skipped.
    assert "a proposal" in set(strings["value"])
    assert {"family", "Family"} <= set(strings["value"])
    assert not {"X", "Y", "Z"} & set(strings["value"])
    eliz = strings.set_index("value").loc["Elizabeth"]
    assert list(eliz["fields"]) == ["sender", "subject"] and eliz["flows"] == 2
    # Party characters: only real BookNLP IDs (>= 0).
    assert set(zip(party_chars["value"], party_chars["character_id"])) == {
        ("Elizabeth", 1), ("Jane", 2)}
    assert len(value_map[value_map["field"] == "recipient"]) == 1


def test_level_values_case_folds():
    prev = pd.DataFrame({"value": ["a", "b", "c"], "abstraction": ["Family ", "family", None]})
    out = ab.level_values(prev)
    assert out.to_dict("records") == [{"value": "family", "sources": 2}]


def test_vote():
    assert ab.vote_abstraction(["Kin", "kin", "Love", None])[:2] == ("Kin", 2)
    assert ab.vote_abstraction(["Love", "Kin"])[0] == "Love"   # tie: first in sweep order
    assert ab.vote_abstraction([None, None]) == (None, 0, [])


def _cfg(**extra):
    return OmegaConf.create({
        "prompt_abstraction": {"name": "abstract_this", "system_prompt": "",
                               "prompt_template": "abstract this: {{value}}"},
        "sampling_params": {"max_tokens": 256}, "model": {}, "runtime": {}, **extra})


def _reply(user, _m):
    value = user.split("abstract this: ", 1)[1]
    if value == "BAD":
        return ("{", "stop")
    return (json.dumps({"abstraction": value.upper()}), "stop")


def test_level_with_memo_and_failures(monkeypatch, tmp_path):
    engine = ScriptedEngine(_reply)
    monkeypatch.setattr(ab, "run_vllm_inference", engine)
    first = ab.run_abstraction_stage(pd.DataFrame({"value": ["kin", "BAD"]}), _cfg(), level=1)
    assert first.set_index("value").loc["kin", "abstraction"] == "KIN"
    assert first.set_index("value").loc["BAD", "abstraction_error"].startswith("JSONDecodeError")
    memo = tmp_path / "level_1.parquet"
    first.to_parquet(memo)

    engine.calls.clear()
    second = ab.run_abstraction_stage(pd.DataFrame({"value": ["kin", "BAD", "love"]}), _cfg(), level=2,
                                      memo_paths=[str(memo)]).set_index("value")
    # kin is a memo hit, not sent; BAD failed before, so it is sent again.
    assert len(engine.calls) == 2
    assert second.loc["kin", "abstraction"] == "KIN"
    assert second.loc["kin", "abstraction_from"] == str(memo)
    assert pd.isna(second.loc["love", "abstraction_from"])
    assert (second["level"] == 2).all()


def test_memo_from_another_prompt_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(ab, "run_vllm_inference", ScriptedEngine(_reply))
    table = ab.run_abstraction_stage(pd.DataFrame({"value": ["kin"]}), _cfg(), level=1)
    memo = tmp_path / "m.parquet"
    table.to_parquet(memo)
    other = _cfg()
    other.prompt_abstraction.name = "general_concept"
    with pytest.raises(ValueError, match="made with"):
        ab.run_abstraction_stage(pd.DataFrame({"value": ["kin"]}), other, 2, [str(memo)])


def test_replicates_vote(monkeypatch):
    answers = iter(["Kin", "Love", "kin"])

    def reply(user, _m):
        return (json.dumps({"abstraction": next(answers)}), "stop")

    engine = ScriptedEngine(reply)
    monkeypatch.setattr(ab, "run_vllm_inference", engine)
    out = ab.run_abstraction_stage(pd.DataFrame({"value": ["family"]}), _cfg(), level=1, replicates=3)
    row = out.iloc[0]
    assert len(engine.calls) == 3
    assert row["abstraction"] == "Kin" and row["abstraction_votes"] == 2
    assert list(row["abstraction_replicates"]) == ["Kin", "Love", "kin"]
    assert row["abstraction_k"] == 3


def test_level_runner_memo_order_and_batch_invariant(monkeypatch, tmp_path):
    from research.dagspaces.structured_extraction.runners import abstraction as runner_mod

    prev = pd.DataFrame({"value": ["x", "y"], "abstraction": ["Kin", "kin"]})
    prev_path = tmp_path / "prev.parquet"
    prev.to_parquet(prev_path)
    seen = {}

    def fake_stage(values, cfg, level, memo_paths, replicates, replicate_seed):
        seen.update(values=values["value"].tolist(), level=level, memo=memo_paths, k=replicates)
        return pd.DataFrame({"value": ["kin"], "abstraction": ["KIN"]})

    monkeypatch.setattr("research.dagspaces.structured_extraction.stages.abstraction.run_abstraction_stage", fake_stage)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)

    class _Ctx:
        cfg = OmegaConf.create({"abstraction": {"level": 3, "replicates": 5, "batch_invariant": True},
                                "runtime": {}, "data": {}})
        inputs = {"dataset": str(prev_path), "memo_2": "/m2", "memo": "/m1", "memo_10": "/m10"}
        output_paths = {"dataset": str(tmp_path / "out.parquet")}

        class node:
            key = "level_3"
            outputs: dict = {}

    runner_mod.AbstractionLevelRunner().run(_Ctx())
    assert seen == {"values": ["kin"], "level": 3, "memo": ["/m1", "/m2", "/m10"], "k": 5}
    assert os.environ.pop("VLLM_BATCH_INVARIANT") == "1"


def test_values_runner_writes_three_tables(tmp_path):
    from research.dagspaces.structured_extraction.runners.abstraction import AbstractionValuesRunner

    src = tmp_path / "linking.parquet"
    _linking_table().assign(article_text="chunk").to_parquet(src)
    out = {k: str(tmp_path / f"{k}.parquet") for k in ("dataset", "value_map", "party_characters")}

    class _Ctx:
        cfg = OmegaConf.create({"abstraction": {"books": None}, "runtime": {}, "data": {}})
        inputs = {"dataset": str(src)}
        output_paths = out

        class node:
            key = "values"
            outputs: dict = {}

    AbstractionValuesRunner().run(_Ctx())
    assert "Elizabeth" in set(pd.read_parquet(out["dataset"])["value"])
    assert set(pd.read_parquet(out["value_map"])["field"]) >= {"sender", "context"}
    assert len(pd.read_parquet(out["party_characters"])) == 2


def test_party_linking_runner_needs_chunking(tmp_path):
    from research.dagspaces.structured_extraction.runners.party_passes import PartyLinkingRunner

    class _Ctx:
        cfg = OmegaConf.create({"party_linking": {"chunk_size": None, "overlap": None}, "runtime": {}})
        inputs = {"dataset": "/x.parquet", "booknlp_dir": "/b"}
        output_paths: dict = {}

        class node:
            key = "linking"
            outputs: dict = {}

    with pytest.raises(ValueError, match="chunk_size"):
        PartyLinkingRunner().run(_Ctx())
