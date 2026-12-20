"""sft_data_prep reads both structured_extraction CI schemas.

* **old schema** (COLM, tag ``colm-extraction-2026``): output must be
  byte-identical to the pre-change stage. The expected output in
  ``fixtures/sft_data_prep_old_schema_expected.json`` was produced by
  ``run_sft_data_prep_stage`` as of commit 0ef1c21 (before the stage learned
  the new schema) on the fixture frames built below; the real-corpus hashes
  were produced the same way on the COLM gemma4 fiction10 parquets.
* **new schema** (lfpw-ported stages): ``ci_novel_flow`` maps to the trained
  ``is_new_flow`` key, list-typed ``ci_norms_invoked`` survives, and failed /
  carried / flagged rows never become pairs.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from tests.site_paths import env_path
from dagspaces.grpo_training.extraction_compat import (
    as_str_list,
    ci_extraction_row_masks,
    is_new_ci_schema,
    novel_flow,
    usable_ci_flows,
)
from dagspaces.grpo_training.stages.sft_data_prep import run_sft_data_prep_stage

_FIXTURES = Path(__file__).parent / "fixtures"

_CFGS = {
    "default": {},
    "contentless": {"negative_selection": "contentless"},
    "noneg": {"include_negative_examples": False},
    "nonorms": {"flow_norms_meta": False},
}


def _cfg(**sft):
    return OmegaConf.create({"training": {"sft": sft}})


def _completions(df: pd.DataFrame) -> list[dict]:
    return [json.loads(json.loads(m)[1]["content"]) for m in df["messages"]]


# ---------------------------------------------------------------------------
# Old schema: byte-identical to the pre-change stage
# ---------------------------------------------------------------------------

def old_schema_fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Old (COLM) ci_reasoning + ci_extraction frames. Do not edit: the
    expected output is frozen against exactly these frames."""
    reasoning = pd.DataFrame([
        # g1/0: two flows, positive
        {"gutenberg_id": "g1", "chunk_id": 0, "article_text": "Anna told Ben the secret about the will.",
         "ci_reasoning_json": "{}", "ci_reasoning_parse_error": None,
         "has_information_exchange": True, "ci_flow_count": 2,
         "ci_reasoning_text": "Anna discloses the will to Ben."},
        # g1/1: one flow, novel, empty norms list
        {"gutenberg_id": "g1", "chunk_id": 1, "article_text": "The steward reported the debts to the lord.",
         "ci_reasoning_json": "{}", "ci_reasoning_parse_error": None,
         "has_information_exchange": True, "ci_flow_count": 1,
         "ci_reasoning_text": "A report of debts."},
        # g1/2: negative, contentless
        {"gutenberg_id": "g1", "chunk_id": 2, "article_text": "The fields were green under the summer sky.",
         "ci_reasoning_json": "{}", "ci_reasoning_parse_error": None,
         "has_information_exchange": False, "ci_flow_count": 0,
         "ci_reasoning_text": "A landscape description; no agents."},
        # g2/0: negative that describes a real conversation (dropped under contentless)
        {"gutenberg_id": "g2", "chunk_id": 0, "article_text": "They had a long conversation by the fire.",
         "ci_reasoning_json": "{}", "ci_reasoning_parse_error": None,
         "has_information_exchange": False, "ci_flow_count": 0,
         "ci_reasoning_text": "A conversation occurs but no norm regulates it."},
        # g2/1: negative with empty reasoning text -> boilerplate reasoning
        {"gutenberg_id": "g2", "chunk_id": 1, "article_text": "Rain.",
         "ci_reasoning_json": "{}", "ci_reasoning_parse_error": None,
         "has_information_exchange": False, "ci_flow_count": 0,
         "ci_reasoning_text": ""},
        # g2/2: positive, one flow with a non-empty norms list
        {"gutenberg_id": "g2", "chunk_id": 2, "article_text": "The doctor wrote to the mother about her son's illness.",
         "ci_reasoning_json": "{}", "ci_reasoning_parse_error": None,
         "has_information_exchange": True, "ci_flow_count": 1,
         "ci_reasoning_text": "Medical news by letter."},
    ])

    def flow(gid, cid, idx, **kw):
        base = {
            "gutenberg_id": gid, "chunk_id": cid, "ci_flow_index": idx,
            "ci_reasoning_trace": f"trace {gid}/{cid}/{idx}",
            "ci_flow_snippet": f"snippet {gid}/{cid}/{idx}",
            "ci_is_new_flow_reasoning": False,
            "ci_subject": "subj", "ci_sender": "snd", "ci_recipient": "rcp",
            "ci_information_type": "itype", "ci_transmission_principle": "tp",
            "ci_context": "ctx", "ci_appropriateness": "appropriate",
            "ci_norms_invoked": "[]", "ci_norm_source": "implicit",
            "ci_is_new_flow": False, "ci_confidence_qual": "high", "ci_confidence_quant": 8,
        }
        base.update(kw)
        return base

    extraction = pd.DataFrame([
        # rows deliberately out of ci_flow_index order
        flow("g1", 0, 1, ci_sender="Ben", ci_recipient="Carl", ci_appropriateness="inappropriate",
             ci_norms_invoked=json.dumps(["Secrets stay in the family"]), ci_norm_source="explicit"),
        flow("g1", 0, 0, ci_sender="Anna", ci_recipient="Ben",
             ci_norms_invoked=json.dumps(["Kin may share wills", "Wills are private"]), ci_norm_source="both"),
        flow("g1", 1, 0, ci_is_new_flow=True, ci_flow_snippet="", ci_appropriateness="ambiguous",
             ci_confidence_qual="low"),
        flow("g2", 2, 0, ci_norms_invoked=json.dumps(["Doctors inform kin of illness"]),
             ci_reasoning_trace="  padded trace  "),
        flow("g2", 2, 1, ci_reasoning_trace="", ci_norms_invoked="not json"),
        # extraction group with no reasoning row: ignored
        flow("g9", 0, 0),
    ])
    return reasoning, extraction


@pytest.fixture(scope="module")
def old_expected() -> dict:
    return json.loads((_FIXTURES / "sft_data_prep_old_schema_expected.json").read_text())


@pytest.mark.parametrize("cfg_name", sorted(_CFGS))
def test_old_schema_output_is_byte_identical(cfg_name, old_expected):
    reasoning, extraction = old_schema_fixtures()
    random.seed(0)
    out = run_sft_data_prep_stage(reasoning, extraction, _cfg(**_CFGS[cfg_name]))
    assert out.to_dict("records") == old_expected[cfg_name]


def test_old_schema_parquet_roundtrip_is_byte_identical(tmp_path, old_expected):
    """Through parquet, as the runner reads it."""
    reasoning, extraction = old_schema_fixtures()
    reasoning.to_parquet(tmp_path / "r.parquet")
    extraction.to_parquet(tmp_path / "e.parquet")
    out = run_sft_data_prep_stage(
        pd.read_parquet(tmp_path / "r.parquet"), pd.read_parquet(tmp_path / "e.parquet"), _cfg()
    )
    assert out.to_dict("records") == old_expected["default"]


# Real COLM corpora (old schema): sha256 over the output records, frozen from
# the pre-change stage with random.seed(0). Cluster-only.
_GEMMA4 = (Path(__file__).resolve().parents[2] / "outputs/2026-07-12_fiction10_flows_gemma4/"
           "23-14-17/COLM_flows_fiction_gemma4/outputs")
_N2S4CIR = env_path("TEXT_FORWARD_TEST_N2S4CIR_FICTION10") or Path(__file__).parent / "<TEXT_FORWARD_TEST_N2S4CIR_FICTION10 unset>"
_REAL = {
    ("gemma4", "default"): (
        _GEMMA4 / "ci_reasoning/reasoning.parquet", _GEMMA4 / "ci_extraction/ci_flows.parquet", {},
        2993, "bea166b48391b04da04f86cb89942b48fc4609b9b82bee4264e4e00f6f811369"),
    ("gemma4", "contentless"): (
        _GEMMA4 / "ci_reasoning/reasoning.parquet", _GEMMA4 / "ci_extraction/ci_flows.parquet",
        {"negative_selection": "contentless"},
        2874, "c29e2c5b628a1a2d24f8e8b4b07fb94be3c7a3a0a416e6458a7710bc9c96c446"),
    ("n2s4cir", "default"): (
        _N2S4CIR / "ci_reasoning.parquet", _N2S4CIR / "ci_flows.parquet", {},
        772, "f8c5ef1a1e7f8035b387d8109fc40e55668f686de0170b239d4179d40d653215"),
}


@pytest.mark.data
@pytest.mark.parametrize("key", sorted(_REAL))
def test_old_schema_real_corpus_is_byte_identical(key):
    rpath, epath, sft, n, digest = _REAL[key]
    if not (rpath.exists() and epath.exists()):
        pytest.skip(f"{key[0]} corpus not on disk")
    random.seed(0)
    out = run_sft_data_prep_stage(pd.read_parquet(rpath), pd.read_parquet(epath), _cfg(**sft))
    got = hashlib.sha256(
        json.dumps(out.to_dict("records"), ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    assert (len(out), got) == (n, digest)


# ---------------------------------------------------------------------------
# New schema
# ---------------------------------------------------------------------------

def _new_reasoning_row(gid, cid, text, exchange, flows_n, reasoning_text, error=None):
    failed = error is not None
    return {
        "gutenberg_id": gid, "chunk_id": cid, "article_text": text,
        "ci_reasoning_error": error,
        "ci_reasoning_json": None if failed else "{}",
        "has_information_exchange": None if failed else exchange,
        "ci_flow_count": None if failed else flows_n,
        "ci_reasoning_text": None if failed else reasoning_text,
        "ci_snippet_in_chunk": None if failed else [True] * flows_n,
        "ci_snippet_in_chunk_count": None if failed else flows_n,
        "ci_reasoning_max_tokens": 4096,
        "ci_reasoning_first_error": None,
    }


def _new_flow_row(gid, cid, idx, *, novel=False, norms=("N1",), error=None, exchange=True):
    """A new-schema ci_extraction row. idx=None makes a carried/flagged row."""
    carried = idx is None
    row = {
        "gutenberg_id": gid, "chunk_id": cid, "article_text": f"text {gid}/{cid}",
        "ci_reasoning_error": None,
        "has_information_exchange": exchange,
        "ci_flow_index": idx,
        "ci_flow_snippet": None if carried else f"snippet {gid}/{cid}/{idx}",
        "ci_reasoning_trace": None if carried else f"trace {gid}/{cid}/{idx}",
        "ci_flow_context": None if carried else "ctx",
        "ci_flow_direction": None if carried else "a->b",
        "ci_flow_potential_appropriateness": None if carried else "appropriate",
        "ci_novel_flow_reasoning": None if carried else novel,
        "ci_extraction_error": error,
    }
    filled = not carried and error is None
    row.update({
        "ci_subject": "subj" if filled else None,
        "ci_sender": "snd" if filled else None,
        "ci_recipient": "rcp" if filled else None,
        "ci_information_type": "itype" if filled else None,
        "ci_transmission_principle": "tp" if filled else None,
        "ci_context": "ctx" if filled else None,
        "ci_appropriateness": "inappropriate" if filled else None,
        "ci_norms_invoked": list(norms) if filled else None,
        "ci_norm_source": "explicit" if filled else None,
        "ci_novel_flow": novel if filled else None,
        "ci_confidence_qual": "high" if filled else None,
        "ci_confidence_quant": 7 if filled else None,
    })
    return row


def new_schema_fixtures(tmp_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """New-schema frames, round-tripped through parquet so list columns are numpy arrays."""
    reasoning = pd.DataFrame([
        # ok positive: two flows, one novel
        _new_reasoning_row("g1", 0, "Anna told Ben.", True, 2, "Anna tells Ben."),
        # failed reasoning: must be neither positive nor negative
        _new_reasoning_row("g1", 1, "Some failed chunk.", None, 0, None, error="JSONDecodeError: x"),
        # no exchange (carried in extraction): negative candidate
        _new_reasoning_row("g1", 2, "Green fields.", False, 0, "A landscape; no agents."),
        # every flow failed the snippet check (flagged in extraction)
        _new_reasoning_row("g2", 0, "Flagged chunk.", True, 1, "A told B."),
        # one of two flows failed extraction: whole chunk skipped
        _new_reasoning_row("g2", 1, "Partly failed chunk.", True, 2, "A told B; C told D."),
        # second no-exchange chunk (no extraction row at all)
        _new_reasoning_row("g2", 2, "Rain.", False, 0, ""),
    ])
    extraction = pd.DataFrame([
        _new_flow_row("g1", 0, 0, novel=False, norms=("Kin may share wills", "Wills are private")),
        _new_flow_row("g1", 0, 1, novel=True, norms=()),
        _new_flow_row("g1", 2, None, exchange=False),                      # carried
        _new_flow_row("g2", 0, None, error="all 1 flows failed the snippet check"),  # flagged
        _new_flow_row("g2", 1, 0),
        _new_flow_row("g2", 1, 1, error="ValidationError: bad"),
    ])
    extraction["ci_flow_index"] = extraction["ci_flow_index"].astype("Int64")
    reasoning.to_parquet(tmp_path / "r.parquet")
    extraction.to_parquet(tmp_path / "e.parquet")
    return pd.read_parquet(tmp_path / "r.parquet"), pd.read_parquet(tmp_path / "e.parquet")


def test_new_schema_fixture_has_array_norms(tmp_path):
    _, e = new_schema_fixtures(tmp_path)
    assert isinstance(e.loc[0, "ci_norms_invoked"], np.ndarray)


def test_new_schema_positives_negatives_and_skips(tmp_path, capsys):
    r, e = new_schema_fixtures(tmp_path)
    out = run_sft_data_prep_stage(r, e, _cfg())
    comps = _completions(out)
    texts = [json.loads(m)[0]["content"].split("\n\n", 1)[1] for m in out["messages"]]

    positives = [(t, c) for t, c in zip(texts, comps) if c["has_information_exchange"]]
    negatives = [(t, c) for t, c in zip(texts, comps) if not c["has_information_exchange"]]

    # Only g1/0 is a positive: g2/0 (flagged) and g2/1 (an errored flow) are not.
    assert [t for t, _ in positives] == ["Anna told Ben."]
    # Negatives are capped at the positive count (1); both candidates are the
    # no-exchange chunks, never the failed-reasoning chunk.
    assert len(negatives) == 1
    assert negatives[0][0] in {"Green fields.", "Rain."}
    assert "Some failed chunk." not in texts
    assert all(c["flows"] == [] for _, c in negatives)

    log = capsys.readouterr().out
    assert "skipped 1 failed ci_reasoning rows" in log
    assert "2 ci_extraction error/flagged rows in 2 chunks" in log
    assert "1 of those chunks also had usable flows" in log
    assert "1 carried no-exchange rows" in log


def test_new_schema_negative_pool_excludes_failed_reasoning(tmp_path):
    """With no cap pressure, every no-exchange chunk is a negative; the failed one is not."""
    r, e = new_schema_fixtures(tmp_path)
    # add positives so the 1:1 cap does not bind
    extra_r = pd.DataFrame([_new_reasoning_row("g3", i, f"pos {i}", True, 1, "x") for i in range(3)])
    extra_e = pd.DataFrame([_new_flow_row("g3", i, 0) for i in range(3)])
    extra_e["ci_flow_index"] = extra_e["ci_flow_index"].astype("Int64")
    r = pd.concat([r, extra_r], ignore_index=True)
    e = pd.concat([e, extra_e], ignore_index=True)
    out = run_sft_data_prep_stage(r, e, _cfg())
    negs = sorted(
        json.loads(m)[0]["content"].split("\n\n", 1)[1]
        for m, c in zip(out["messages"], _completions(out))
        if not c["has_information_exchange"]
    )
    assert negs == ["Green fields.", "Rain."]


def test_new_schema_flow_fields_map_to_trained_keys(tmp_path):
    r, e = new_schema_fixtures(tmp_path)
    out = run_sft_data_prep_stage(r, e, _cfg(include_negative_examples=False))
    (comp,) = _completions(out)
    flows = comp["flows"]
    assert [f["is_new_flow"] for f in flows] == [False, True]
    assert flows[0]["norms_invoked"] == ["Kin may share wills", "Wills are private"]
    assert flows[1]["norms_invoked"] == []
    # The trained per-flow schema is unchanged: no new-schema key leaks in.
    assert set(flows[0]) == {
        "sender", "recipient", "subject", "information_type", "transmission_principle",
        "context", "appropriateness", "norms_invoked", "norm_source", "is_new_flow", "confidence",
    }
    assert comp["reasoning"].startswith('Flow 1: Re: "snippet g1/0/0" — trace g1/0/0')


def test_new_schema_completion_parses_with_reward_parser(tmp_path):
    """The m-series parser reads is_new_flow off the SFT target; novel flows must survive it."""
    from dagspaces.grpo_training.stages.parsing import parse_completion
    r, e = new_schema_fixtures(tmp_path)
    out = run_sft_data_prep_stage(r, e, _cfg(include_negative_examples=False))
    content = json.loads(out["messages"].iloc[0])[1]["content"]
    parsed = parse_completion(content)
    assert [f["is_new_flow"] for f in parsed["extraction"]] == [False, True]
    assert parsed["reasoning"]["has_information_exchange"] is True


# ---------------------------------------------------------------------------
# extraction_compat helpers
# ---------------------------------------------------------------------------

class TestCompatHelpers:
    def test_as_str_list(self):
        assert as_str_list(np.array(["a", "b"], dtype=object)) == ["a", "b"]
        assert as_str_list(["a"]) == ["a"]
        assert as_str_list(("a",)) == ["a"]
        assert as_str_list('["a", "b"]') == ["a", "b"]
        assert as_str_list("not json") == []
        assert as_str_list('{"a": 1}') == []
        assert as_str_list(None) == []
        assert as_str_list(float("nan")) == []

    def test_novel_flow_prefers_new_column(self):
        cols = ["ci_novel_flow", "ci_is_new_flow"]
        assert novel_flow({"ci_novel_flow": True, "ci_is_new_flow": False}, cols) is True
        assert novel_flow({"ci_is_new_flow": True}, ["ci_is_new_flow"]) is True
        assert novel_flow({"ci_novel_flow": None}, ["ci_novel_flow"]) is False
        assert novel_flow({"ci_novel_flow": float("nan")}, ["ci_novel_flow"]) is False

    def test_old_frame_is_untouched(self):
        _, e = old_schema_fixtures()
        assert not is_new_ci_schema(e)
        assert usable_ci_flows(e) is e
        m = ci_extraction_row_masks(e)
        assert not m["error"].any() and not m["carried"].any()

    def test_usable_ci_flows_drops_error_and_carried(self, tmp_path):
        _, e = new_schema_fixtures(tmp_path)
        kept = usable_ci_flows(e)
        assert list(zip(kept["chunk_id"], kept["ci_flow_index"])) == [(0, 0), (0, 1), (1, 0)]
