"""ontology_build reads both structured_extraction schemas.

The lfpw-ported norm/flow extraction stages keep error, flagged and carried
rows (null label columns) in their outputs. Those rows must not count toward
the corpus row floor or the locator stats; old-schema inputs are unchanged.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from omegaconf import OmegaConf

from research.dagspaces.sae_ontology.stages import ontology_build as ob

TEXT = "Mary told John that the letter must stay private. The servant listened."


def _cfg(debug: bool):
    return OmegaConf.create({
        "runtime": {"debug": debug},
        "ontology": {
            "locator_coverage_floor": 0.8,
            "context_coverage": 0.9,
            "context_max_size": 50,
            "cluster_tail": False,
        },
    })


def _norm(idx, **kw):
    row = {
        "gutenberg_id": "g1", "chunk_id": 0, "article_text": TEXT, "book_title": "B",
        "norm_snippet": "the letter must stay private",
        "raz_context": "family", "raz_norm_subject": "servants", "raz_norm_act": "read letters",
        "raz_condition_of_application": "always", "raz_normative_force": "prohibited",
    }
    row.update(kw)
    return row


def _flow(**kw):
    row = {
        "gutenberg_id": "g1", "chunk_id": 0, "article_text": TEXT, "book_title": "B",
        "ci_flow_snippet": "Mary told John", "ci_context": "family",
        "ci_information_type": "letter contents", "ci_transmission_principle": "in confidence",
    }
    row.update(kw)
    return row


def _null_label(row, *cols):
    for c in cols:
        row[c] = None
    return row


_NORM_LABELS = ("norm_snippet", "raz_context", "raz_norm_subject", "raz_norm_act",
                "raz_condition_of_application", "raz_normative_force")
_FLOW_LABELS = ("ci_flow_snippet", "ci_context", "ci_information_type", "ci_transmission_principle")


def _new_frames():
    norms = pd.DataFrame([
        {**_norm(0), "norm_index": 0, "extracted_norm_index": 0, "norm_extraction_error": None},
        # carried (no prescriptive content) - same chunk text but no norm
        _null_label({**_norm(0), "chunk_id": 1, "norm_index": None, "extracted_norm_index": None,
                     "norm_extraction_error": None}, *_NORM_LABELS),
        # failed call
        _null_label({**_norm(0), "chunk_id": 2, "norm_index": 0, "extracted_norm_index": None,
                     "norm_extraction_error": "JSONDecodeError"}, *_NORM_LABELS[1:]),
        # flagged (every snippet failed the check)
        _null_label({**_norm(0), "chunk_id": 3, "norm_index": None, "extracted_norm_index": None,
                     "norm_extraction_error": "all 2 norms failed the snippet check"}, *_NORM_LABELS),
    ])
    flows = pd.DataFrame([
        {**_flow(), "ci_flow_index": 0, "ci_extraction_error": None},
        _null_label({**_flow(), "chunk_id": 1, "ci_flow_index": None, "ci_extraction_error": None},
                    *_FLOW_LABELS),
        _null_label({**_flow(), "chunk_id": 2, "ci_flow_index": 0,
                     "ci_extraction_error": "ValidationError"}, *_FLOW_LABELS[1:]),
    ])
    return norms, flows


def _paths(tmp_path):
    return {
        "ontology": str(tmp_path / "ontology.parquet"),
        "label_spans": str(tmp_path / "label_spans.parquet"),
        "stats": str(tmp_path / "stats.json"),
    }


def test_new_schema_null_rows_are_excluded(tmp_path):
    norms, flows = _new_frames()
    payload = ob.run_ontology_build(norms, flows, _cfg(debug=True), _paths(tmp_path))
    # Only the one real norm and the one real flow are walked: nothing empty.
    assert payload["locator"]["norms"]["total"] == 1
    assert payload["locator"]["flows"]["total"] == 1
    assert payload["locator"]["norms"]["empty"] == 0
    assert payload["locator"]["flows"]["empty"] == 0
    assert payload["rows_dropped_before_build"] == {
        "norms": {"rows_in": 4, "error_rows_dropped": 2, "carried_rows_dropped": 1},
        "flows": {"rows_in": 3, "error_rows_dropped": 1, "carried_rows_dropped": 1},
    }
    assert json.loads((tmp_path / "stats.json").read_text())["rows_dropped_before_build"]


def test_row_floor_counts_only_usable_rows(tmp_path, monkeypatch):
    """4 norm rows on disk, 1 usable: a floor of 2 must fail."""
    monkeypatch.setattr(ob, "MIN_EXPECTED_ROWS", {"norms": 2, "flows": 1})
    norms, flows = _new_frames()
    with pytest.raises(ValueError, match="norms corpus has 1 rows"):
        ob.run_ontology_build(norms, flows, _cfg(debug=False), _paths(tmp_path))


def test_old_schema_frames_are_unchanged(tmp_path):
    """No marker column: no rows dropped, no new stats key."""
    norms = pd.DataFrame([
        {**_norm(0), "norm_index": 0, "raz_norm_index": 0, "extraction_failed": False},
        # old-schema failed extraction keeps its reasoning snippet; it is walked as before
        _null_label({**_norm(0), "chunk_id": 1, "norm_index": 0, "raz_norm_index": None,
                     "extraction_failed": True}, *_NORM_LABELS[1:]),
    ])
    flows = pd.DataFrame([{**_flow(), "ci_flow_index": 0}])
    assert ob._usable_rows("norms", norms) == (norms, None)
    payload = ob.run_ontology_build(norms, flows, _cfg(debug=True), _paths(tmp_path))
    assert "rows_dropped_before_build" not in payload
    assert payload["locator"]["norms"]["total"] == 2
