"""Scripts that read structured_extraction outputs accept both schemas.

Old (COLM, tag colm-extraction-2026) vs new (lfpw-ported) extraction columns:
the norms inspector tags new-schema null rows instead of mixing them in with
real norms/flows, and build_grounding_disagreement hands
analyze_norms_invoked a JSON string whichever way ci_norms_invoked was stored.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts.analysis.analyze_norms_invoked import parse_cited
from scripts.analysis.build_grounding_disagreement import norms_invoked_strings
from scripts.inspectors.norms_inspector import add_extraction_status, build_stage_data


def _new_flows():
    df = pd.DataFrame([
        {"gutenberg_id": "1", "chunk_id": 0, "ci_flow_index": 0, "ci_extraction_error": None,
         "ci_sender": "A", "ci_novel_flow": True, "ci_norms_invoked": ["n1", "n2"],
         "article_text": "t", "has_information_exchange": True},
        {"gutenberg_id": "1", "chunk_id": 1, "ci_flow_index": None, "ci_extraction_error": None,
         "ci_sender": None, "ci_novel_flow": None, "ci_norms_invoked": None,
         "article_text": "t", "has_information_exchange": False},
        {"gutenberg_id": "1", "chunk_id": 2, "ci_flow_index": None,
         "ci_extraction_error": "all 2 flows failed the snippet check",
         "ci_sender": None, "ci_novel_flow": None, "ci_norms_invoked": None,
         "article_text": "t", "has_information_exchange": True},
    ])
    df["ci_flow_index"] = df["ci_flow_index"].astype("Int64")
    return df


class TestNormsInspector:
    def test_new_schema_rows_get_a_status(self):
        out = add_extraction_status(_new_flows(), "ci_flows")
        assert out["extraction_status"].tolist() == ["extracted", "carried", "error"]

    def test_new_norms_status_uses_extracted_norm_index(self):
        df = pd.DataFrame({
            "norm_extraction_error": [None, None, "ValidationError"],
            "norm_index": pd.array([0, None, 0], dtype="Int64"),
            "extracted_norm_index": pd.array([0, None, None], dtype="Int64"),
        })
        out = add_extraction_status(df, "abstracted_norms")
        assert out["extraction_status"].tolist() == ["extracted", "carried", "error"]

    def test_old_schema_frame_is_untouched(self):
        old = pd.DataFrame({"ci_flow_index": [0, 1], "ci_is_new_flow": [True, False]})
        assert add_extraction_status(old, "ci_flows") is old

    def test_build_stage_data_shows_new_columns_and_facets(self):
        rows, meta = build_stage_data(add_extraction_status(_new_flows(), "ci_flows"), "ci_flows")
        assert rows[0]["fields"]["ci_novel_flow"] is True
        assert rows[0]["fields"]["ci_norms_invoked"] == ["n1", "n2"]
        assert rows[0]["_facets"]["extraction_status"] == "extracted"
        assert rows[2]["fields"]["ci_extraction_error"].startswith("all 2 flows")
        # Old columns absent from a new-schema parquet are simply not shown.
        assert "ci_is_new_flow" not in rows[0]["fields"]


class TestNormsInvokedStrings:
    def test_old_json_strings_pass_through(self):
        col = pd.Series(['["a"]', '["b", "c"]'])
        assert norms_invoked_strings(col).tolist() == ['["a"]', '["b", "c"]']

    def test_new_lists_become_parseable_json(self):
        col = pd.Series([np.array(["a", "b"], dtype=object), None, np.array([], dtype=object)])
        out = norms_invoked_strings(col)
        assert [parse_cited(v) for v in out] == [["a", "b"], [], []]
        assert json.loads(out.iloc[0]) == ["a", "b"]
        assert pd.isna(out.iloc[1])

    def test_absent_column(self):
        assert norms_invoked_strings(None) is None
