"""grpo_training readers of structured_extraction outputs accept both schemas.

Covers the readers other than sft_data_prep (see test_sft_data_prep_schemas.py):
the R-DIRECT chunk-gold index (teacher flows from CI_EXTRACTION_PATH), the
m-series dataset build (gold from the ci_reasoning chunks), and the norm
universe. On old (COLM) frames each is a no-op; on new (lfpw-ported) frames
error / flagged / carried rows are excluded and act_polarity is carried.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dagspaces.grpo_training.stages.norm_universe import _NORM_FIELDS, drop_unusable_norm_rows


# ---------------------------------------------------------------------------
# R-DIRECT chunk-gold index
# ---------------------------------------------------------------------------
class _Emb:
    def __init__(self):
        self.queries: list[str] = []

    def encode_batch(self, queries):
        self.queries.extend(queries)
        return [[1.0, float(i + 1)] for i in range(len(queries))]


class _Retriever:
    def retrieve(self, vec, source_id, return_scores=False, top_k=2):
        norm = {"normative_force": "prohibited", "act_polarity": "performing",
                "governs_info_flow": True, "norm_articulation": "x"}
        return [norm, norm], [0.9, 0.8]


def _flow(cid, idx, sender, *, error=None, flagged=False):
    filled = idx is not None and error is None
    return {
        "gutenberg_id": "g1", "chunk_id": cid, "ci_flow_index": idx,
        "ci_extraction_error": error if not flagged else "all flows failed the snippet check",
        "ci_sender": sender if filled else None, "ci_recipient": "r" if filled else None,
        "ci_subject": "s" if filled else None, "ci_information_type": "i" if filled else None,
        "ci_transmission_principle": "t" if filled else None, "ci_context": "c" if filled else None,
        "ci_novel_flow": False if filled else None,
    }


def _chunk_gold(df, keys):
    from dagspaces.grpo_training.stages.aux_scorers import make_direct_chunk_gold
    emb = _Emb()
    gold = make_direct_chunk_gold(
        None, {}, {}, keys, extraction_df=df, embedding_client=emb,
        norm_retriever=_Retriever(), gold_k=1,
    )
    return gold, emb


def test_chunk_gold_ignores_new_schema_null_rows():
    df = pd.DataFrame([
        _flow(0, 0, "Ann"),
        _flow(0, 1, "Ben"),
        _flow(1, None, None),                          # carried no-exchange chunk
        _flow(2, None, None, flagged=True),            # every flow failed the snippet check
        _flow(3, 0, None, error="ValidationError"),    # failed extraction
        _flow(3, 1, "Cat"),
    ])
    df["ci_flow_index"] = df["ci_flow_index"].astype("Int64")
    keys = {("g1", str(c)) for c in range(4)}
    gold, emb = _chunk_gold(df, keys)
    # Only the three real teacher flows were embedded and indexed.
    assert len(emb.queries) == 3
    assert sorted(gold.index) == [("g1", "0"), ("g1", "3")]
    assert len(gold.get("g1", "0")["golds"]) == 2
    assert len(gold.get("g1", "3")["golds"]) == 1


def test_chunk_gold_old_schema_unchanged():
    """Old frames (no marker column) keep every row, as before."""
    df = pd.DataFrame([_flow(0, 0, "Ann"), _flow(1, 0, "Ben")]).drop(
        columns=["ci_extraction_error", "ci_novel_flow"])
    _, emb = _chunk_gold(df, {("g1", "0"), ("g1", "1")})
    assert len(emb.queries) == 2


# ---------------------------------------------------------------------------
# m-series dataset build: gold from ci_reasoning chunks
# ---------------------------------------------------------------------------
class _Tok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        return f"<user>{messages[0]['content']}</user>"


def _reward():
    from dagspaces.grpo_training.stages.modular_reward import ModularReward
    return ModularReward(
        auxiliaries=(), reward_core=True, core_mode="direct",
        abstain={"wrong": 0.1, "correct": 0.6, "unknown": 0.4},
        direct_gold_fn=None,
    )


def _build(tmp_path, chunks):
    from dagspaces.grpo_training.stages.modular_reward import build_modular_dataset
    pq = tmp_path / "pools.parquet"
    pd.DataFrame([{"gutenberg_id": "135", "chunk_id": "c-yes", "probe_id": "p1",
                   "gold": "yes", "prompt_text": "Q?", "norm_index": 0}]).to_parquet(pq)
    grpo_cfg = {"probes": {"pools_path": str(pq), "k_max": 4},
                "task_mix": {"extract": 1.0, "vignette": 0.0},
                "prescreen": {"target_n": 10}, "battery": {}}
    rf = _reward()
    dataset, metadata = build_modular_dataset(
        cfg=None, grpo_cfg=grpo_cfg, chunks_df=chunks, norm_universes={}, reward_fn=rf,
        tokenizer=_Tok(), ci_prompt_template="Extract: {{chunk_text}}",
        output_dir=str(tmp_path), seed=0, embed_fn=None,
    )
    return list(dataset), metadata


def test_dataset_build_skips_failed_reasoning_chunks(tmp_path):
    chunks = pd.DataFrame([
        {"chunk_text": "Alice tells Bob.", "source_id": "135", "chunk_id": "c-yes",
         "has_information_exchange": True, "ci_flow_count": 1, "ci_reasoning_error": None},
        {"chunk_text": "Quiet fields.", "source_id": "135", "chunk_id": "c-no",
         "has_information_exchange": False, "ci_flow_count": 0, "ci_reasoning_error": None},
        # failed reasoning: null gate, NaN flow count (would crash int(NaN) before)
        {"chunk_text": "Failed chunk.", "source_id": "135", "chunk_id": "c-failed",
         "has_information_exchange": None, "ci_flow_count": None,
         "ci_reasoning_error": "JSONDecodeError"},
    ])
    path = tmp_path / "chunks.parquet"
    chunks.to_parquet(path)
    rows, metadata = _build(tmp_path, pd.read_parquet(path))
    assert sorted(str(r["gold_has_exchange"]) for r in rows) == ["False", "True"]
    assert metadata["n_src_failed_reasoning_chunks_skipped"] == 1


def test_dataset_build_old_schema_has_no_new_metadata_key(tmp_path):
    chunks = pd.DataFrame([
        {"chunk_text": "Alice tells Bob.", "source_id": "135", "chunk_id": "c-yes",
         "has_information_exchange": True},
        {"chunk_text": "Quiet fields.", "source_id": "135", "chunk_id": "c-no",
         "has_information_exchange": False},
    ])
    rows, metadata = _build(tmp_path, chunks)
    assert len(rows) == 2
    assert "n_src_failed_reasoning_chunks_skipped" not in metadata


# ---------------------------------------------------------------------------
# norm universe
# ---------------------------------------------------------------------------
def test_norm_universe_carries_act_polarity():
    assert "raz_act_polarity" in _NORM_FIELDS


def test_drop_unusable_norm_rows_new_schema():
    df = pd.DataFrame({
        "gutenberg_id": ["1"] * 4,
        "norm_extraction_error": [None, None, "ValidationError", "all norms failed"],
        "extracted_norm_index": pd.array([0, None, None, None], dtype="Int64"),
        "raz_norm_articulation": ["a", None, None, None],
    })
    out = drop_unusable_norm_rows(df)
    assert out["raz_norm_articulation"].tolist() == ["a"]


def test_drop_unusable_norm_rows_old_schema_is_noop():
    df = pd.DataFrame({"raz_norm_articulation": ["a", None], "extraction_failed": [False, True]})
    assert drop_unusable_norm_rows(df) is df
