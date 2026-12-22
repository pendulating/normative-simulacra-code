"""Tests for the rollout-vs-prose layer probe.

The invariant that matters most here is the POOLING SLICE. If `rollout` mode
pooled the prompt as well as the completion, the two modes would both be
reading the same passage, rollout would come out equal to prose, and the run
would report "deciding does not build a normative representation" for a purely
mechanical reason. That failure is silent — every array has the right shape and
nothing raises. So it is asserted rather than trusted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "sae_ontology"))

import rollout_layer_probe as R  # noqa: E402


class FakeTokenizer:
    """Whitespace tokenizer with the two methods the builder calls.

    A real Gemma tokenizer would make these tests slow and would not check
    anything the builder is responsible for.
    """

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "PROMPT " + " ".join(m["content"] for m in messages) + " GO"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [abs(hash(w)) % 1000 for w in str(text).split()]
        return {"input_ids": ids}


@pytest.fixture
def corpus(tmp_path):
    """Two books, four chunks. Chunk A carries three principles, one modal."""
    chunks = pd.DataFrame(
        [
            {"chunk_key": "1:0", "gutenberg_id": "1", "chunk_id": 0, "article_text": "alpha " * 40},
            {"chunk_key": "1:1", "gutenberg_id": "1", "chunk_id": 1, "article_text": "beta " * 40},
            {"chunk_key": "2:0", "gutenberg_id": "2", "chunk_id": 0, "article_text": "gamma " * 40},
            {"chunk_key": "2:1", "gutenberg_id": "2", "chunk_id": 1, "article_text": "delta " * 40},
        ]
    )
    rows = []
    # 1:0 -> discretion is modal (3 vs 1); the others are unambiguous.
    for key, label, n in [
        ("1:0", "L3:tp:discretion", 3),
        ("1:0", "L3:tp:consent", 1),
        ("1:1", "L3:tp:consent", 2),
        ("2:0", "L3:tp:discretion", 2),
        ("2:1", "L3:tp:consent", 2),
    ]:
        rows += [{"chunk_key": key, "label_id": label, "level": "L3"}] * n
    spans = pd.DataFrame(rows)
    onto = pd.DataFrame(
        [
            {"label_id": "L3:tp:discretion", "label_name": "discretion"},
            {"label_id": "L3:tp:consent", "label_name": "consent"},
        ]
    )
    paths = {}
    for name, frame in [("chunks", chunks), ("spans", spans), ("onto", onto)]:
        path = tmp_path / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        paths[name] = str(path)
    return paths, chunks


def _rollouts(tmp_path, chunks, *, sample=0, completion="verdict inappropriate because discretion"):
    rows = [
        {
            "record_id": f"{r.chunk_key}#{sample}",
            "chunk_key": r.chunk_key,
            "sample": sample,
            "generated_text": completion,
            "messages": json.dumps([{"role": "user", "content": r.article_text}]),
        }
        for r in chunks.itertuples()
    ]
    path = tmp_path / "rollouts.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return str(path)


def _args(paths, rollouts):
    return argparse.Namespace(
        rollouts=rollouts,
        chunks=paths["chunks"],
        label_spans=paths["spans"],
        ontology=paths["onto"],
        family="L3:tp",
        min_count=1,
        max_classes=10,
    )


class TestGatherRecords:
    def test_label_is_the_chunks_modal_principle(self, corpus, tmp_path):
        paths, chunks = corpus
        records, keep, _ = R.gather_records(_args(paths, _rollouts(tmp_path, chunks)))
        by_key = {r["chunk_key"]: r["label_id"] for r in records}
        # 1:0 has discretion x3 against consent x1.
        assert by_key["1:0"] == "L3:tp:discretion"
        assert by_key["1:1"] == "L3:tp:consent"
        assert set(keep) == {"L3:tp:discretion", "L3:tp:consent"}

    def test_book_comes_from_the_chunk_not_the_record_id(self, corpus, tmp_path):
        paths, chunks = corpus
        records, _, _ = R.gather_records(_args(paths, _rollouts(tmp_path, chunks)))
        assert {r["book"] for r in records} == {"1", "2"}

    def test_several_samples_per_chunk_are_refused(self, corpus, tmp_path):
        # Samples of one chunk are not independent, and pairing them against a
        # single prose vector would weight some chunks more than others.
        paths, chunks = corpus
        with pytest.raises(SystemExit, match="one rollout per chunk"):
            R.gather_records(_args(paths, _rollouts(tmp_path, chunks, sample=1)))

    def test_an_empty_completion_is_dropped(self, corpus, tmp_path):
        paths, chunks = corpus
        rollouts = _rollouts(tmp_path, chunks, completion="   ")
        with pytest.raises(SystemExit, match="no records"):
            R.gather_records(_args(paths, rollouts))


class TestPoolingSlice:
    def test_rollout_mode_pools_the_completion_only(self, corpus, tmp_path):
        paths, chunks = corpus
        records, _, _ = R.gather_records(_args(paths, _rollouts(tmp_path, chunks)))
        seqs = R.build_sequences(records, FakeTokenizer(), "rollout", max_len=100_000)
        # The completion is 4 whitespace tokens; the prompt is far longer.
        for seq in seqs:
            assert len(seq["ids"]) - seq["lo"] == 4
            assert seq["lo"] > 4

    def test_prose_mode_pools_the_whole_chunk(self, corpus, tmp_path):
        paths, chunks = corpus
        records, _, _ = R.gather_records(_args(paths, _rollouts(tmp_path, chunks)))
        seqs = R.build_sequences(records, FakeTokenizer(), "prose", max_len=100_000)
        for seq in seqs:
            assert seq["lo"] == 0
            assert len(seq["ids"]) == 40

    def test_truncation_keeps_the_completion_whole(self, corpus, tmp_path):
        # Truncating from the front is what protects the object of study. If it
        # ever truncated from the back, the pooled span would lose the verdict.
        paths, chunks = corpus
        records, _, _ = R.gather_records(_args(paths, _rollouts(tmp_path, chunks)))
        seqs = R.build_sequences(records, FakeTokenizer(), "rollout", max_len=10)
        for seq in seqs:
            assert len(seq["ids"]) == 10
            assert len(seq["ids"]) - seq["lo"] == 4

    def test_prompt_mode_pools_the_prompt_of_the_same_sequence(self, corpus, tmp_path):
        # `prompt` is the TIGHT control: same chat template, same context, and
        # only the pooled slice differs from `rollout`. If it ever pooled the
        # completion too, it would stop being a control for anything.
        paths, chunks = corpus
        records, _, _ = R.gather_records(_args(paths, _rollouts(tmp_path, chunks)))
        tok = FakeTokenizer()
        roll = R.build_sequences(records, tok, "rollout", max_len=100_000)
        prom = R.build_sequences(records, tok, "prompt", max_len=100_000)
        for r, p in zip(roll, prom):
            assert p["lo"] == 0
            # The prompt slice is exactly the rollout's non-pooled prefix.
            assert len(p["ids"]) == r["lo"]
            assert p["ids"] == r["ids"][: r["lo"]]

    def test_prompt_mode_pools_more_than_the_completion(self, corpus, tmp_path):
        paths, chunks = corpus
        records, _, _ = R.gather_records(_args(paths, _rollouts(tmp_path, chunks)))
        tok = FakeTokenizer()
        roll = R.build_sequences(records, tok, "rollout", max_len=100_000)
        prom = R.build_sequences(records, tok, "prompt", max_len=100_000)
        for r, p in zip(roll, prom):
            assert len(p["ids"]) - p["lo"] > len(r["ids"]) - r["lo"]

    def test_both_modes_stay_aligned_row_for_row(self, corpus, tmp_path):
        paths, chunks = corpus
        records, _, _ = R.gather_records(_args(paths, _rollouts(tmp_path, chunks)))
        tok = FakeTokenizer()
        built = [
            R.build_sequences(records, tok, m, max_len=100_000) for m in R.MODES
        ]
        assert all(len(x) == len(records) for x in built)
