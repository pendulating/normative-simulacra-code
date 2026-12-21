"""Tests for the prompted activation cache builder.

The offsets are the whole contract. `token_index.parquet` must record
character spans **into the chunk text**, not into the rendered prompt, because
phase-B `label_spans` is keyed that way. An off-by-`len(instruction)` error
here would not raise: every array would have the right shape, the join would
still return rows, and they would point at the wrong words. So the round-trip
is asserted directly.

The other asserted invariant is that instruction positions are DROPPED. They
are a constant prefix, so under causal masking they are identical for every
chunk; caching them would give the SAE a block of repeated vectors to spend
features on.
"""

from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "sae_ontology"))

import build_prompted_cache as B  # noqa: E402

INSTRUCTION = "You are a CI expert. Analyse the passage."
TEMPLATE = INSTRUCTION + "\n\n{{chunk_text}}"


class FakeTokenizer:
    """Whitespace tokenizer with offsets, standing in for the Gemma tokenizer."""

    is_fast = True
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<bos><user>" + messages[0]["content"] + "<end><model>"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets, pos = [], [], 0
        for word in str(text).split(" "):
            if word:
                start = str(text).index(word, pos)
                ids.append(abs(hash(word)) % 1000)
                offsets.append((start, start + len(word)))
                pos = start + len(word)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


@pytest.fixture
def frame():
    return pd.DataFrame(
        [
            {"chunk_key": "84:0", "gutenberg_id": "84", "chunk_id": 0,
             "article_text": "the surgeon told her mother the diagnosis"},
            {"chunk_key": "84:1", "gutenberg_id": "84", "chunk_id": 1,
             "article_text": "she wrote the letter in confidence"},
        ]
    )


class TestSequencePlanning:
    def test_every_kept_span_round_trips_against_the_chunk_text(self, frame):
        # THE contract. `token_index` records chunk-relative offsets, and
        # phase-B `label_spans` is keyed that way. An off-by-len(instruction)
        # error would not raise — the join would return rows pointing at the
        # wrong words — so the round-trip is asserted directly.
        tok = FakeTokenizer()
        seqs, _ = B.build_sequences(frame, tok, TEMPLATE, 10_000)
        assert len(seqs) == 2
        for seq, text in zip(seqs, frame["article_text"]):
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": TEMPLATE.replace("{{chunk_text}}", text)}]
            )
            offsets = tok(prompt, return_offsets_mapping=True)["offset_mapping"]
            assert seq["keep"], "no chunk positions kept at all"
            for pos, char_start, char_end in seq["keep"]:
                p_start, p_end = offsets[pos]
                assert prompt[p_start:p_end] == text[char_start:char_end]

    def test_kept_spans_lie_inside_the_chunk(self, frame):
        seqs, _ = B.build_sequences(frame, FakeTokenizer(), TEMPLATE, 10_000)
        for seq, text in zip(seqs, frame["article_text"]):
            for _, char_start, char_end in seq["keep"]:
                assert 0 <= char_start < char_end <= len(text)

    def test_boundary_straddling_tokens_are_dropped_and_COUNTED(self, frame):
        # A token covering the end of the instruction and the start of the
        # chunk has no clean chunk-relative span. Dropping it is right; doing
        # so silently is not — this dagspace counts what it discards.
        seqs, counters = B.build_sequences(frame, FakeTokenizer(), TEMPLATE, 10_000)
        # This fake tokenizer splits on spaces, so `passage.\n\nthe` and
        # `diagnosis<end>` each glue a chunk word to its neighbour.
        assert counters["boundary_dropped"] == 4, counters
        for seq, text in zip(seqs, frame["article_text"]):
            words = text.split(" ")
            assert len(seq["keep"]) == len(words) - 2  # first and last straddle

    def test_instruction_positions_are_dropped(self, frame):
        # The prefix is constant, so its activations are identical for every
        # chunk. Caching them would waste dictionary capacity on repeats.
        seqs, _ = B.build_sequences(frame, FakeTokenizer(), TEMPLATE, 10_000)
        for seq in seqs:
            assert len(seq["keep"]) < len(seq["ids"])

    def test_a_non_constant_prefix_raises(self, frame):
        # If the template ever interpolated something per-chunk, the
        # causal-masking argument for dropping prefix positions would fail.
        bad = "chunk {{chunk_key}} :: {{chunk_text}}"

        class Interpolating(FakeTokenizer):
            def apply_chat_template(self, messages, **kw):
                content = messages[0]["content"]
                return "<user>" + content.replace("{{chunk_key}}", str(len(content)))

        with pytest.raises(SystemExit, match="NOT constant"):
            B.build_sequences(frame, Interpolating(), bad, 10_000)

    def test_an_over_long_sequence_is_counted_not_truncated(self, frame):
        seqs, counters = B.build_sequences(frame, FakeTokenizer(), TEMPLATE, 3)
        assert seqs == [] and counters["too_long"] == 2

    def test_an_empty_chunk_is_counted(self):
        frame = pd.DataFrame(
            [{"chunk_key": "1:0", "gutenberg_id": "1", "chunk_id": 0, "article_text": "  "}]
        )
        seqs, counters = B.build_sequences(frame, FakeTokenizer(), TEMPLATE, 10_000)
        assert seqs == [] and counters["empty"] == 1


class TestSplits:
    def test_train_and_hold_are_disjoint_by_book(self, monkeypatch, tmp_path):
        chunks = pd.DataFrame(
            [
                {"gutenberg_id": str(b), "chunk_id": c, "article_text": "x",
                 "chunk_key": f"{b}:{c}"}
                for b in range(40) for c in range(2)
            ]
        )
        path = tmp_path / "top100.parquet"
        chunks.to_parquet(path, index=False)
        monkeypatch.setattr(B, "TOP100", str(path))
        train = B.select_chunks("train", 0)
        hold = B.select_chunks("hold", 0)
        assert set(train["gutenberg_id"]) & set(hold["gutenberg_id"]) == set()
        assert len(train) + len(hold) == len(chunks)
