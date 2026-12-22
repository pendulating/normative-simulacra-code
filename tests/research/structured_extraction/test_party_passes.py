"""Party passes (lfpw d-0086 to d-0095) over a small fake BookNLP run.

The BookNLP files are written by hand in the formats party_candidates reads
(``.book`` JSON; ``.tokens`` and ``.entities`` TSV), over a text cut into two
chunks by the real chunker, so the chunk replay and the in-chunk candidate rule
are exercised for real.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from dagspaces.common.gutenberg.chunking import chunk_text
from research.dagspaces.structured_extraction import party_linking_schema as pls
from research.dagspaces.structured_extraction.stages import party_candidates as pc
from research.dagspaces.structured_extraction.stages import party_passes as pp
from tests.site_paths import env_path
from tests.research.structured_extraction._engine import ScriptedEngine

PARA_0 = "Elizabeth told Jane the news. The narrator watched Lizzy closely."
PARA_1 = "Mr. Darcy heard of it later."
TEXT = PARA_0 + "\n\n" + PARA_1
CHUNK_SIZE, OVERLAP = 80, 0
# id -> (proper names, common descriptions, mention words in TEXT)
CHARACTERS = {
    1: (["Elizabeth", "Lizzy"], [], ["Elizabeth", "Lizzy"]),
    2: (["Jane"], [], ["Jane"]),
    4: (["Mr. Darcy"], [], ["Darcy"]),   # only in chunk 1
    7: ([], [], ["it"]),                  # pronoun-only: never a candidate
}


def _book_dir(tmp_path: Path) -> Path:
    root = tmp_path / "booknlp"
    (root / "texts").mkdir(parents=True)
    (root / "texts" / "b1.txt").write_text(TEXT, encoding="utf-8")
    book = root / "books" / "b1"
    book.mkdir(parents=True)
    toks = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[A-Za-z.]+", TEXT)]
    pd.DataFrame({"token_ID_within_document": range(len(toks)), "word": [t[2] for t in toks],
                  "byte_onset": [t[0] for t in toks], "byte_offset": [t[1] for t in toks]}
                 ).to_csv(book / "b1.tokens", sep="\t", index=False)
    words = [t[2].rstrip(".") for t in toks]
    ents = []
    for cid, (_, _, mention_words) in CHARACTERS.items():
        for w in mention_words:
            i = words.index(w)
            ents.append({"COREF": cid, "start_token": i, "end_token": i, "prop": "PROP", "cat": "PER",
                         "text": w})
    pd.DataFrame(ents).to_csv(book / "b1.entities", sep="\t", index=False)
    chars = [{"id": cid, "mentions": {"proper": [{"n": n, "c": 2} for n in names],
                                      "common": [{"n": d, "c": 1} for d in descs], "pronoun": []}}
             for cid, (names, descs, _) in CHARACTERS.items()]
    (book / "b1.book").write_text(json.dumps({"characters": chars}), encoding="utf-8")
    return root


def _flows() -> pd.DataFrame:
    chunks = chunk_text(TEXT, CHUNK_SIZE, OVERLAP)
    assert len(chunks) == 2
    rows = [
        # (flow index, sender, subject, recipient)
        (0, "Elizabeth", "Jane", "Mr. Collins"),
        (1, "Elizabeth and Jane", "the neighbours", "the narrator"),
        (2, "Elizabeth and her sister", "Jane", "Jane"),
        (3, None, None, None),
        (4, "BROKEN", "Jane", "Jane"),
        (5, "Jane", "Elizabeth", "Jane"),
    ]
    return pd.DataFrame([{
        "gutenberg_id": "b1", "chunk_id": 0, "ci_flow_index": i, "article_text": chunks[0],
        "ci_sender": s, "ci_subject": sub, "ci_recipient": r, "ci_extraction_error": None,
        "generated_text": "extraction output",
    } for i, s, sub, r in rows])


def _cfg(**extra):
    return OmegaConf.create({
        "prompt_party_multiparty": {"name": "mp", "system_prompt": "S",
                                    "prompt_template": "Sender: {{ci_sender}}\nSubject: {{ci_subject}}\n"
                                                       "Recipient: {{ci_recipient}}"},
        "prompt_party_linking": {"name": "pl", "system_prompt": "S",
                                 "prompt_template": "{{article_text}}\n{{candidates}}\n"
                                                    "Sender: {{ci_sender}} ({{ci_sender_marking}})\n"
                                                    "Subject: {{ci_subject}} ({{ci_subject_marking}})\n"
                                                    "Recipient: {{ci_recipient}} ({{ci_recipient_marking}})"},
        "sampling_params": {"max_tokens": 512}, "model": {}, "runtime": {}, **extra})


def _line(user: str, role: str) -> str:
    return re.search(rf"^{role}: (.*?)(?: \((?:single|multiparty|absent)\))?$", user, re.M).group(1)


def _multiparty_reply(user, _m):
    sender = _line(user, "Sender")
    if sender == "BROKEN":
        return ("{not json", "stop")
    flags = {f"is_ci_{p}_multiparty": " and " in _line(user, p.capitalize()) for p in pls.PARTIES}
    return (json.dumps(flags), "stop")


LINKS = {  # sender -> pass-2 answer
    "Elizabeth": {"ci_sender_parties_involved": [1], "ci_subject_parties_involved": [2],
                  "ci_recipient_parties_involved": [-1]},
    "Elizabeth and Jane": {"ci_sender_parties_involved": [1, 2], "ci_subject_parties_involved": [-2],
                           "ci_recipient_parties_involved": [-3]},
    "Elizabeth and her sister": {"ci_sender_parties_involved": [1, 1], "ci_subject_parties_involved": [2],
                                 "ci_recipient_parties_involved": [2]},
    # subject is single but gets two IDs: that party fails, the others stand.
    "Jane": {"ci_sender_parties_involved": [2], "ci_subject_parties_involved": [1, 2],
             "ci_recipient_parties_involved": [2]},
}


def _run_both(monkeypatch, tmp_path):
    seen_linking = []
    monkeypatch.setattr(pp, "run_vllm_inference", ScriptedEngine(_multiparty_reply))
    flags = pp.run_party_multiparty_stage(_flows(), _cfg())

    def linking(user, _m):
        seen_linking.append(user)
        return (json.dumps(LINKS[_line(user, "Sender")]), "stop")

    engine = ScriptedEngine(linking)
    monkeypatch.setattr(pp, "run_vllm_inference", engine)
    out = pp.run_party_linking_stage(flags, _cfg(), _book_dir(tmp_path), CHUNK_SIZE, OVERLAP)
    return flags, out.set_index("ci_flow_index"), seen_linking


def test_pass_one_flags_and_failures(monkeypatch):
    monkeypatch.setattr(pp, "run_vllm_inference", ScriptedEngine(_multiparty_reply))
    flags = pp.run_party_multiparty_stage(_flows(), _cfg()).set_index("ci_flow_index")
    assert bool(flags.loc[1, "is_ci_sender_multiparty"]) is True
    assert bool(flags.loc[0, "is_ci_sender_multiparty"]) is False
    # Three null party strings: not sent, flags false (d-0089.4).
    assert flags.loc[3, "is_ci_sender_multiparty"] == False  # noqa: E712
    assert pd.isna(flags.loc[3, "party_multiparty_error"])
    assert flags.loc[4, "party_multiparty_error"].startswith("JSONDecodeError")
    assert pd.isna(flags.loc[4, "is_ci_sender_multiparty"])
    # The extraction's model outputs are kept under a prefix, not overwritten.
    assert (flags["ci_extraction_generated_text"] == "extraction output").all()


def test_link_statuses(monkeypatch, tmp_path):
    _, out, _ = _run_both(monkeypatch, tmp_path)
    st = lambda i, p: out.loc[i, f"ci_{p}_link_status"]  # noqa: E731
    ids = lambda i, p: list(out.loc[i, f"ci_{p}_parties_involved"])  # noqa: E731
    assert (st(0, "sender"), st(0, "subject"), st(0, "recipient")) == ("linked", "linked", "no_candidate")
    assert (st(1, "sender"), st(1, "subject"), st(1, "recipient")) == ("linked", "group", "narrator_or_reader")
    assert st(2, "sender") == "booknlp_merged" and ids(2, "sender") == [1]  # d-0091.2
    assert all(st(3, p) == "null" and ids(3, p) == [] for p in pls.PARTIES)
    assert all(st(4, p) == "failed" for p in pls.PARTIES)
    assert out.loc[4, "party_linking_error"] == "pass 1 failed for this flow"
    # d-0091.2: only the party with the problem fails.
    assert st(5, "subject") == "failed" and st(5, "sender") == "linked" and st(5, "recipient") == "linked"
    assert "single" in out.loc[5, "party_linking_error"]


def test_candidates_are_the_chunks_characters(monkeypatch, tmp_path):
    _, out, seen = _run_both(monkeypatch, tmp_path)
    # Darcy (4) is only in chunk 1; the pronoun-only cluster (7) is never a candidate.
    assert list(out.loc[0, "party_candidate_ids"]) == [1, 2]
    assert "ID 1: names: \"elizabeth\", \"lizzy\"" in seen[0]
    assert "ID 4" not in seen[0] and "ID 7" not in seen[0]
    # Flows not sent: the all-null flow and the pass-1 failure.
    assert len(seen) == 4


def test_decoding_schema_limits_ids():
    flags = pls.MultipartyFlags(is_ci_sender_multiparty=True, is_ci_subject_multiparty=False,
                                is_ci_recipient_multiparty=False)
    schema = pls.parties_decoding_schema(flags, [2, 1], null_parties=["subject"],
                                         narrator_parties=["recipient"])
    props = schema["properties"]
    assert props["ci_sender_parties_involved"]["items"]["enum"] == [1, 2, -1, -2]
    assert props["ci_sender_parties_involved"]["minItems"] == 2
    assert props["ci_sender_parties_involved"]["maxItems"] == 2 + pls.EXTRA_MULTIPARTY_ENTRIES
    assert props["ci_subject_parties_involved"]["maxItems"] == 0
    assert props["ci_recipient_parties_involved"]["items"]["enum"] == [1, 2, -1, -2, -3]
    assert props["ci_recipient_parties_involved"]["minItems"] == 1 == props["ci_recipient_parties_involved"]["maxItems"]


def test_mismatched_booknlp_text_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(pp, "run_vllm_inference", ScriptedEngine(_multiparty_reply))
    flags = pp.run_party_multiparty_stage(_flows(), _cfg())
    root = _book_dir(tmp_path)
    (root / "texts" / "b1.txt").write_text(TEXT.replace("news", "NEWS"), encoding="utf-8")
    with pytest.raises(ValueError, match="replayed chunk differs"):
        pp.run_party_linking_stage(flags, _cfg(), root, CHUNK_SIZE, OVERLAP)


class TestChunkSpans:
    def test_spans_match_chunk_text_on_synthetic_text(self):
        para = " ".join(f"Sentence number {i} goes here." for i in range(60))
        long_word = "x" * 700
        text = "\n\n".join([para, "Short one.", long_word + ". " + para, "  \n\nEnd."])
        for size, overlap in [(500, 100), (300, 0), (6000, 1000)]:
            spans = pc.chunk_spans(text, size, overlap)
            assert [c for c, _, _ in spans] == chunk_text(text, size, overlap)

    @pytest.mark.data
    def test_spans_match_chunk_text_on_real_books(self):
        from dagspaces.common.gutenberg.chunking import clean_gutenberg_boilerplate

        texts = env_path("TEXT_FORWARD_TEST_GUTENBERG_TEXTS")
        books = sorted(glob.glob(str(texts / "*.txt")))[:20] if texts else []
        if not books:
            pytest.skip("TEXT_FORWARD_TEST_GUTENBERG_TEXTS is unset or holds no .txt files")
        for path in books:
            with open(path, encoding="utf-8", newline="") as f:
                text = clean_gutenberg_boilerplate(f.read())
            spans = pc.chunk_spans(text, 6000, 1000)
            assert [c for c, _, _ in spans] == chunk_text(text, 6000, 1000), path
