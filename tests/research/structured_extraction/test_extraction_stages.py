"""The four extraction stages adopted from lfpw (2026-12-20), run end to end.

Each stage runs for real, with ``run_vllm_inference`` replaced by a scripted
engine that answers each prompt from a table. lfpw had no pytest suite; these
tests pin the behaviors its decision ledger made load-bearing:

* strict JSON, no repair (d-0001): a reply ``json_repair`` would fix still fails;
* failed rows are kept and marked, never dropped or guessed (d-0020);
* rows cut at max_tokens get one rerun at a larger cap (d-0058, d-0067, d-0072);
* the snippet-in-chunk check (d-0038): a flow or norm whose quote is not in its
  chunk is skipped, and a chunk with nothing left is kept once as a failure;
* chunks with no exchange/content are carried once with null columns (d-0048, d-0068);
* one norm_extraction call per reasoning entry, exploded to one row per norm,
  an empty list kept once as a failure (d-0079, d-0081);
* character names are flagged in extracted norms (name_detection, d-0075);
* prompt guards: a prompt that asks for a field the grammar cannot produce, or
  still states a removed cap, refuses to run.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest
from omegaconf import OmegaConf

from tests.research.structured_extraction._engine import ScriptedEngine
from research.dagspaces.structured_extraction.stages import (
    ci_extraction as ci_ext_mod,
    ci_reasoning as ci_rsn_mod,
    norm_extraction as norm_ext_mod,
    norm_reasoning as norm_rsn_mod,
)

CHUNK = (
    "Elizabeth whispered to Jane that Mr. Darcy had proposed. "
    "Jane promised to tell no one, not even their mother."
)
QUOTE = "Elizabeth whispered to Jane that Mr. Darcy had proposed."


def _cfg(prompt_key: str, template: str, system: str = "SYSTEM", **extra) -> Any:
    return OmegaConf.create({
        prompt_key: {"name": f"test_{prompt_key}", "system_prompt": system,
                     "prompt_template": template},
        "sampling_params": {"max_tokens": 100, "temperature": 0.0},
        "model": {},
        "runtime": {},
        **extra,
    })


def _chunks(*texts: str) -> pd.DataFrame:
    return pd.DataFrame({
        "gutenberg_id": ["1342"] * len(texts),
        "chunk_id": list(range(len(texts))),
        "article_text": list(texts),
    })


def _ci_entry(snippet: str, novel: bool = False) -> dict:
    return {"original_text_snippet": snippet, "reasoning": "r", "context_identified": "family",
            "flow_direction": "Elizabeth -> Jane", "potential_appropriateness": "appropriate",
            "novel_flow": novel}


def _ci_reasoning_json(flows: list[dict]) -> str:
    return json.dumps({"reasoning": "overall", "flows": flows,
                       "has_information_exchange": bool(flows)})


def _ci_flow_json(novel: bool = True) -> str:
    return json.dumps({"flow": {
        "flow": {"subject": "Elizabeth", "sender": "Elizabeth", "recipient": "Jane",
                 "information_type": "a proposal", "transmission_principle": "in confidence"},
        "context": "family", "appropriateness": "appropriate",
        "norms_invoked": ["Sisters may confide in each other"], "norm_source": "implicit",
        "novel_flow": novel, "confidence_qual": "certain", "confidence_quant": 8,
    }})


def _norm_entry(snippet: str) -> dict:
    return {"original_text_snippet": snippet, "reasoning": "trace for " + snippet[:20],
            "preliminary_normative_force": "obligatory", "governs_information_flow": True}


def _norm_reasoning_json(norms: list[dict]) -> str:
    return json.dumps({"reasoning": "overall", "norms": norms,
                       "has_prescriptive_content": bool(norms)})


def _norm(subject: str, articulation: str) -> dict:
    return {"norm": {"prescriptive_element": "must", "norm_subject": subject,
                     "norm_act": "keep a sister's confidence", "act_polarity": "performing",
                     "condition_of_application": "when told a secret"},
            "context": "family", "normative_force": "obligatory",
            "norm_articulation": articulation, "governs_information_flow": True,
            "information_flow_note": "a sister to no one", "confidence_qual": "certain"}


# ---------------------------------------------------------------- ci_reasoning


class TestCIReasoning:
    TEMPLATE = "TEXT: {{article_text}}"

    def _run(self, monkeypatch, reply, df=None, **cfg_extra):
        engine = ScriptedEngine(reply)
        monkeypatch.setattr(ci_rsn_mod, "run_vllm_inference", engine)
        cfg = _cfg("prompt_ci_reasoning", self.TEMPLATE, **cfg_extra)
        out = ci_rsn_mod.run_ci_reasoning_stage(df if df is not None else _chunks(CHUNK), cfg)
        return out, engine

    def test_parses_and_checks_snippets(self, monkeypatch):
        reply = _ci_reasoning_json([_ci_entry(QUOTE), _ci_entry("A sentence not in the chunk.")])
        out, _ = self._run(monkeypatch, lambda u, m: (reply, "stop"))
        row = out.iloc[0]
        assert row["ci_reasoning_error"] is None or pd.isna(row["ci_reasoning_error"])
        assert row["ci_flow_count"] == 2
        assert list(row["ci_snippet_in_chunk"]) == [True, False]
        assert row["ci_snippet_in_chunk_count"] == 1
        assert row["prompt_name"] == "test_prompt_ci_reasoning"

    def test_no_json_repair(self, monkeypatch):
        # A trailing comma json_repair would fix (d-0001: it is a failure).
        bad = _ci_reasoning_json([_ci_entry(QUOTE)])[:-1] + ",}"
        out, _ = self._run(monkeypatch, lambda u, m: (bad, "stop"))
        assert len(out) == 1
        assert out.iloc[0]["ci_reasoning_error"].startswith("JSONDecodeError")
        assert pd.isna(out.iloc[0]["has_information_exchange"])

    def test_upstream_reasoning_error_marks_row(self, monkeypatch):
        out, _ = self._run(monkeypatch, lambda u, m: {"__reasoning_error__": "no </think>"})
        assert out.iloc[0]["ci_reasoning_error"] == "upstream: no </think>"

    def test_length_rerun(self, monkeypatch):
        good = _ci_reasoning_json([_ci_entry(QUOTE)])
        df = _chunks(CHUNK, "LONG " + CHUNK)

        def reply(user, max_tokens):
            if "LONG" in user and max_tokens < 400:
                return good[:40], "length"
            return good, "stop"

        out, engine = self._run(monkeypatch, reply, df=df, length_rerun={"max_tokens": 400})
        assert ("ci_reasoning_length_rerun", 400) in engine.calls
        assert sum(1 for s, _ in engine.calls if s == "ci_reasoning_length_rerun") == 1
        assert out["ci_reasoning_error"].isna().all()
        long_row = out[out["chunk_id"] == 1].iloc[0]
        assert long_row["ci_reasoning_max_tokens"] == 400
        assert long_row["ci_reasoning_first_error"].startswith("JSONDecodeError")
        assert out[out["chunk_id"] == 0].iloc[0]["ci_reasoning_max_tokens"] == 100

    def test_no_rerun_without_config(self, monkeypatch):
        good = _ci_reasoning_json([_ci_entry(QUOTE)])
        out, engine = self._run(monkeypatch, lambda u, m: (good[:40], "length"))
        assert {s for s, _ in engine.calls} == {"ci_reasoning"}
        assert out.iloc[0]["ci_reasoning_error"].startswith("JSONDecodeError")

    def test_prompt_naming_is_new_flow_refuses(self, monkeypatch):
        engine = ScriptedEngine(lambda u, m: ("{}", "stop"))
        monkeypatch.setattr(ci_rsn_mod, "run_vllm_inference", engine)
        cfg = _cfg("prompt_ci_reasoning", self.TEMPLATE, system="set is_new_flow to true")
        with pytest.raises(RuntimeError, match="novel_flow"):
            ci_rsn_mod.run_ci_reasoning_stage(_chunks(CHUNK), cfg)
        assert engine.calls == []


# --------------------------------------------------------------- ci_extraction


def _ci_reasoning_table(monkeypatch, replies: dict[int, Any]) -> pd.DataFrame:
    """Real ci_reasoning output for chunks 0..n-1, chunk i answered by replies[i]."""
    texts = [f"[{i}] {CHUNK}" for i in replies]

    def reply(user, _max_tokens):
        i = int(user.split("[", 1)[1].split("]", 1)[0])
        return replies[i]

    monkeypatch.setattr(ci_rsn_mod, "run_vllm_inference", ScriptedEngine(reply))
    cfg = _cfg("prompt_ci_reasoning", "TEXT: {{article_text}}")
    return ci_rsn_mod.run_ci_reasoning_stage(_chunks(*texts), cfg)


class TestCIExtraction:
    TEMPLATE = "Source Text:\n{{article_text}}\n\nReasoning Trace:\n{{reasoning_trace}}"

    def test_flows_carried_flagged_and_failed(self, monkeypatch):
        reasoning = _ci_reasoning_table(monkeypatch, {
            0: (_ci_reasoning_json([_ci_entry(QUOTE, novel=True),
                                    _ci_entry("Not in the chunk at all.")]), "stop"),
            1: (_ci_reasoning_json([]), "stop"),                             # no exchange
            2: (_ci_reasoning_json([_ci_entry("Missing quote.")]), "stop"),  # all snippets fail
            3: ("not json", "stop"),                                         # reasoning failed
        })
        engine = ScriptedEngine(lambda u, m: (_ci_flow_json(novel=True), "stop"))
        monkeypatch.setattr(ci_ext_mod, "run_vllm_inference", engine)
        out = ci_ext_mod.run_ci_extraction_stage(
            reasoning, _cfg("prompt_ci_extraction", self.TEMPLATE))

        # Chunk 3's reasoning failed: dropped (d-0048). One call: chunk 0's in-chunk flow.
        assert set(out["chunk_id"]) == {0, 1, 2}
        assert len(engine.calls) == 1
        flows = out[out["ci_flow_index"].notna()]
        assert len(flows) == 1 and flows.iloc[0]["chunk_id"] == 0
        assert flows.iloc[0]["ci_flow_index"] == 0
        assert bool(flows.iloc[0]["ci_novel_flow"]) is True
        assert list(flows.iloc[0]["ci_norms_invoked"]) == ["Sisters may confide in each other"]
        assert pd.isna(flows.iloc[0]["ci_extraction_error"])

        carried = out[out["chunk_id"] == 1].iloc[0]
        assert pd.isna(carried["ci_flow_index"]) and pd.isna(carried["ci_extraction_error"])
        flagged = out[out["chunk_id"] == 2].iloc[0]
        assert pd.isna(flagged["ci_flow_index"])
        assert "snippet check" in flagged["ci_extraction_error"]

    def test_unparseable_flow_is_marked(self, monkeypatch):
        reasoning = _ci_reasoning_table(
            monkeypatch, {0: (_ci_reasoning_json([_ci_entry(QUOTE)]), "stop")})
        monkeypatch.setattr(ci_ext_mod, "run_vllm_inference",
                            ScriptedEngine(lambda u, m: ('{"flow": {}}', "stop")))
        out = ci_ext_mod.run_ci_extraction_stage(
            reasoning, _cfg("prompt_ci_extraction", self.TEMPLATE))
        assert len(out) == 1
        assert out.iloc[0]["ci_extraction_error"].startswith("ValidationError")

    def test_prompt_naming_is_new_flow_refuses(self, monkeypatch):
        reasoning = _ci_reasoning_table(
            monkeypatch, {0: (_ci_reasoning_json([_ci_entry(QUOTE)]), "stop")})
        monkeypatch.setattr(ci_ext_mod, "run_vllm_inference",
                            ScriptedEngine(lambda u, m: (_ci_flow_json(), "stop")))
        cfg = _cfg("prompt_ci_extraction", self.TEMPLATE, system="- **Is New Flow**: is_new_flow")
        with pytest.raises(RuntimeError, match="is_new_flow"):
            ci_ext_mod.run_ci_extraction_stage(reasoning, cfg)


# -------------------------------------------------------------- norm_reasoning


class TestNormReasoning:
    TEMPLATE = "Text from fiction:\n{{article_text}}"

    def test_one_row_per_chunk_with_snippet_check(self, monkeypatch):
        reply = _norm_reasoning_json([_norm_entry(QUOTE), _norm_entry("Not here.")])
        monkeypatch.setattr(norm_rsn_mod, "run_vllm_inference",
                            ScriptedEngine(lambda u, m: (reply, "stop")))
        out = norm_rsn_mod.run_norm_reasoning_stage(
            _chunks(CHUNK), _cfg("prompt_norm_reasoning", self.TEMPLATE))
        assert len(out) == 1
        row = out.iloc[0]
        assert row["norm_count"] == 2
        assert list(row["norm_snippet_in_chunk"]) == [True, False]
        assert row["norm_snippet_in_chunk_count"] == 1

    def test_length_rerun(self, monkeypatch):
        good = _norm_reasoning_json([_norm_entry(QUOTE)])
        engine = ScriptedEngine(lambda u, m: (good, "stop") if m >= 400 else (good[:30], "length"))
        monkeypatch.setattr(norm_rsn_mod, "run_vllm_inference", engine)
        out = norm_rsn_mod.run_norm_reasoning_stage(
            _chunks(CHUNK), _cfg("prompt_norm_reasoning", self.TEMPLATE,
                                 length_rerun={"max_tokens": 400}))
        row = out.iloc[0]
        assert pd.isna(row["norm_reasoning_error"])
        assert row["norm_reasoning_max_tokens"] == 400
        assert row["norm_reasoning_first_error"].startswith("JSONDecodeError")

    def test_prompt_with_ten_norm_cap_refuses(self, monkeypatch):
        monkeypatch.setattr(norm_rsn_mod, "run_vllm_inference",
                            ScriptedEngine(lambda u, m: ("{}", "stop")))
        cfg = _cfg("prompt_norm_reasoning", self.TEMPLATE,
                   system="(the output schema caps the array at 10)")
        with pytest.raises(RuntimeError, match="no limit"):
            norm_rsn_mod.run_norm_reasoning_stage(_chunks(CHUNK), cfg)


# ------------------------------------------------------------- norm_extraction


def _norm_reasoning_table(monkeypatch, replies: dict[int, Any]) -> pd.DataFrame:
    texts = [f"[{i}] {CHUNK}" for i in replies]

    def reply(user, _max_tokens):
        i = int(user.split("[", 1)[1].split("]", 1)[0])
        return replies[i]

    monkeypatch.setattr(norm_rsn_mod, "run_vllm_inference", ScriptedEngine(reply))
    return norm_rsn_mod.run_norm_reasoning_stage(
        _chunks(*texts), _cfg("prompt_norm_reasoning", "TEXT: {{article_text}}"))


class TestNormExtraction:
    TEMPLATE = ("Source Text:\n{{article_text}}\n\nReasoning Trace:\n{{reasoning_trace}}\n"
                "Tag act_polarity.")

    def _run(self, monkeypatch, reasoning, reply, system="SYSTEM"):
        engine = ScriptedEngine(reply)
        monkeypatch.setattr(norm_ext_mod, "run_vllm_inference", engine)
        out = norm_ext_mod.run_norm_extraction_stage(
            reasoning, _cfg("prompt_norm_extraction", self.TEMPLATE, system=system))
        return out, engine

    def test_explode_carry_flag_and_name_flags(self, monkeypatch):
        reasoning = _norm_reasoning_table(monkeypatch, {
            0: (_norm_reasoning_json([_norm_entry(QUOTE), _norm_entry("Not in chunk.")]), "stop"),
            1: (_norm_reasoning_json([]), "stop"),                         # no content: carried
            2: (_norm_reasoning_json([_norm_entry("Absent quote.")]), "stop"),  # all fail: flagged
        })
        two_norms = json.dumps({"norms": [
            _norm("a sister", "A sister must keep a sister's confidence."),
            _norm("Jane Bennet", "Jane Bennet must keep Elizabeth's secret."),
        ]})
        out, engine = self._run(monkeypatch, reasoning, lambda u, m: (two_norms, "stop"))

        # d-0065: the snippet only is sent, never the chunk; one call per kept entry.
        assert len(engine.calls) == 1
        norms = out[out["extracted_norm_index"].notna()]
        assert list(norms["extracted_norm_index"]) == [0, 1]
        assert set(norms["norm_index"]) == {0}
        assert list(norms["raz_act_polarity"]) == ["performing", "performing"]
        # Name detection: a role passes, a character's name is flagged.
        clean, named = norms.iloc[0], norms.iloc[1]
        assert bool(clean["norm_quality_passed"]) is True and list(clean["norm_quality_flags"]) == []
        assert bool(named["norm_quality_passed"]) is False
        assert any(f.startswith("person_entity_in_subject:Jane") for f in named["norm_quality_flags"])

        carried = out[out["chunk_id"] == 1].iloc[0]
        assert pd.isna(carried["extracted_norm_index"]) and pd.isna(carried["norm_extraction_error"])
        flagged = out[out["chunk_id"] == 2].iloc[0]
        assert "snippet check" in flagged["norm_extraction_error"]

    def test_titled_name_flagged_without_ner_layer_hit(self, monkeypatch):
        reasoning = _norm_reasoning_table(
            monkeypatch, {0: (_norm_reasoning_json([_norm_entry(QUOTE)]), "stop")})
        reply = json.dumps({"norms": [_norm("a gentleman", "Mr. Darcy ought to hide his feelings.")]})
        out, _ = self._run(monkeypatch, reasoning, lambda u, m: (reply, "stop"))
        row = out[out["extracted_norm_index"].notna()].iloc[0]
        assert "titled_name_in_articulation" in list(row["norm_quality_flags"])

    def test_empty_norms_list_is_a_failure(self, monkeypatch):
        reasoning = _norm_reasoning_table(
            monkeypatch, {0: (_norm_reasoning_json([_norm_entry(QUOTE)]), "stop")})
        out, _ = self._run(monkeypatch, reasoning, lambda u, m: ('{"norms": []}', "stop"))
        assert len(out) == 1
        assert "empty norms list" in out.iloc[0]["norm_extraction_error"]

    def test_length_rerun_at_twice_the_cap(self, monkeypatch):
        reasoning = _norm_reasoning_table(
            monkeypatch, {0: (_norm_reasoning_json([_norm_entry(QUOTE)]), "stop")})
        good = json.dumps({"norms": [_norm("a sister", "A sister must keep confidences.")]})
        out, engine = self._run(
            monkeypatch, reasoning,
            lambda u, m: (good, "stop") if m >= 200 else (good[:20], "length"))
        assert ("norm_extraction_length_rerun", 200) in engine.calls
        row = out.iloc[0]
        assert pd.isna(row["norm_extraction_error"])
        assert row["norm_extraction_max_tokens"] == 200
        assert row["norm_extraction_first_error"].startswith("JSONDecodeError")

    @pytest.mark.parametrize("system,match", [
        ("give a confidence_quant from 0 to 10", "confidence_quant"),
        ("state the norm_source", "norm_source"),
        ("Unconditional: use null in this case", "never null"),
    ])
    def test_prompt_conflicts_refuse(self, monkeypatch, system, match):
        reasoning = _norm_reasoning_table(
            monkeypatch, {0: (_norm_reasoning_json([_norm_entry(QUOTE)]), "stop")})
        with pytest.raises(RuntimeError, match=match):
            self._run(monkeypatch, reasoning, lambda u, m: ("{}", "stop"), system=system)

    def test_prompt_without_act_polarity_refuses(self, monkeypatch):
        reasoning = _norm_reasoning_table(
            monkeypatch, {0: (_norm_reasoning_json([_norm_entry(QUOTE)]), "stop")})
        monkeypatch.setattr(norm_ext_mod, "run_vllm_inference",
                            ScriptedEngine(lambda u, m: ("{}", "stop")))
        cfg = _cfg("prompt_norm_extraction", "Source: {{article_text}} {{reasoning_trace}}")
        with pytest.raises(RuntimeError, match="act_polarity"):
            norm_ext_mod.run_norm_extraction_stage(reasoning, cfg)


# ---------------------------------------------------------------- real prompts


@pytest.mark.parametrize("stage_mod,key,variant", [
    (ci_rsn_mod, "prompt_ci_reasoning", "ci_reasoning_fiction"),
    (ci_rsn_mod, "prompt_ci_reasoning", "ci_reasoning_prescriptive"),
    (norm_rsn_mod, "prompt_norm_reasoning", "norm_reasoning_fiction"),
    (norm_rsn_mod, "prompt_norm_reasoning", "norm_reasoning_prescriptive"),
])
def test_shipped_reasoning_prompts_pass_the_guards(monkeypatch, stage_mod, key, variant):
    """Every shipped reasoning prompt passes its stage's guards (none names a
    removed field or cap) and fills the chunk slot."""
    import yaml
    from pathlib import Path

    import research.dagspaces.structured_extraction as se

    prompt = yaml.safe_load((Path(se.__file__).parent / "conf" / "prompt" / f"{variant}.yaml").read_text())
    seen: list[str] = []

    def reply(user, _m):
        seen.append(user)
        return ("not json", "stop")

    monkeypatch.setattr(stage_mod, "run_vllm_inference", ScriptedEngine(reply))
    cfg = OmegaConf.create({key: prompt, "sampling_params": {"max_tokens": 10},
                            "model": {}, "runtime": {}})
    run = getattr(stage_mod, "run_ci_reasoning_stage", None) or stage_mod.run_norm_reasoning_stage
    run(_chunks(CHUNK), cfg)
    assert CHUNK in seen[0] and "{{" not in seen[0]


@pytest.mark.parametrize("stage_mod,key,variant", [
    (ci_ext_mod, "prompt_ci_extraction", "ci_extraction_fiction"),
    (ci_ext_mod, "prompt_ci_extraction", "ci_extraction_prescriptive"),
    (norm_ext_mod, "prompt_norm_extraction", "norm_extraction_fiction"),
    (norm_ext_mod, "prompt_norm_extraction", "norm_extraction_prescriptive"),
])
def test_shipped_extraction_prompts_pass_the_guards(monkeypatch, stage_mod, key, variant):
    import yaml
    from pathlib import Path

    import research.dagspaces.structured_extraction as se

    prompt = yaml.safe_load((Path(se.__file__).parent / "conf" / "prompt" / f"{variant}.yaml").read_text())
    if stage_mod is ci_ext_mod:
        reasoning = _ci_reasoning_table(
            monkeypatch, {0: (_ci_reasoning_json([_ci_entry(QUOTE)]), "stop")})
    else:
        reasoning = _norm_reasoning_table(
            monkeypatch, {0: (_norm_reasoning_json([_norm_entry(QUOTE)]), "stop")})
    seen: list[str] = []

    def reply(user, _m):
        seen.append(user)
        return ("not json", "stop")

    monkeypatch.setattr(stage_mod, "run_vllm_inference", ScriptedEngine(reply))
    cfg = OmegaConf.create({key: prompt, "sampling_params": {"max_tokens": 10},
                            "model": {}, "runtime": {}})
    run = getattr(stage_mod, "run_ci_extraction_stage", None) or stage_mod.run_norm_extraction_stage
    run(reasoning, cfg)
    assert len(seen) == 1 and "{{" not in seen[0]


# The reasoning table reaches the extraction stage through the framework's
# writer, which stores list columns as JSON text. The first g3 smoke run
# (2026-12-21) stopped at "3 norms but 18 norm_snippet_in_chunk entries":
# list() of the string '[true, true, true]'.
def _through_the_writer(df: pd.DataFrame, tmp_path) -> pd.DataFrame:
    from dagspaces.common.orchestrator import save_stage_outputs

    path = tmp_path / "reasoning.parquet"
    save_stage_outputs(df, {"dataset": str(path)})
    return pd.read_parquet(path)


def test_norm_extraction_reads_the_written_reasoning_table(monkeypatch, tmp_path):
    reasoning = _norm_reasoning_table(monkeypatch, {
        0: (_norm_reasoning_json([_norm_entry(QUOTE), _norm_entry("Not in chunk.")]), "stop"),
    })
    written = _through_the_writer(reasoning, tmp_path)
    assert isinstance(written.iloc[0]["norm_snippet_in_chunk"], str)  # what the stage receives
    one_norm = json.dumps({"norms": [_norm("a sister", "A sister must keep a sister's confidence.")]})
    engine = ScriptedEngine(lambda u, m: (one_norm, "stop"))
    monkeypatch.setattr(norm_ext_mod, "run_vllm_inference", engine)
    out = norm_ext_mod.run_norm_extraction_stage(
        written, _cfg("prompt_norm_extraction", TestNormExtraction.TEMPLATE))
    assert len(engine.calls) == 1
    assert list(out["norm_index"].dropna()) == [0]


def test_ci_extraction_reads_the_written_reasoning_table(monkeypatch, tmp_path):
    reasoning = _ci_reasoning_table(monkeypatch, {
        0: (_ci_reasoning_json([_ci_entry(QUOTE, novel=True), _ci_entry("Not in the chunk at all.")]), "stop"),
    })
    written = _through_the_writer(reasoning, tmp_path)
    assert isinstance(written.iloc[0]["ci_snippet_in_chunk"], str)
    engine = ScriptedEngine(lambda u, m: (_ci_flow_json(novel=True), "stop"))
    monkeypatch.setattr(ci_ext_mod, "run_vllm_inference", engine)
    out = ci_ext_mod.run_ci_extraction_stage(written, _cfg("prompt_ci_extraction", TestCIExtraction.TEMPLATE))
    assert len(engine.calls) == 1
    assert list(out["ci_flow_index"].dropna()) == [0]
