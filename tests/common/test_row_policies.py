"""Row-failure policies of run_vllm_inference (2026-12-20, ported from lfpw).

The same edge cases had three different hard-coded answers in three repos:
this one clamped max_tokens and fell back to regex and plain-text prompts,
image-forward dropped rows, lfpw failed them (d-0002, d-0003, d-0029, d-0030).
They are config settings now:

    runtime.on_context_overflow   clamp (default) | fail_row
    runtime.on_template_error     plain (default) | fail_row
    runtime.reasoning_fallback    regex (default) | raise
    model.reasoning_parser        auto (default)  | <name> | null

The defaults must keep the historical behavior (benchmarks depend on the
clamp). The strict values must mark the row and let the run continue.

Most tests here drive the real ``run_vllm_inference`` against a fake vLLM
engine, so the preprocessing loop, the reasoning split and the postprocess
merge all run; the GPU is the only thing faked.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from omegaconf import OmegaConf

vllm = pytest.importorskip("vllm")

from dagspaces.common import reasoning as R  # noqa: E402
from dagspaces.common import vllm_inference as vi  # noqa: E402

MODEL = "/zoo/Llama-3.1-8B-Instruct"  # no reasoning parser for this family
MAX_LEN = 100  # tokens; the fake tokenizer counts whitespace-separated words


# ── _split_reasoning: explicit parser and the raise policy ───────────────────


class TestSplitReasoningPolicy:
    def test_default_is_unchanged_regex_fallback(self):
        assert R._split_reasoning("<think>why</think> answer", MODEL, True, None) == (
            "why",
            "answer",
        )

    def test_raise_with_no_parser_and_clean_text_returns_content(self):
        out = R._split_reasoning("answer", MODEL, False, None, on_failure="raise")
        assert out == ("", "answer")

    def test_raise_with_no_parser_and_think_tags_raises(self):
        with pytest.raises(R.ReasoningParseError, match="think tags"):
            R._split_reasoning("<think>x</think> y", MODEL, True, None, on_failure="raise")

    def test_explicit_null_parser_overrides_detection(self):
        # Qwen would detect the qwen3 parser; an explicit null says "no reasoning".
        out = R._split_reasoning(
            "plain", "/zoo/Qwen3.5-9B", False, None, parser_name=None, on_failure="raise"
        )
        assert out == ("", "plain")

    def test_failing_parser_raises_under_raise(self):
        # qwen3 parser with tokenizer=None fails: the defect the server fix addresses.
        with pytest.raises(R.ReasoningParseError, match="qwen3"):
            R._split_reasoning(
                "<think>a</think>b", MODEL, True, None, parser_name="qwen3", on_failure="raise"
            )

    def test_failing_parser_falls_back_under_regex(self):
        out = R._split_reasoning("<think>a</think>b", MODEL, True, None, parser_name="qwen3")
        assert out == ("a", "b")

    def test_unknown_policy_is_rejected(self):
        with pytest.raises(ValueError):
            R._split_reasoning("x", MODEL, True, None, on_failure="ignore")


# ── _row_policies: config resolution ────────────────────────────────────────


class TestRowPolicies:
    def test_defaults(self):
        p = vi._row_policies(OmegaConf.create({"model": {}, "runtime": {}}))
        assert p["on_context_overflow"] == "clamp"
        assert p["on_template_error"] == "plain"
        assert p["reasoning_fallback"] == "regex"
        assert p["reasoning_parser"] is R.AUTO_PARSER

    def test_strict_values(self):
        p = vi._row_policies(OmegaConf.create({
            "model": {"reasoning_parser": "qwen3"},
            "runtime": {
                "on_context_overflow": "fail_row",
                "on_template_error": "fail_row",
                "reasoning_fallback": "raise",
            },
        }))
        assert (p["on_context_overflow"], p["on_template_error"], p["reasoning_fallback"]) == (
            "fail_row", "fail_row", "raise",
        )
        assert p["reasoning_parser"] == "qwen3"

    def test_null_parser_and_auto(self):
        assert vi._row_policies(
            OmegaConf.create({"model": {"reasoning_parser": None}})
        )["reasoning_parser"] is None
        assert vi._row_policies(
            OmegaConf.create({"model": {"reasoning_parser": "auto"}})
        )["reasoning_parser"] is R.AUTO_PARSER

    def test_bad_value_is_rejected(self):
        with pytest.raises(ValueError, match="on_context_overflow"):
            vi._row_policies(OmegaConf.create({"runtime": {"on_context_overflow": "drop"}}))


# ── run_vllm_inference against a fake engine ────────────────────────────────


class _FakeTokenizer:
    model_max_length = MAX_LEN

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        text = " ".join(m["content"] for m in messages)
        if "BAD_TEMPLATE" in text:
            raise ValueError("template exploded")
        return text

    def encode(self, text, add_special_tokens=False):
        return text.split()


class _FakeLLM:
    """Echo engine: the completion is the text after 'REPLY:' in the prompt."""

    seen_max_tokens: list[int] = []

    def __init__(self, **kwargs):
        self.llm_engine = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=MAX_LEN)
        )

    def get_tokenizer(self):
        return _FakeTokenizer()

    def generate(self, prompts, sampling_params, lora_request=None):
        sps = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(prompts)
        outs = []
        for prompt, sp in zip(prompts, sps):
            type(self).seen_max_tokens.append(sp.max_tokens)
            text = prompt.split("REPLY:", 1)[1].strip() if "REPLY:" in prompt else "ok"
            finish = "length" if "CUT" in prompt else "stop"
            outs.append(SimpleNamespace(
                prompt_token_ids=prompt.split(),
                outputs=[SimpleNamespace(text=text, token_ids=text.split(), finish_reason=finish)],
            ))
        return outs


@pytest.fixture
def fake_engine(monkeypatch):
    _FakeLLM.seen_max_tokens = []
    monkeypatch.setattr(vllm, "LLM", _FakeLLM)
    monkeypatch.setattr(vi, "_build_engine_kwargs", lambda cfg: {"model": MODEL})
    monkeypatch.setattr(vi, "_resolve_streaming_dir", lambda cfg, stage: None)
    monkeypatch.setattr(vi, "_shutdown_llm", lambda llm, stage_name="vllm": None)
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    return _FakeLLM


def _cfg(**runtime):
    return OmegaConf.create({
        "model": {"model_source": MODEL, "chat_template_kwargs": {"enable_thinking": False}},
        "runtime": dict(runtime),
    })


def _run(texts: list[str], cfg, max_tokens: int = 20) -> pd.DataFrame:
    df = pd.DataFrame({"text": texts})

    def pre(row: dict[str, Any]) -> dict[str, Any]:
        row = dict(row)
        row["messages"] = [{"role": "user", "content": row["text"]}]
        row["sampling_params"] = {"max_tokens": max_tokens, "temperature": 0.0}
        return row

    def post(row: dict[str, Any]) -> dict[str, Any]:
        return row

    return vi.run_vllm_inference(df, cfg, pre, post, stage_name="t")


LONG = " ".join(["w"] * 80) + " REPLY: fine"  # 82 tokens: room 18 (>= 16 min), < 20 asked


class TestContextOverflow:
    def test_clamp_is_the_default(self, fake_engine):
        out = _run([LONG], _cfg())
        assert "__preprocess_error__" not in out.columns or out["__preprocess_error__"].isna().all()
        assert out.loc[0, "generated_text"] == "fine"
        assert fake_engine.seen_max_tokens == [MAX_LEN - 82]

    def test_fail_row_marks_and_skips(self, fake_engine):
        out = _run([LONG, "short REPLY: yes"], _cfg(on_context_overflow="fail_row"))
        assert "exceeds context" in out.loc[0, "__preprocess_error__"]
        assert out.loc[0, "generated_text"] == ""
        assert out.loc[1, "generated_text"] == "yes"
        assert fake_engine.seen_max_tokens == [20]  # only the short row ran, unclamped


class TestTemplateError:
    def test_plain_fallback_is_the_default(self, fake_engine):
        out = _run(["BAD_TEMPLATE REPLY: still"], _cfg())
        # The plain fallback sends "role: content ... Assistant:"; the row runs.
        assert out.loc[0, "generated_text"].startswith("still")
        assert "Assistant:" in out.loc[0, "generated_text"]

    def test_fail_row_marks_and_skips(self, fake_engine):
        out = _run(["BAD_TEMPLATE REPLY: x", "fine REPLY: y"], _cfg(on_template_error="fail_row"))
        assert "chat template failed" in out.loc[0, "__preprocess_error__"]
        assert out.loc[1, "generated_text"] == "y"
        assert len(fake_engine.seen_max_tokens) == 1


class TestReasoningFallbackInRun:
    def test_regex_default_strips(self, fake_engine):
        out = _run(["REPLY: <think>t</think> ans"], _cfg())
        assert out.loc[0, "generated_text"] == "ans"

    def test_raise_marks_the_row_and_keeps_raw_text(self, fake_engine):
        out = _run(["REPLY: <think>t</think> ans", "REPLY: clean"], _cfg(reasoning_fallback="raise"))
        assert "think tags" in out.loc[0, "__reasoning_error__"]
        assert out.loc[0, "generated_raw_text"] == "<think>t</think> ans"
        assert out.loc[0, "generated_text"] == ""
        assert out.loc[1, "generated_text"] == "clean"
        assert pd.isna(out.loc[1, "__reasoning_error__"])


class TestFinishReason:
    def test_single_process_sets_finish_reason(self, fake_engine):
        out = _run(["CUT REPLY: partial", "REPLY: done"], _cfg())
        assert list(out["finish_reason"]) == ["length", "stop"]


def test_dp_path_copies_finish_reason():
    """The data-parallel merge must copy finish_reason (length reruns read it)."""
    import inspect

    src = inspect.getsource(vi.run_vllm_inference)
    dp_block = src.split("if dp_size > 1:", 2)[2].split("else:\n            # Single-process path")[0]
    assert 'row["finish_reason"] = out["finish_reason"]' in dp_block
