"""Two vllm_inference fixes ported from lfpw (2026-12-20).

1. The VLM LoRA key remap writes a fresh temporary directory per call. It used
   to write ``<lora_path>/_vlm_remapped/`` and reuse it if present, so an
   adapter retrained in place was served with its stale remap, and concurrent
   callers (GRPO ranks) wrote the same files.
2. Server mode's client-side reasoning split gets a real tokenizer. It used to
   pass ``tokenizer=None``; vLLM's reasoning parsers need the vocabulary, so
   every such row silently went to the regex fallback. The tokenizer goes
   through vLLM's ``get_cached_tokenizer`` because a parser is built per row
   and ``get_vocab()`` on a plain HF tokenizer copies the vocabulary each time.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
from safetensors import safe_open  # noqa: E402

from dagspaces.common import vllm_inference as vi  # noqa: E402

BASE_KEY = "model.language_model.layers.0.self_attn.q_proj.weight"
ADAPTER_KEY = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
REMAPPED_KEY = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"


def _make_base(tmp_path: Path) -> Path:
    base = tmp_path / "base"
    base.mkdir()
    safetensors_torch.save_file({BASE_KEY: torch.zeros(2, 2)}, str(base / "model.safetensors"))
    return base


def _make_adapter(tmp_path: Path, value: float) -> Path:
    adapter = tmp_path / "adapter"
    adapter.mkdir(exist_ok=True)
    safetensors_torch.save_file(
        {ADAPTER_KEY: torch.full((2, 2), value)}, str(adapter / "adapter_model.safetensors")
    )
    (adapter / "adapter_config.json").write_text("{}")
    return adapter


def _read(path: str) -> dict:
    with safe_open(os.path.join(path, "adapter_model.safetensors"), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


class TestVlmRemapFreshDir:
    def test_remap_goes_outside_the_adapter_dir(self, tmp_path):
        base, adapter = _make_base(tmp_path), _make_adapter(tmp_path, 1.0)
        before = sorted(os.listdir(adapter))

        out = vi._remap_lora_keys_for_vlm(str(adapter), str(base), "test")

        assert out != str(adapter)
        assert not Path(out).resolve().is_relative_to(adapter.resolve())
        assert sorted(os.listdir(adapter)) == before, "the adapter dir must not be written"
        assert list(_read(out)) == [REMAPPED_KEY]
        assert (Path(out) / "adapter_config.json").exists()

    def test_retrained_adapter_is_not_served_a_stale_remap(self, tmp_path):
        base = _make_base(tmp_path)
        adapter = _make_adapter(tmp_path, 1.0)
        first = vi._remap_lora_keys_for_vlm(str(adapter), str(base), "test")

        _make_adapter(tmp_path, 2.0)  # retrain in place
        second = vi._remap_lora_keys_for_vlm(str(adapter), str(base), "test")

        assert first != second
        assert float(_read(second)[REMAPPED_KEY][0, 0]) == 2.0

    def test_no_remap_when_base_has_no_language_model_prefix(self, tmp_path):
        base = tmp_path / "base"
        base.mkdir()
        safetensors_torch.save_file(
            {"model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2)},
            str(base / "model.safetensors"),
        )
        adapter = _make_adapter(tmp_path, 1.0)
        assert vi._remap_lora_keys_for_vlm(str(adapter), str(base), "test") == str(adapter)


class TestServerSplitTokenizer:
    def test_no_tokenizer_for_a_family_without_a_parser(self):
        assert vi._load_split_tokenizer("/zoo/Llama-3.1-8B-Instruct", "test") is None

    def test_no_tokenizer_for_harmony(self):
        assert vi._load_split_tokenizer("/zoo/gpt-oss-20b", "test") is None

    def test_no_tokenizer_for_empty_source(self):
        assert vi._load_split_tokenizer("", "test") is None

    def test_reasoning_family_gets_a_cached_tokenizer(self, monkeypatch):
        import transformers
        import vllm.tokenizers.hf as hf

        sentinel = object()
        monkeypatch.setattr(
            transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: sentinel)
        )
        monkeypatch.setattr(hf, "get_cached_tokenizer", lambda tok: ("cached", tok))

        assert vi._load_split_tokenizer("/zoo/Qwen3.5-9B", "test") == ("cached", sentinel)

    def test_load_failure_warns_and_returns_none(self, monkeypatch, capsys):
        import transformers

        def boom(*a, **k):
            raise OSError("no such model")

        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(boom))

        assert vi._load_split_tokenizer("/zoo/Qwen3.5-9B", "test") is None
        assert "regex fallback" in capsys.readouterr().out

    def test_server_path_passes_the_loaded_tokenizer(self):
        """The client-side split in _run_server_inference must not pass None."""
        import inspect

        src = inspect.getsource(vi._run_server_inference)
        assert "_load_split_tokenizer(" in src
        assert "tokenizer=None" not in src


ZOO_QWEN = Path("/share/ju/matt/zoo/models/Qwen3.5-0.8B")


@pytest.mark.skipif(not ZOO_QWEN.exists(), reason="needs the local Qwen3.5-0.8B tokenizer")
def test_qwen3_parser_needs_the_tokenizer():
    """The defect itself: the qwen3 parser fails with None and works with the loaded tokenizer."""
    from vllm.reasoning import ReasoningParserManager

    parser_cls = ReasoningParserManager.get_reasoning_parser("qwen3")
    with pytest.raises(Exception):
        parser_cls(None, chat_template_kwargs={"enable_thinking": True})

    tok = vi._load_split_tokenizer(str(ZOO_QWEN), "test")
    assert tok is not None
    parser = parser_cls(tok, chat_template_kwargs={"enable_thinking": True})
    reasoning, content = parser.extract_reasoning("<think>why</think>answer", None)
    assert (reasoning or "").strip() == "why"
    assert (content or "").strip() == "answer"
