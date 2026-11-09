"""Tests for the merge-checkpoint policy.

The invariant these guard: **a pre-2026-07-18 Gemma-4 SFT adapter must never
reach an SAE.** Those adapters trained against the Gemma-3 template, whose
control tokens are absent from the Gemma-4 vocabulary
(``project_gemma4_sft_template_bug``). Activations read from them would be
off-distribution, and nothing downstream would flag it — the SAE would fit
happily and the features would mean nothing.

The merge itself needs torch and peft, so it stays out of these tests. The
policy around it does not.
"""

from __future__ import annotations

import os

import pytest
from omegaconf import OmegaConf

from dagspaces.sae_ontology.stages.merge_checkpoint import (
    INVALID_LORA_MARKERS,
    _assert_adapter_is_valid,
    run_merge_checkpoint,
)


class TestInvalidAdapterRefusal:
    def test_the_pre_fix_run_is_refused(self):
        bad = (
            "/share/ju/matt/normative-simulacra/multirun/2026-07-15_sft_canonical_gemma4/"
            "10-47-28/0/sft_only/outputs/sft/checkpoint/checkpoint-513"
        )
        with pytest.raises(ValueError, match="pre-2026-07-18"):
            _assert_adapter_is_valid(bad)

    def test_the_repair_run_is_allowed(self):
        good = (
            "/share/ju/matt/normative-simulacra/multirun/"
            "2026-07-19_sft_canonical_gemma4_repair_oom/12-49-41/1/sft_only/"
            "outputs/sft/checkpoint/checkpoint-513"
        )
        _assert_adapter_is_valid(good)  # must not raise

    def test_the_marker_list_is_not_empty(self):
        # A future edit that empties this list would silently disable the guard.
        assert INVALID_LORA_MARKERS


class TestDenseCheckpointPath:
    def test_a_dense_checkpoint_is_linked_not_copied(self, tmp_path):
        source = tmp_path / "stock_model"
        source.mkdir()
        (source / "config.json").write_text("{}")
        out = tmp_path / "out" / "model"

        cfg = OmegaConf.create({"model": {"model_source": str(source)}})
        meta = run_merge_checkpoint(cfg, str(out))

        assert meta["merged"] is False
        assert os.path.islink(str(out))
        assert os.path.realpath(str(out)) == os.path.realpath(str(source))

    def test_rerunning_replaces_a_stale_link(self, tmp_path):
        first = tmp_path / "a"
        second = tmp_path / "b"
        for d in (first, second):
            d.mkdir()
        out = tmp_path / "out" / "model"

        run_merge_checkpoint(
            OmegaConf.create({"model": {"model_source": str(first)}}), str(out)
        )
        run_merge_checkpoint(
            OmegaConf.create({"model": {"model_source": str(second)}}), str(out)
        )
        assert os.path.realpath(str(out)) == os.path.realpath(str(second))

    def test_a_real_directory_is_never_clobbered(self, tmp_path):
        source = tmp_path / "stock_model"
        source.mkdir()
        out = tmp_path / "out" / "model"
        out.mkdir(parents=True)
        (out / "precious.bin").write_text("do not delete me")

        cfg = OmegaConf.create({"model": {"model_source": str(source)}})
        with pytest.raises(FileExistsError):
            run_merge_checkpoint(cfg, str(out))
        assert (out / "precious.bin").exists()

    def test_a_missing_source_fails_loudly(self, tmp_path):
        cfg = OmegaConf.create(
            {"model": {"model_source": str(tmp_path / "nope")}}
        )
        with pytest.raises(FileNotFoundError):
            run_merge_checkpoint(cfg, str(tmp_path / "out" / "model"))

    def test_a_missing_adapter_fails_loudly(self, tmp_path):
        source = tmp_path / "stock_model"
        source.mkdir()
        cfg = OmegaConf.create(
            {
                "model": {
                    "model_source": str(source),
                    "lora_path": str(tmp_path / "no_adapter"),
                }
            }
        )
        with pytest.raises(FileNotFoundError):
            run_merge_checkpoint(cfg, str(tmp_path / "out" / "model"))
