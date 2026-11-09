"""GRPO Training stage runner.

Runs the m-series GRPO stage in vLLM colocate mode: a preflight checks that
the external embedding (and, when auxiliaries are active, judge) servers the
modular reward calls are reachable, then calls run_grpo_training_stage
directly (TP=1) or under `accelerate launch` (TP>1 colocate).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any

from omegaconf import OmegaConf

from dagspaces.common.orchestrator import (
    StageExecutionContext,
    StageResult,
)

from .base import StageRunner


def _check_external_server(
    url: str,
    label: str,
    timeout: int = 60,
    poll_interval: int = 5,
) -> None:
    """Verify an external vLLM server is reachable before starting training.

    Polls the /health endpoint with retries. Raises RuntimeError if the
    server is not reachable within the timeout.
    """
    import urllib.request

    health_url = f"{url.rstrip('/')}/health"
    start = time.time()
    last_error = None

    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(health_url, timeout=5)
            print(f"[grpo_training] External {label} server OK: {url} "
                  f"(checked in {time.time() - start:.1f}s)")
            return
        except Exception as e:
            last_error = e
            time.sleep(poll_interval)

    raise RuntimeError(
        f"External {label} server at {url} not reachable within {timeout}s. "
        f"Last error: {last_error}"
    )


class GRPOTrainingRunner(StageRunner):
    """Runner for the grpo_training stage.

    Produces a checkpoint directory instead of a DataFrame.
    """

    stage_name = "grpo_training"

    def run(self, context: StageExecutionContext) -> StageResult:
        from ..stages.grpo_training import run_grpo_training_stage

        cfg = context.cfg
        sft_checkpoint = context.inputs.get("sft_checkpoint")
        chunks_path = context.inputs.get("chunks")
        norm_universes_path = context.inputs.get("norm_universes", "")

        missing = []
        if not sft_checkpoint:
            missing.append("sft_checkpoint")
        if not chunks_path:
            missing.append("chunks")

        if missing:
            raise ValueError(
                f"Node '{context.node.key}' requires inputs: {missing}"
            )
        checkpoint_dir = context.output_paths.get("checkpoint")
        if not checkpoint_dir:
            checkpoint_dir = os.path.join(context.output_dir, "checkpoint")

        os.makedirs(checkpoint_dir, exist_ok=True)

        grpo_cfg = OmegaConf.to_container(
            OmegaConf.select(cfg, "training.grpo"), resolve=True
        )
        vllm_mode = grpo_cfg.get("vllm_mode", "colocate")

        # m-series preflight (audit 2026-07-28, config M4): the modular path
        # once launched with NO server checks — a dead judge silently degrades
        # `full` to `core` (aux scorers return group-neutral on failure) and a dead embedding
        # server degrades the direct core, both without a crash. Fail at
        # launch, not 40 hours in.
        if str(grpo_cfg.get("reward_composition") or "") == "modular":
            _pre_timeout = grpo_cfg.get("external_server_check_timeout", 300)
            _emb_url = (
                str(grpo_cfg.get("embedding_server_url") or "")
                or os.environ.get("GRPO_EMBEDDING_SERVER_URL", "")
                or os.environ.get("EMBEDDING_SERVER_URL", "")
            )
            if not _emb_url:
                raise ValueError(
                    "[grpo_training] modular reward needs an embedding server "
                    "(chunk-gold index + R-DIRECT match queries + aux "
                    "retrieval) but no EMBEDDING_SERVER_URL is configured"
                )
            _check_external_server(_emb_url, "embedding", timeout=_pre_timeout)
            if list(grpo_cfg.get("reward_auxiliaries", []) or []):
                _judge_url = (
                    str(grpo_cfg.get("judge_server_url") or "")
                    or os.environ.get("VLLM_SERVER_URL", "")
                    or os.environ.get("JUDGE_SERVER_URL", "")
                )
                if not _judge_url:
                    raise ValueError(
                        "[grpo_training] reward_auxiliaries are active but no "
                        "judge server URL is configured (VLLM_SERVER_URL)"
                    )
                _check_external_server(_judge_url, "judge", timeout=_pre_timeout)

        # TP>1 colocate REQUIRES a multi-process launch: TRL's colocate vLLM
        # asserts accelerate world_size % vllm_tensor_parallel_size == 0
        # (VLLMGeneration._init_vllm), so a single-process call with TP=2
        # dies with "tensor_parallel_size (2) must divide world size (1)".
        # Mirror the SFT DDP path (SFTTrainingRunner._run_with_accelerate):
        # spawn `accelerate launch --num_processes <tp>` so world_size==tp and
        # the colocate TP group is well-formed. Gated on TP>1 AND >1 visible
        # GPU, so the single-GPU keeper path is byte-identical (direct call).
        _tp = int(grpo_cfg.get("vllm_tensor_parallel_size", 1) or 1)
        _colocate = grpo_cfg.get("vllm_mode", "colocate") == "colocate"
        _use_vllm = bool(grpo_cfg.get("use_vllm", True))
        import torch as _torch
        _n_gpus_visible = _torch.cuda.device_count()
        if _use_vllm and _colocate and _tp > 1 and _n_gpus_visible >= _tp:
            self._run_grpo_with_accelerate(
                sft_checkpoint=sft_checkpoint,
                chunks_path=chunks_path,
                norm_universes_path=norm_universes_path or "",
                checkpoint_dir=checkpoint_dir,
                cfg=cfg,
                num_processes=_tp,
            )
        else:
            if _use_vllm and _colocate and _tp > 1:
                print(f"[grpo_training] WARNING: vllm_tensor_parallel_size="
                      f"{_tp} but only {_n_gpus_visible} GPU(s) visible; "
                      f"falling back to single-process (TP will fail in TRL). "
                      f"Request >={_tp} GPUs via hydra/launcher=slurm_train_{_tp}x.")
            run_grpo_training_stage(
                sft_checkpoint=sft_checkpoint,
                chunks_path=chunks_path,
                norm_universes_path=norm_universes_path or "",
                output_dir=checkpoint_dir,
                cfg=cfg,
            )

        metadata: dict[str, Any] = {
            "sft_checkpoint": sft_checkpoint,
            "checkpoint_dir": checkpoint_dir,
            "vllm_mode": vllm_mode,
            "rows": 0,
        }

        return StageResult(
            outputs={"checkpoint": checkpoint_dir},
            metadata=metadata,
        )

    def _run_grpo_with_accelerate(
        self,
        *,
        sft_checkpoint: str,
        chunks_path: str,
        norm_universes_path: str,
        checkpoint_dir: str,
        cfg: Any,
        num_processes: int,
    ) -> None:
        """Launch GRPO via `accelerate launch` for TP>1 colocate (world_size=tp).

        Mirrors SFTTrainingRunner._run_with_accelerate. Serializes the resolved
        config to a temp JSON and runs _grpo_accelerate_entry.py under accelerate
        so TRL's colocate vLLM sees world_size == vllm_tensor_parallel_size.
        """
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, prefix="grpo_cfg_"
        ) as f:
            json.dump(cfg_dict, f)
            cfg_path = f.name

        entry_script = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "stages", "_grpo_accelerate_entry.py",
        ))

        cmd = [
            sys.executable, "-m", "accelerate.commands.launch",
            "--num_processes", str(num_processes),
            "--num_machines", "1",
            "--mixed_precision", "bf16",
            entry_script,
            "--sft_checkpoint", sft_checkpoint,
            "--chunks_path", chunks_path,
            "--norm_universes_path", norm_universes_path,
            "--output_dir", checkpoint_dir,
            "--cfg_path", cfg_path,
        ]

        print(f"[grpo_training] TP={num_processes} colocate: launching "
              f"{num_processes}-process DDP via accelerate (world_size="
              f"{num_processes} = vllm_tensor_parallel_size)")
        print(f"[grpo_training] Command: {' '.join(cmd)}")

        try:
            result = subprocess.run(cmd, env=os.environ.copy(),
                                    stdout=sys.stdout, stderr=sys.stderr)
        finally:
            try:
                os.unlink(cfg_path)
            except OSError:
                pass

        if result.returncode != 0:
            raise RuntimeError(
                f"accelerate launch (GRPO TP={num_processes}) failed with "
                f"return code {result.returncode}"
            )
