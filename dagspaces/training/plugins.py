"""Import-path plugins for the GRPO stage.

The GRPO stage (``stages/grpo_training.py``) is a generic TRL ``GRPOTrainer``
around a LoRA-merged SFT checkpoint. What it trains for comes from the project,
named by import path (``package.module:attribute``) under ``training.grpo``:

=====================  ==========  ==================================================
key                    required    called as
=====================  ==========  ==================================================
``reward``             yes         ``fn(ctx, *, trace_log_path, trace_every_n_calls)``
                                   -> a TRL reward function (or a list of them)
``dataset_builder``    yes         ``fn(ctx, chunks_df, reward_fn, tokenizer,
                                   prompt_template, *, embed_fn)``
                                   -> ``(datasets.Dataset, build_meta: dict)``
``prepare``            no          ``fn(ctx, chunks_df)`` -> ``chunks_df``; runs after
                                   the prompt table is loaded, before anything else
``rollout_template``   no          ``fn(ctx)`` -> the rollout prompt template
                                   (``{{chunk_text}}`` placeholder); default: the
                                   ``prompt`` config node (see
                                   :func:`default_rollout_template`)
``run_metadata``       no          ``fn(ctx, reward_fn, dataset, eval_dataset,
                                   build_meta)`` -> dict merged into
                                   ``training_metadata.json`` (and W&B)
``promotion_gates``    no          ``fn(checkpoint_dir)`` -> report dict; default
                                   :func:`dagspaces.training.gates.check_promotion_gates`
``preflight``          no          ``fn(grpo_cfg: dict, inputs: dict)``; runs in the
                                   runner before the stage (e.g. check that the
                                   reward's servers answer)
=====================  ==========  ==================================================

Every plugin gets the same :class:`GRPOTaskContext`; ``ctx.state`` is a dict the
plugins of one run may share (for example data that ``prepare`` loads and
``reward`` uses). ``ctx.inputs`` holds the node inputs other than
``sft_checkpoint`` and ``chunks`` (name -> path), so a project pipeline can feed
its reward whatever it needs.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = [
    "GRPOTaskContext",
    "load_object",
    "grpo_plugin",
    "default_rollout_template",
    "check_external_server",
]

#: The keys of ``training.grpo`` that name plugins.
PLUGIN_KEYS = (
    "reward",
    "dataset_builder",
    "prepare",
    "rollout_template",
    "run_metadata",
    "promotion_gates",
    "preflight",
)
_REQUIRED = ("reward", "dataset_builder")


@dataclass
class GRPOTaskContext:
    """What every GRPO plugin of one run sees."""

    cfg: Any
    grpo_cfg: dict[str, Any]
    inputs: dict[str, str]
    output_dir: str
    seed: int
    enable_thinking: bool = False
    state: dict[str, Any] = field(default_factory=dict)


def load_object(path: str, *, key: str = "plugin") -> Any:
    """Import ``package.module:attribute`` and return the attribute."""
    module_name, sep, attr = str(path).partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"{key}: write 'package.module:attribute', not {path!r}")
    obj = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def grpo_plugin(grpo_cfg: dict[str, Any], key: str) -> Callable[..., Any] | None:
    """The callable that ``training.grpo.<key>`` names, or None when unset.

    Raises for an unset required plugin (``reward``, ``dataset_builder``).
    """
    if key not in PLUGIN_KEYS:
        raise KeyError(f"unknown GRPO plugin key {key!r}; known: {PLUGIN_KEYS}")
    path = grpo_cfg.get(key)
    if not path:
        if key in _REQUIRED:
            raise ValueError(
                f"training.grpo.{key} is not set. The GRPO stage has no built-in "
                f"reward or dataset: name the project's as 'package.module:function' "
                f"(see dagspaces/training/plugins.py)."
            )
        return None
    fn = load_object(str(path), key=f"training.grpo.{key}")
    if not callable(fn):
        raise TypeError(f"training.grpo.{key}: {path} is not callable")
    return fn


def default_rollout_template(ctx: GRPOTaskContext) -> str:
    """The rollout prompt from the ``prompt`` config node.

    ``prompt.prompt_template`` with ``{{instruction}}`` replaced by
    ``prompt.instruction``; the template keeps its ``{{chunk_text}}``
    placeholder for the dataset builder.
    """
    from omegaconf import OmegaConf

    node = OmegaConf.select(ctx.cfg, "prompt")
    template = str(OmegaConf.select(node, "prompt_template") or "") if node is not None else ""
    if not template:
        raise ValueError(
            "GRPO needs a rollout prompt: set training.grpo.rollout_template to a "
            "plugin, or give a `prompt` config with prompt_template."
        )
    instruction = str(OmegaConf.select(node, "instruction") or "")
    return template.replace("{{instruction}}", instruction.strip())


def check_external_server(
    url: str,
    label: str,
    timeout: int = 60,
    poll_interval: int = 5,
) -> None:
    """Wait until ``<url>/health`` answers, or raise RuntimeError after ``timeout`` s."""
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
        except Exception as e:  # noqa: BLE001 - any failure means "not up yet"
            last_error = e
            time.sleep(poll_interval)

    raise RuntimeError(
        f"External {label} server at {url} not reachable within {timeout}s. "
        f"Last error: {last_error}"
    )
