"""A stand-in for run_vllm_inference that answers each prompt from a function."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd


class ScriptedEngine:
    """Stands in for run_vllm_inference: replies looked up by a function of the prompt.

    ``reply(user_message, max_tokens)`` returns ``(text, finish_reason)``, or a
    dict of row fields to set (e.g. ``{"__reasoning_error__": "..."}``).
    """

    def __init__(self, reply: Callable[[str, int], Any]):
        self.reply = reply
        self.calls: list[tuple[str, int]] = []

    def __call__(self, df, cfg, preprocess, postprocess, stage_name, **_):
        out = []
        for row in df.to_dict("records"):
            pre = preprocess(dict(row))
            user = pre["messages"][-1]["content"]
            max_tokens = int(pre["sampling_params"]["max_tokens"])
            self.calls.append((stage_name, max_tokens))
            got = self.reply(user, max_tokens)
            if isinstance(got, dict):
                pre.update(got)
                pre.setdefault("generated_text", "")
                pre.setdefault("finish_reason", None)
            else:
                pre["generated_text"], pre["finish_reason"] = got
            out.append(postprocess(pre))
        return pd.DataFrame(out)
