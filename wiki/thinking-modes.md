# Thinking modes in this project

The framework page is [docs/thinking-modes.md](https://github.com/pendulating/text-forward/blob/main/docs/thinking-modes.md): the
three layers of the mode contract (chat template, reasoning parser, parsing
code), `model.thinking_mode`, `resolve_thinking_mode`, the reasoning parser
policies and the model-family notes. This page keeps what this project chose.

## This project's settings

| Phase | Mechanism | What the model learns / does |
|---|---|---|
| **SFT** (`dagspaces/training/stages/sft_training.py`) | The Qwen template hard-codes `<think>\n\n</think>\n` as a prefix inside the `{% generation %}` block | The model is trained to emit the empty-think sentinel, then JSON |
| **GRPO** (`stages/grpo_training.py`) | `enable_thinking_grpo` on the chat template | `training/grpo=m_series` (the default) sets it to `false`, so the model emits JSON directly. A training config that leaves it unset falls back to `model.thinking_mode`, then to think-then-answer. |
| **Eval** (`common/vllm_inference.py`) | `chat_template_kwargs.enable_thinking` + vLLM reasoning parser (+ regex fallback) | Most Qwen3.5 configs set `enable_thinking: false` |

So the m-series trains and evaluates in the same no-think mode, as the
framework page recommends. The removed `online_rground_4gpu.yaml` (69acad7)
had disabled thinking for the reason the framework page gives: the model
filled the whole `max_completion_length` with `<think>` blocks, so every
reward was 0.

## Why the reasoning columns matter here

`generated_reasoning` is kept because `R_cohere` measured
reasoning-to-extraction coherence, the paper's Appendix C evaluation traces
rely on it, and qualitative review requires it.
