# Thinking modes: training and eval

How reasoning (`<think>`) tokens are handled across SFT, GRPO and evaluation,
and how to keep the three consistent.

## TL;DR

- **Thinking-capable models** (Qwen3+, Gemma-4, DeepSeek-R1, gpt-oss, ...) can
  emit a reasoning block before their answer.
- Thinking is controlled at **three independent layers**, which together form
  the "mode contract":
  1. **Chat template** (the `enable_thinking` kwarg): what generation prompt
     the model sees.
  2. **Reasoning parser** (vLLM's, or a regex fallback): splits reasoning from
     content after generation.
  3. **Parsing / reward code**: reads the content, not the reasoning.
- A mismatch between the layers is silent and can wreck training or eval. Use
  `model.thinking_mode` as the single source of truth.

## The knobs

### `model.thinking_mode` — the single source of truth

One field per model config:

```yaml
model:
  thinking_mode: off   # "on" or "off"
```

When it is set, every phase derives its thinking flag from it.

### `model.chat_template_kwargs.enable_thinking` (older, still read)

Passed to `tokenizer.apply_chat_template(..., enable_thinking=...)`. For Qwen3+
templates it injects:

- `<think>\n\n</think>\n\n` (closed: the model skips reasoning) when `false`
- `<think>\n` (open: the model fills in reasoning) when `true`

### The training dagspace's thinking flag

- **GRPO:** `training.grpo.enable_thinking_grpo` (true/false). When it is
  unset (the default), the stage derives it from the model config
  (`resolve_thinking_mode(cfg.model, default=True)`). The value reaches the
  plugins as `GRPOTaskContext.enable_thinking`, so the dataset builder renders
  the rollout prompts with the same flag, and it is recorded in
  `training_metadata.json`.
- **SFT:** no key of its own. The stage reads `resolve_thinking_mode(cfg.model,
  default=False)`. The flag matters only when the stage falls back to its
  built-in Qwen template, which then adds the closed `<think>\n\n</think>\n\n`
  block when thinking is off. A model template with `{% generation %}` markers,
  or TRL's training template for the family, is used as it is.

### Reading the resolved value

```python
from dagspaces.common.stage_utils import resolve_thinking_mode
think_on = resolve_thinking_mode(cfg.model)  # -> bool
```

Priority:

1. `cfg.model.thinking_mode` — "on"/"off"/True/False
2. `cfg.model.chat_template_kwargs.enable_thinking` — bool
3. Default: `True` (the `apply_chat_template` default)

## The asymmetry trap

A common setup trains three different distributions without meaning to:

1. SFT teaches a closed `<think></think>` sentinel followed by the answer (the
   SFT template hard-codes the empty block).
2. GRPO, with thinking on, re-trains the policy to fill `<think>...</think>`
   before the answer.
3. Eval deploys with thinking off.

This can be defended (many reasoning-model papers do it), but it is
load-bearing:

- **GRPO with thinking on can exhaust the token budget.** The model fills the
  whole `max_completion_length` with reasoning and leaves no tokens for the
  answer; every reward is then 0 and there is no training signal.
- **Eval distribution shift.** You deploy in a mode GRPO never trained. The
  format stays stable (the template stamps the sentinel), but answer quality
  extrapolates from the thinking-mode distribution.

**Recommendation:** match GRPO to eval. If you deploy with
`thinking_mode: off`, train GRPO with thinking off.

## What is standard

- **DeepSeek-R1**: reasoning during RL *and* eval; the answer is taken after
  `</think>`.
- **Qwen3 / Qwen3.5**: dual-mode, trained both ways, switched at inference by
  `enable_thinking`. The empty `<think>\n\n</think>\n` is the canonical
  no-think sentinel.
- **Kimi k1.5**: long-CoT RL; the reward reads the extracted answer span.
- **OpenAI o-series**: reasoning produced but hidden from the API.

Stripping the reasoning before parsing is the standard, not an artifact.

## The reasoning parser

vLLM ships per-family reasoning parsers that return `reasoning_content` and
`content` separately (`deepseek_r1`, `qwen3`, `gemma4`, `gptoss`, `granite`,
`kimi_k2`, `mistral`, ...). `dagspaces/common/reasoning.py` picks the parser:

| `model.reasoning_parser` | Behavior |
|--------------------------|----------|
| `auto` (default) | Detect the parser from the model path |
| `<parser name>` | Use that parser |
| `null` | The model emits no reasoning block |

When the parser fails or leaves think tags (for example output cut mid-think),
`runtime.reasoning_fallback` decides: `regex` (default) strips with the regex
fallback; `raise` marks the row with `__reasoning_error__` and keeps the raw
output in `generated_raw_text`. See [gotchas.md](gotchas.md#edge-case-policies).

gpt-oss uses the harmony format (an `analysis` channel and a `final`
channel); `vllm_inference` splits it separately from the parser detection.
Reading the analysis channel as the answer is a silent failure.

## Reasoning is kept

| Column | Content |
|--------|---------|
| `generated_text` | The answer (after the reasoning) |
| `generated_reasoning` | The reasoning trace (may be empty) |

Analyses that score reasoning, and qualitative review, read
`generated_reasoning`. A benchmark whose upstream scorer expects literal
`<think>` tags in the text (for example CIRL's strict extraction) rebuilds
`<think>{reasoning}</think>\n{content}` from the two columns (see
[benchmarks/cirl.md](benchmarks/cirl.md)). Reasoning captured in a non-literal
form (harmony, Gemma-4's thought channel) counts as a reasoning block there.

## Model-family notes

- **Qwen3.5**: native `enable_thinking` kwarg. `false` emits the closed
  sentinel; `true` emits an open `<think>\n`.
- **Gemma-4**: the tokenizer has no chat template (it is in the multimodal
  processor). Use the `gemma4` parser. **Do not** reuse the Qwen `<think>`
  regex for Gemma-4; it fails silently.
- **DeepSeek-R1 and distills**: the `deepseek_r1` parser.
- **ContextReasoner-style models** use `<|begin_of_thought|>…<|end_of_thought|>`;
  the regex fallback handles that tag family.
- **Phi-4, Llama 3.x**: no think tokens; `thinking_mode` is a no-op.

## Migrating a model config

```yaml
# Before (still works):
model:
  chat_template_kwargs:
    enable_thinking: false

# After (preferred):
model:
  thinking_mode: off
  chat_template_kwargs:
    enable_thinking: false   # keep for older readers
```

For a new model config, set `thinking_mode`; the runtime derives
`chat_template_kwargs.enable_thinking` from it.
