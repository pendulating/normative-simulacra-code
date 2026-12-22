"""Does DECIDING build a normative representation that READING does not?

The question
------------
Every prose measurement in this dagspace says the same thing. The width ladder
found L2 flat at 1.10-1.15x null at every width; the judge found ~96% surface
features and ZERO rule features; the layer sweep found the signal peaking at
layers 0-2 and DECAYING with depth, with layer 25 no better than the bare token
embeddings on `L3:tp` and strictly worse on `L1`.

All of that is consistent with one explanation: **a model reading a novel never
has to represent the novel's norms.** It does next-token work over words. The
prose-based design assumed the representation is there to be found, and that
assumption now has direct evidence against it.

Deciding a contextual-integrity case is different. To emit an appropriateness
verdict the model must weigh who is sending what to whom under which principle,
so the norm is causally required for the output rather than incidental to it.
This script measures whether that difference shows up in the activations.

⚠️ Why the prose control is MANDATORY, not optional
---------------------------------------------------
The obvious move is to score rollouts and compare against the span-level 0.174
from `span_signal_survival.py`. **That comparison would be invalid**, and it is
the exact error that cost this dagspace the 0.195 figure. A gold `L3:tp` span is
one principle over ~25 tokens; a rollout covers a whole chunk, and a chunk
carries a mean of **3.4 distinct principles**. Only 47 of 1,063 chunks have
exactly one. So a chunk-level label is a blurrier target than a span-level one,
and its macro-F1 is not on the same scale.

So `--mode prose` scores the SOURCE CHUNKS at the SAME granularity, with the
SAME modal label, the SAME books, the SAME leave-one-book-out folds and the SAME
classifier. Only one thing differs: whether the model was reading the passage or
arguing about it. `gather_records()` is shared by both modes so they cannot
drift apart.

Reading the result
------------------
- **rollout >> prose, and rising with depth.** The representation exists, it is
  built by deciding rather than by reading, and an SAE on rollouts is worth
  fitting. This is the outcome the design is betting on.
- **rollout ~= prose.** Deciding does not build it either. That closes the last
  live corpus hypothesis and is a publishable negative rather than another void
  phase.
- **rollout < prose.** The completion is mostly boilerplate JSON and the pooling
  is diluted; check the parse rate before reading anything into it.

⚠️ The labels are NOT in the prompt. The model emits `transmission_principle`
itself; the gold label comes from the ontology's extraction of the same chunk.
Feeding the ontology strings in as text instead would cache activations ON the
label, which is circular and only ~10^5 tokens.

Run from .venv-vllm025cu129 (Gemma-4 loads nowhere else).

    P=scripts/sae_ontology/rollout_layer_probe.py
    O=/scratch/$USER/sae_rollout_probe
    python $P build --mode rollout --layers "1-25:4" --out $O
    python $P build --mode prose   --layers "1-25:4" --out $O
    python $P probe --out $O
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import time
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from dagspaces.common.stage_utils import project_root  # noqa: E402

REPO = project_root()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from research.dagspaces.sae_ontology.stages.activation_cache import (  # noqa: E402
    truncate_to_hooked_layer,
)
from span_signal_survival import lobo  # noqa: E402
from probe_layer_sweep import parse_layers, plateau_scores  # noqa: E402

MODEL_DIR = "/share/ju/matt/zoo/models/gemma-4-12B-it"
HOOK_TEMPLATE = "model.language_model.layers.{layer}"
SHARE = f"{REPO}/outputs/sae_rollouts"
MODES = ("rollout", "prompt", "prose")


# --------------------------------------------------------------------------- #
# records — one definition, shared by both modes
# --------------------------------------------------------------------------- #

def gather_records(args):
    """One record per rollout, with the chunk's modal gold principle.

    Both modes call this, so the two runs score identical items in identical
    order under identical folds. A mode that built its own record set would not
    be a control for the other.
    """
    rollouts = pd.read_parquet(args.rollouts)
    if "sample" in rollouts.columns and int(rollouts["sample"].max()) > 0:
        raise SystemExit(
            "this probe assumes one rollout per chunk (--n-samples 1). Several "
            "samples of one chunk are not independent, and pairing them against "
            "a single prose vector would silently weight some chunks more."
        )

    spans = pd.read_parquet(args.label_spans)
    spans = spans[spans["label_id"].str.startswith(args.family)]
    counts = Counter(spans["label_id"])
    onto = pd.read_parquet(args.ontology).set_index("label_id")
    keep = [
        l
        for l, c in counts.most_common(args.max_classes)
        if c >= args.min_count and str(onto.loc[l, "label_name"]) != "other"
    ]
    if len(keep) < 2:
        raise SystemExit(f"only {len(keep)} usable classes at {args.family}")

    # A chunk carries several principles; the modal one is the label. This is a
    # blurrier target than a span label, which is exactly why the prose control
    # is scored the same way rather than against the span-level number.
    sub = spans[spans["label_id"].isin(keep)]
    modal = sub.groupby("chunk_key")["label_id"].agg(
        lambda s: s.value_counts().idxmax()
    )

    chunks = pd.read_parquet(args.chunks).set_index("chunk_key")
    records = []
    for rec in rollouts.to_dict("records"):
        key = str(rec.get("chunk_key") or "")
        label = modal.get(key)
        if label is None or key not in chunks.index:
            continue
        completion = str(rec.get("generated_text") or "")
        if not completion.strip():
            continue
        messages = rec.get("messages")
        if isinstance(messages, str):
            messages = json.loads(messages)
        records.append(
            {
                "record_id": str(rec["record_id"]),
                "chunk_key": key,
                "book": str(chunks.loc[key, "gutenberg_id"]),
                "label_id": label,
                "completion": completion,
                "messages": messages,
                "chunk_text": str(chunks.loc[key, "article_text"]),
            }
        )
    if not records:
        raise SystemExit("no records — check that the rollouts carry chunk_key")
    print(
        f"[rollprobe] {len(records)} records | {len(keep)} classes | "
        f"{len({r['book'] for r in records})} books | "
        f"balance {Counter(r['label_id'] for r in records).most_common(3)}",
        flush=True,
    )
    return records, keep, onto


def build_sequences(records, tokenizer, mode, max_len):
    """Token ids per record, plus the slice of positions that gets pooled.

    Three slices, tightest control first:

    * `rollout` — the COMPLETION only. The model arguing.
    * `prompt` — the PROMPT positions of the same rollout. The model reading
      the same passage, under the same chat template, at the same position in
      the same context. (Only the prompt is forwarded; causal masking makes
      that identical to slicing it out of the full sequence.) ⚠️ This is the control that matters: a
      completion token attends to the whole chunk, while under causal masking
      an early `prose` token has seen almost nothing, so part of any
      rollout-over-prose gap is context ACCESS rather than reading-vs-deciding.
      `prompt` removes that asymmetry; `prose` does not.
    * `prose` — the raw chunk, no chat template. Kept because it is what every
      earlier prose measurement in this dagspace used, so it ties the new
      numbers to the old ones.
    """
    out = []
    for rec in records:
        if mode in ("rollout", "prompt"):
            prompt_text = tokenizer.apply_chat_template(
                rec["messages"], tokenize=False, add_generation_prompt=True
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            comp_ids = tokenizer(rec["completion"], add_special_tokens=False)["input_ids"]
            ids = list(prompt_ids) + list(comp_ids)
            if len(ids) > max_len:
                # Truncate the FRONT of the prompt. The completion is the object
                # of study and must survive whole.
                ids = ids[-max_len:]
            n_prompt = max(0, len(ids) - len(comp_ids))
            if mode == "rollout":
                lo = n_prompt
            else:
                # Forward the PROMPT ONLY, and pool all of it. Under causal
                # masking a prompt position cannot attend to the completion,
                # so its activation is bit-identical to what the same position
                # gets in the full `rollout` sequence — dropping the completion
                # is exactly equivalent here and costs a third less compute.
                # ⚠️ This equivalence is what makes `prompt` a TIGHT control.
                # It holds only because the slice is a PREFIX; do not reuse
                # this shortcut for any slice that is not.
                ids, lo = ids[:n_prompt], 0
        else:
            ids = tokenizer(rec["chunk_text"], add_special_tokens=False)["input_ids"]
            ids = list(ids[:max_len])
            lo = 0
        if len(ids) - lo < 1:
            continue
        out.append({"ids": ids, "lo": lo})
    return out


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #

def cmd_build(args) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    layers = parse_layers(args.layers)
    os.makedirs(args.out, exist_ok=True)
    records, keep, onto = gather_records(args)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    seqs = build_sequences(records, tokenizer, args.mode, args.max_len)
    if len(seqs) != len(records):
        raise SystemExit(
            f"{len(records)} records but {len(seqs)} sequences — the two modes "
            "would no longer be aligned row for row"
        )
    pooled_tokens = sum(len(s["ids"]) - s["lo"] for s in seqs)
    print(
        f"[rollprobe] mode={args.mode} | {sum(len(s['ids']) for s in seqs)} tokens "
        f"forward, {pooled_tokens} pooled ({pooled_tokens / len(seqs):.0f}/record)",
        flush=True,
    )

    truncate = args.placement == "truncate"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        device_map=None if truncate else "auto",
        trust_remote_code=True,
    )
    model.eval()
    d_in = int(model.config.text_config.hidden_size)

    forward_module = model
    if truncate:
        forward_module, _ = truncate_to_hooked_layer(model, max(layers))
        forward_module.to("cuda" if torch.cuda.is_available() else "cpu")

    captured: dict[int, torch.Tensor] = {}

    def _make_hook(layer: int):
        def _hook(_m, _a, output):
            captured[layer] = output[0] if isinstance(output, tuple) else output

        return _hook

    handles = [
        model.get_submodule(HOOK_TEMPLATE.format(layer=layer)).register_forward_hook(
            _make_hook(layer)
        )
        for layer in layers
    ]

    pooled = {layer: np.zeros((len(seqs), d_in), dtype=np.float32) for layer in layers}
    pad_id = tokenizer.pad_token_id or 0
    started = time.time()
    try:
        with torch.inference_mode():
            for lo in range(0, len(seqs), args.batch_size):
                batch = seqs[lo : lo + args.batch_size]
                width = max(len(s["ids"]) for s in batch)
                input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
                attention = torch.zeros((len(batch), width), dtype=torch.long)
                for i, s in enumerate(batch):
                    input_ids[i, : len(s["ids"])] = torch.tensor(s["ids"])
                    attention[i, : len(s["ids"])] = 1
                device = next(forward_module.parameters()).device
                captured.clear()
                forward_module(
                    input_ids=input_ids.to(device),
                    attention_mask=attention.to(device),
                    use_cache=False,
                )
                for layer in layers:
                    acts = captured[layer].float()
                    for i, s in enumerate(batch):
                        pooled[layer][lo + i] = (
                            acts[i, s["lo"] : len(s["ids"])].mean(0).cpu().numpy()
                        )
                if (lo // args.batch_size) % 25 == 0:
                    done = lo + len(batch)
                    rate = done / max(time.time() - started, 1e-6)
                    print(
                        f"[rollprobe] {done}/{len(seqs)} records  {rate:.1f}/s",
                        flush=True,
                    )
    finally:
        for handle in handles:
            handle.remove()

    dest = os.path.join(args.out, args.mode, "pooled")
    os.makedirs(dest, exist_ok=True)
    for layer in layers:
        np.save(os.path.join(dest, f"layer{layer:02d}.npy"), pooled[layer])

    meta = pd.DataFrame(
        {
            "record_id": [r["record_id"] for r in records],
            "chunk_key": [r["chunk_key"] for r in records],
            "book": [r["book"] for r in records],
            "label_id": [r["label_id"] for r in records],
        }
    )
    meta.to_parquet(os.path.join(args.out, args.mode, "records.parquet"), index=False)
    with open(os.path.join(args.out, args.mode, "build_stats.json"), "w") as fh:
        json.dump(
            {
                "mode": args.mode,
                "layers_built": layers,
                "n_records": len(records),
                "d_in": d_in,
                "classes": [str(onto.loc[l, "label_name"]) for l in keep],
                "class_ids": keep,
                "pooled_tokens": int(pooled_tokens),
                "forward_seconds": round(time.time() - started, 1),
            },
            fh,
            indent=2,
        )
    print(
        f"[rollprobe] built {len(layers)} layers for mode={args.mode} in "
        f"{time.time() - started:.0f}s -> {dest}",
        flush=True,
    )
    return 0


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #

def _score_mode(out_dir, mode, args):
    base = os.path.join(out_dir, mode)
    stats_path = os.path.join(base, "build_stats.json")
    if not os.path.exists(stats_path):
        return None
    stats = json.load(open(stats_path))
    meta = pd.read_parquet(os.path.join(base, "records.parquet"))
    keep = stats["class_ids"]
    index = {l: i for i, l in enumerate(keep)}
    y = torch.tensor([index[l] for l in meta["label_id"]], dtype=torch.long)
    books = meta["book"].to_numpy()

    rows = []
    for layer in stats["layers_built"]:
        path = os.path.join(base, "pooled", f"layer{layer:02d}.npy")
        if not os.path.exists(path):
            continue
        X = torch.from_numpy(np.load(path))
        point, lo, hi = lobo(X, y, books, len(keep), args)
        rng = np.random.default_rng(args.seed + layer)
        y_shuf = torch.tensor(rng.permutation(y.numpy()), dtype=torch.long)
        null, _, _ = lobo(X, y_shuf, books, len(keep), args)
        rows.append(
            {
                "layer": layer,
                "macro_f1": round(point, 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
                "shuffled": round(null, 4),
                "excess": round(point - null, 4),
            }
        )
        print(
            f"[rollprobe] {mode:8s} layer {layer:2d}  macroF1 {point:.4f} "
            f"[{lo:.3f}, {hi:.3f}]  shuffled {null:.4f}  excess {point - null:+.4f}",
            flush=True,
        )
    return {"stats": stats, "rows": rows}


def cmd_probe(args) -> int:
    result = {}
    for mode in MODES:
        scored = _score_mode(args.out, mode, args)
        if scored is None:
            print(f"[rollprobe] \u26a0\ufe0f mode={mode} not built \u2014 skipping", flush=True)
            continue
        result[mode] = scored

    if "rollout" not in result or len(result) < 2:
        print(
            "\n[rollprobe] \u26a0\ufe0f need `rollout` plus at least one control. The "
            "rollout number ALONE means nothing \u2014 a chunk-modal label is a "
            "different task from the span-level 0.174, so it is not comparable "
            "to it. Build `prompt` (and ideally `prose`) before reading this.",
            flush=True,
        )
    else:
        per_token = {}
        for mode in result:
            st = result[mode]["stats"]
            per_token[mode] = st["pooled_tokens"] / max(st["n_records"], 1)
        result["pooled_tokens_per_record"] = {k: round(v, 1) for k, v in per_token.items()}

        a = pd.DataFrame(result["rollout"]["rows"]).set_index("layer")
        comparisons = {}
        for control in ("prompt", "prose"):
            if control not in result:
                continue
            b = pd.DataFrame(result[control]["rows"]).set_index("layer")
            shared = sorted(set(a.index) & set(b.index))

            # \u26a0\ufe0f A mean over 800 tokens and a mean over 1,300 tokens are not
            # equally noisy estimates. Say so HERE rather than letting the
            # reader assume the only difference between the modes is the task.
            ratio = per_token["rollout"] / per_token[control] if per_token[control] else 0.0
            note = (
                "TIGHT control \u2014 same forward pass, same context, only the "
                "pooled slice differs"
                if control == "prompt"
                else "LOOSE control \u2014 no chat template, and causal masking gives an "
                "early chunk token far less context than any completion token"
            )
            print(f"\n[rollprobe] ROLLOUT vs {control.upper()} ({note})")
            print(
                f"  pooled tokens/record: rollout {per_token['rollout']:.0f}, "
                f"{control} {per_token[control]:.0f} (ratio {ratio:.2f})"
            )
            if ratio < 0.5 or ratio > 2.0:
                print(
                    "  \u26a0\ufe0f the two modes pool very different token counts. A "
                    "rollout WIN is then CONSERVATIVE; a rollout LOSS is "
                    "CONFOUNDED and needs a length-matched control first."
                )
            print(f"  layer   rollout    {control:8s}    delta   disjoint?")
            deltas = []
            for layer in shared:
                r, c = a.loc[layer], b.loc[layer]
                disjoint = bool(r["ci_low"] > c["ci_high"] or c["ci_low"] > r["ci_high"])
                deltas.append(
                    {
                        "layer": int(layer),
                        "rollout": float(r["macro_f1"]),
                        control: float(c["macro_f1"]),
                        "delta": round(float(r["macro_f1"] - c["macro_f1"]), 4),
                        "intervals_disjoint": disjoint,
                    }
                )
                print(
                    f"  {layer:5d}   {r['macro_f1']:.4f}     {c['macro_f1']:.4f}   "
                    f"{r['macro_f1'] - c['macro_f1']:+.4f}   {'YES' if disjoint else 'no'}"
                )
            comparisons[control] = deltas
        result["comparison"] = comparisons

        # A single winning layer among many is biased upward; report plateaus.
        for mode in MODES:
            if mode in result:
                result[mode]["plateaus"] = plateau_scores(
                    result[mode]["rows"], width=args.plateau_width
                )

        # The SLOPE is the signature, not the level. A representation that is
        # BUILT by deciding should strengthen with depth; prose peaks at 0-2.
        for mode in MODES:
            if mode not in result or len(result[mode]["rows"]) < 2:
                continue
            rows = sorted(result[mode]["rows"], key=lambda r: r["layer"])
            first, last = rows[0], rows[-1]
            trend = last["macro_f1"] - first["macro_f1"]
            result[mode]["depth_trend"] = round(trend, 4)
            print(
                f"[rollprobe] {mode:8s} depth trend layer {first['layer']} -> "
                f"{last['layer']}: {trend:+.4f}"
            )

    path = os.path.join(args.out, "rollout_probe.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\n[rollprobe] wrote {path}")
    return 0


def _lobo_pred(X, y, books, n_classes, args):
    """Leave-one-book-out, returning the per-record predictions.

    `span_signal_survival.lobo` discards them and returns only the aggregate.
    A PAIRED test needs the predictions themselves, because the two conditions
    must be resampled over the SAME records.
    """
    from span_signal_survival import fit_probe

    pred = np.zeros(len(y), dtype=np.int64)
    for book in np.unique(books):
        test = books == book
        train = ~test
        if test.sum() == 0 or train.sum() == 0:
            continue
        mu = X[train].mean(0, keepdim=True)
        sd = X[train].std(0, keepdim=True).clamp(min=1e-6)
        Z = (X - mu) / sd
        pred[test] = fit_probe(
            Z[train], y[train], Z[test], y[test], n_classes,
            epochs=args.epochs, lr=args.lr, seed=args.seed, device=args.device,
            boots=0, return_pred=True,
        )
    return pred


def cmd_paired(args) -> int:
    """Paired bootstrap of the macro-F1 DIFFERENCE between two conditions.

    ⚠️ Why this exists. The per-layer table reports each condition's own
    bootstrap interval, and it is tempting to call two conditions different
    when those intervals do not overlap. That is the WRONG test: the two
    conditions are measured on the SAME records, so their errors are
    correlated, and non-overlapping marginal intervals are a conservative and
    non-equivalent proxy for a real paired comparison. This resamples records
    ONCE per draw and scores both conditions on the same resample.

    Two comparisons, both paired:

    * ``--vs-control`` — rollout against a control at the SAME layer. Answers
      "does arguing beat reading here?"
    * ``--vs-layer`` — one mode against ITSELF at a reference layer. Answers
      "is the depth climb real?", and with reference layer 0 it prices out the
      completion's own vocabulary, since layer 0 IS those embeddings.
    """
    from span_signal_survival import macro_f1

    base = os.path.join(args.out, args.mode)
    stats = json.load(open(os.path.join(base, "build_stats.json")))
    meta = pd.read_parquet(os.path.join(base, "records.parquet"))
    keep = stats["class_ids"]
    index = {l: i for i, l in enumerate(keep)}
    y = torch.tensor([index[l] for l in meta["label_id"]], dtype=torch.long)
    books = meta["book"].to_numpy()
    true = y.numpy()
    n_classes = len(keep)

    def load(mode, layer):
        path = os.path.join(args.out, mode, "pooled", f"layer{layer:02d}.npy")
        if not os.path.exists(path):
            raise SystemExit(f"not built: {path}")
        other = pd.read_parquet(os.path.join(args.out, mode, "records.parquet"))
        if list(other["record_id"]) != list(meta["record_id"]):
            raise SystemExit(
                f"mode={mode} records do not match mode={args.mode} row for row "
                "— a paired test on mismatched rows is meaningless"
            )
        return torch.from_numpy(np.load(path))

    layers = parse_layers(args.layers) if args.layers else stats["layers_built"]
    rng = np.random.default_rng(args.seed)
    out_rows = []
    for layer in layers:
        pred_a = _lobo_pred(load(args.mode, layer), y, books, n_classes, args)
        if args.vs_control:
            label_b = f"{args.vs_control}@{layer}"
            pred_b = _lobo_pred(load(args.vs_control, layer), y, books, n_classes, args)
        else:
            label_b = f"{args.mode}@{args.vs_layer}"
            pred_b = _lobo_pred(
                load(args.mode, args.vs_layer), y, books, n_classes, args
            )
        a = macro_f1(true, pred_a, n_classes)
        b = macro_f1(true, pred_b, n_classes)
        draws = []
        for _ in range(args.boots):
            i = rng.integers(0, len(true), len(true))
            draws.append(
                macro_f1(true[i], pred_a[i], n_classes)
                - macro_f1(true[i], pred_b[i], n_classes)
            )
        lo, hi = np.percentile(draws, [2.5, 97.5])
        # A paired difference is significant when its OWN interval excludes 0.
        sig = bool(lo > 0 or hi < 0)
        out_rows.append(
            {
                "layer": int(layer),
                "a": f"{args.mode}@{layer}",
                "b": label_b,
                "macro_f1_a": round(a, 4),
                "macro_f1_b": round(b, 4),
                "paired_delta": round(a - b, 4),
                "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4),
                "excludes_zero": sig,
            }
        )
        print(
            f"[paired] {args.mode}@{layer:2d} vs {label_b:14s}  "
            f"{a:.4f} - {b:.4f} = {a - b:+.4f}  "
            f"95% [{lo:+.4f}, {hi:+.4f}]  {'SIGNIFICANT' if sig else 'ns'}",
            flush=True,
        )

    name = (
        f"paired_{args.mode}_vs_{args.vs_control}"
        if args.vs_control
        else f"paired_{args.mode}_vs_layer{args.vs_layer}"
    )
    path = os.path.join(args.out, f"{name}.json")
    with open(path, "w") as fh:
        json.dump(out_rows, fh, indent=2)
    print(f"[paired] wrote {path}")
    return 0


def main() -> int:
    user = os.environ.get("USER", "mwf62")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default=f"/scratch/{user}/sae_rollout_probe")
    common.add_argument("--family", default="L3:tp")
    common.add_argument("--min-count", type=int, default=100)
    common.add_argument("--max-classes", type=int, default=10)
    common.add_argument("--seed", type=int, default=42)

    inputs = argparse.ArgumentParser(add_help=False)
    inputs.add_argument("--rollouts", default=f"{SHARE}/ci_extraction_fiction.parquet")
    inputs.add_argument("--chunks", default=f"{SHARE}/inputs/probe_chunks_labelled.parquet")
    inputs.add_argument("--label-spans", default=f"{SHARE}/inputs/label_spans.parquet")
    inputs.add_argument("--ontology", default=f"{SHARE}/inputs/ontology.parquet")

    b = sub.add_parser("build", parents=[common, inputs])
    b.add_argument("--mode", required=True, choices=MODES)
    b.add_argument("--layers", required=True, help="'1-25:4' or '5,10,25'")
    b.add_argument("--placement", default="truncate", choices=("truncate", "auto"))
    b.add_argument("--max-len", type=int, default=4096)
    b.add_argument("--batch-size", type=int, default=2)
    b.set_defaults(func=cmd_build)

    p = sub.add_parser("probe", parents=[common])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--plateau-width", type=int, default=3)
    p.set_defaults(func=cmd_probe)

    q = sub.add_parser("paired", parents=[common])
    q.add_argument("--mode", default="rollout", choices=MODES)
    q.add_argument("--layers", default="", help="default: every built layer")
    q.add_argument("--vs-control", default="", choices=("", *MODES),
                   help="compare against this mode at the SAME layer")
    q.add_argument("--vs-layer", type=int, default=0,
                   help="compare against THIS mode at this reference layer")
    q.add_argument("--boots", type=int, default=2000)
    q.add_argument("--epochs", type=int, default=60)
    q.add_argument("--lr", type=float, default=1e-3)
    q.add_argument("--device", default="cuda")
    q.set_defaults(func=cmd_paired)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
