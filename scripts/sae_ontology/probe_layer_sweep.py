"""Which layer carries the normative signal? Probe every layer and find out.

Why this exists
---------------
Layer 25 was chosen on **residual norm** (2026-08-16 probe P2: layers 21-25 are
the flattest high-norm plateau). Residual norm is a magnitude criterion. It says
nothing about where contextual-integrity information lives, and every result in
this dagspace inherits that one choice. This is the last major design decision
that was never validated against the thing being measured.

The instrument already exists: the span-pooled leave-one-book-out probe from
`span_signal_survival.py` reads **0.174 macro-F1** on `L3:tp` at layer 25. Run
the same probe at every layer and the curve says whether 25 was lucky, unlucky,
or irrelevant.

What it can and cannot settle
-----------------------------
- **Can**: whether a better hook exists. A win redirects the ladder, the span
  SAEs and everything downstream. A null permanently kills "we hooked the wrong
  layer" and leaves only the corpus and `k` as live hypotheses.
- **Cannot**: fix H1. The judge found ZERO `rule` features at every width, and
  that is a fact about what a k=32 dictionary ALLOCATES its capacity to.
  Reconstruction at layer 25 is already 0.991 against a 0.9795 free floor, so
  there is almost no pressure pushing the dictionary past lexical features. A
  better layer raises the ceiling; it does not change that pressure.

Why this is cheap
-----------------
It needs no activation cache. `span_signal_survival.py` pools over the tokens of
each **labelled span**, so the only thing a probe ever reads is ~6,000 pooled
vectors per layer — 92 MB, not the 9.1 GB a full token cache costs per layer.
One forward pass hooks every requested layer at once, pools on the GPU, and
keeps only the pooled result. Rows carrying no labelled span are never forwarded.

⚠️ Truncation and what fits
---------------------------
`truncate_to_hooked_layer` drops every block above the deepest hook, which is
what lets the 12B run on a 24 GB A5000 at layer 25 (26 of 48 blocks). A sweep
whose deepest layer is 47 keeps the whole stack and will NOT fit. Run it in two
passes — `--layers 1-25` truncated, then `--layers 27-47 --placement auto`,
which offloads the overflow to CPU and is slower but correct.

⚠️ The argmax of many noisy estimates is biased upward
------------------------------------------------------
The interval at layer 25 is ±0.011 and there are up to 48 candidates, so the
single best layer will look better than it is. This is the same class of error
that cost this dagspace the "features map to CI concepts" claim and the 0.195
span-probe figure. So this script reports the WHOLE curve with intervals and
scores contiguous PLATEAUS rather than points: a real effect should show up in a
layer and its neighbours, noise should not. Confirm any winner on held-back
books before acting on it.

Run from .venv-vllm025cu129 (Gemma-4 loads nowhere else).

    # pass A — shallow half, truncated, fits on one A5000
    python scripts/sae_ontology/probe_layer_sweep.py build \\
        --layers 1-25:2 --out /scratch/$USER/sae_layers

    # pass B — deep half needs the whole stack
    python scripts/sae_ontology/probe_layer_sweep.py build \\
        --layers 27-47:2 --placement auto --out /scratch/$USER/sae_layers

    python scripts/sae_ontology/probe_layer_sweep.py probe \\
        --out /scratch/$USER/sae_layers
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

from research.dagspaces.sae_ontology.keys import chunk_key_series  # noqa: E402
from research.dagspaces.sae_ontology.stages.activation_cache import (  # noqa: E402
    plan_windows,
    truncate_to_hooked_layer,
)

# The method is IMPORTED, not reimplemented, so a layer-25 row in this sweep is
# comparable to the 0.1739 in span_signal_survival.json by construction.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from span_signal_survival import collect_spans, lobo, macro_f1  # noqa: E402

HOOK_TEMPLATE = "model.language_model.layers.{layer}"
MODEL_DIR = "/share/ju/matt/zoo/models/gemma-4-12B-it"
PHASE_B = "/scratch/{user}/sae_ontology/phase_b"

# The layer-25 result this sweep must reproduce. Not a hard assert — the cache
# stored float16 and this pools from bf16 — but a large gap means the build is
# wrong, not that the layer moved.
LAYER25_REFERENCE = 0.1739


def parse_layers(spec: str) -> list[int]:
    """'1-25:2' -> [1,3,...,25]; '5,10,25' -> [5,10,25]; both may be mixed."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if ":" in part:
            part, step_s = part.split(":", 1)
            step = int(step_s)
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            out.extend(range(lo, hi + 1, step))
        else:
            out.append(int(part))
    return sorted(set(out))


# --------------------------------------------------------------------------- #
# shared: the labelled spans
# --------------------------------------------------------------------------- #

def gather_records(args: argparse.Namespace):
    """The windows, the labelled spans, and the classes — one definition.

    `build` and `baseline` MUST see the same spans in the same order, or the
    baseline is not a control for anything. So neither one builds this itself.
    """
    from transformers import AutoTokenizer

    chunks = pd.read_parquet(args.chunks)
    token_index = pd.read_parquet(args.token_index)
    spans = pd.read_parquet(args.label_spans)
    spans = spans[spans["level"] == args.level]
    if args.family:
        spans = spans[spans["label_id"].str.startswith(args.family)]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    windows, counters = plan_windows(
        tokenizer,
        list(chunks["article_text"]),
        list(chunk_key_series(chunks)),
        context_size=args.context_size,
        drop_partial=True,
    )
    n_rows_index = int(token_index["row"].max()) + 1
    if len(windows) != n_rows_index:
        raise SystemExit(
            f"re-planned {len(windows)} windows but token_index has {n_rows_index} "
            "rows — the window plan does not match the cache the labels were "
            "joined against, so every flat position would be wrong"
        )
    ctx = args.context_size
    token_index = token_index.assign(flat=token_index["row"] * ctx + token_index["pos"])
    records = collect_spans(token_index, spans, ctx, args.min_tokens)
    counts_by_label = Counter(r["label_id"] for r in records)
    onto = pd.read_parquet(args.ontology).set_index("label_id")
    keep = [
        l
        for l, c in counts_by_label.most_common(args.max_classes)
        if c >= args.min_count and str(onto.loc[l, "label_name"]) != "other"
    ]
    records = [r for r in records if r["label_id"] in keep]
    if len(keep) < 2:
        raise SystemExit(f"only {len(keep)} usable classes at {args.level}/{args.family}")
    print(
        f"[layers] {len(windows)} windows match the existing token_index | "
        f"{len(records)} labelled spans | {len(keep)} classes | "
        f"{len({r['book'] for r in records})} books",
        flush=True,
    )
    return windows, records, keep, onto, counters, ctx


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #

def cmd_build(args: argparse.Namespace) -> int:
    from transformers import AutoModelForCausalLM

    layers = parse_layers(args.layers)
    os.makedirs(args.out, exist_ok=True)
    print(f"[layers] {len(layers)} layers: {layers}", flush=True)

    windows, records, keep, onto, counters, ctx = gather_records(args)
    n_spans = len(records)

    # row -> [(span_idx, positions within the row)]
    by_row: dict[int, list[tuple[int, np.ndarray]]] = {}
    for i, rec in enumerate(records):
        flat = rec["flat"].astype(np.int64)
        for row in np.unique(flat // ctx):
            sel = flat[flat // ctx == row]
            by_row.setdefault(int(row), []).append((i, (sel % ctx).astype(np.int64)))
    needed = sorted(by_row)
    print(
        f"[layers] forwarding {len(needed)}/{len(windows)} rows "
        f"({100 * len(needed) / len(windows):.0f}% carry a labelled span)",
        flush=True,
    )

    # ---- the model ------------------------------------------------------------
    truncate = args.placement == "truncate"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        device_map=None if truncate else "auto",
        trust_remote_code=True,
    )
    model.eval()
    d_in = int(model.config.text_config.hidden_size)

    hook_names = {layer: HOOK_TEMPLATE.format(layer=layer) for layer in layers}
    forward_module = model
    if truncate:
        forward_module, _ = truncate_to_hooked_layer(model, max(layers))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        forward_module.to(device)
        print(f"[layers] truncated tower on {device}", flush=True)

    captured: dict[int, torch.Tensor] = {}

    def _make_hook(layer: int):
        def _hook(_m, _a, output):
            captured[layer] = output[0] if isinstance(output, tuple) else output

        return _hook

    handles = [
        model.get_submodule(name).register_forward_hook(_make_hook(layer))
        for layer, name in hook_names.items()
    ]

    sums = {layer: torch.zeros(n_spans, d_in, dtype=torch.float32) for layer in layers}
    hits = torch.zeros(n_spans, dtype=torch.float32)

    started = time.time()
    try:
        with torch.inference_mode():
            for lo in range(0, len(needed), args.batch_size):
                rows = needed[lo : lo + args.batch_size]
                input_ids = torch.tensor(
                    [windows[r].input_ids for r in rows], dtype=torch.long
                ).to(forward_module.device)
                captured.clear()
                forward_module(input_ids=input_ids, use_cache=False)

                b_idx, p_idx, s_idx = [], [], []
                for b, row in enumerate(rows):
                    for span_idx, poss in by_row[row]:
                        b_idx.append(np.full(len(poss), b, dtype=np.int64))
                        p_idx.append(poss)
                        s_idx.append(np.full(len(poss), span_idx, dtype=np.int64))
                b_t = torch.from_numpy(np.concatenate(b_idx))
                p_t = torch.from_numpy(np.concatenate(p_idx))
                s_np = np.concatenate(s_idx)
                # Only the spans this batch touches get a dense buffer, so the
                # scatter is ~10 x d_in rather than n_spans x d_in per layer.
                uniq, inverse = np.unique(s_np, return_inverse=True)
                inv_t = torch.from_numpy(inverse)

                for layer in layers:
                    acts = captured[layer]
                    dev = acts.device
                    vals = acts[b_t.to(dev), p_t.to(dev)].float()
                    buf = torch.zeros(len(uniq), d_in, dtype=torch.float32, device=dev)
                    buf.index_add_(0, inv_t.to(dev), vals)
                    sums[layer][torch.from_numpy(uniq)] += buf.cpu()

                hits.index_add_(
                    0, torch.from_numpy(s_np), torch.ones(len(s_np), dtype=torch.float32)
                )
                # hits counts once per (span, token) pair per batch, and a batch
                # visits a row once, so it ends at the span's true token count.

                if (lo // args.batch_size) % 50 == 0:
                    done = lo + len(rows)
                    rate = done / max(time.time() - started, 1e-6)
                    print(
                        f"[layers] {done}/{len(needed)} rows  {rate:.1f} rows/s",
                        flush=True,
                    )
    finally:
        for handle in handles:
            handle.remove()

    hits = hits.clamp(min=1.0).unsqueeze(1)
    os.makedirs(os.path.join(args.out, "pooled"), exist_ok=True)
    for layer in layers:
        pooled = (sums[layer] / hits).numpy().astype(np.float32)
        np.save(os.path.join(args.out, "pooled", f"layer{layer:02d}.npy"), pooled)

    meta = pd.DataFrame(
        {
            "label_id": [r["label_id"] for r in records],
            "book": [r["book"] for r in records],
            "n_tokens": [len(r["flat"]) for r in records],
        }
    )
    meta.to_parquet(os.path.join(args.out, "spans_meta.parquet"), index=False)
    payload = {
        "layers_built": layers,
        "n_spans": n_spans,
        "d_in": d_in,
        "classes": [str(onto.loc[l, "label_name"]) for l in keep],
        "class_ids": keep,
        "level": args.level,
        "family": args.family,
        "rows_forwarded": len(needed),
        "rows_total": len(windows),
        "placement": args.placement,
        "forward_seconds": round(time.time() - started, 1),
        "planner": counters,
    }
    stats_path = os.path.join(args.out, "build_stats.json")
    if os.path.exists(stats_path):
        # A second pass adds layers; it must not erase the first pass's record.
        prior = json.load(open(stats_path))
        payload["layers_built"] = sorted(set(prior.get("layers_built", [])) | set(layers))
        payload["passes"] = prior.get("passes", []) + [
            {"layers": layers, "placement": args.placement,
             "forward_seconds": payload["forward_seconds"]}
        ]
    else:
        payload["passes"] = [
            {"layers": layers, "placement": args.placement,
             "forward_seconds": payload["forward_seconds"]}
        ]
    with open(stats_path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\n[layers] built {len(layers)} layers in "
          f"{payload['forward_seconds']:.0f}s -> {args.out}/pooled/", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #

def plateau_scores(rows: list[dict], width: int = 3) -> list[dict]:
    """Score every contiguous run of `width` built layers by its mean excess.

    A single layer's point estimate is one draw from an interval of about
    ±0.011, and taking the max over dozens of them is biased upward. A real
    effect should raise a layer AND its neighbours; noise should not. So the
    thing to rank is the plateau, not the point.
    """
    out = []
    for i in range(len(rows) - width + 1):
        window = rows[i : i + width]
        # Adjacent in the BUILT list, whatever the grid. An earlier version
        # required a fixed step and so dropped every window silently once the
        # grid stopped being uniform — the span is reported instead, so a
        # window covering 21-25 is not mistaken for one covering 0-2.
        out.append(
            {
                "layers": [r["layer"] for r in window],
                "span": window[-1]["layer"] - window[0]["layer"],
                "mean_excess": round(float(np.mean([r["excess"] for r in window])), 4),
                "mean_macro_f1": round(float(np.mean([r["macro_f1"] for r in window])), 4),
            }
        )
    out.sort(key=lambda r: -r["mean_excess"])
    return out


def cmd_probe(args: argparse.Namespace) -> int:
    stats = json.load(open(os.path.join(args.out, "build_stats.json")))
    meta = pd.read_parquet(os.path.join(args.out, "spans_meta.parquet"))
    keep = stats["class_ids"]
    label_ix = {l: i for i, l in enumerate(keep)}
    y = torch.tensor([label_ix[l] for l in meta["label_id"]], dtype=torch.long)
    books = meta["book"].values
    n_classes = len(keep)
    shuffled = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(args.seed))]

    pooled_dir = os.path.join(args.out, "pooled")
    layers = sorted(
        int(f[5:7]) for f in os.listdir(pooled_dir) if f.startswith("layer")
    )
    print(
        f"[probe] {len(layers)} layers | {len(y)} spans | {n_classes} classes | "
        f"{len(set(books))} books | leave-one-book-out",
        flush=True,
    )

    rows = []
    for layer in layers:
        X = torch.from_numpy(np.load(os.path.join(pooled_dir, f"layer{layer:02d}.npy")))
        point, lo, hi = lobo(X, y, books, n_classes, args)
        null, _, _ = lobo(X, shuffled, books, n_classes, args)
        row = {
            "layer": layer,
            "macro_f1": round(point, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
            "shuffled": round(null, 4),
            "excess": round(point - null, 4),
        }
        rows.append(row)
        print(
            f"  layer {layer:2d}  macroF1={row['macro_f1']:.4f} "
            f"[{row['ci_lo']:.3f},{row['ci_hi']:.3f}]  shuffled={row['shuffled']:.4f}"
            f"  excess={row['excess']:+.4f}",
            flush=True,
        )

    # The reference number is the L3:tp span-pooled LOBO score. On any other
    # level or family it would compare two different tasks and print a
    # meaningless MISMATCH.
    is_reference_task = stats["level"] == "L3" and stats["family"] == "L3:tp"
    ref = next((r for r in rows if r["layer"] == 25), None) if is_reference_task else None
    check = None
    if not is_reference_task:
        print(
            f"\n[probe] layer-25 check SKIPPED — this is "
            f"{stats['level']}/{stats['family'] or 'all'}, not L3/L3:tp",
            flush=True,
        )
    if ref is not None:
        delta = ref["macro_f1"] - LAYER25_REFERENCE
        check = {
            "layer25_here": ref["macro_f1"],
            "layer25_reference": LAYER25_REFERENCE,
            "delta": round(delta, 4),
            "ok": bool(abs(delta) < 0.02),
        }
        print(
            f"\n[probe] layer-25 check: {ref['macro_f1']:.4f} here vs "
            f"{LAYER25_REFERENCE:.4f} in span_signal_survival.json "
            f"(delta {delta:+.4f}) — {'OK' if check['ok'] else '⚠️ MISMATCH'}",
            flush=True,
        )

    plateaus = plateau_scores(rows, width=args.plateau_width)
    payload = {
        "level": stats["level"],
        "family": stats["family"],
        "cv": "book",
        "n_spans": int(len(y)),
        "classes": stats["classes"],
        "layer25_check": check,
        "plateau_width": args.plateau_width,
        "plateaus": plateaus[:5],
        "layers": rows,
    }
    with open(os.path.join(args.out, "layer_sweep.json"), "w") as fh:
        json.dump(payload, fh, indent=2)

    if plateaus:
        print("\n[probe] best contiguous plateaus (rank on these, not on the argmax):")
        for p in plateaus[:3]:
            print(
                f"  layers {p['layers']}  mean excess {p['mean_excess']:+.4f}  "
                f"mean macro-F1 {p['mean_macro_f1']:.4f}"
            )
    best = max(rows, key=lambda r: r["excess"])
    print(
        f"\n[probe] single best layer is {best['layer']} at excess "
        f"{best['excess']:+.4f} — ⚠️ this is the argmax of {len(rows)} noisy "
        "estimates and is biased upward. Confirm on held-back books before "
        "moving the hook."
    )
    print(f"wrote {args.out}/layer_sweep.json")
    return 0


# --------------------------------------------------------------------------- #
# baseline — the control the layer curve cannot be read without
# --------------------------------------------------------------------------- #

def cmd_baseline(args: argparse.Namespace) -> int:
    """How much of the probe score is just VOCABULARY?

    Why this is not optional. The layer curve falls monotonically with depth and
    peaks at layer 1 — two blocks above the token embedding. A representation
    that shallow has barely been contextualised, so a probe that does BEST there
    is probably reading words, not a normative representation. And the `L3:tp`
    classes are exactly the kind that words give away: `confidentiality` is cued
    by conceal/secret/hide, `public record` by register/record/annals, `consent`
    by permission/allow, `state mandate` by law/warrant/magistrate.

    So the layer curve is uninterpretable until we know what a model-free
    representation of the same spans scores. Two of them here:

    * **`embed_mean`** — mean of the model's own input embeddings over the
      span's tokens. Same 3,840 dimensions, same probe, ZERO contextualisation.
      This is the "layer 0" the sweep cannot hook, because the hook template
      points at block outputs.
    * **`bow_binary`** — which of the K most common tokens the span contains.
      No model at all, not even its embedding geometry.

    If either lands near the layer curve, the curve is a vocabulary curve and no
    hook layer fixes it. If both fall well below it, the layers are adding
    something and the shallow peak needs a different explanation.
    """
    from safetensors import safe_open

    os.makedirs(args.out, exist_ok=True)
    windows, records, keep, onto, _counters, ctx = gather_records(args)
    label_ix = {l: i for i, l in enumerate(keep)}
    y = torch.tensor([label_ix[r["label_id"]] for r in records], dtype=torch.long)
    books = np.array([r["book"] for r in records])
    n_classes = len(keep)

    span_ids: list[np.ndarray] = []
    for rec in records:
        flat = rec["flat"].astype(np.int64)
        span_ids.append(
            np.array(
                [windows[int(f) // ctx].input_ids[int(f) % ctx] for f in flat],
                dtype=np.int64,
            )
        )

    reps: dict[str, torch.Tensor] = {}

    # ---- 1. mean input embedding ---------------------------------------------
    uniq = np.unique(np.concatenate(span_ids))
    with safe_open(f"{MODEL_DIR}/model.safetensors", framework="pt") as handle:
        emb = handle.get_tensor("model.language_model.embed_tokens.weight")
    print(f"[baseline] embedding matrix {tuple(emb.shape)}, {len(uniq)} tokens used",
          flush=True)
    lookup = {int(t): i for i, t in enumerate(uniq)}
    rows = emb[torch.from_numpy(uniq)].float()
    del emb
    reps["embed_mean"] = torch.stack(
        [rows[[lookup[int(t)] for t in ids]].mean(0) for ids in span_ids]
    )

    # ---- 2. bag of words ------------------------------------------------------
    doc_freq = Counter()
    for ids in span_ids:
        doc_freq.update(set(int(t) for t in ids))
    vocab = [t for t, _ in doc_freq.most_common(args.bow_dim)]
    col = {t: i for i, t in enumerate(vocab)}
    bow = torch.zeros(len(records), len(vocab), dtype=torch.float32)
    for i, ids in enumerate(span_ids):
        for t in set(int(t) for t in ids):
            j = col.get(t)
            if j is not None:
                bow[i, j] = 1.0
    reps["bow_binary"] = bow
    print(f"[baseline] bag of words over {len(vocab)} tokens", flush=True)

    # ---- 3. TF-IDF, the FAIR vocabulary baseline ------------------------------
    # `bow_binary` is built badly on purpose-free grounds and understates what
    # vocabulary can do: binary presence loses counts, and capping at the
    # COMMONEST tokens keeps function words while discarding the informative
    # rare ones (conceal, warrant, annals) that actually separate these classes.
    # TF-IDF over everything that occurs at df >= min_df is the honest test.
    df = Counter()
    for ids in span_ids:
        df.update(set(int(t) for t in ids))
    tf_vocab = [t for t, c in df.items() if c >= args.tfidf_min_df]
    tf_col = {t: i for i, t in enumerate(tf_vocab)}
    n_docs = len(records)
    idf = torch.tensor(
        [np.log(n_docs / df[t]) for t in tf_vocab], dtype=torch.float32
    )
    tfidf = torch.zeros(n_docs, len(tf_vocab), dtype=torch.float32)
    for i, ids in enumerate(span_ids):
        counts = Counter(int(t) for t in ids)
        for t, c in counts.items():
            j = tf_col.get(t)
            if j is not None:
                tfidf[i, j] = 1.0 + float(np.log(c))
    tfidf *= idf.unsqueeze(0)
    tfidf /= tfidf.norm(dim=1, keepdim=True).clamp(min=1e-6)
    reps["tfidf"] = tfidf
    print(
        f"[baseline] tf-idf over {len(tf_vocab)} tokens "
        f"(df >= {args.tfidf_min_df} of {len(df)} seen)",
        flush=True,
    )

    shuffled = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(args.seed))]
    results = []
    for name, X in reps.items():
        point, lo, hi = lobo(X, y, books, n_classes, args)
        null, _, _ = lobo(X, shuffled, books, n_classes, args)
        row = {
            "representation": name,
            "dim": int(X.shape[1]),
            "macro_f1": round(point, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
            "shuffled": round(null, 4),
            "excess": round(point - null, 4),
        }
        results.append(row)
        print(
            f"  {name:12s} dim={row['dim']:5d}  macroF1={row['macro_f1']:.4f} "
            f"[{row['ci_lo']:.3f},{row['ci_hi']:.3f}]  shuffled={row['shuffled']:.4f}"
            f"  excess={row['excess']:+.4f}",
            flush=True,
        )

    payload = {
        "level": args.level,
        "family": args.family,
        "cv": "book",
        "n_spans": int(len(y)),
        "classes": [str(onto.loc[l, "label_name"]) for l in keep],
        "results": results,
    }
    with open(os.path.join(args.out, "layer_baselines.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out}/layer_baselines.json")
    return 0


# --------------------------------------------------------------------------- #

def main() -> int:
    user = os.environ.get("USER", "mwf62")
    phase_b = PHASE_B.format(user=user)

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default=f"/scratch/{user}/sae_layers")
    common.add_argument("--level", default="L3")
    common.add_argument("--family", default="L3:tp")
    common.add_argument("--min-tokens", type=int, default=3)
    common.add_argument("--min-count", type=int, default=100)
    common.add_argument("--max-classes", type=int, default=10)
    common.add_argument("--seed", type=int, default=42)

    b = sub.add_parser("build", parents=[common])
    b.add_argument("--layers", required=True, help="'1-25:2' or '5,10,25' or both")
    b.add_argument(
        "--placement",
        default="truncate",
        choices=("truncate", "auto"),
        help="truncate drops every block above the deepest hook and is what "
        "lets the 12B fit a 24 GB card — but only for a shallow sweep. A sweep "
        "reaching layer 47 keeps the whole stack; use auto, which offloads the "
        "overflow to CPU.",
    )
    b.add_argument("--chunks", default=f"{phase_b}/probe_chunks_labelled.parquet")
    b.add_argument("--label-spans", default=f"{phase_b}/label_spans.parquet")
    b.add_argument("--ontology", default=f"{phase_b}/ontology.parquet")
    b.add_argument("--token-index", default=f"/scratch/{user}/sae_probe/token_index.parquet")
    b.add_argument("--context-size", type=int, default=512)
    b.add_argument("--batch-size", type=int, default=4)
    b.set_defaults(func=cmd_build)

    p = sub.add_parser("probe", parents=[common])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--plateau-width", type=int, default=3)
    p.set_defaults(func=cmd_probe)

    n = sub.add_parser("baseline", parents=[common])
    n.add_argument("--chunks", default=f"{phase_b}/probe_chunks_labelled.parquet")
    n.add_argument("--label-spans", default=f"{phase_b}/label_spans.parquet")
    n.add_argument("--ontology", default=f"{phase_b}/ontology.parquet")
    n.add_argument("--token-index", default=f"/scratch/{user}/sae_probe/token_index.parquet")
    n.add_argument("--context-size", type=int, default=512)
    n.add_argument("--bow-dim", type=int, default=4096)
    n.add_argument("--tfidf-min-df", type=int, default=3,
                   help="drop tokens seen in fewer than this many spans — a "
                        "wide sparse matrix against ~4,000 training rows "
                        "overfits, which would UNDERSTATE the baseline")
    n.add_argument("--epochs", type=int, default=60)
    n.add_argument("--lr", type=float, default=1e-3)
    n.add_argument("--device", default="cuda")
    n.set_defaults(func=cmd_baseline)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
