"""What does each SAE feature detect? Max-activating examples against the ontology.

Why top activations rather than the full support
------------------------------------------------
Token-level precision against span labels caps at about 0.23: a norm snippet is
~30 tokens wide and a feature fires on one or two of them, so every other token
in the span counts as a miss and F1 ranks everything near zero. A feature's
meaning lives at its peak. So we keep each feature's strongest activations, read
off the ontology labels of those positions, and report the modal label with its
share and its lift over that label's base rate.

Three traps this file exists to avoid
-------------------------------------
1. **`save_inference_model` does not reproduce BatchTopK sparsity.** A loaded
   SAE returns every feature positive on every token. Top-k is imposed here
   explicitly rather than trusted.
2. **Never score a residual stream by cosine or explained variance.**
   cos(x, dataset mean) is 0.9804 on this stream, so both are ~free.
3. **Shares and lifts need a null.** The label distribution is severely
   imbalanced — most nineteenth-century fiction sits in a handful of social
   contexts, so a feature can score a high share on L1 by firing anywhere.
   `--null-shifts`
   re-scores the same top activations against positions rotated through the
   corpus, which holds every label's base rate and run structure fixed while
   destroying the link to the feature. Anything a feature does that the null
   also does is not a finding. Each draw rotates every feature by its own
   random offset (`--null-seed` makes a rerun reproduce them exactly), and
   the summary reports the null's SD, an empirical p-value and a z next to
   its mean — three deterministic draws with no dispersion reported proved
   nothing.

Run from .venv-sae-cu129.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# torch / datasets / sae_lens are imported lazily inside main(). This module
# also hosts the pure null-sampling and statistics helpers that the test
# suite exercises in environments without the SAE stack.

# The prose ontology's levels. Reassigned in main() from whatever levels the
# ontology actually carries, so the same scorer reads rollout label families
# (RTP / GTP / RAP) without a fork.
LEVELS = ("L1", "L2", "L3")


def bh_discoveries(pvalues: np.ndarray, q: float) -> int:
    """Benjamini-Hochberg count at false-discovery rate ``q``.

    Counting is enough — the ranked list itself is in the parquet. BH rather
    than Bonferroni because the tests are neither independent nor few: one
    feature contributes a test for every label its top activations touch.
    """
    if not len(pvalues):
        return 0
    ordered = np.sort(pvalues)
    m = len(ordered)
    passing = np.nonzero(ordered <= q * np.arange(1, m + 1) / m)[0]
    return int(passing[-1] + 1) if len(passing) else 0


def sample_null_fracs(rng: np.random.Generator, n_features: int) -> np.ndarray:
    """One draw of per-feature rotation fractions, uniform over (0, 1).

    The old schedule cycled fixed fracs ``(j+1)/(N+1)`` across draws: with the
    default of 3 shifts that was three deterministic rotations and no
    dispersion to report. Each draw now samples an independent fraction for
    EVERY feature from a seeded generator, over the same range that schedule
    discretised. The endpoints are excluded because frac=0 and frac=1 both
    step a window onto itself (``step = len(peers)``), which would make the
    "null" an exact copy of the observed statistic.
    """
    return np.clip(rng.uniform(0.0, 1.0, size=n_features), 1e-9, 1.0 - 1e-9)


def sample_null_shifts(rng: np.random.Generator, n_features: int, n_tokens: int) -> np.ndarray:
    """One draw of per-feature cyclic shifts for the GLOBAL null.

    Same shift mechanics as ever — ``(position + shift) % n_tokens`` — but
    the shift is drawn per feature instead of cycling the deterministic
    schedule. Minimum 1: shift=0 would leave positions untouched.
    """
    steps = (n_tokens * sample_null_fracs(rng, n_features)).astype(np.int64)
    return np.maximum(steps, 1)


def null_stats(observed: float, draws) -> dict:
    """Mean/SD/p_emp/z of one statistic against its null draws.

    ``p_emp`` is the fraction of null draws at least as extreme as the
    observed value; ``z`` standardises the observation against the null's own
    dispersion and is None when every draw landed on the same value (SD=0
    makes z undefined, not zero).
    """
    arr = np.asarray(list(draws), dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"null_mean": 0.0, "null_sd": 0.0, "p_emp": 1.0, "z": None,
                "n_null_draws": 0}
    mean = float(arr.mean())
    sd = float(arr.std())
    p_emp = float(np.mean(arr >= observed))
    z = (float(observed) - mean) / sd if sd > 0 else None
    return {
        "null_mean": round(mean, 4),
        "null_sd": round(sd, 4),
        "p_emp": round(p_emp, 4),
        "z": None if z is None else round(z, 4),
        "n_null_draws": n,
    }


def build_position_labels(
    token_index: pd.DataFrame,
    spans: pd.DataFrame,
    ctx: int,
    n_tokens: int,
    *,
    match: str = "containment",
    min_overlap: float = 0.5,
) -> tuple[dict[int, list[str]], dict[str, float], dict[str, int]]:
    """Map each cached position to the ontology labels covering it.

    Returns the position lookup, each label's rate over ALL cached positions
    (what lift divides by), and each label's raw covered-position count (what the
    per-feature binomial test needs, conditioned on labelled positions).

    ``match`` picks how a position counts as covered:

    * ``containment`` — the position's characters fall inside the label span.
      Correct when a position is ONE TOKEN, which is smaller than any label.
    * ``overlap`` — the position and the label span overlap by at least
      ``min_overlap`` of the position's width. ⚠️ REQUIRED for a SPAN cache: a
      pooled window is about the size of a labelled span, so containment is
      almost never satisfied and would silently report no labels at all.
    """
    token_index = token_index.assign(flat=token_index["row"] * ctx + token_index["pos"])
    groups = {k: g for k, g in token_index.groupby("chunk_key", sort=False)}
    pos_labels: dict[int, list[str]] = {}
    counts: Counter = Counter()
    for chunk_key, chunk_spans in spans.groupby("chunk_key", sort=False):
        g = groups.get(chunk_key)
        if g is None:
            continue
        starts = g["char_start"].values
        ends = g["char_end"].values
        flat = g["flat"].values
        widths = np.maximum(ends - starts, 1)
        for span in chunk_spans.itertuples():
            if match == "overlap":
                shared = np.minimum(ends, span.char_end) - np.maximum(starts, span.char_start)
                covered = (shared / widths) >= min_overlap
            else:
                covered = (starts >= span.char_start) & (ends <= span.char_end)
            if not covered.any():
                continue
            for p in flat[covered]:
                pos_labels.setdefault(int(p), []).append(span.label_id)
            counts[span.label_id] += int(covered.sum())
    base = {label: c / n_tokens for label, c in counts.items()}
    return pos_labels, base, dict(counts)


class WithinBookRotation:
    """Move every position to another window OF THE SAME BOOK.

    The global rotation null is too blunt for this corpus. A feature whose top
    activations all sit in one passage picks up whatever that passage is labelled
    with, and rotating it into a random other passage reproduces that effect —
    so the global null and the observed counts both measure chunk-locality, and
    they cancel. Holding the book fixed and moving only the window asks the
    sharper question: within a book, does the feature find THIS label rather
    than the book's labels in general?

    This is the same shape of null the grounding and gold-validity analyses in
    this project already use.
    """

    def __init__(self, token_index: pd.DataFrame, ctx: int, n_rows: int) -> None:
        rows = token_index[["row", "chunk_key"]].drop_duplicates("row")
        book = rows["chunk_key"].str.split(":").str[0]
        self.ctx = ctx
        self.row_book = np.full(n_rows, -1, dtype=np.int64)
        self.row_rank = np.zeros(n_rows, dtype=np.int64)
        self.book_rows: list[np.ndarray] = []
        for code, (_, group) in enumerate(rows.assign(book=book).groupby("book", sort=True)):
            r = np.sort(group["row"].values)
            self.book_rows.append(r)
            self.row_book[r] = code
            self.row_rank[r] = np.arange(len(r))

    def __call__(self, flat: int, frac: float) -> int:
        row, pos = divmod(flat, self.ctx)
        code = self.row_book[row] if row < len(self.row_book) else -1
        if code < 0:
            return flat
        peers = self.book_rows[code]
        step = max(1, int(len(peers) * frac))
        return int(peers[(self.row_rank[row] + step) % len(peers)]) * self.ctx + pos


def modal_labels(
    top_val: np.ndarray,
    top_pos: np.ndarray,
    pos_labels: dict[int, list[str]],
    base: dict[str, float],
    *,
    topn: int,
    min_labelled: int,
    shift: "int | np.ndarray" = 0,
    n_tokens: int = 0,
    rotation: "WithinBookRotation | None" = None,
    frac: "float | np.ndarray" = 0.0,
    book_of: np.ndarray | None = None,
) -> pd.DataFrame:
    """Modal ontology label among each feature's top activations.

    ``shift`` rotates positions through the whole corpus; ``rotation``+``frac``
    rotates them within their own book. Either one is a null: the same features,
    the same label base rates, no real correspondence. Both accept a per-feature
    ARRAY of offsets, so each feature rotates by its own draw instead of every
    feature sharing one deterministic offset.

    ``book_of`` adds the spread diagnostic — how many distinct books a feature's
    top activations come from. A feature that fires in one passage only cannot
    be said to detect a concept, however clean its label looks.
    """
    rows = []
    ctx = rotation.ctx if rotation is not None else 1
    for feature in range(top_val.shape[1]):
        if top_val[0, feature] <= 0:
            continue
        # This feature's own null offset for the draw (scalar keeps the
        # observed-statistic path unchanged).
        f_shift = shift[feature] if isinstance(shift, np.ndarray) else shift
        f_frac = frac[feature] if isinstance(frac, np.ndarray) else frac
        counts: Counter = Counter()
        n_labelled = 0
        books: set[int] = set()
        for r in range(topn):
            if top_val[r, feature] <= 0:
                continue
            p = int(top_pos[r, feature])
            if f_shift:
                p = (p + int(f_shift)) % n_tokens
            elif rotation is not None and f_frac:
                p = rotation(p, float(f_frac))
            if book_of is not None:
                row = p // ctx if ctx > 1 else 0
                if row < len(book_of) and book_of[row] >= 0:
                    books.add(int(book_of[row]))
            labels = pos_labels.get(p)
            if labels:
                n_labelled += 1
                counts.update(set(labels))
        if n_labelled < min_labelled:
            continue
        for label, c in counts.items():
            share = c / n_labelled
            rows.append(
                {
                    "feature": feature,
                    "label_id": label,
                    "share": share,
                    "hits": c,
                    "n_labelled": n_labelled,
                    "n_books": len(books),
                    "lift": share / max(base.get(label, 1e-9), 1e-9),
                    "peak": int(top_pos[0, feature]),
                    "peak_val": float(top_val[0, feature]),
                }
            )
    return pd.DataFrame(rows)


def level_counts(df: pd.DataFrame, share: float, lift: float) -> dict[str, int]:
    """Features that are SPECIFIC to a label at each ontology level."""
    out = {}
    for level in LEVELS:
        sub = df[(df["level"] == level) & (df["share"] >= share) & (df["lift"] >= lift)]
        sub = sub[sub["label_name"] != "other"]
        out[level] = int(sub["feature"].nunique())
    return out


# A loose gate does not survive the null. At share >= 0.5 and lift >= 2, the
# rotation control reaches 82 of the 108 "specific" L1 features — that gate
# mostly measures how common a label is. The grid is
# reported at several gates so the reading is taken where the null is near zero,
# not where it flatters.
GATES = ((0.5, 2.0), (0.7, 5.0), (0.8, 10.0), (0.9, 25.0))


def main() -> int:
    import torch
    from datasets import load_from_disk

    ap = argparse.ArgumentParser()
    for field in ("sae", "cache", "token-index", "label-spans", "ontology", "chunks", "out"):
        ap.add_argument(f"--{field}", required=True)
    ap.add_argument("--hook", default="model.language_model.layers.25")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--topn", type=int, default=64)
    ap.add_argument("--show", type=int, default=8)
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--lift", type=float, default=2.0)
    ap.add_argument("--null-shifts", type=int, default=100,
                    help="null draws. 3 deterministic rotations could not "
                    "support a mean-vs-SD reading; 100 can.")
    ap.add_argument("--null-seed", type=int, default=0,
                    help="seeds the dedicated generator that draws each "
                    "null's per-feature rotation offsets; a rerun with the "
                    "same seed reproduces the same nulls")
    ap.add_argument("--fdr", type=float, default=0.01)
    ap.add_argument("--match", default="containment", choices=("containment", "overlap"),
                    help="overlap is REQUIRED for a span cache — see build_position_labels")
    ap.add_argument("--min-overlap", type=float, default=0.5)
    ap.add_argument(
        "--null",
        default="within_book",
        choices=("within_book", "global", "label_permute"),
        help="within_book/global rotate POSITIONS. label_permute reassigns "
        "LABELS across documents instead — the matching null when a label "
        "spans a whole document, where rotating a position inside it lands on "
        "the same label every time (rollout attributes, see rollout_labels.py).",
    )
    ap.add_argument("--min-books", type=int, default=3,
                    help="a feature must span this many books to count as bound")
    ap.add_argument(
        "--reuse",
        action="store_true",
        help="re-score from a previous run's top_val/top_pos and skip the GPU pass",
    )
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    val_path = os.path.join(args.out, "top_val.npy")
    pos_path = os.path.join(args.out, "top_pos.npy")
    reuse = args.reuse and os.path.exists(val_path) and os.path.exists(pos_path)

    ds = load_from_disk(args.cache)
    ctx = len(ds[0]["token_ids"])
    n_tokens = len(ds) * ctx

    if reuse:
        tv = np.load(val_path)
        tp = np.load(pos_path)
        d_sae = tv.shape[1]
        print(f"d_sae={d_sae} | reusing cached top activations from {args.out}", flush=True)
    else:
        from sae_lens import SAE

        sae = SAE.load_from_disk(args.sae, device="cuda")
        d_sae, d_in = sae.cfg.d_sae, sae.cfg.d_in
        print(
            f"d_sae={d_sae} | {n_tokens} probe tokens | top-{args.topn} per feature "
            f"| k={args.k} imposed at encode",
            flush=True,
        )

        # ---- running top-N activating positions per feature ------------------
        top_val = torch.full((args.topn, d_sae), -1e9, device="cuda")
        top_pos = torch.zeros((args.topn, d_sae), dtype=torch.long, device="cuda")
        batch = 16
        for lo in range(0, len(ds), batch):
            x = torch.tensor(ds[lo : lo + batch][args.hook], dtype=torch.float32)
            x = x.cuda().reshape(-1, d_in)
            with torch.no_grad():
                f = sae.encode(x)
                thr = f.topk(args.k, dim=-1).values[:, -1:]
                f = torch.where(f >= thr, f, torch.zeros_like(f))
            keep = min(args.topn, f.shape[0])
            v, i = f.topk(keep, dim=0)
            cat_v = torch.cat([top_val, v], 0)
            cat_p = torch.cat([top_pos, i + lo * ctx], 0)
            sel = cat_v.topk(args.topn, dim=0)
            top_val = sel.values
            top_pos = torch.gather(cat_p, 0, sel.indices)
            del x, f, v, i, cat_v, cat_p
        tv = top_val.cpu().numpy()
        tp = top_pos.cpu().numpy()
        np.save(val_path, tv)
        np.save(pos_path, tp)
        del sae, top_val, top_pos
        torch.cuda.empty_cache()
    print("building the label lookup", flush=True)

    token_index = pd.read_parquet(args.token_index)
    spans = pd.read_parquet(args.label_spans)
    onto = pd.read_parquet(args.ontology).set_index("label_id")
    global LEVELS
    present = tuple(sorted(str(x) for x in onto["level"].dropna().unique()))
    if present:
        LEVELS = present
    pos_labels, base, label_counts = build_position_labels(
        token_index, spans, ctx, n_tokens,
        match=args.match, min_overlap=args.min_overlap,
    )
    print(f"labelled positions {len(pos_labels)} | labels {len(base)}", flush=True)

    def decorate(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.assign(level="?", label_name="", base_rate=0.0)
        df = df.copy()
        df["level"] = df["label_id"].map(
            lambda l: onto.loc[l, "level"] if l in onto.index else "?"
        )
        df["label_name"] = df["label_id"].map(
            lambda l: str(onto.loc[l, "label_name"]) if l in onto.index else l
        )
        df["base_rate"] = df["label_id"].map(lambda l: base.get(l, 0.0))
        return df

    n_rows = len(ds)
    rotation = WithinBookRotation(token_index, ctx, n_rows)
    book_of = rotation.row_book
    min_labelled = args.topn // 4
    df = decorate(
        modal_labels(
            tv,
            tp,
            pos_labels,
            base,
            topn=args.topn,
            min_labelled=min_labelled,
            rotation=rotation,
            book_of=book_of,
        )
    )
    # ---- the per-feature test -------------------------------------------------
    # A gate on share and lift is a blunt instrument: it cannot tell 8 hits out
    # of 16 labelled positions from 47 out of 64. The binomial tail can. Under
    # the null a feature's top activations are placed at random among labelled
    # positions, so its modal label should appear at that label's rate among
    # labelled positions.
    from scipy.stats import binom

    n_lab_pos = max(len(pos_labels), 1)
    p_lab = {label: c / n_lab_pos for label, c in label_counts.items()}

    def add_pvalues(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame.assign(p_value=1.0)
        p = frame["label_id"].map(lambda l: min(max(p_lab.get(l, 1e-9), 1e-12), 1.0)).values
        return frame.assign(
            p_value=binom.sf(frame["hits"].values - 1, frame["n_labelled"].values, p)
        )

    df = add_pvalues(df)
    df.to_parquet(os.path.join(args.out, "top_activation_labels.parquet"), index=False)

    # ---- the null ------------------------------------------------------------
    # One dedicated generator, seeded by --null-seed: the draws must neither
    # depend on nor disturb any other consumer of randomness, and a rerun with
    # the same seed reproduces the same offsets exactly.
    null_rng = np.random.default_rng(args.null_seed)
    print(
        f"[null] mode={args.null} draws={args.null_shifts} seed={args.null_seed} "
        "(random per-feature rotation offsets)",
        flush=True,
    )

    def null_frame(j: int) -> pd.DataFrame:
        """One null draw, in whichever mode `--null` selects."""
        if args.null == "label_permute":
            # Same spans, same geometry, labels dealt to other documents.
            rng = np.random.default_rng(1000 + j)
            docs = spans["chunk_key"].unique()
            mapping = dict(zip(docs, rng.permutation(docs)))
            shuffled = spans.assign(chunk_key=spans["chunk_key"].map(mapping))
            null_pos, null_base, _ = build_position_labels(
                token_index, shuffled, ctx, n_tokens
            )
            return modal_labels(
                tv, tp, null_pos, null_base, topn=args.topn,
                min_labelled=min_labelled, rotation=rotation, book_of=book_of,
            )
        if args.null == "global":
            return modal_labels(
                tv, tp, pos_labels, base, topn=args.topn, min_labelled=min_labelled,
                shift=sample_null_shifts(null_rng, d_sae, n_tokens),
                n_tokens=n_tokens, rotation=rotation, book_of=book_of,
            )
        return modal_labels(
            tv, tp, pos_labels, base, topn=args.topn, min_labelled=min_labelled,
            rotation=rotation, frac=sample_null_fracs(null_rng, d_sae), book_of=book_of,
        )

    null_dfs = [add_pvalues(decorate(null_frame(j))) for j in range(args.null_shifts)]

    # BH is applied over ALL pairs at once, then attributed by level — running
    # it per level would let a level with few tests keep weak discoveries.
    def discoveries(frame: pd.DataFrame) -> dict[str, int]:
        if frame.empty:
            return {level: 0 for level in LEVELS}
        # A feature confined to one book cannot be said to detect a concept —
        # it detects a passage. The BH pool is filtered before ranking so those
        # do not consume the FDR budget either.
        frame = frame[frame["n_books"] >= args.min_books]
        if frame.empty:
            return {level: 0 for level in LEVELS}
        n_keep = bh_discoveries(frame["p_value"].values, args.fdr)
        kept = frame.nsmallest(n_keep, "p_value") if n_keep else frame.iloc[:0]
        kept = kept[kept["label_name"] != "other"]
        return {
            level: int(kept[kept["level"] == level]["feature"].nunique()) for level in LEVELS
        }

    spread = df.drop_duplicates("feature")["n_books"]
    print(
        f"\nbooks per feature among its top-{args.topn}: median {spread.median():.0f}, "
        f">= {args.min_books} books: {int((spread >= args.min_books).sum())}/{len(spread)}"
    )

    def per_level_null_stats(stat_fn, observed_by_level: dict) -> dict:
        """Per-level null mean/SD/p_emp/z for one statistic over all draws."""
        draws = [stat_fn(n) for n in null_dfs]
        return {
            level: null_stats(observed_by_level[level], [d[level] for d in draws])
            for level in LEVELS
        }

    found = discoveries(df)
    found_stats = per_level_null_stats(discoveries, found)
    # Backward-compatible key: unchanged shape (level -> rounded mean).
    found_null = {
        level: round(found_stats[level]["null_mean"], 1) for level in LEVELS
    }
    print(
        f"features bound to a label at FDR {args.fdr}, spanning >= {args.min_books} "
        f"books (observed / {args.null} null mean±sd | p_emp):"
    )
    print(
        "  "
        + "  ".join(
            f"{level}={found[level]}/{found_null[level]}"
            f"±{found_stats[level]['null_sd']:.1f}"
            f"|p={found_stats[level]['p_emp']:.2f}"
            for level in LEVELS
        )
    )

    grid = {}
    print(f"\nfeature-label pairs from top activations: {len(df)}")
    print("specific features per level, observed vs the rotation null:")
    print(f"{'gate':>16}" + "".join(f"{level:>16}" for level in LEVELS))
    for share, lift in GATES:
        observed_gate = level_counts(df, share, lift)
        gate_stats = per_level_null_stats(
            lambda frame: level_counts(frame, share, lift), observed_gate
        )
        null = {
            level: round(gate_stats[level]["null_mean"], 1) for level in LEVELS
        }
        grid[f"share>={share},lift>={lift}"] = {
            "observed": observed_gate,
            "null": null,
            "null_sd": {level: gate_stats[level]["null_sd"] for level in LEVELS},
            "p_emp": {level: gate_stats[level]["p_emp"] for level in LEVELS},
            "z": {level: gate_stats[level]["z"] for level in LEVELS},
            "n_null_draws": len(null_dfs),
        }
        print(
            f"  s>={share} L>={lift:<5.0f}"
            + "".join(
                f"{observed_gate[level]:>9d} ({null[level]:>4}"
                f"±{gate_stats[level]['null_sd']:.1f})"
                for level in LEVELS
            )
        )
    observed = level_counts(df, args.share, args.lift)
    null_mean = grid.get(f"share>={args.share},lift>={args.lift}", {}).get("null", {})
    specific_stats = per_level_null_stats(
        lambda frame: level_counts(frame, args.share, args.lift), observed
    )

    # ---- the evidence --------------------------------------------------------
    chunks = pd.read_parquet(args.chunks)
    chunks["chunk_key"] = (
        chunks["gutenberg_id"].astype(str) + ":" + chunks["chunk_id"].astype(str)
    )
    text_of = chunks.set_index("chunk_key")["article_text"].to_dict()
    by_flat = token_index.assign(
        flat=token_index["row"] * ctx + token_index["pos"]
    ).set_index("flat")

    def snippet(flat: int, width: int = 70) -> str:
        if flat not in by_flat.index:
            return ""
        row = by_flat.loc[flat]
        text = text_of.get(row["chunk_key"], "")
        s, e = int(row["char_start"]), int(row["char_end"])
        return (
            text[max(0, s - width) : s]
            + "[["
            + text[s:e]
            + "]]"
            + text[e : min(len(text), e + width)]
        ).replace("\n", " ")

    titles = {
        "L1": "CONTEXTS (L1)",
        "L2": "NORMS (L2)", "L3": "FLOW SLOTS (L3)",
        "RTP": "the MODEL'S OWN transmission principle (RTP)",
        "GTP": "the ONTOLOGY's transmission principle (GTP)",
        "RAP": "the model's APPROPRIATENESS verdict (RAP)",
    }
    for level in LEVELS:
        title = titles.get(level, level)
        sub = df[(df["level"] == level) & (df["share"] >= args.share) & (df["lift"] >= args.lift)]
        sub = sub[sub["label_name"] != "other"]
        sub = sub.sort_values(["share", "lift"], ascending=False).drop_duplicates("label_name")
        if not len(sub):
            continue
        print("\n" + "=" * 78 + f"\n  FEATURES DETECTING {title}\n" + "=" * 78)
        for r in sub.head(args.show).itertuples():
            print(
                f"\nfeature {r.feature:5d}  {r.share:.0%} of its top-{args.topn} "
                f"activations are in '{r.label_name[:60]}'  "
                f"(base {r.base_rate:.1%}, lift {r.lift:.0f}x)"
            )
            for j in np.argsort(-tv[:, r.feature])[:3]:
                if tv[j, r.feature] <= 0:
                    continue
                print(f"   {tv[j, r.feature]:6.2f}  ...{snippet(int(tp[j, r.feature]))}...")

    summary = {
        "sae": args.sae,
        "d_sae": int(d_sae),
        "probe_tokens": n_tokens,
        "pairs": int(len(df)),
        "share_gate": args.share,
        "lift_gate": args.lift,
        "specific_features": observed,
        "specific_features_null": null_mean,
        # Null dispersion and significance, per level. The flat *_null keys
        # above keep their original level->mean shape for backward
        # compatibility; these carry what the mean alone never did.
        "specific_features_null_sd": {
            level: specific_stats[level]["null_sd"] for level in LEVELS
        },
        "specific_features_p_emp": {
            level: specific_stats[level]["p_emp"] for level in LEVELS
        },
        "specific_features_z": {
            level: specific_stats[level]["z"] for level in LEVELS
        },
        "gate_grid": grid,
        "fdr": args.fdr,
        "bound_features": found,
        "bound_features_null": found_null,
        "bound_features_null_sd": {
            level: found_stats[level]["null_sd"] for level in LEVELS
        },
        "bound_features_p_emp": {
            level: found_stats[level]["p_emp"] for level in LEVELS
        },
        "bound_features_z": {
            level: found_stats[level]["z"] for level in LEVELS
        },
        "n_null_draws": int(args.null_shifts),
        "null_seed": int(args.null_seed),
        "labelled_positions": len(pos_labels),
    }
    with open(os.path.join(args.out, "interpret_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\nDONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
