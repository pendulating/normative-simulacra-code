"""Poster cut of the main-paper norm-flow map: one novel per figure.

`\\autoref{fig:norm-flow-map}` (`fig_paired_displacement_per_book_contrast_
bycontext_print_governs`) packs eight novels into a 5.5in 4x2 grid. On a poster
each novel gets its own scene instead, authored at its final printed size so
no scaling happens between this script and the board.

Everything is reconstructed from the artifacts `norm_flow_embedding_space.py`
caches, with the same choices that notebook makes for the paper figure:

- flows serialised `noappr`, one `shared` embedding instruction;
- the `governs` norm pool (what R-DIRECT retrieves against);
- pairing = nearest same-novel governing norm by cosine;
- the one shared `contrast` basis, so every scene sits in the same coordinates
  and the scenes are comparable with each other and with the paper panel;
- the seven-context hue assignment, in frequency order, plus neutral `other`.

It reads caches only — no embedding server, no refits — and writes only under
`figures/norm_flow_embedding/poster/`, never into the paper tree. The contrast
layout must already exist (run the notebook once if it does not).

Per the plotting house rules, no caption is rendered into the image; each
figure gets a co-located `.json` with title, caption, label, and tags.

    python notebooks/colm-camera-ready/poster_norm_flow_scenes.py [--width 12]
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from _paths import PROJECT_ROOT

NB_DIR = PROJECT_ROOT / "notebooks/colm-camera-ready"
EMB_DIR = PROJECT_ROOT / "outputs/camera_ready/embeddings"
CACHE_DIR = PROJECT_ROOT / "outputs/camera_ready/projections"
OUT_DIR = NB_DIR / "figures/norm_flow_embedding/poster"

CORPUS, FLOW_TEXT, INSTR, NORM_SET = "fiction10", "noappr", "shared", "governs"
LAYOUT_STEM = f"{CORPUS}_{FLOW_TEXT}_{INSTR}_{NORM_SET}_perbook_contrast"

# Identical to norm_flow_embedding_space.py:197-203 and :2285-2290, so a hue
# means the same thing on the poster as in the paper.
NORM_COLOR = "#4C72B0"
FLOW_COLOR = "#DD8452"
BG_COLOR = "#E8E8E8"
LINK_COLOR = "#6E5B8A"
ARROW_COLOR = "#1F1233"
CONTEXT_HUES = ["#0072B2", "#D55E00", "#009E73", "#B07800",
                "#6A3D9A", "#3E8FC7", "#A64D79"]
OTHER_COLOR = "#B0B0B0"
INK, MUTED = "#222222", "#555555"

# The paper figure's font (norm_flow_embedding_space.py:211-212).
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"]})

# Poster titles use the full title: there is room now, and a reader at a
# poster has not seen the paper's abbreviations.
TITLE = {"Nineteen Eighty-Four": "Nineteen Eighty-Four"}

# Marker areas and line widths in the paper figure were tuned for ~1.3in
# panels (norm_flow_embedding_space.py:1391, :1398, :1419-1453). The poster
# multiplies linear sizes by `k` = panel width / 1.3in, damped: full k^2 area
# scaling would reproduce the paper's overplotting at 8x the size, and the
# extra resolution is the reason to redraw rather than enlarge.
PAPER_PANEL_IN = 1.3
DAMP = 0.55


def slug(title: str) -> str:
    title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def load():
    norms = pd.read_parquet(EMB_DIR / f"{CORPUS}_norms_meta.parquet")
    flows = pd.read_parquet(EMB_DIR / f"{CORPUS}_flows_meta.parquet")
    ne_all = np.load(EMB_DIR / f"{CORPUS}_norms_{INSTR}.npy")
    fe = np.load(EMB_DIR / f"{CORPUS}_flows_{FLOW_TEXT}_{INSTR}.npy")
    assert len(ne_all) == len(norms) and len(fe) == len(flows)

    gov = np.flatnonzero(norms["raz_governs_info_flow"].fillna(False).astype(bool).values)
    ne = ne_all[gov]
    nbook = norms["book_title"].astype(str).values[gov]
    fbook = flows["book_title"].astype(str).values

    xy = np.load(CACHE_DIR / f"{LAYOUT_STEM}.npy")
    meta = json.loads((CACHE_DIR / f"{LAYOUT_STEM}_meta.json").read_text())
    assert xy.shape[0] == len(ne) + len(fe), "contrast cache predates the current pool"

    # Nearest same-novel governing norm (norm_flow_embedding_space.py:990-1000),
    # keyed on title rather than gutenberg_id; the two are 1:1 in fiction10.
    norm_pos = np.full(len(fe), -1)
    for bk in np.unique(fbook):
        fi, ni = np.flatnonzero(fbook == bk), np.flatnonzero(nbook == bk)
        if len(ni):
            norm_pos[fi] = ni[(fe[fi] @ ne[ni].T).argmax(axis=1)]
    assert (norm_pos >= 0).all(), "a novel has flows but no governing norms"

    # Context hue: primary term before the first '/', top 7 by frequency in the
    # governing pool, the rest `other` (norm_flow_embedding_space.py:2269-2279).
    prim = (norms["raz_context"].fillna("(missing)").astype(str).str.strip()
            .str.lower().str.split("/").str[0].str.strip()).values[gov]
    top = list(pd.Series(prim).value_counts().head(7).index)
    ctx = np.where(np.isin(prim, top), prim, "other")
    colors = dict(zip(top, CONTEXT_HUES)) | {"other": OTHER_COLOR}
    return dict(xy=xy, meta=meta, n_norm=len(ne), nbook=nbook, fbook=fbook,
                norm_pos=norm_pos, ctx=ctx, colors=colors)


def check_against_notebook(d):
    """The poster must show the paper's numbers, so fail if they drift."""
    ref = pd.read_csv(NB_DIR / "tables/norm_flow_embedding/displacement_per_book_governs.csv")
    indeg = np.bincount(d["norm_pos"], minlength=d["n_norm"])
    for _, r in ref.iterrows():
        pool = d["nbook"] == r["book"]
        got = (indeg[pool] > 0).mean()
        assert abs(got - r["frac_reached"]) < 1e-9, (r["book"], got, r["frac_reached"])
        assert (d["fbook"] == r["book"]).sum() == r["n_flows"], r["book"]


LEGEND_FONT = [None]  # the legend size the fit settled on, for the log


def scene(bk, d, width, out_stem, with_legend=True):
    k = width / PAPER_PANEL_IN * DAMP
    fs = dict(title=38, axis=26, corner=24, legend=22)
    xy, n_norm = d["xy"], d["n_norm"]
    nxy, fxy = xy[:n_norm], xy[n_norm:]
    indeg = np.bincount(d["norm_pos"], minlength=n_norm)
    reached = indeg > 0
    bk_norm, bk_flow = d["nbook"] == bk, d["fbook"] == bk

    # Fixed layout in inches, saved without a tight bbox, so every scene is
    # exactly the same size and the type is the same size on the board no
    # matter how long the title is or whether the legend is drawn.
    L, R, B, T = 0.85, 0.25, 0.8, 0.95          # y-label, right, x-label, title
    LB = 4.7 if with_legend else 0.0            # legend header band
    pw = width - L - R
    ph = 0.74 * pw
    W, H = width, B + ph + T + LB
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([L / W, B / H, pw / W, ph / H])

    # Shared-basis limits: every scene frames the same region, so positions
    # compare across scenes exactly as they do across the paper's panels.
    pad = 0.03
    lo, hi = xy.min(0), xy.max(0)
    span = hi - lo
    ax.set_xlim(lo[0] - pad * span[0], hi[0] + pad * span[0])
    ax.set_ylim(lo[1] - pad * span[1], hi[1] + pad * span[1])

    ax.scatter(xy[:, 0], xy[:, 1], c=BG_COLOR, s=0.5 * k * k, alpha=0.35,
               linewidths=0, rasterized=True, zorder=1)
    ax.scatter(nxy[bk_norm & ~reached, 0], nxy[bk_norm & ~reached, 1],
               c=NORM_COLOR, s=2.8 * k * k, alpha=0.55, linewidths=0,
               rasterized=True, zorder=2)
    ax.scatter(fxy[bk_flow, 0], fxy[bk_flow, 1], c=FLOW_COLOR, s=3.2 * k * k,
               alpha=0.45, marker="x", linewidths=0.35 * k, rasterized=True, zorder=2)

    fi = np.flatnonzero(bk_flow)
    ax.add_collection(LineCollection(
        np.stack([fxy[fi], nxy[d["norm_pos"][fi]]], axis=1),
        colors=LINK_COLOR, linewidths=0.18 * k, alpha=0.12 if len(fi) < 1500 else 0.08,
        rasterized=True, zorder=3))

    HUB_S0, HUB_K = 3.0, 3.1
    hub = np.flatnonzero(bk_norm & reached)
    hub = hub[np.argsort(-indeg[hub])]
    ax.scatter(nxy[hub, 0], nxy[hub, 1],
               c=[d["colors"][c] for c in d["ctx"][hub]],
               s=(HUB_S0 + HUB_K * np.sqrt(indeg[hub])) * k * k, alpha=0.85,
               linewidths=0.25 * k, edgecolors="white", rasterized=True, zorder=4)

    fc, nc = fxy[bk_flow].mean(0), nxy[bk_norm].mean(0)
    for lw, col, z, ms in ((2.8 * k * 0.75, "white", 5, 15 * k * 0.6),
                           (1.5 * k * 0.75, ARROW_COLOR, 6, 13 * k * 0.6)):
        ax.annotate("", xy=nc, xytext=fc, zorder=z,
                    arrowprops=dict(arrowstyle="-|>", lw=lw, color=col,
                                    shrinkA=0, shrinkB=0, mutation_scale=ms))

    n_pairs = int(bk_flow.sum())
    frac = float(reached[bk_norm].mean())
    plate = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9)
    for x, y, va, ha, txt in (
        (0.015, 0.985, "top", "left", f"{n_pairs:,} flow → norm pairs"),
        (0.015, 0.015, "bottom", "left",
         f"{frac:.0%} of {int(bk_norm.sum())} governing norms retrieved"),
    ):
        ax.text(x, y, txt, transform=ax.transAxes, fontsize=fs["corner"], va=va,
                ha=ha, color=INK, zorder=10, bbox=plate)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)
        sp.set_color("#BBBBBB")
    # Axis names on the figure (house rule: never make the reader guess); the
    # measured variance and effect size live in the caption JSON.
    ax.set_xlabel("flows  ←   norm ↔ flow contrast axis   →  norms",
                  fontsize=fs["axis"], color=MUTED, labelpad=10)
    ax.set_ylabel("leading orthogonal component", fontsize=fs["axis"],
                  color=MUTED, labelpad=10)

    fig.text(L / W, (B + ph + 0.18) / H, TITLE.get(bk, bk), fontsize=fs["title"],
             fontweight="bold", color=INK, va="bottom", ha="left")

    if with_legend:
        # Three stacked rows — context hue, mark encodings, size ramp — each
        # left-aligned with the panel. Kept as separate legends: mixing shape
        # keys with size keys reads as one scale. The header is identical for
        # every novel (global context list, corpus-wide ramp), so the font it
        # settles on is the same on every scene.
        ramp = [v for v in (1, 10, 100, 500) if v <= max(indeg.max(), 1)]

        def build(fsz):
            ms = 0.62 * fsz
            rows = [
                dict(handles=[Line2D([], [], marker="o", ls="none", color=c, ms=ms,
                                     label=lab) for lab, c in d["colors"].items()],
                     ncol=3, title="norm context (norms retrieved by ≥ 1 flow)"),
                dict(handles=[
                    # Column-major fill: marks in column one, lines in two.
                    Line2D([], [], marker="x", ls="none", color=FLOW_COLOR, ms=ms * 0.9,
                           mew=2.2, label="CI flow"),
                    Line2D([], [], marker="o", ls="none", color=NORM_COLOR, ms=ms * 0.7,
                           label="norm never retrieved"),
                    Line2D([], [], color=LINK_COLOR, lw=2.5, label="flow → nearest norm"),
                    Line2D([], [], color=ARROW_COLOR, lw=4.5, label="mean displacement"),
                ], ncol=2, title=None),
                # Keyed to real in-degrees (scatter `s` is area, `ms` diameter).
                dict(handles=[Line2D([], [], marker="o", ls="none", color=CONTEXT_HUES[4],
                                     ms=np.sqrt((HUB_S0 + HUB_K * np.sqrt(v)) * k * k),
                                     label=f"{v:,}") for v in ramp],
                     ncol=len(ramp),
                     title="retrieved norms: area ∝ √(flows retrieving the norm)"),
            ]
            legs, y = [], 1 - 0.1 / H
            for r in rows:
                lg = fig.legend(handles=r["handles"], loc="upper left",
                                bbox_to_anchor=(L / W, y), ncol=r["ncol"],
                                frameon=False, fontsize=fsz, title=r["title"],
                                title_fontsize=fsz, alignment="left",
                                handletextpad=0.35, columnspacing=1.1, borderaxespad=0)
                fig.canvas.draw()
                y = lg.get_window_extent().y0 / fig.bbox.height - 0.18 / H
                legs.append(lg)
            return legs

        right = (W - R) * fig.dpi
        fsz = fs["legend"]
        while True:
            legs = build(fsz)
            if max(lg.get_window_extent().x1 for lg in legs) <= right or fsz <= 16:
                break
            for lg in legs:
                fig.legends.remove(lg)
            fsz -= 1
        assert max(lg.get_window_extent().x1 for lg in legs) <= right, "legend too wide"
        header_y0 = min(lg.get_window_extent().y0 for lg in legs) / fig.dpi
        assert header_y0 >= B + ph + T, f"legend overlaps title ({header_y0:.2f}in)"
        LEGEND_FONT[0] = fsz

    for ext in ("pdf", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=300)
    plt.close(fig)
    return n_pairs, frac


def caption(bk, n_pairs, frac, n_norms, meta):
    return (
        f"Which informational norm each contextual-integrity flow in "
        f"\\textit{{{bk}}} retrieves. Orange crosses are the novel's {n_pairs:,} "
        f"extracted flows; each thin segment joins a flow to the governing norm "
        f"it retrieves (nearest by cosine in the full 4096-dimensional "
        f"Qwen3-Embedding-8B space, same novel only). Retrieved norms are coloured "
        f"by context and sized by how many flows retrieve them; blue dots are "
        f"governing norms no flow retrieves ({frac:.0%} of the novel's {n_norms} "
        f"governing norms are retrieved). The dark arrow runs from the flow "
        f"centroid to the norm centroid. The pooled ten-novel corpus sits behind "
        f"in grey. All scenes share one linear basis, so positions are comparable "
        f"across novels: the horizontal axis is the corpus norm-minus-flow "
        f"contrast direction ({meta['var_x']:.1%} of variance), the vertical the "
        f"leading component orthogonal to it ({meta['var_y']:.1%}). Because the "
        f"horizontal axis is chosen using the norm/flow labels, the left-right "
        f"split and the rightward arrow hold by construction; the separation "
        f"itself is real (Cohen's $d{{=}}{meta['cohens_d']:.1f}$). A segment "
        f"records which norm a flow retrieved, not that the two are close on the "
        f"page."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--width", type=float, default=12.0,
                    help="printed width of one scene, inches (default 12)")
    ap.add_argument("--books", nargs="*", default=None,
                    help="restrict to these titles (default: all ten)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = load()
    check_against_notebook(d)

    for bk in args.books or sorted(np.unique(d["fbook"])):
        n_norms = int((d["nbook"] == bk).sum())
        for with_legend, suffix in ((True, ""), (False, "_nolegend")):
            name = f"poster_norm_flow_{slug(bk)}{suffix}"
            n_pairs, frac = scene(bk, d, args.width, OUT_DIR / name, with_legend)
            (OUT_DIR / f"{name}.json").write_text(json.dumps({
                "plot-title": f"Norm retrieval in {bk}",
                "plot-caption": caption(bk, n_pairs, frac, n_norms, d["meta"]),
                "plot-latex-label": f"fig:poster-norm-flow-{slug(bk).replace('_', '-')}",
                "plot-tags": ["poster", "normative-simulacra", "norm-flow-map",
                              "contrast-basis", "governs", "by-context", slug(bk)],
            }, indent=2, ensure_ascii=False) + "\n")
            print(f"[poster] {OUT_DIR / name}.pdf|.png"
                  + (f"  (legend {LEGEND_FONT[0]}pt)" if with_legend else ""))


if __name__ == "__main__":
    main()
