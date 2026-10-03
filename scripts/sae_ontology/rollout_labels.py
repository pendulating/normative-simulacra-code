"""Stage R3: label the rollouts, in the schema the scorers already read.

Where labels come from now
--------------------------
On prose, a label was a located snippet — a char span inside the passage. A
rollout has no such spans: the CI attributes belong to the WHOLE argument. So
each completion becomes one span per attribute, and the unit of analysis moves
from "a token inside a norm sentence" to "a token inside a rollout that reached
this conclusion".

Three label families, deliberately kept apart:

* `RTP:` — the transmission principle the MODEL named in its own extraction.
  What it thinks the passage is about.
* `GTP:` — the transmission principle the ONTOLOGY records for the same chunk.
  What the corpus says the passage is about. The two disagreeing is a finding,
  not a bug — see the gold-validity work.
* `RAP:` — the appropriateness verdict the model reached.

⚠️ Because a label now spans the whole completion, the within-book rotation null
is no longer sufficient on its own: rotating inside one rollout lands on the
same label every time. Score these with `--null label_permute`, which reassigns
attributes across rollouts and is the matching null for a rollout-level
attribute.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from collections import Counter

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from dagspaces.common.stage_utils import extract_last_json  # noqa: E402


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")[:60]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--cache-dir", required=True, help="stage R2 output")
    ap.add_argument("--gold-spans", default="", help="phase-B label_spans.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-mentions", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rollouts = pd.read_parquet(args.rollouts)
    texts = pd.read_parquet(os.path.join(args.cache_dir, "rollout_texts.parquet"))
    length_of = {
        f"{r.gutenberg_id}:{r.chunk_id}": len(str(r.article_text))
        for r in texts.itertuples()
    }

    # ---- gold principles for the source chunk --------------------------------
    gold_by_chunk: dict[str, set[str]] = {}
    if args.gold_spans:
        gold = pd.read_parquet(args.gold_spans)
        gold = gold[gold["label_id"].str.startswith("L3:tp")]
        for row in gold.itertuples():
            gold_by_chunk.setdefault(row.chunk_key, set()).add(
                row.label_id.split(":")[-1]
            )

    spans, names = [], {}
    parsed_ok = 0
    for rec in rollouts.to_dict("records"):
        record_id = str(rec["record_id"])
        n_chars = length_of.get(record_id)
        if not n_chars:
            continue
        labels: list[tuple[str, str, str]] = []  # (level, label_id, label_name)

        payload = extract_last_json(str(rec.get("generated_text") or "")) or {}
        flows = payload.get("flows") or []
        if isinstance(flows, list) and flows:
            parsed_ok += 1
            for flow in flows:
                if not isinstance(flow, dict):
                    continue
                principle = flow.get("transmission_principle")
                if principle:
                    labels.append(("RTP", f"RTP:{slug(principle)}", str(principle)))
                verdict = flow.get("appropriateness")
                if verdict:
                    labels.append(("RAP", f"RAP:{slug(verdict)}", str(verdict)))

        source_key = str(rec.get("chunk_key") or record_id.split("#")[0])
        for principle in gold_by_chunk.get(source_key, ()):
            labels.append(("GTP", f"GTP:{principle}", principle.replace("_", " ")))

        for level, label_id, label_name in set(labels):
            names[label_id] = (level, label_name)
            spans.append(
                {
                    "chunk_key": record_id,
                    "gutenberg_id": record_id.rsplit(":", 1)[0],
                    "chunk_id": record_id.rsplit(":", 1)[-1],
                    "source": level,
                    "level": level,
                    "label_id": label_id,
                    # The whole completion. A rollout-level attribute has no
                    # narrower home, and pretending otherwise would invent
                    # precision the data does not have.
                    "char_start": 0,
                    "char_end": int(n_chars),
                    "locate_method": "whole_completion",
                    "locate_coverage": 1.0,
                }
            )

    frame = pd.DataFrame(spans)
    if frame.empty:
        raise SystemExit("no labels built — check that the rollouts parsed")
    counts = Counter(frame["label_id"])
    keep = {k for k, c in counts.items() if c >= args.min_mentions}
    dropped = sorted(set(counts) - keep)
    frame = frame[frame["label_id"].isin(keep)]
    ontology = pd.DataFrame(
        [
            {
                "label_id": label_id,
                "level": names[label_id][0],
                "label_name": names[label_id][1],
                "parent_id": "",
                "n_mentions": counts[label_id],
            }
            for label_id in sorted(keep)
        ]
    )
    frame.to_parquet(os.path.join(args.out, "label_spans.parquet"), index=False)
    ontology.to_parquet(os.path.join(args.out, "ontology.parquet"), index=False)

    print(
        f"[rollout_labels] {parsed_ok}/{len(rollouts)} rollouts parsed a flow list\n"
        f"[rollout_labels] {len(frame)} spans over {len(keep)} labels "
        f"(dropped {len(dropped)} below {args.min_mentions} mentions)"
    )
    for level in ("RTP", "GTP", "RAP"):
        sub = ontology[ontology["level"] == level]
        if len(sub):
            top = sub.nlargest(5, "n_mentions")[["label_name", "n_mentions"]]
            print(f"  {level}: {len(sub)} labels | " + ", ".join(
                f"{r.label_name}={r.n_mentions}" for r in top.itertuples()
            ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
