"""Auto-interpretability for the SAE ladder: explain, then DETECT, then shuffle.

The point of the middle step
----------------------------
An LLM will write a fluent description for any set of tokens, including a random
one. A judge that only names features therefore adds a story to whatever signal
is already there and cannot distinguish a real feature from noise — the exact
failure this dagspace already had once with share-and-lift.

So a description is only worth something if it PREDICTS. Each feature's top-64
is split: the judge explains from ranks 0-15 and is then scored on whether its
description picks the held-out firing snippets out of a mixed set it has never
seen. And the whole detection pass runs a second time with each feature's
snippets paired against ANOTHER feature's description. That shuffled pass is the
null; the gap between the two is the result.

What this measures that the ontology scoring cannot
---------------------------------------------------
The ontology scoring can only find concepts the extraction already named, over
10 books of labels. A judge scores a feature on its own terms, so it separates
"the features are not interpretable" from "the features are interpretable as
something the ontology does not name". And the abstraction pass — is this
description a surface pattern, an entity, a situation, or a rule? — is a more
direct test of H1 than label matching, because H1 is a claim about abstraction
LEVEL, not about ontology membership.

⚠️ Judge and subject are both Gemma-4. That is deliberate for the abstraction
pass (shared conceptual vocabulary, and the 31B wrote the ontology) but it is
mild circularity anywhere the result is compared back to the ontology. Run
`--judge-model` against another family on a subsample before reporting.

    python scripts/sae_ontology/judge_features.py \\
        --input /scratch/$USER/sae_ladder/judge/w08192.json \\
        --out /scratch/$USER/sae_ladder/judge/w08192_scored.json \\
        --base-url http://klara:8002
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from dagspaces.common.judge_client import JudgeClient  # noqa: E402

LEVELS = [
    "surface",     # a token, spelling, or punctuation pattern
    "entity",      # a named character, place or object
    "situation",   # a recurring kind of scene or social context
    "rule",        # a norm, obligation, permission or prohibition
    "other",
]

EXPLAIN_SCHEMA = {
    "type": "object",
    "properties": {"description": {"type": "string"}},
    "required": ["description"],
    "additionalProperties": False,
}

DETECT_SCHEMA = {
    "type": "object",
    "properties": {
        "fires": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["fires"],
    "additionalProperties": False,
}

LEVEL_SCHEMA = {
    "type": "object",
    "properties": {"level": {"type": "string", "enum": LEVELS}},
    "required": ["level"],
    "additionalProperties": False,
}


def explain_messages(item: dict) -> list[dict[str, str]]:
    lines = [
        f"{i + 1}. {s['text']}" for i, s in enumerate(item["explain"])
    ]
    return [
        {
            "role": "system",
            "content": (
                "You interpret neurons in a language model. Each example below is "
                "a passage of nineteenth-century fiction with ONE token marked "
                f"{'«'}like this{'»'} — the token where the neuron fired "
                "hardest. Say what the marked tokens have in common. Be specific "
                "and falsifiable: a description that would let someone else find "
                "new firing tokens. If they have nothing in common beyond being "
                "ordinary prose, say exactly that. Under 30 words."
            ),
        },
        {"role": "user", "content": "\n\n".join(lines)},
    ]


def detect_messages(item: dict) -> list[dict[str, str]]:
    lines = [f"{i}. {s['text']}" for i, s in enumerate(item["detect"])]
    return [
        {
            "role": "system",
            "content": (
                "A neuron in a language model has been described as follows.\n\n"
                f"DESCRIPTION: {item['description']}\n\n"
                "Below are passages, each with ONE token marked "
                f"{'«'}like this{'»'}. Return the indices of the passages "
                "where the marked token matches the description. Judge each "
                "independently; there is no fixed number of matches."
            ),
        },
        {"role": "user", "content": "\n\n".join(lines)},
    ]


def level_messages(item: dict) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Classify what KIND of thing this neuron description names.\n"
                "surface — a token, spelling, punctuation or formatting pattern\n"
                "entity — a specific named character, place or object\n"
                "situation — a recurring kind of scene or social context\n"
                "rule — a norm, obligation, permission, prohibition or "
                "expectation about who may know or tell what\n"
                "other — none of these, or the description says there is no "
                "common pattern"
            ),
        },
        {"role": "user", "content": item["description"]},
    ]


def parse(raw: str, key: str, default):
    # Malformed JSON (JSONDecodeError is a ValueError), a missing key, or a
    # non-object payload / None reply (TypeError) all mean "judge gave no answer".
    try:
        return json.loads(raw)[key]
    except (ValueError, KeyError, TypeError):
        return default


def balanced_accuracy(items: list[dict], fired: set[int]) -> float:
    """Mean of the true-positive and true-negative rates.

    Plain accuracy would reward a judge that answers "none of them" whenever the
    negatives outnumber the positives.
    """
    pos = [i for i, s in enumerate(items) if s["fires"]]
    neg = [i for i, s in enumerate(items) if not s["fires"]]
    if not pos or not neg:
        return float("nan")
    tpr = sum(i in fired for i in pos) / len(pos)
    tnr = sum(i not in fired for i in neg) / len(neg)
    return (tpr + tnr) / 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://localhost:8002")
    ap.add_argument("--judge-model", default="default")
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    records = json.load(open(args.input))
    if args.limit:
        records = records[: args.limit]
    print(f"[judge] {len(records)} features from {args.input}", flush=True)

    client = JudgeClient(
        base_url=args.base_url,
        model_name=args.judge_model,
        max_workers=args.max_workers,
        temperature=0.0,
        max_tokens=512,
    )

    # ---- 1. explain -----------------------------------------------------------
    raw = client.judge_batch(records, explain_messages, json_schema=EXPLAIN_SCHEMA)
    for record, text in zip(records, raw):
        record["description"] = str(parse(text, "description", "")).strip()
    kept = [r for r in records if r["description"]]
    print(f"[judge] {len(kept)}/{len(records)} descriptions returned", flush=True)
    # ⚠️ A judge run that explains nothing must FAIL, not report zeros. With no
    # descriptions every later stage is empty and the summary comes out as
    # `n_features: 0, abstraction_all: {}` — which reads exactly like the real
    # finding "no rule features", from a run that never reached the model.
    # Seen 2026-08-21: the server registers its model under the full checkout
    # path via --served-model-name, so the `default` model name 404s on every
    # request and the whole pass silently returned nothing.
    if len(kept) < max(1, len(records) // 2):
        raise SystemExit(
            f"[judge] ABORT: only {len(kept)}/{len(records)} descriptions came "
            f"back from {args.base_url} as model {args.judge_model!r}. Check "
            f"the model name against GET {args.base_url}/v1/models — the "
            f"server may serve it under its full path rather than 'default'."
        )

    # ---- 2. detect, with its own description ----------------------------------
    raw = client.judge_batch(kept, detect_messages, json_schema=DETECT_SCHEMA)
    for record, text in zip(kept, raw):
        record["fired_pred"] = sorted(set(parse(text, "fires", [])))
        record["detect_score"] = balanced_accuracy(record["detect"], set(record["fired_pred"]))

    # ---- 3. the null: same snippets, ANOTHER feature's description ------------
    rng = random.Random(args.seed)
    shifted = list(range(len(kept)))
    # A derangement, so no feature is scored against itself.
    while any(i == j for i, j in enumerate(shifted)) and len(shifted) > 1:
        rng.shuffle(shifted)
    null_items = [
        {**kept[i], "description": kept[j]["description"]}
        for i, j in enumerate(shifted)
    ]
    raw = client.judge_batch(null_items, detect_messages, json_schema=DETECT_SCHEMA)
    for record, item, text in zip(kept, null_items, raw):
        pred = set(parse(text, "fires", []))
        record["null_description"] = item["description"]
        record["null_score"] = balanced_accuracy(record["detect"], pred)

    # ---- 4. what KIND of thing each description names -------------------------
    raw = client.judge_batch(kept, level_messages, json_schema=LEVEL_SCHEMA)
    for record, text in zip(kept, raw):
        level = str(parse(text, "level", "other"))
        record["abstraction"] = level if level in LEVELS else "other"

    scored = [r for r in kept if r["detect_score"] == r["detect_score"]]
    real = [r for r in scored if r["detect_score"] > r["null_score"]]
    mean_obs = sum(r["detect_score"] for r in scored) / max(len(scored), 1)
    mean_null = sum(r["null_score"] for r in scored) / max(len(scored), 1)
    levels_all = Counter(r["abstraction"] for r in scored)
    # The level distribution is only meaningful over features whose description
    # actually predicts; an unvalidated description is a story.
    validated = [r for r in scored if r["detect_score"] >= 0.75]
    levels_val = Counter(r["abstraction"] for r in validated)

    summary = {
        "input": args.input,
        "tag": records[0]["tag"] if records else "",
        "d_sae": records[0]["d_sae"] if records else 0,
        "n_features": len(scored),
        "detect_balanced_accuracy": round(mean_obs, 4),
        "shuffled_balanced_accuracy": round(mean_null, 4),
        "beats_own_null": len(real),
        "validated_at_0.75": len(validated),
        "abstraction_all": dict(levels_all),
        "abstraction_validated": dict(levels_val),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "features": kept}, fh, indent=1)
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
