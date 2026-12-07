#!/usr/bin/env python
"""Apply the frozen Stage 1 + loan-router + main-head protection triage.

Frozen rule (2026-12-07, decision A):

    stage1 = (p41 >= 0.02478269301354885) OR (pmain >= 0.10603086650371552)
    pred_loan = p_loan >= 0.5
    clear = stage1 AND pred_loan AND max(p41, pmain) < 0.10
    keep = stage1 AND NOT clear
    main-head protection: pmain >= 0.10603086650371552 => keep

Input is a feature NPZ produced by ``eval/features.py --task highrisk`` and
the matching goldens JSONL (labels are optional for target traffic).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

T41 = 0.02478269301354885
TMAIN = 0.10603086650371552
TLOAN = 0.5
TCLEAR = 0.10


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def logits_from_head(head: dict, x: np.ndarray) -> np.ndarray:
    z = np.clip((x - head["mean"]) / np.maximum(head["std"], 1e-6), -10.0, 10.0)
    return z @ head["weight"].T + head["bias"]


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--p41-head", default="runs/v2/probe_41high_v2/probe_head_41.npz")
    ap.add_argument("--main-head", default="runs/v2/probe_highrisk_v2/probe_head.npz")
    ap.add_argument("--loan-head", default="runs/v2/scene_router/probe_head.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=None,
                    help="optional split filter; default scores all rows")
    args = ap.parse_args()

    data = np.load(args.features, allow_pickle=True)
    feats = data["feats"]
    ids = data["ids"].astype(str)
    splits = data["splits"].astype(str)
    layers = [int(x) for x in data["layers"]]
    gold = {r["id"]: r for r in load_jsonl(Path(args.goldens))}

    def prob(head_path: str) -> np.ndarray:
        h = np.load(head_path, allow_pickle=True)
        layer = int(h["layer"])
        x = feats[:, layers.index(layer), :]
        return softmax(logits_from_head(
            {"weight": h["weight"], "bias": h["bias"],
             "mean": h["mean"], "std": h["std"]}, x))[:, 1]

    p41 = prob(args.p41_head)
    pmain = prob(args.main_head)
    ploan = prob(args.loan_head)
    score = np.maximum(p41, pmain)
    stage1 = (p41 >= T41) | (pmain >= TMAIN)
    pred_loan = ploan >= TLOAN
    clear = stage1 & pred_loan & (score < TCLEAR)
    keep = stage1 & ~clear
    # Main-head protection; must be implied by the 0.10 clear threshold.
    protection_violation = clear & (pmain >= TMAIN)

    rows = []
    for i, row_id in enumerate(ids):
        if args.split and splits[i] != args.split:
            continue
        g = gold.get(row_id, {})
        rows.append({
            "id": row_id,
            "split": splits[i],
            "label": g.get("label"),
            "is_fraud": g.get("is_fraud"),
            "cohort": g.get("cohort"),
            "source_date": g.get("source_date"),
            "category": g.get("category"),
            "p41": float(p41[i]),
            "pmain": float(pmain[i]),
            "p_loan": float(ploan[i]),
            "score": float(score[i]),
            "stage1": bool(stage1[i]),
            "pred_loan": bool(pred_loan[i]),
            "clear": bool(clear[i]),
            "keep": bool(keep[i]),
            "main_protection": bool(pmain[i] >= TMAIN),
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n": len(rows),
        "stage1": sum(r["stage1"] for r in rows),
        "clear": sum(r["clear"] for r in rows),
        "keep": sum(r["keep"] for r in rows),
        "unflagged": sum(not r["stage1"] for r in rows),
        "protection_violations": int(protection_violation.sum()),
        "by_split": dict(collections.Counter(r["split"] for r in rows)),
        "rules": {
            "t41": T41, "tmain": TMAIN, "tloan": TLOAN, "tclear": TCLEAR,
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
