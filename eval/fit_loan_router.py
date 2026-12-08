#!/usr/bin/env python
"""Fit and save the frozen loan-vs-rest router (all-mode, selected config).

Selected in ``runs/v2/scene_router.json``: layer 32 / L2 0.1 / balanced,
trained on all cal rows with a concrete scene category (贷款相关 vs rest).
This script freezes that head for the shadow scoring pipeline.

Outputs ``runs/v2/scene_router/probe_head.npz`` and
``runs/v2/scene_router/predictions.jsonl``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.fileio import load_features, load_jsonl, write_jsonl  # noqa: E402
from eval.heads import fit_head, save_head  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="runs/v2/features_highrisk_v2.npz")
    ap.add_argument("--goldens", default="eval_v2/goldens_highrisk_v2.jsonl")
    ap.add_argument("--out-dir", default="runs/v2/scene_router")
    ap.add_argument("--layer", type=int, default=32)
    ap.add_argument("--l2", type=float, default=0.1)
    ap.add_argument("--class-weight", default="balanced")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    data = load_features(args.features)
    feats = data["feats"]
    ids = data["ids"].astype(str)
    splits = data["splits"].astype(str)
    layers = [int(x) for x in data["layers"]]
    rows = {r["id"]: r for r in load_jsonl(args.goldens)}
    categories = np.asarray([str(rows[i].get("category") or "") for i in ids])
    route = (categories != "") & (categories != "正常")
    y = (categories == "贷款相关").astype(np.int64)
    train = (splits == "cal") & route
    if args.layer not in layers:
        raise SystemExit(f"layer {args.layer} not in {layers}")
    head, probs = fit_head(feats, layers, y, train, layer=args.layer, l2=args.l2,
                           class_weight=args.class_weight, max_iter=args.max_iter,
                           seed=args.seed, options=["非贷款", "贷款相关"])
    probs = probs[:, 1]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_head(out_dir / "probe_head.npz", head)
    write_jsonl(out_dir / "predictions.jsonl", ({
        "id": row_id, "split": splits[i],
        "category": categories[i],
        "is_loan": int(y[i]),
        "p_loan": float(probs[i]),
    } for i, row_id in enumerate(ids)))
    print(f"train rows={int(train.sum())} loan={int(y[train].sum())} "
          f"layer={args.layer} l2={args.l2} cw={args.class_weight}")
    print(f"wrote {out_dir / 'probe_head.npz'} and predictions.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
