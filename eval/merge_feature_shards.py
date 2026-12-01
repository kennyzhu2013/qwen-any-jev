#!/usr/bin/env python
"""Merge contiguous feature shards and verify they match the golden order."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    golden_ids = [
        json.loads(line)["id"]
        for line in Path(args.goldens).open(encoding="utf-8")
        if line.strip()
    ]
    parts = [np.load(p, allow_pickle=True) for p in args.shards]
    layers = parts[0]["layers"]
    options = parts[0]["options"]
    question = parts[0]["question"]
    for p in parts[1:]:
        if not np.array_equal(p["layers"], layers):
            raise SystemExit("layer mismatch across shards")
        if not np.array_equal(p["options"], options):
            raise SystemExit("option mismatch across shards")

    feats = np.concatenate([p["feats"] for p in parts], axis=0)
    ids = np.concatenate([p["ids"].astype(str) for p in parts], axis=0)
    labels = np.concatenate([p["labels"].astype(str) for p in parts], axis=0)
    categories = np.concatenate([p["categories"].astype(str) for p in parts], axis=0)
    cohorts = np.concatenate([p["cohorts"].astype(str) for p in parts], axis=0)
    splits = np.concatenate([p["splits"].astype(str) for p in parts], axis=0)
    if list(ids) != golden_ids:
        raise SystemExit("shard ids do not match golden order")
    if len(feats) != len(golden_ids):
        raise SystemExit(f"row count mismatch: {len(feats)} vs {len(golden_ids)}")

    elapsed = float(sum(float(p["elapsed_s"]) for p in parts))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        feats=feats.astype(np.float32),
        ids=ids,
        labels=labels,
        categories=categories,
        cohorts=cohorts,
        splits=splits,
        layers=layers,
        question=question,
        options=options,
        elapsed_s=np.asarray(elapsed),
    )
    print(f"merged {len(parts)} shards -> {out} shape={feats.shape} "
          f"elapsed={elapsed:.1f}s")
    print(f"splits={dict(zip(*np.unique(splits, return_counts=True)))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
