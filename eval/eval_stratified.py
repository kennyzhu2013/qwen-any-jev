#!/usr/bin/env python
"""Stratified / weighted evaluation with confidence intervals.

Reads a labeled goldens JSONL, frozen predictions and a threshold file
(``gate_results*.json``), then reports per-stratum recall/FPR plus overall
weighted metrics.  Weights can correct an enriched evaluation sample to a
deployment mix; bootstrap resamples clusters (default: source_date) so
near-duplicate/time-correlated rows do not get treated as independent.

Usage:
  python eval/eval_stratified.py \
      --goldens eval_v2/goldens_highrisk.jsonl \
      --predictions runs/v2/probe_highrisk/predictions.jsonl \
      --gate-results runs/v2/gate_results_highrisk.json \
      --options 非高风险,高风险 --stratum-col category \
      --weights weights.csv --cluster-col source_date \
      --out runs/v2/highrisk_stratified.json

``weights.csv`` columns: stratum,weight (stratum values match --stratum-col).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import wilson_ci  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_weights(path: Path | None) -> dict[str, float]:
    if not path:
        return {}
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in payload.items()}
    out = {}
    for enc in ("utf-8-sig", "gb18030"):
        try:
            with path.open(encoding=enc, newline="") as fh:
                for row in csv.DictReader(fh):
                    out[str(row["stratum"])] = float(row["weight"])
            return out
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"cannot read weights: {path}")


def weighted_rate(values: np.ndarray, weights: np.ndarray) -> float:
    denom = weights.sum()
    return float((values * weights).sum() / denom) if denom else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--gate-results", required=True)
    ap.add_argument("--options", default="非涉诈,涉诈")
    ap.add_argument("--split", default=None,
                    help="optional split filter, e.g. gate")
    ap.add_argument("--stratum-col", default="category")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--cluster-col", default="source_date")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    options = [x.strip() for x in args.options.split(",")]
    negative, positive = options
    gold = {r["id"]: r for r in load_jsonl(Path(args.goldens))}
    pred = {r["id"]: r for r in load_jsonl(Path(args.predictions))}
    ids = [i for i in gold if i in pred
           and (not args.split or gold[i].get("split") == args.split)]
    y = np.asarray([1 if gold[i]["label"] == positive else 0 for i in ids])
    probs = np.asarray([pred[i]["probs"][1] for i in ids], dtype=float)
    strata = np.asarray([str(gold[i].get(args.stratum_col) or "") for i in ids])
    clusters = np.asarray([str(gold[i].get(args.cluster_col) or i) for i in ids])
    weight_map = load_weights(Path(args.weights) if args.weights else None)
    weights = np.asarray([weight_map.get(s, 1.0) for s in strata], dtype=float)

    gate = json.loads(Path(args.gate_results).read_text(encoding="utf-8"))
    thresholds = {}
    for name, point in gate.get("operating_points", {}).items():
        thresholds[name] = float(point["threshold"])
    sel = gate.get("selection", {}).get("thresholds", {})
    for name, value in sel.items():
        thresholds.setdefault(name, float(value))
    if not thresholds:
        raise SystemExit("no thresholds found in gate results")

    rng = np.random.default_rng(args.seed)
    cluster_ids = sorted(set(clusters))
    cluster_rows = {c: np.flatnonzero(clusters == c) for c in cluster_ids}
    results = {
        "n": len(ids),
        "support": {positive: int(y.sum()), negative: int((1 - y).sum())},
        "stratum_col": args.stratum_col,
        "weights": bool(weight_map),
        "cluster_col": args.cluster_col,
        "thresholds": {},
        "strata": {},
    }

    for s in sorted(set(strata)):
        sel_rows = strata == s
        results["strata"][s] = {
            "n": int(sel_rows.sum()),
            "positive": int(y[sel_rows].sum()),
            "negative": int((1 - y[sel_rows]).sum()),
        }

    for name, threshold in thresholds.items():
        pred_pos = probs >= threshold
        tp = int((pred_pos & (y == 1)).sum())
        fn = int(((~pred_pos) & (y == 1)).sum())
        fp = int((pred_pos & (y == 0)).sum())
        tn = int(((~pred_pos) & (y == 0)).sum())
        recall = tp / (tp + fn) if tp + fn else float("nan")
        fpr = fp / (fp + tn) if fp + tn else float("nan")
        w_recall = weighted_rate((pred_pos & (y == 1)).astype(float), weights) / \
            weighted_rate((y == 1).astype(float), weights)
        w_fpr = weighted_rate((pred_pos & (y == 0)).astype(float), weights) / \
            weighted_rate((y == 0).astype(float), weights)

        boot_recall, boot_fpr = [], []
        for _ in range(args.bootstrap):
            picked = rng.choice(cluster_ids, size=len(cluster_ids), replace=True)
            rows = np.concatenate([cluster_rows[c] for c in picked])
            yy, pp, ww = y[rows], pred_pos[rows], weights[rows]
            pos_w = ww[yy == 1].sum()
            neg_w = ww[yy == 0].sum()
            if pos_w:
                boot_recall.append(float((pp[yy == 1] * ww[yy == 1]).sum() / pos_w))
            if neg_w:
                boot_fpr.append(float((pp[yy == 0] * ww[yy == 0]).sum() / neg_w))

        def ci(values):
            if not values:
                return None
            return [float(np.percentile(values, 2.5)),
                    float(np.percentile(values, 97.5))]

        stratum_metrics = {}
        for s in sorted(set(strata)):
            sel_rows = strata == s
            tp_s = int((pred_pos[sel_rows] & (y[sel_rows] == 1)).sum())
            fn_s = int(((~pred_pos[sel_rows]) & (y[sel_rows] == 1)).sum())
            fp_s = int((pred_pos[sel_rows] & (y[sel_rows] == 0)).sum())
            tn_s = int(((~pred_pos[sel_rows]) & (y[sel_rows] == 0)).sum())
            rec_ci = wilson_ci(tp_s, tp_s + fn_s) if tp_s + fn_s else None
            fpr_ci = wilson_ci(fp_s, fp_s + tn_s) if fp_s + tn_s else None
            stratum_metrics[s] = {
                "n": int(sel_rows.sum()),
                "positive": tp_s + fn_s,
                "recall": tp_s / (tp_s + fn_s) if tp_s + fn_s else None,
                "recall_ci95": list(rec_ci) if rec_ci else None,
                "negative": fp_s + tn_s,
                "fpr": fp_s / (fp_s + tn_s) if fp_s + tn_s else None,
                "fpr_ci95": list(fpr_ci) if fpr_ci else None,
            }

        results["thresholds"][name] = {
            "threshold": threshold,
            "recall": recall,
            "recall_ci95": ci(boot_recall),
            "fpr": fpr,
            "fpr_ci95": ci(boot_fpr),
            "weighted_recall": w_recall,
            "weighted_fpr": w_fpr,
            "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
            "strata_metrics": stratum_metrics,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")

    print(f"n={results['n']} support={results['support']}")
    for name, r in results["thresholds"].items():
        print(f"{name}: recall={r['recall']:.3f} "
              f"CI={r['recall_ci95']} FPR={r['fpr']:.3f} "
              f"CI={r['fpr_ci95']} weighted_recall={r['weighted_recall']:.3f} "
              f"weighted_fpr={r['weighted_fpr']:.3f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
