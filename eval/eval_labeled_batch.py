#!/usr/bin/env python
"""Score a labeled external batch with the frozen v2 probe thresholds.

Unlike ``eval_external_forward.py`` this takes labels directly from the
goldens JSONL and works for any new matched batch (e.g. 20261115-1125).
No training or threshold selection is performed.

Usage:
  python eval/eval_labeled_batch.py \
      --goldens runs/external_cq/match_1115_1125.jsonl \
      --predictions runs/external_cq/match_1115_1125/predictions.jsonl \
      --out runs/external_cq/match_1115_1125/eval.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import summarize_binary  # noqa: E402
from eval.score_external import load_thresholds  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--gate-results", default="runs/v2/gate_results.json")
    ap.add_argument("--options", default="非涉诈,涉诈",
                    help="negative,positive option names")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gold = {r["id"]: r for r in load_jsonl(Path(args.goldens))}
    pred = {r["id"]: r for r in load_jsonl(Path(args.predictions))}
    ids = [i for i in gold if i in pred]
    y = [str(gold[i]["label"]) for i in ids]
    probs = np.asarray([pred[i]["probs"] for i in ids], dtype=float)
    options = [x.strip() for x in args.options.split(",")]
    if len(options) != 2:
        raise SystemExit(f"--options expects two values, got {args.options}")
    positive = options[1]
    thresholds = load_thresholds(Path(args.gate_results))

    results = {
        "n": len(ids),
        "support": {
            positive: sum(1 for v in y if v == positive),
            options[0]: sum(1 for v in y if v != positive),
        },
        "by_category": {},
        "thresholds": {},
    }
    cats = collections.defaultdict(list)
    for i, label in zip(ids, y):
        cats[gold[i].get("category") or gold[i].get("human_category") or ""].append(label)
    for cat, labels in cats.items():
        results["by_category"][cat] = {
            "n": len(labels),
            positive: sum(1 for v in labels if v == positive),
        }

    for name, threshold in thresholds.items():
        answers = [positive if float(p[1]) >= threshold else options[0]
                   for p in probs]
        m = summarize_binary(y, answers, probs, options)
        results["thresholds"][name] = {
            "threshold": threshold,
            "recall": m["fraud_recall"],
            "recall_ci95": m["fraud_recall_ci95"],
            "tnr": m["normal_recall_tnr"],
            "tnr_ci95": m["normal_recall_ci95"],
            "balanced_accuracy": m["balanced_accuracy"],
            "confusion": m["confusion"],
            "fn_ids": [i for i, a, b in zip(ids, y, answers)
                       if a == positive and b == options[0]],
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")

    print(f"n={results['n']} support={results['support']}")
    print(f"{'config':>12} {'t':>8} {'recall':>8} {'95% CI':>16} {'TNR':>7} "
          f"{'tp/fn/fp/tn':>16}")
    for name, r in results["thresholds"].items():
        c = r["confusion"]
        print(f"{name:>12} {r['threshold']:>8.4f} {r['recall']:>8.3f} "
              f"[{r['recall_ci95'][0]:.3f}, {r['recall_ci95'][1]:.3f}] "
              f"{r['tnr']:>7.3f} "
              f"{c['tp']}/{c['fn']}/{c['fp']}/{c['tn']:>5}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
