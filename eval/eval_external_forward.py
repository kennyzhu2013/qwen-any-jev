#!/usr/bin/env python
"""Time-forward external evaluation of the frozen v2 probe.

Only rows with a decided label participate:

  * positives: ``labels_external_final.csv`` rows with source 1103-1113 and
    ``is_fraud=1`` (user-confirmed + reviewed sample);
  * negatives: every 1103-1113 row whose agent result is 正常/违规, plus the
    reviewed sample negatives (agent 涉诈 but human 0);
  * pending agent-fraud rows are excluded from both numerator and denominator.

The probe head, thresholds and operating points are frozen in
``runs/v2/probe`` / ``runs/v2/gate_results.json``; nothing is selected here.

Usage:
  python eval/eval_external_forward.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import summarize_binary  # noqa: E402
from eval.score_external import load_thresholds  # noqa: E402

SRC_PREFIX = "chongqing20261103-1113"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_csv(path: Path) -> list[dict]:
    import csv

    for encoding in ("utf-8-sig", "gb18030", "gbk"):
        try:
            with path.open(encoding=encoding, newline="") as fh:
                return list(csv.DictReader(fh))
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"cannot decode {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goldens", default="runs/external_cq/forward_1103_1113.jsonl")
    ap.add_argument("--predictions",
                    default="runs/external_cq/forward_1103_1113/predictions.jsonl")
    ap.add_argument("--labels", default="runs/external_cq/labels_external_final.csv")
    ap.add_argument("--gate-results", default="runs/v2/gate_results.json")
    ap.add_argument("--out", default="runs/external_cq/forward_eval.json")
    args = ap.parse_args()

    gold = {r["id"]: r for r in load_jsonl(Path(args.goldens))}
    pred = {r["id"]: r for r in load_jsonl(Path(args.predictions))}
    labels = [r for r in load_csv(Path(args.labels))
              if r["source_file"].startswith(SRC_PREFIX)]
    positives = {r["id"] for r in labels if r["is_fraud"] == "1"}
    reviewed_neg = {r["id"] for r in labels if r["is_fraud"] == "0"}
    agent_neg = {i for i, r in gold.items()
                 if r["agent_res"].startswith("正常") or r["agent_res"].startswith("违规")}
    # A reviewed positive must not also be a negative; agent-fraud rows are
    # never in agent_neg, so the only overlap is a reviewed negative.
    reviewed_neg -= positives
    ids = sorted(positives | reviewed_neg | agent_neg)
    ids = [i for i in ids if i in pred]
    y = ["涉诈" if i in positives else "非涉诈" for i in ids]
    probs = np.asarray([pred[i]["probs"] for i in ids], dtype=float)
    options = ["非涉诈", "涉诈"]

    thresholds = load_thresholds(Path(args.gate_results))
    results = {
        "scope": "1103-1113 time-forward (2026-11-04..11-13)",
        "n": len(ids),
        "positives": len(positives),
        "negatives_agent": len(agent_neg & set(ids)),
        "negatives_reviewed": len(reviewed_neg & set(ids)),
        "pending_agent_fraud_excluded": sum(
            1 for i, r in gold.items()
            if r["agent_res"].startswith("涉诈")
            and i not in positives and i not in reviewed_neg),
        "thresholds": {},
    }
    for name, threshold in thresholds.items():
        answers = ["涉诈" if float(p[1]) >= threshold else "非涉诈" for p in probs]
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
                       if a == "涉诈" and b == "非涉诈"],
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")

    print(f"n={results['n']} positives={results['positives']} "
          f"neg_agent={results['negatives_agent']} "
          f"neg_reviewed={results['negatives_reviewed']} "
          f"pending_excluded={results['pending_agent_fraud_excluded']}")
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
