#!/usr/bin/env python
"""Compute shadow-run metrics from the human-reviewed workbook.

Reads ``review.xlsx`` sheets ``已标记*`` and ``未标记抽样*``, requires the
manual ``复核_is_fraud`` column, and estimates:

  * precision on reviewed flagged calls;
  * recall = TP / (TP + estimated FN), where the FN count is extrapolated from
    the unflagged random sample to all unflagged calls.

Agent labels are not used as ground truth here.

Usage:
  python eval/shadow_monitor.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_sheet(ws) -> list[dict]:
    iterator = ws.iter_rows(values_only=True)
    headers = ["" if h is None else str(h) for h in next(iterator)]
    out = []
    for row in iterator:
        rec = {h: ("" if v is None else str(v)) for h, v in zip(headers, row)}
        if rec.get("callid"):
            out.append(rec)
    return out


def verdict(row: dict) -> int | None:
    value = (row.get("复核_is_fraud") or "").strip()
    return int(value) if value in ("0", "1") else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workbook",
                    default="runs/external_cq/shadow_1101_1116/review.xlsx")
    ap.add_argument("--summary",
                    default="runs/external_cq/shadow_1101_1116/shadow_summary.json")
    ap.add_argument("--out", default="runs/external_cq/shadow_1101_1116/monitor.json")
    args = ap.parse_args()

    wb = load_workbook(args.workbook, read_only=True, data_only=True)
    flagged_sheet = next((n for n in wb.sheetnames if n.startswith("已标记")), None)
    sample_sheet = next((n for n in wb.sheetnames if n.startswith("未标记抽样")), None)
    if not flagged_sheet or not sample_sheet:
        raise SystemExit(f"missing sheets in {wb.sheetnames}")
    flagged = read_sheet(wb[flagged_sheet])
    sample = read_sheet(wb[sample_sheet])
    with open(args.summary, encoding="utf-8") as fh:
        summary = json.load(fh)

    flagged_reviewed = [r for r in flagged if verdict(r) is not None]
    tp = sum(1 for r in flagged_reviewed if verdict(r) == 1)
    fp = len(flagged_reviewed) - tp
    sample_reviewed = [r for r in sample if verdict(r) is not None]
    fn_sample = sum(1 for r in sample_reviewed if verdict(r) == 1)

    n = summary["n"]
    n_flagged = summary["flagged"]
    n_unflagged = n - n_flagged
    fn_rate = fn_sample / len(sample_reviewed) if sample_reviewed else None
    est_fn = fn_rate * n_unflagged if fn_rate is not None else None
    recall = tp / (tp + est_fn) if est_fn is not None and tp + est_fn else None
    precision = tp / (tp + fp) if tp + fp else None

    out = {
        "n": n,
        "flagged": n_flagged,
        "flagged_reviewed": len(flagged_reviewed),
        "flagged_unreviewed": len(flagged) - len(flagged_reviewed),
        "tp": tp,
        "fp": fp,
        "precision": precision,
        "unflagged": n_unflagged,
        "unflagged_sample": len(sample),
        "unflagged_sample_reviewed": len(sample_reviewed),
        "fn_in_sample": fn_sample,
        "fn_rate_in_sample": fn_rate,
        "estimated_fn_total": est_fn,
        "estimated_recall": recall,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(f"flagged reviewed {len(flagged_reviewed)}/{len(flagged)}; "
          f"TP={tp} FP={fp} precision={precision:.3f}"
          if precision is not None else "flagged not reviewed yet")
    print(f"unflagged sample {len(sample_reviewed)}/{len(sample)}; "
          f"FN={fn_sample} rate={fn_rate:.3f}; "
          f"estimated FN={est_fn:.1f}; estimated recall={recall:.3f}"
          if recall is not None else "sample not reviewed yet")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
