#!/usr/bin/env python
"""One-command shadow-run pipeline for a new high-risk CSV batch.

Steps: build deduped goldens -> extract v2 features -> score frozen head ->
build review workbook + summary.  Does not train or select anything.

Usage:
  python eval/run_shadow.py --source /path/to/CQ_highrisk_level_YYYYMMDD-YYYYMMDD.csv \
      --name shadow_YYYYMMDD_YYYYMMDD --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--python", default=sys.executable,
                    help="interpreter for the pipeline steps")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    out_dir = ROOT / "runs" / "external_cq"
    out_dir.mkdir(parents=True, exist_ok=True)
    goldens = out_dir / f"{args.name}.jsonl"
    features = out_dir / f"features_{args.name}.npz"
    score_dir = out_dir / args.name

    with open(args.source, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    seen: set[str] = set()
    kept = []
    for r in rows:
        rid = r.get("data_id") or r.get("callid") or r.get("id")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        kept.append({
            "id": rid,
            "state": r.get("content") or r.get("state") or "",
            "label": "agent_涉诈" if str(r.get("cq_agent_is_fraud")) == "1" else "agent_非涉诈",
            "split": args.name,
            "cohort": args.name,
            "category": r.get("cq_agent_scene_category") or "",
            "source_file": Path(args.source).name,
            "source_date": rid[:8],
            "agent_is_fraud": int(r.get("cq_agent_is_fraud") or 0),
            "agent_scene": r.get("cq_agent_scene_category") or "",
            "agent_subtype": r.get("cq_agent_scene_subtype") or "",
            "agent_risk": r.get("cq_agent_risk_level") or "",
        })
    with goldens.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"goldens: {goldens} ({len(kept)} rows)")

    py = args.python
    subprocess.run([
        py, str(ROOT / "eval/features.py"), "--task", "v2",
        "--goldens", str(goldens), "--out", str(features),
        "--device", args.device, "--batch-size", str(args.batch_size),
    ], check=True, cwd=ROOT)
    subprocess.run([
        py, str(ROOT / "eval/score_external.py"),
        "--features", str(features), "--out-dir", str(score_dir),
    ], check=True, cwd=ROOT)
    subprocess.run([
        py, str(ROOT / "eval/make_shadow_workbook.py"),
        "--goldens", str(goldens),
        "--predictions", str(score_dir / "predictions.jsonl"),
        "--out-dir", str(score_dir),
    ], check=True, cwd=ROOT)
    print(f"shadow run ready: {score_dir / 'review.xlsx'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
