#!/usr/bin/env python
"""Recompute stale ``recall_at_fpr`` fields with the fixed metric.

The 2026-12-07 metrics fix changed ``eval.metrics.recall_at_fpr``; historical
JSON/report artifacts were not regenerated.  This script updates only the
``recall_at_fpr`` field in stored per-config metrics (it does not retrain or
change thresholds), then the report scripts can be re-run.

Usage:
  .venv312/bin/python scripts/recompute_recall_at_fpr.py --write
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.fileio import load_jsonl  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def summary_for_rows(rows: list[dict], options: list[str]) -> dict:
    return summarize_binary(
        [r["label"] for r in rows],
        [r["answer"] for r in rows],
        [r["probs"] for r in rows],
        options,
    )


def walk_update(obj, options: list[str]) -> int:
    changed = 0
    if isinstance(obj, dict):
        if isinstance(obj.get("rows"), list) and isinstance(obj.get("metrics"), dict):
            new = summary_for_rows(obj["rows"], options)
            obj["metrics"]["recall_at_fpr"] = new["recall_at_fpr"]
            changed += 1
        for value in obj.values():
            changed += walk_update(value, options)
    elif isinstance(obj, list):
        for value in obj:
            changed += walk_update(value, options)
    return changed


def update_file(path: Path, options: list[str], backup: bool = True) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if backup:
        shutil.copy2(path, path.with_suffix(path.suffix + ".pre_recallfix.bak"))
    changed = walk_update(payload, options)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{path}: updated {changed} metrics objects")
    return changed


def update_selected_metrics(goldens: str, predictions: str, target: Path,
                            options: list[str], key_path: tuple[str, ...]) -> None:
    gold = {r["id"]: r for r in load_jsonl(ROOT / goldens)}
    pred = {r["id"]: r for r in load_jsonl(ROOT / predictions)}
    ids = [i for i in gold if i in pred and gold[i].get("split") == "dev"]
    rows = [
        {"label": gold[i]["label"], "answer": pred[i]["answer"],
         "probs": pred[i]["probs"]}
        for i in ids
    ]
    new = summary_for_rows(rows, options)["recall_at_fpr"]
    payload = json.loads(target.read_text(encoding="utf-8"))
    shutil.copy2(target, target.with_suffix(target.suffix + ".pre_recallfix.bak"))
    node = payload
    for key in key_path[:-1]:
        node = node[key]
    node[key_path[-1]]["recall_at_fpr"] = new
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{target}: updated {'/'.join(key_path)}.recall_at_fpr")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if not args.write:
        raise SystemExit("pass --write to update files")

    m05 = ROOT / "runs/m0.5"
    # Per-config rows/metrics in the harness outputs.
    for rel in ("dev/results.json", "gate/_base/results.json", "gate/results.json"):
        update_file(m05 / rel, ["正常", "涉诈"])

    # Selected probe dev metrics (no rows in these files).
    update_selected_metrics(
        "eval/goldens.jsonl", "runs/m0.5/probe/predictions.jsonl",
        m05 / "probe/probe_grid.json", ["正常", "涉诈"], ("dev_metrics",),
    )
    update_selected_metrics(
        "eval/goldens.jsonl", "runs/m0.5/probe/predictions.jsonl",
        m05 / "selection.json", ["正常", "涉诈"], ("probe", "dev_metrics"),
    )
    update_selected_metrics(
        "eval_v2/goldens.jsonl", "runs/v2/probe/predictions.jsonl",
        ROOT / "runs/v2/probe/probe_grid.json", ["非涉诈", "涉诈"],
        ("dev_metrics",),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
