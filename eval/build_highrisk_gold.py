#!/usr/bin/env python
"""Build the rebuilt high-risk gold set (cal/dev/gate + external).

Design (2026-12-01):
  * union of the frozen main dataset ``assets/复核数据_v2.csv`` and the new
    ``assets/复核数据_hq_gold.csv``; main rows win on ID conflicts;
  * exact content duplicates are dropped; near-duplicate clusters (SimHash,
    char 3-gram, Hamming <= 4) are kept intact;
  * whole clusters are assigned to a time window, so no cluster crosses
    cal/dev/gate/external:
        cal      <= 2026-11-07
        dev      2026-11-08 .. 2026-11-11
        gate     2026-11-12 .. 2026-11-14
        external 2026-11-15 .. 2026-11-25   (time extrapolation, not trained)
  * label = 高风险 iff risk_level == 高风险; 4.2 vs 4.1-high is kept in
    ``is_fraud`` so the probe can report the two recalls separately.

Outputs:
  eval_v2/goldens_highrisk_v2.jsonl
  runs/v2/highrisk_gold_split.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.merge_review_batch import near_duplicate_groups  # noqa: E402

MAIN = Path("assets/复核数据_v2.csv")
HQ = Path("assets/复核数据_hq_gold.csv")
WINDOWS = ("cal", "dev", "gate", "external")


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def date_of(row: dict) -> str:
    raw = (row.get("source_date") or "").strip()
    if not raw:
        raw = (row.get("data_id") or "")[:8]
    return raw if re.fullmatch(r"\d{8}", raw or "") else "99999999"


def window_of(date: str) -> str:
    if date <= "20261107":
        return "cal"
    if date <= "20261111":
        return "dev"
    if date <= "20261114":
        return "gate"
    if date <= "20261125":
        return "external"
    return "cal"


def load_csv(path: Path, source: str) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            data_id = (r.get("data_id") or "").strip()
            if not data_id:
                continue
            risk = (r.get("risk_level") or "").strip()
            category = (r.get("scene_category") or r.get("category") or "").strip()
            subtype = (r.get("scene_subtype") or "").strip()
            rows.append({
                "id": data_id,
                "state": r.get("content") or "",
                "label": "高风险" if risk == "高风险" else "非高风险",
                "risk_level": risk,
                "is_fraud": int(r.get("is_fraud") or 0),
                "is_violation": int(r.get("is_violation") or 0),
                "category": category,
                "scene_subtype": subtype,
                "cohort": (r.get("cohort") or source).strip(),
                "source": (r.get("source_file") or path.name).strip(),
                "source_date": date_of({"source_date": r.get("source_date"), "data_id": data_id}),
                "label_source": (r.get("label_source") or source).strip(),
                "gold_status": (r.get("gold_status") or source).strip(),
            })
    return rows


def dedupe(rows: list[dict]) -> tuple[list[dict], dict]:
    by_id: dict[str, dict] = {}
    dup_ids = []
    for row in rows:
        if row["id"] in by_id:
            dup_ids.append(row["id"])
            continue
        by_id[row["id"]] = row
    id_unique = list(by_id.values())

    by_content: dict[str, dict] = {}
    dup_content = []
    for row in id_unique:
        key = content_hash(row["state"])
        if key in by_content:
            dup_content.append(row["id"])
            continue
        by_content[key] = row
    unique = list(by_content.values())
    stats = {
        "raw_rows": len(rows),
        "unique_id_rows": len(id_unique),
        "duplicate_id_rows": len(dup_ids),
        "unique_content_rows": len(unique),
        "duplicate_content_rows": len(dup_content),
    }
    return unique, stats


LARGE_CLUSTER = 100


def assign_clusters(rows: list[dict]) -> tuple[dict[str, str], dict]:
    for row in rows:
        row["content"] = row["state"]  # near_duplicate_groups expects "content"
    groups = near_duplicate_groups(rows)
    split_of: dict[str, str] = {}
    cluster_stats = {
        "n_clusters": len(groups),
        "multi_row_clusters": sum(len(g) > 1 for g in groups),
        "largest_cluster": max((len(g) for g in groups), default=0),
        "mixed_window_clusters": 0,
        "large_clusters_split_by_time": 0,
        "large_cluster_rows": 0,
        "moved_rows": 0,
    }
    split_sizes: collections.Counter[str] = collections.Counter()
    for group in groups:
        counts = collections.Counter(window_of(rows[i]["source_date"]) for i in group)
        if len(counts) > 1:
            cluster_stats["mixed_window_clusters"] += 1
        cluster_id = hashlib.sha256(
            "|".join(sorted(rows[i]["id"] for i in group)).encode("utf-8")
        ).hexdigest()[:16]
        if len(group) > LARGE_CLUSTER:
            # Generic call-center template (the current data has a 2,387-row
            # "低息贷款" script); forcing it into one split would either put
            # future rows into training or wipe out external.  Split it by date.
            cluster_stats["large_clusters_split_by_time"] += 1
            cluster_stats["large_cluster_rows"] += len(group)
            for i in group:
                split = window_of(rows[i]["source_date"])
                rows[i]["cluster_id"] = cluster_id
                rows[i]["cluster_size"] = len(group)
                rows[i]["cluster_policy"] = "split_by_time_large"
                split_of[rows[i]["id"]] = split
                split_sizes[split] += 1
            continue
        # Small cluster: keep it intact, assign to the latest window it touches
        # so no template is trained on and then tested on a later date.
        best = max(
            WINDOWS,
            key=lambda w: WINDOWS.index(w) if counts.get(w, 0) else -1,
        )
        cluster_stats["moved_rows"] += sum(
            1 for i in group if window_of(rows[i]["source_date"]) != best
        )
        for i in group:
            rows[i]["cluster_id"] = cluster_id
            rows[i]["cluster_size"] = len(group)
            rows[i]["cluster_policy"] = "cluster_latest_window"
            split_of[rows[i]["id"]] = best
            split_sizes[best] += 1
    return split_of, {**cluster_stats, "split_sizes": dict(split_sizes)}


def in_window(split: str, date: str) -> bool:
    if split == "cal":
        return date <= "20261107"
    if split == "dev":
        return "20261108" <= date <= "20261111"
    if split == "gate":
        return "20261112" <= date <= "20261114"
    if split == "external":
        return "20261115" <= date <= "20261125"
    return False


def summarize(rows: list[dict], split_of: dict[str, str], dedupe_stats: dict,
              cluster_stats: dict) -> dict:
    def count(key: str, subset=None) -> dict:
        subset = rows if subset is None else subset
        return dict(collections.Counter(str(r[key]) for r in subset).most_common())

    summary = {
        "rows": len(rows),
        "split": count("split"),
        "cohort": count("cohort"),
        "risk_level": count("risk_level"),
        "is_fraud": count("is_fraud"),
        "is_violation": count("is_violation"),
        "label": count("label"),
        "by_split": {},
        "dedupe": dedupe_stats,
        "clusters": cluster_stats,
    }
    for split in WINDOWS:
        sub = [r for r in rows if r["split"] == split]
        if not sub:
            continue
        summary["by_split"][split] = {
            "n": len(sub),
            "highrisk": sum(r["label"] == "高风险" for r in sub),
            "fraud_42": sum(r["is_fraud"] == 1 for r in sub),
            "highrisk_41": sum(
                r["label"] == "高风险" and r["is_fraud"] == 0 for r in sub
            ),
            "nonhigh": sum(r["label"] == "非高风险" for r in sub),
            "date_min": min(r["source_date"] for r in sub),
            "date_max": max(r["source_date"] for r in sub),
            "cohort": dict(collections.Counter(r["cohort"] for r in sub).most_common()),
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="eval_v2/goldens_highrisk_v2.jsonl")
    ap.add_argument("--summary", default="runs/v2/highrisk_gold_split.json")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    rows = load_csv(MAIN, "main") + load_csv(HQ, "hq_gold")
    unique, dedupe_stats = dedupe(rows)
    split_of, cluster_stats = assign_clusters(unique)
    kept = []
    dropped = collections.Counter()
    for row in unique:
        row["split"] = split_of[row["id"]]
        if in_window(row["split"], row["source_date"]):
            kept.append(row)
        else:
            dropped[row["split"]] += 1
    unique = kept
    dedupe_stats["post_window_rows"] = len(unique)
    cluster_stats["dropped_out_of_window"] = dict(dropped)
    summary = summarize(unique, split_of, dedupe_stats, cluster_stats)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.write:
        print("\n(dry-run; pass --write to write the JSONL and summary)")
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id", "state", "label", "split", "cohort", "risk_level",
        "is_fraud", "is_violation", "category", "scene_subtype",
        "source", "source_date", "label_source", "gold_status",
        "cluster_id", "cluster_size",
    ]
    with out.open("w", encoding="utf-8") as fh:
        for row in unique:
            fh.write(json.dumps({k: row.get(k) for k in fields}, ensure_ascii=False) + "\n")
    summary["output"] = str(out)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {out} ({len(unique)} rows)")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
