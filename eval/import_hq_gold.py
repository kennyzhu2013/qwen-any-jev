#!/usr/bin/env python
"""Import the 高质量数据集.csv sources as human gold.

Policy (business decision, 2026-12-01):
  * the four ``*_match_result.csv`` files are human-reviewed + agent-agreed
    and are human gold;
  * ``CQ_highrisk_level_1101-1116.csv`` is also treated as human gold per
    business confirmation, even though its export only carries ``cq_agent_*``
    columns.  The original agent fields are kept as ``old_*`` audit columns.
  * ``*_unmatch_result.csv`` is NOT imported here; it is not gold.

The output is additive: ``assets/复核数据_hq_gold.csv`` and
``runs/hq_gold/summary.json``.  The frozen ``assets/复核数据_v2.csv`` and
``eval_v2/`` artifacts are not modified.

Usage:
  python eval/import_hq_gold.py            # dry-run stats
  python eval/import_hq_gold.py --write    # write CSV + summary
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
from pathlib import Path

BASE = Path("/nfsdisk3/dataset/industry_card")
MATCH_FILES = [
    (
        "human_hq_match_1015-1102",
        BASE / "chongqing/trainning_summary/chongqing20261015-1102_match_result.csv",
    ),
    (
        "human_hq_match_1030-1102_normal",
        BASE / "chongqing/trainning_summary/chongqing20261030-1102_normal_match_result.csv",
    ),
    (
        "human_hq_match_1103-1113",
        BASE / "chongqing/trainning_summary/chongqing20261103-1113_match_result.csv",
    ),
    (
        "human_hq_match_1115-1125",
        BASE / "chongqing/trainning_summary/chongqing20261115-1125_match_result.csv",
    ),
]
HIGHRISK_FILE = BASE / "Agent_dataset/CQ_highrisk_level_1101-1116.csv"
HIGHRISK_COHORT = "human_highrisk_1101_1116"

# 4.1 violation categories (new standard); everything else with a category is 4.2.
V41 = {
    "引流第三方平台",
    "贷款相关",
    "法律服务",
    "企业营销与招商服务",
    "商品推销",
    "商业地产",
    "违规催收",
    "其他",
}
# Known 4.2 variants present in the exports.  ``验证码/短信转发诈骗`` is in the
# source's 23-category table but not in the spec's 22 headings; keep it as 4.2.
V42 = {
    "机票退、改签诈骗",
    "手机租赁套路贷诈骗",
    "证券投资类",
    "网贷平台退息退费",
    "个体工商户年报补录收费",
    "验证码/短信转发诈骗",
    "贷款相关-ab贷",
    "引导贷款用户添加第三方微信",
    "套路运诈骗",
    "抖音会员关闭诈骗",
    "电商平台刷单送礼物诈骗",
    "套路租房诈骗",
    "六合彩特码诈骗",
    "货运送现金诈骗",
    "创业导师诈骗",
    "拼多多退保诈骗",
    "聊天代付外卖诈骗",
    "失物招领/车祸目击人敲诈诈骗",
    "抖音/快手网红奖金冒领诈骗",
    "店铺搭建诈骗",
    "扶贫救助诈骗",
    "开箱密码诈骗",
    "冒充快递中心理赔诈骗",
    "冒充快递理赔诈骗",
}
RISK_MAP = {
    "0": "合规",
    "1": "高风险",
    "2": "中风险",
    "3": "低风险",
    "正常": "合规",
    "高": "高风险",
    "中": "中风险",
    "低": "低风险",
    "高风险": "高风险",
    "中风险": "中风险",
    "低风险": "低风险",
    "合规": "合规",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def base_row(
    *,
    data_id: str,
    content: str,
    label_v2: str,
    is_violation: int,
    is_fraud: int,
    risk_level: str,
    scene_category: str,
    scene_subtype: str,
    gold_status: str,
    label_source: str,
    cohort: str,
    source_file: str,
    source_date: str,
    old_label: str,
    old_risk: str,
    old_category: str,
    note: str = "",
) -> dict:
    return {
        "data_id": data_id,
        "content": content,
        "label_v2": label_v2,
        "is_violation": is_violation,
        "is_fraud": is_fraud,
        "risk_level": risk_level,
        "scene_category": scene_category,
        "scene_subtype": scene_subtype,
        "gold_status": gold_status,
        "label_source": label_source,
        "cohort": cohort,
        "source_file": source_file,
        "source_date": source_date,
        "old_label": old_label,
        "old_risk_level": old_risk,
        "old_category": old_category,
        "note": note,
    }


def read_match_rows() -> list[dict]:
    rows: list[dict] = []
    for cohort, path in MATCH_FILES:
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as fh:
            for r in csv.DictReader(fh):
                old_label = (r.get("label") or "").strip()
                category = (r.get("category") or "").strip()
                old_risk = (r.get("risk_level") or "").strip()
                risk = RISK_MAP.get(old_risk, old_risk or "合规")
                is_violation = 1 if old_label == "涉诈" else 0
                is_fraud = 1 if is_violation and category in V42 else 0
                rows.append(
                    base_row(
                        data_id=(r.get("callid") or "").strip(),
                        content=r.get("content") or "",
                        label_v2="涉诈" if is_fraud else "非涉诈",
                        is_violation=is_violation,
                        is_fraud=is_fraud,
                        risk_level=risk if is_violation else "合规",
                        scene_category=category,
                        scene_subtype="",
                        gold_status="human_gold",
                        label_source="human_hq_match",
                        cohort=cohort,
                        source_file=path.name,
                        source_date=(r.get("source_date") or "").strip(),
                        old_label=old_label,
                        old_risk=risk,
                        old_category=category,
                    )
                )
    return rows


def read_highrisk_rows() -> list[dict]:
    if not HIGHRISK_FILE.exists():
        raise FileNotFoundError(HIGHRISK_FILE)
    rows: list[dict] = []
    with HIGHRISK_FILE.open(encoding="utf-8-sig", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            data_id = (r.get("data_id") or "").strip()
            category = (r.get("cq_agent_scene_category") or "").strip()
            subtype = (r.get("cq_agent_scene_subtype") or "").strip()
            agent_fraud = (r.get("cq_agent_is_fraud") or "").strip()
            is_fraud = 1 if category in V42 else 0
            note = ""
            if agent_fraud == "1" and not is_fraud:
                note = "agent_is_fraud=1 but category is 4.1; is_fraud derived from category"
            rows.append(
                base_row(
                    data_id=data_id,
                    content=r.get("content") or "",
                    label_v2="涉诈" if is_fraud else "非涉诈",
                    is_violation=1,
                    is_fraud=is_fraud,
                    risk_level="高风险",
                    scene_category=category,
                    scene_subtype=subtype,
                    gold_status="human_gold_confirmed",
                    label_source="human_confirmed_agent_highrisk",
                    cohort=HIGHRISK_COHORT,
                    source_file=HIGHRISK_FILE.name,
                    source_date=data_id[:8],
                    old_label="涉诈" if agent_fraud == "1" else "违规",
                    old_risk=(r.get("cq_agent_risk_level") or "").strip(),
                    old_category=category,
                    note=note,
                )
            )
    return rows


def dedupe(rows: list[dict]) -> tuple[list[dict], dict]:
    by_id: dict[str, dict] = {}
    duplicate_ids: list[dict] = []
    for row in rows:
        key = row["data_id"]
        if key in by_id:
            duplicate_ids.append(row)
            continue
        by_id[key] = row
    id_unique = list(by_id.values())

    by_content: dict[str, dict] = {}
    duplicate_content: list[dict] = []
    for row in id_unique:
        key = content_hash(row["content"])
        if key in by_content:
            duplicate_content.append(row)
            continue
        by_content[key] = row
    unique = list(by_content.values())
    stats = {
        "raw_rows": len(rows),
        "unique_id_rows": len(id_unique),
        "duplicate_id_rows": len(duplicate_ids),
        "unique_content_rows": len(unique),
        "duplicate_content_rows": len(duplicate_content),
        "duplicate_ids": [r["data_id"] for r in duplicate_ids[:20]],
        "duplicate_content_ids": [r["data_id"] for r in duplicate_content[:20]],
    }
    return unique, stats


def summarize(rows: list[dict], dup_stats: dict) -> dict:
    def count(key: str) -> dict:
        return dict(collections.Counter(str(r[key]) for r in rows).most_common())

    dates = sorted(r["source_date"] for r in rows if r["source_date"])
    highrisk = [r for r in rows if r["risk_level"] == "高风险"]
    fraud = [r for r in rows if r["is_fraud"] == 1]
    summary = {
        "policy": {
            "gold": [
                "four *_match_result.csv files (human review + agent agreement)",
                "CQ_highrisk_level_1101-1116.csv (business-confirmed human gold; source export carries cq_agent_* only)",
            ],
            "not_gold": ["*_unmatch_result.csv"],
        },
        "rows": len(rows),
        "cohort": count("cohort"),
        "gold_status": count("gold_status"),
        "risk_level": count("risk_level"),
        "is_fraud": count("is_fraud"),
        "is_violation": count("is_violation"),
        "label_v2": count("label_v2"),
        "highrisk_total": len(highrisk),
        "highrisk_42": sum(1 for r in highrisk if r["is_fraud"] == 1),
        "highrisk_41": sum(1 for r in highrisk if r["is_fraud"] == 0),
        "fraud_total": len(fraud),
        "fraud_by_category": dict(
            collections.Counter(r["scene_category"] for r in fraud).most_common()
        ),
        "highrisk_by_category": dict(
            collections.Counter(r["scene_category"] for r in highrisk).most_common()
        ),
        "date_min": dates[0] if dates else None,
        "date_max": dates[-1] if dates else None,
        "dedupe": dup_stats,
    }
    return summary


def overlap_with_main(rows: list[dict]) -> dict:
    main_path = Path("assets/复核数据_v2.csv")
    if not main_path.exists():
        return {"main": str(main_path), "exists": False}
    main = list(csv.DictReader(main_path.open(encoding="utf-8-sig")))
    main_ids = {r["data_id"] for r in main}
    overlap = [r for r in rows if r["data_id"] in main_ids]
    return {
        "main": str(main_path),
        "exists": True,
        "main_rows": len(main),
        "overlap_rows": len(overlap),
        "overlap_by_cohort": dict(
            collections.Counter(r["cohort"] for r in overlap).most_common()
        ),
        "overlap_by_risk": dict(
            collections.Counter(r["risk_level"] for r in overlap).most_common()
        ),
        "overlap_highrisk": sum(1 for r in overlap if r["risk_level"] == "高风险"),
        "overlap_fraud": sum(1 for r in overlap if r["is_fraud"] == 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="assets/复核数据_hq_gold.csv")
    ap.add_argument("--summary", default="runs/hq_gold/summary.json")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    rows = read_match_rows() + read_highrisk_rows()
    unique, dup_stats = dedupe(rows)
    summary = summarize(unique, dup_stats)
    summary["overlap_with_main"] = overlap_with_main(unique)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.write:
        print("\n(dry-run; pass --write to write the CSV and summary)")
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(unique[0].keys())
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(unique)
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
