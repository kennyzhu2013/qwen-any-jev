#!/usr/bin/env python
"""Build the shadow review workbook for the frozen two-stage triage.

Reads ``eval/score_triage.py`` predictions and samples:
  * cleared stream: all if <= 300, else by score band (0-0.02, ..., 0.08-0.10);
  * Stage 1 unflagged stream: stratified by source_date for FN audit;
  * kept review stream: all or a sampled fraction.

Outputs CSV samples, ``sampling_summary.json`` and ``shadow_workbook.xlsx``.
Review columns are left blank for human annotation.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

BANDS = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.08), (0.08, 0.10)]
REVIEW_COLS = [
    "复核_is_fraud", "复核_risk_level", "复核_scene", "复核_subtype",
    "复核依据", "复核人", "复核日期",
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def band_of(score: float) -> str:
    for lo, hi in BANDS:
        if lo <= score < hi:
            return f"[{lo:.2f},{hi:.2f})"
    return "other"


def stratified_sample(rows: list[dict], n: int, key_fn, seed: int):
    if n >= len(rows):
        return rows, {str(key_fn(r)): 1.0 for r in rows}
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        groups[str(key_fn(r))].append(r)
    total = len(rows)
    alloc = {k: max(1, int(round(n * len(v) / total))) for k, v in groups.items()}
    # trim to n, starting with the largest allocations
    while sum(alloc.values()) > n:
        k = max(alloc, key=lambda x: alloc[x])
        if alloc[k] <= 1:
            break
        alloc[k] -= 1
    rng = random.Random(seed)
    out, weights = [], {}
    for k, v in groups.items():
        take = min(alloc[k], len(v))
        weights[k] = len(v) / max(take, 1)
        for r in rng.sample(v, take):
            r["sample_weight"] = weights[k]
            out.append(r)
    return out, weights


def write_csv(path: Path, rows: list[dict]):
    fields = [
        "id", "split", "source_date", "cohort", "category",
        "p41", "pmain", "p_loan", "score", "score_band",
        "sample_weight", "content", *REVIEW_COLS,
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            out = {k: r.get(k) for k in fields}
            out["score_band"] = r.get("score_band") or band_of(float(r.get("score") or 0))
            out["sample_weight"] = float(r.get("sample_weight", 1.0))
            for c in REVIEW_COLS:
                out[c] = ""
            w.writerow(out)


def add_sheet(wb: Workbook, title: str, rows: list[dict], weights=None):
    ws = wb.create_sheet(title)
    headers = [
        "id", "source_date", "cohort", "category", "score_band", "score",
        "p41", "pmain", "p_loan", "sample_weight", "content", *REVIEW_COLS,
    ]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="4F81BD")
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for r in rows:
        band = r.get("score_band") or band_of(float(r.get("score") or 0))
        w = float(r.get("sample_weight", 1.0))
        content = (r.get("content") or "")
        if len(content) > 30000:
            content = content[:30000] + "\n...[truncated]"
        ws.append([
            r.get("id"), r.get("source_date"), r.get("cohort"), r.get("category"),
            band, round(float(r.get("score") or 0), 6),
            round(float(r.get("p41") or 0), 6), round(float(r.get("pmain") or 0), 6),
            round(float(r.get("p_loan") or 0), 6), round(w, 4), content,
            *["" for _ in REVIEW_COLS],
        ])
    widths = {"id": 24, "source_date": 12, "cohort": 28, "category": 24,
              "score_band": 12, "score": 10, "p41": 9, "pmain": 9,
              "p_loan": 9, "sample_weight": 12, "content": 70}
    for i, h in enumerate(headers, 1):
        ws.column_dimensions[get_column_letter(i)].width = widths.get(h, 16)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    if rows:
        for col, choices in (("复核_is_fraud", "1,0"), ("复核_risk_level", "合规,低,中,高")):
            letter = get_column_letter(headers.index(col) + 1)
            dv = DataValidation(type="list", formula1=f'"{choices}"', allow_blank=True)
            dv.add(f"{letter}2:{letter}{len(rows) + 1}")
            ws.add_data_validation(dv)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--cleared-all-threshold", type=int, default=300)
    ap.add_argument("--cleared-per-band", type=int, default=100)
    ap.add_argument("--unflagged-n", type=int, default=300)
    ap.add_argument("--kept-rate", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--dry-run", action="store_true",
                    help="label the workbook as a pipeline dry-run")
    args = ap.parse_args()

    preds = load_jsonl(Path(args.predictions))
    if args.split:
        preds = [r for r in preds if r["split"] == args.split]
    gold = {r["id"]: r for r in load_jsonl(Path(args.goldens))}
    for r in preds:
        g = gold.get(r["id"], {})
        r["content"] = g.get("state") or ""
        r["source_date"] = r.get("source_date") or g.get("source_date") or ""
        r["cohort"] = r.get("cohort") or g.get("cohort") or ""
        r["category"] = r.get("category") or g.get("category") or ""

    cleared = [r for r in preds if r["clear"]]
    kept = [r for r in preds if r["keep"]]
    unflagged = [r for r in preds if not r["stage1"]]

    rng = random.Random(args.seed)
    if len(cleared) <= args.cleared_all_threshold:
        cleared_sample = cleared
        cleared_weights = {band_of(float(r["score"])): 1.0 for r in cleared}
    else:
        groups = collections.defaultdict(list)
        for r in cleared:
            groups[band_of(float(r["score"]))].append(r)
        cleared_sample, cleared_weights = [], {}
        for band, rows in groups.items():
            take = min(len(rows), args.cleared_per_band)
            cleared_weights[band] = len(rows) / max(take, 1)
            cleared_sample.extend(rng.sample(rows, take))
    for r in cleared_sample:
        r["sample_weight"] = cleared_weights.get(band_of(float(r["score"])), 1.0)

    unflagged_sample, unflagged_weights = stratified_sample(
        unflagged, args.unflagged_n, lambda r: (r.get("source_date") or "", r.get("cohort") or ""),
        args.seed,
    )
    if args.kept_rate >= 1.0 or not kept:
        kept_sample = kept
        kept_weights = None
    else:
        kept_sample, kept_weights = stratified_sample(
            kept, int(round(args.kept_rate * len(kept))),
            lambda r: (r.get("source_date") or "", r.get("cohort") or ""), args.seed,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "cleared_sample.csv", cleared_sample)
    write_csv(out_dir / "unflagged_sample.csv", unflagged_sample)
    write_csv(out_dir / "kept_sample.csv", kept_sample)

    summary = {
        "dry_run": bool(args.dry_run),
        "split": args.split or "all",
        "n": len(preds),
        "stage1": len(cleared) + len(kept),
        "clear": len(cleared),
        "keep": len(kept),
        "unflagged": len(unflagged),
        "samples": {
            "cleared": {"population": len(cleared), "sample": len(cleared_sample),
                        "weights": cleared_weights},
            "unflagged": {"population": len(unflagged), "sample": len(unflagged_sample),
                          "weights": unflagged_weights},
            "kept": {"population": len(kept), "sample": len(kept_sample),
                     "weights": kept_weights or {}},
        },
    }
    (out_dir / "sampling_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    wb = Workbook()
    ws = wb.active
    ws.title = "说明"
    ws["A1"] = "二阶段分诊影子复核"
    ws["A1"].font = Font(bold=True, size=14)
    lines = [
        "冻结配置：Stage 1 OR (t41=0.0248 / tmain=0.1060) + 全量 loan-router 0.10 + 主头保护",
        "自动清除：Stage 1 flagged 且 predicted 贷款相关 (p_loan>=0.5) 且 max(p41,pmain)<0.10",
        "predicted non-loan 一律保留；pmain>=0.1060 一律保留。",
        f"本批：{summary['n']} 条；Stage 1 标记 {summary['stage1']}；清除 {summary['clear']}；"
        f"保留复核 {summary['keep']}；未标记 {summary['unflagged']}。",
        f"清除流抽检 {len(cleared_sample)}/{len(cleared)}；"
        f"未标记 FN 抽检 {len(unflagged_sample)}/{len(unflagged)}；"
        f"保留复核抽检 {len(kept_sample)}/{len(kept)}。",
        "复核列：复核_is_fraud (1/0) 与 复核_risk_level (合规/低/中/高) 必填；"
        "复核_scene、复核依据、复核人、复核日期。",
        "高风险 = 复核_risk_level=高（4.2 涉诈一律为高；4.1 高风险 is_fraud=0）。"
        "不要只看 复核_is_fraud，否则会漏掉 4.1 高风险。",
        "重点：清除流低分带是静默漏判高风险区；未标记流用于估 Stage 1 FN。",
    ]
    if args.dry_run:
        lines.append("⚠ 本工作簿是 pipeline dry-run，不是 11/26 之后的目标流量；不要用于上线结论。")
    for i, text in enumerate(lines, 3):
        ws.cell(row=i, column=1, value=text)
    ws.column_dimensions["A"].width = 120

    add_sheet(wb, "清除流抽检", cleared_sample, cleared_weights)
    add_sheet(wb, "未标记FN抽检", unflagged_sample, unflagged_weights)
    add_sheet(wb, "保留复核抽检", kept_sample, kept_weights or {})

    ws2 = wb.create_sheet("汇总")
    ws2.append(["项目", "数量/说明"])
    for k, v in [
        ("本批通话", summary["n"]),
        ("Stage 1 标记", summary["stage1"]),
        ("自动清除", summary["clear"]),
        ("保留复核", summary["keep"]),
        ("Stage 1 未标记", summary["unflagged"]),
        ("清除流抽检", f"{len(cleared_sample)}/{len(cleared)}"),
        ("未标记 FN 抽检", f"{len(unflagged_sample)}/{len(unflagged)}"),
        ("保留复核抽检", f"{len(kept_sample)}/{len(kept)}"),
        ("高风险判定", "复核_risk_level=高；4.2 = 其中 复核_is_fraud=1，4.1高 = 其余"),
        ("TP 清除率", "清除流中高风险（估计数）/ 全部高风险（清除+保留+未标记，估计数）"),
        ("清除 precision", "清除流中高风险 / 清除总数"),
        ("Stage 1 recall", "（清除流 + 保留复核）中高风险 / 全部高风险"),
        ("结算", "填完后运行 eval/triage_shadow_monitor.py --workbook <本文件>；"
                 "各流按抽样分层与 sample_weight 加权，不要手工汇总"),
    ]:
        ws2.append([k, v])
    ws2.column_dimensions["A"].width = 28
    ws2.column_dimensions["B"].width = 100

    xlsx = out_dir / "shadow_workbook.xlsx"
    wb.save(xlsx)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {xlsx} and sample CSVs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
