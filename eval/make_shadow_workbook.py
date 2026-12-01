#!/usr/bin/env python
"""Build the 2-week shadow-run review workbook from frozen probe scores.

Inputs:
  * ``shadow_1101_1116.jsonl``: deduped high-risk calls with agent silver labels;
  * ``shadow_1101_1116/predictions.jsonl``: frozen-head probabilities.

Outputs:
  * ``shadow_1101_1116/review.xlsx``: summary + flagged calls + unflagged FN sample;
  * ``shadow_1101_1116/summary.json``: counts and silver-label agreement.

The agent labels are silver, not human gold; the workbook is for human review.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.score_external import load_thresholds  # noqa: E402

THRESHOLD = 0.5  # overwritten from --gate-results in main()
HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(color="FFFFFF", bold=True)
MANUAL_FILL = PatternFill("solid", fgColor="DDEBF7")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")

COLUMNS = [
    ("序号", 6), ("日期", 11), ("callid", 22), ("probe_P涉诈", 11),
    ("probe判定", 9), ("agent_is_fraud", 12), ("agent场景", 24),
    ("agent子类", 20), ("内容", 100), ("复核_is_fraud", 12),
    ("复核_scene", 24), ("复核_subtype", 20), ("复核依据", 40),
    ("复核人", 10), ("复核日期", 12),
]
MANUAL = {"复核_is_fraud", "复核_scene", "复核_subtype", "复核依据", "复核人", "复核日期"}


def safe(value) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in "=+-@":
        text = "'" + text
    return text


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_table(ws, rows: list[dict], preds: dict[str, dict]) -> None:
    ws.append([c for c, _ in COLUMNS])
    for idx, (name, width) in enumerate(COLUMNS, start=1):
        cell = ws.cell(row=1, column=idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center",
                                   horizontal="center")
        cell.border = BORDER
        ws.column_dimensions[get_column_letter(idx)].width = width
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{len(rows) + 1}"

    for n, r in enumerate(rows, start=1):
        p = preds[r["id"]]["probs"][1]
        ws.append([
            n, r.get("source_date", ""), r["id"], p,
            "涉诈" if p >= THRESHOLD else "非涉诈",
            r.get("agent_is_fraud", ""), r.get("agent_scene", ""),
            r.get("agent_subtype", ""), safe(r.get("state", "")),
            "", "", "", "", "", "",
        ])
        line = ws.max_row
        ws.row_dimensions[line].height = 58
        for col, cell in enumerate(ws[line], start=1):
            cell.alignment = WRAP
            cell.border = BORDER
            if COLUMNS[col - 1][0] in MANUAL:
                cell.fill = MANUAL_FILL
            elif COLUMNS[col - 1][0] == "probe_P涉诈":
                cell.number_format = "0.000"

    if rows:
        last = len(rows) + 1
        dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
        ws.add_data_validation(dv)
        col = get_column_letter([c for c, _ in COLUMNS].index("复核_is_fraud") + 1)
        dv.add(f"{col}2:{col}{last}")


def write_summary(ws, rows: list[dict], preds: dict[str, dict],
                  flagged: list[dict], unflagged_sample: list[dict]) -> dict:
    ws.title = "汇总"
    for col, width in zip("ABCDEFG", [22, 12, 12, 12, 12, 14, 14]):
        ws.column_dimensions[col].width = width
    ws["A1"] = "FPR10 影子运行汇总（2026-11-01..11-16）"
    ws["A1"].font = Font(bold=True, size=14)
    ws.merge_cells("A1:G1")

    n = len(rows)
    agent_fraud = sum(1 for r in rows if int(r.get("agent_is_fraud") or 0) == 1)
    flagged_ids = {r["id"] for r in flagged}
    tp = sum(1 for r in rows if r["id"] in flagged_ids and int(r.get("agent_is_fraud") or 0) == 1)
    fp = len(flagged) - tp
    fn = agent_fraud - tp
    tn = n - agent_fraud - fp
    summary = {
        "n": n, "threshold": THRESHOLD,
        "flagged": len(flagged), "flagged_rate": len(flagged) / n if n else None,
        "agent_fraud": agent_fraud,
        "agent_fraud_rate": agent_fraud / n if n else None,
        "silver_tp": tp, "silver_fp": fp, "silver_fn": fn, "silver_tn": tn,
        "silver_precision": tp / (tp + fp) if tp + fp else None,
        "silver_recall": tp / (tp + fn) if tp + fn else None,
        "days": len({r.get("source_date") for r in rows}),
        "flagged_per_day": len(flagged) / len({r.get("source_date") for r in rows}),
    }
    lines = [
        ("总通话", n), ("FPR10 阈值", THRESHOLD),
        ("标记数", len(flagged)), ("标记率", f"{summary['flagged_rate']:.1%}"),
        ("agent 判涉诈", agent_fraud), ("agent 涉诈率", f"{summary['agent_fraud_rate']:.1%}"),
        ("标记∩agent涉诈 (TP)", tp), ("标记-非涉诈 (FP)", fp),
        ("未标记-agent涉诈 (FN)", fn), ("未标记-非涉诈 (TN)", tn),
        ("precision vs agent silver", f"{summary['silver_precision']:.3f}"),
        ("recall vs agent silver", f"{summary['silver_recall']:.3f}"),
        ("覆盖天数", summary["days"]),
        ("日均标记量", f"{summary['flagged_per_day']:.0f}"),
        ("已标记复核", len(flagged)), ("未标记 FN 抽样", len(unflagged_sample)),
    ]
    ws.append([]); ws.append(["指标", "值"])
    header_row = ws.max_row
    for cell in ws[header_row]:
        cell.fill = HEADER_FILL; cell.font = HEADER_FONT; cell.border = BORDER
    for key, value in lines:
        ws.append([key, value])
        for cell in ws[ws.max_row]:
            cell.border = BORDER
            cell.alignment = Alignment(vertical="center")

    start = ws.max_row + 2
    ws.cell(row=start, column=1, value="按日期").font = Font(bold=True)
    ws.append(["日期", "n", "agent涉诈", "标记数", "标记率", "precision", "recall"])
    hdr = ws.max_row
    for cell in ws[hdr]:
        cell.fill = HEADER_FILL; cell.font = HEADER_FONT; cell.border = BORDER
    by_date = collections.defaultdict(list)
    for r in rows:
        by_date[r.get("source_date", "")].append(r)
    for date in sorted(by_date):
        rr = by_date[date]
        fl = [r for r in rr if r["id"] in flagged_ids]
        af = sum(1 for r in rr if int(r.get("agent_is_fraud") or 0) == 1)
        t = sum(1 for r in fl if int(r.get("agent_is_fraud") or 0) == 1)
        prec = t / len(fl) if fl else 0.0
        rec = t / af if af else 0.0
        ws.append([date, len(rr), af, len(fl), f"{len(fl)/len(rr):.1%}",
                   f"{prec:.3f}", f"{rec:.3f}"])
        for cell in ws[ws.max_row]:
            cell.border = BORDER
            cell.alignment = Alignment(vertical="center")

    start = ws.max_row + 2
    ws.cell(row=start, column=1, value="按 agent 场景").font = Font(bold=True)
    ws.append(["场景", "n", "agent涉诈", "标记数", "标记率", "precision", "recall"])
    hdr = ws.max_row
    for cell in ws[hdr]:
        cell.fill = HEADER_FILL; cell.font = HEADER_FONT; cell.border = BORDER
    by_scene = collections.defaultdict(list)
    for r in rows:
        by_scene[r.get("agent_scene", "")].append(r)
    for scene, rr in sorted(by_scene.items(), key=lambda kv: -len(kv[1])):
        fl = [r for r in rr if r["id"] in flagged_ids]
        af = sum(1 for r in rr if int(r.get("agent_is_fraud") or 0) == 1)
        t = sum(1 for r in fl if int(r.get("agent_is_fraud") or 0) == 1)
        prec = t / len(fl) if fl else 0.0
        rec = t / af if af else 0.0
        ws.append([scene, len(rr), af, len(fl), f"{len(fl)/len(rr):.1%}",
                   f"{prec:.3f}", f"{rec:.3f}"])
        for cell in ws[ws.max_row]:
            cell.border = BORDER
            cell.alignment = Alignment(vertical="center")
    return summary


def write_notes(ws) -> None:
    ws.title = "说明"
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 110
    lines = [
        ("用途", "2026-11-01..11-16 高风险流量的 FPR10 影子运行复核表。"),
        ("冻结配置", "Qwen3.5-4B layer 24 / L2 0.1 / balanced；阈值 0.1403（dev FPR10）。"),
        ("队列", "已标记：score≥0.1403 的全部通话；未标记抽样：随机 200 条，用于 FN 审计。"
                 "另单列「引导加微已标记」和「引导加微未标记抽样 200」——该场景占 agent 涉诈 60%，"
                 "且 vs silver recall 只有 0.367，优先复核。"),
        ("标签提醒", "agent_is_fraud 是 CQ agent 的 silver 标签，不是人工金标；汇总里的 precision/recall 只是与 silver 的一致性，最终以人工复核为准。"),
        ("复核口径", "复核_is_fraud：1=4.2 涉诈；0=非 4.2；复核_scene/subtype 按 spec。"),
        ("监控", "每日标记率若偏离 bootstrap 值（汇总页）±3pp，暂停并排查漂移。"),
        ("Go/No-go", "人工复核后 recall≥0.90 且复核量可承受 → 上线；否则按 shadow_run_protocol.md 处理。"),
    ]
    for i, (key, value) in enumerate(lines, start=1):
        ws.cell(row=i, column=1, value=key).font = Font(bold=True)
        ws.cell(row=i, column=2, value=value).alignment = WRAP
        ws.row_dimensions[i].height = 42


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goldens", default="runs/external_cq/shadow_1101_1116.jsonl")
    ap.add_argument("--predictions",
                    default="runs/external_cq/shadow_1101_1116/predictions.jsonl")
    ap.add_argument("--out-dir", default="runs/external_cq/shadow_1101_1116")
    ap.add_argument("--unflagged-sample", type=int, default=200)
    ap.add_argument("--gate-results", default="runs/v2/gate_results.json")
    ap.add_argument("--threshold-name", default="fpr_10")
    args = ap.parse_args()

    global THRESHOLD
    THRESHOLD = load_thresholds(Path(args.gate_results))[args.threshold_name]

    goldens = load_jsonl(Path(args.goldens))
    preds = {r["id"]: r for r in load_jsonl(Path(args.predictions))}
    rows = [r for r in goldens if r["id"] in preds]
    flagged = [r for r in rows if float(preds[r["id"]]["probs"][1]) >= THRESHOLD]
    unflagged = [r for r in rows if float(preds[r["id"]]["probs"][1]) < THRESHOLD]
    sample = random.Random(20261124).sample(
        unflagged, min(args.unflagged_sample, len(unflagged)))
    guide_scene = "引导贷款用户添加第三方微信"
    guide_flagged = [r for r in flagged if r.get("agent_scene") == guide_scene]
    guide_unflagged = [r for r in unflagged if r.get("agent_scene") == guide_scene]
    guide_sample = random.Random(20261125).sample(
        guide_unflagged, min(args.unflagged_sample, len(guide_unflagged)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    write_notes(wb.active)
    summary = write_summary(wb.create_sheet(), rows, preds, flagged, sample)
    write_table(wb.create_sheet(f"已标记{len(flagged)}"), flagged, preds)
    write_table(wb.create_sheet(f"未标记抽样{len(sample)}"), sample, preds)
    write_table(wb.create_sheet(f"引导加微已标记{len(guide_flagged)}"),
                guide_flagged, preds)
    write_table(wb.create_sheet(f"引导加微未标记抽样{len(guide_sample)}"),
                guide_sample, preds)
    wb.save(out_dir / "review.xlsx")

    with (out_dir / "shadow_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    with (out_dir / "flagged.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "source_date", "probe_p", "agent_is_fraud",
                         "agent_scene", "agent_subtype", "content"])
        for r in flagged:
            writer.writerow([r["id"], r.get("source_date"),
                             preds[r["id"]]["probs"][1], r.get("agent_is_fraud"),
                             r.get("agent_scene"), r.get("agent_subtype"),
                             r.get("state")])
    with (out_dir / "unflagged_sample.csv").open(
            "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "source_date", "probe_p", "agent_is_fraud",
                         "agent_scene", "agent_subtype", "content"])
        for r in sample:
            writer.writerow([r["id"], r.get("source_date"),
                             preds[r["id"]]["probs"][1], r.get("agent_is_fraud"),
                             r.get("agent_scene"), r.get("agent_subtype"),
                             r.get("state")])

    print(f"n={summary['n']} flagged={summary['flagged']} "
          f"({summary['flagged_rate']:.1%}) agent_fraud={summary['agent_fraud']} "
          f"silver_precision={summary['silver_precision']:.3f} "
          f"silver_recall={summary['silver_recall']:.3f} "
          f"flagged/day={summary['flagged_per_day']:.0f}")
    print(f"wrote {out_dir/'review.xlsx'} and shadow_summary.json/csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
