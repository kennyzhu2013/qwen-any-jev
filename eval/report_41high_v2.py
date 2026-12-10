#!/usr/bin/env python
"""Render the 4.1+4.2 combination report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.report_fmt import fixed as fmt  # noqa: E402


def cell(ev: dict, split: str, key: str):
    m = ev.get(split, {})
    if key == "recall":
        return fmt(m.get("recall"))
    if key == "fpr":
        return fmt(m.get("fpr"))
    bt = (m.get("by_type") or {}).get(key, {})
    return f"{bt.get('n', '—')} / {fmt(bt.get('recall'))}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="runs/v2/gate_results_41high_v2.json")
    ap.add_argument("--out", default="runs/v2/report_41high_v2.md")
    args = ap.parse_args()
    r = json.loads(Path(args.results).read_text(encoding="utf-8"))

    lines = [
        "# 4.1 专用头 + 4.2 头：OR / 联合阈值（新 gold）",
        "",
        f"- 4.1 头：layer {r['head41']['selection']['layer']} / "
        f"L2 {r['head41']['selection']['l2']} / "
        f"cw {r['head41']['selection']['class_weight']} / "
        f"t41 {r['head41']['selection']['threshold_41_fpr10']:.4f}",
        f"- 4.2 头：layer {r['head42']['selection']['layer']} / "
        f"L2 {r['head42']['selection']['l2']} / "
        f"cw {r['head42']['selection']['class_weight']} / "
        f"t42 {r['head42']['selection']['threshold_42_fpr10']:.4f}",
        f"- joint_max 阈值：{r['joint_max']['threshold']:.4f}；"
        f"joint_grid：{r['joint_grid']['thresholds']}",
        "",
        "| 规则 | dev FPR | gate recall | gate FPR | gate 4.2 | gate 4.1 | "
        "external recall | external FPR | external 4.2 | external 4.1 |",
        "|---|---:|---:|---:|---|---|---:|---:|---|---|",
    ]
    for name, key in (
        ("4.1 head alone", "head41"),
        ("4.2 head alone", "head42"),
        ("OR @individual FPR10", "or_unconstrained"),
        ("joint max-score @dev FPR10", "joint_max"),
        ("joint 2D OR @dev FPR10", "joint_grid"),
    ):
        ev = r[key]["eval"]
        lines.append(
            f"| {name} | {cell(ev, 'dev', 'fpr')} | {cell(ev, 'gate', 'recall')} | "
            f"{cell(ev, 'gate', 'fpr')} | {cell(ev, 'gate', '4.2_fraud')} | "
            f"{cell(ev, 'gate', '4.1_high')} | {cell(ev, 'external', 'recall')} | "
            f"{cell(ev, 'external', 'fpr')} | {cell(ev, 'external', '4.2_fraud')} | "
            f"{cell(ev, 'external', '4.1_high')} |"
        )
    lines += [
        "",
        "## 约束与判读",
        "",
        f"- dev 组合 FPR≤10%：{'✅' if r['criteria']['dev_combined_fpr_le_0.10'] else '❌'}",
        f"- gate recall ≥0.90：{'✅' if r['criteria']['gate_recall_ge_0.90'] else '❌'}",
        f"- external recall ≥0.90：{'✅' if r['criteria']['external_recall_ge_0.90'] else '❌'}",
        "- OR（各自 dev FPR10）只是对照，组合 FPR 通常会超过 10%；"
        "联合阈值以 dev 组合 FPR≤10% 校准，gate/external 的 FPR 是实测值，"
        "不能保证仍在 10% 以内。",
        "- 4.2 / 4.1 分列是 `is_fraud=1` / `is_fraud=0` 的高风险子集；"
        "4.1 正例仍少，external 的 4.1 结论受样本量限制。",
    ]
    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
