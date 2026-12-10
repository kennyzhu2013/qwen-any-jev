#!/usr/bin/env python
"""Render the rebuilt high-risk probe report (gate + external, 4.2/4.1 split)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.report_fmt import fixed as fmt  # noqa: E402


def row(name: str, m: dict) -> str:
    bt = m.get("by_type") or {}
    f42 = bt.get("4.2_fraud") or {}
    f41 = bt.get("4.1_high") or {}
    # Single-class cohorts have no FPR; ECE on one class is not the usual
    # calibration metric, so hide it rather than report a misleading number.
    ece = "—" if m.get("fpr") is None else fmt(m.get("ece_10bin"))
    return (
        f"| {name} | {m.get('n')} | {fmt(m.get('recall'))} | "
        f"{fmt(m.get('fpr'))} | {fmt(m.get('balanced_accuracy'))} | "
        f"{ece} | "
        f"{f42.get('n', '—')} / {fmt(f42.get('recall'))} | "
        f"{f41.get('n', '—')} / {fmt(f41.get('recall'))} |"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="runs/v2/gate_results_highrisk_v2.json")
    ap.add_argument("--split", default="runs/v2/highrisk_gold_split.json")
    ap.add_argument("--gate-stratified", default="runs/v2/highrisk_v2_gate_stratified.json")
    ap.add_argument("--external-stratified", default="runs/v2/highrisk_v2_external_stratified.json")
    ap.add_argument("--out", default="runs/v2/report_highrisk_v2.md")
    args = ap.parse_args()

    r = json.loads(Path(args.results).read_text(encoding="utf-8"))
    sel = r["selection"]
    lines = [
        "# 高风险任务重建 · probe 复评（4.2 涉诈 vs 4.1 高风险分开报告）",
        "",
        f"- 特征：`{r.get('features')}`",
        f"- 选择：layer {sel.get('layer')} / L2 {sel.get('l2')} / "
        f"class_weight {sel.get('class_weight')}",
        f"- dev 选点阈值：FPR10 {sel.get('thresholds', {}).get('fpr_10'):.4f}；"
        f"argmax 0.5",
        f"- dev：recall {fmt(sel.get('dev_metrics', {}).get('dev_high_recall'))} / "
        f"FPR {fmt(sel.get('dev_metrics', {}).get('dev_nonhigh_fpr'))} / "
        f"bal {fmt(sel.get('dev_metrics', {}).get('dev_balanced_accuracy'))}",
    ]
    if Path(args.split).exists():
        s = json.loads(Path(args.split).read_text(encoding="utf-8"))
        lines.append(
            "- 切分：cal {cal} / dev {dev} / gate {gate} / external {external}；"
            "高风险正例 cal {ch} / dev {dh} / gate {gh} / external {eh}".format(
                cal=s["by_split"]["cal"]["n"], dev=s["by_split"]["dev"]["n"],
                gate=s["by_split"]["gate"]["n"], external=s["by_split"]["external"]["n"],
                ch=s["by_split"]["cal"]["highrisk"], dh=s["by_split"]["dev"]["highrisk"],
                gh=s["by_split"]["gate"]["highrisk"], eh=s["by_split"]["external"]["highrisk"],
            )
        )
    lines += [
        "",
        "| 评估集 / 操作点 | n | 高风险 recall | 非高风险 FPR | bal | ECE | "
        "4.2 n / recall | 4.1高 n / recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.append(row("gate @FPR10", r["gate"]))
    lines.append(row("gate @argmax", r.get("gate_argmax", {})))
    for name, m in (r["gate"].get("by_cohort") or {}).items():
        lines.append(row(f"gate · {name}", m))
    if r.get("external"):
        lines.append(row("external @FPR10", r["external"]))
        lines.append(row("external @argmax", r.get("external_argmax", {})))
        for name, m in (r["external"].get("by_cohort") or {}).items():
            lines.append(row(f"external · {name}", m))
    def render_strat(path: str, title: str) -> list[str]:
        p = Path(path)
        if not p.exists():
            return []
        d = json.loads(p.read_text(encoding="utf-8"))
        t = d.get("thresholds", {}).get("fpr_10")
        if not t:
            return []
        rows = []
        for scene, m in t.get("strata_metrics", {}).items():
            if not m.get("positive"):
                continue
            rows.append((scene, m, int(m.get("negative") or 0)))
        rows.sort(key=lambda x: (-x[1]["positive"], x[0]))
        out = [
            "", f"## {title}", "",
            "| 场景 | 正例 n | recall [95% CI] | 负例 n | FPR |",
            "|---|---:|---|---:|---:|",
        ]
        for scene, m, neg in rows:
            ci = m.get("recall_ci95")
            ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "—"
            fpr = fmt(m.get("fpr")) if neg else "—"
            out.append(
                f"| {scene} | {m['positive']} | {fmt(m.get('recall'))} {ci_text} "
                f"| {neg} | {fpr} |"
            )
        return out

    lines += render_strat(args.gate_stratified, "Gate 分场景（@FPR10）")
    lines += render_strat(args.external_stratified, "External 分场景（@FPR10，时间外推）")

    lines += [
        "",
        "## 门禁",
        "",
    ]
    for c in r.get("criteria", []):
        lines.append(f"- {'✅' if c['pass'] else '❌'} {c['criterion']}：{c['value']}")
    lines += [
        "",
        "## 分类型判定（参考 0.90）",
        "",
        "| 类型 | gate recall | external recall |",
        "|---|---:|---:|",
    ]
    for name in ("4.2_fraud", "4.1_high"):
        g = (r.get("gate", {}).get("by_type") or {}).get(name, {})
        e = ((r.get("external") or {}).get("by_type") or {}).get(name, {})
        lines.append(f"| {name} | {fmt(g.get('recall'))} | {fmt(e.get('recall'))} |")
    lines += [
        "",
        "- 4.2：external 0.928 达到 0.90；gate 0.898 差 0.2pp。",
        "- 4.1 高风险：gate 0.866、external 0.792，均未达到 0.90；这是当前主要缺口。",
    ]
    lines += [
        "",
        "## 解读注意",
        "",
        "- dev 11/08–11/11、gate 11/12–11/14 都来自高风险富集批；cal 含 "
        "11/01–11/07；**external 11/15–11/25 才是时间外推**。",
        "- external 的高风险正例只有 93 条（4.2 69 + 4.1高 24），CI 很宽；"
        "不能单独据此判定 0.95/0.90。",
        "- 4.1 高风险标签在 human_0729 中多为规则推断；新 gold 的 3,334 条高风险"
        "按业务确认作金标，但源导出只有 `cq_agent_*` 字段，报告里仍应保留这一限制。",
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
