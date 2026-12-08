#!/usr/bin/env python
"""Combine the dedicated 4.1 head with the all-high-risk main head.

The dedicated 4.2 head trained in ``probe_41high_v2.py`` is weaker than the
all-high-risk head on the rebuilt gold.  This script tests the more useful
combination: 4.1 head + ``probe_highrisk_v2`` main head, under the same
dev-calibrated rules (OR at individual FPR10, joint max-score, 2D OR grid
constrained to dev combined FPR<=10%).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.metrics import wilson_ci  # noqa: E402
from eval.heads import threshold_for_fpr  # noqa: E402


def eval_decision(labels, is_fraud, cohorts, mask, decision):
    y = labels[mask] == "高风险"
    pred = decision[mask]
    tp = int((pred & y).sum())
    fn = int(((~pred) & y).sum())
    fp = int((pred & (~y)).sum())
    tn = int(((~pred) & (~y)).sum())
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    out = {
        "n": int(mask.sum()),
        "support": {"高风险": tp + fn, "非高风险": fp + tn},
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "recall": float(recall),
        "recall_ci95": list(wilson_ci(tp, tp + fn)),
        "fpr": float(fpr),
        "fpr_ci95": list(wilson_ci(fp, fp + tn)),
        "balanced_accuracy": float((recall + (1.0 - fpr)) / 2.0),
        "by_type": {},
        "by_cohort": {},
    }
    for name, sel in (("4.2_fraud", mask & (is_fraud == 1) & (labels == "高风险")),
                      ("4.1_high", mask & (is_fraud == 0) & (labels == "高风险"))):
        if sel.any():
            n = int(sel.sum())
            hits = int(decision[sel].sum())
            out["by_type"][name] = {
                "n": n, "recall": float(hits / n),
                "recall_ci95": list(wilson_ci(hits, n)),
            }
    for cohort in sorted(set(cohorts[mask].tolist())):
        cm = mask & (cohorts == cohort)
        yy = labels[cm] == "高风险"
        pp = decision[cm]
        tpc = int((pp & yy).sum())
        fnc = int(((~pp) & yy).sum())
        fpc = int((pp & (~yy)).sum())
        tnc = int(((~pp) & (~yy)).sum())
        out["by_cohort"][cohort] = {
            "n": int(cm.sum()),
            "recall": float(tpc / max(tpc + fnc, 1)) if (tpc + fnc) else None,
            "recall_ci95": list(wilson_ci(tpc, tpc + fnc)) if (tpc + fnc) else None,
            "fpr": float(fpc / max(fpc + tnc, 1)) if (fpc + tnc) else None,
            "fpr_ci95": list(wilson_ci(fpc, fpc + tnc)) if (fpc + tnc) else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goldens", default="eval_v2/goldens_highrisk_v2.jsonl")
    ap.add_argument("--p41", default="runs/v2/probe_41high_v2/predictions.jsonl")
    ap.add_argument("--main", default="runs/v2/probe_highrisk_v2/predictions.jsonl")
    ap.add_argument("--gate41", default="runs/v2/gate_results_41high_v2.json")
    ap.add_argument("--gate-main", default="runs/v2/gate_results_highrisk_v2.json")
    ap.add_argument("--out", default="runs/v2/combine_41_main.json")
    ap.add_argument("--report", default="runs/v2/report_41_main.md")
    ap.add_argument("--external-split", default="external")
    args = ap.parse_args()

    gold = {}
    labels, is_fraud, cohorts, splits, ids = [], [], [], [], []
    for line in Path(args.goldens).open(encoding="utf-8"):
        r = json.loads(line)
        gold[r["id"]] = r
        ids.append(r["id"])
        labels.append(r["label"])
        is_fraud.append(int(r.get("is_fraud") or 0))
        cohorts.append(str(r.get("cohort") or ""))
        splits.append(r["split"])
    labels = np.asarray(labels)
    is_fraud = np.asarray(is_fraud)
    cohorts = np.asarray(cohorts)
    splits = np.asarray(splits)

    p41_map, pmap = {}, {}
    for line in Path(args.p41).open(encoding="utf-8"):
        r = json.loads(line)
        p41_map[r["id"]] = float(r["p41"])
    for line in Path(args.main).open(encoding="utf-8"):
        r = json.loads(line)
        pmap[r["id"]] = float(r["probs"][1])
    p41 = np.asarray([p41_map[i] for i in ids])
    pmain = np.asarray([pmap[i] for i in ids])

    t41 = float(json.loads(Path(args.gate41).read_text())["head41"]["selection"]["threshold_41_fpr10"])
    tmain = float(json.loads(Path(args.gate_main).read_text())["selection"]["thresholds"]["fpr_10"])

    dev = splits == "dev"
    gate = splits == "gate"
    external = splits == args.external_split
    dev_neg = dev & (labels == "非高风险")
    dev_pos = dev & (labels == "高风险")

    d41 = p41 >= t41
    dmain = pmain >= tmain
    d_or = d41 | dmain
    s_max = np.maximum(p41, pmain)
    t_joint = float(threshold_for_fpr(s_max[dev_neg], 0.10))

    qs = np.linspace(0.80, 0.9995, 60)
    c41 = np.unique(np.quantile(p41[dev_neg], qs))
    cmain = np.unique(np.quantile(pmain[dev_neg], qs))
    best = None
    for a in c41:
        for b in cmain:
            d = (p41 >= a) | (pmain >= b)
            fpr = float(d[dev_neg].mean())
            if fpr > 0.10 + 1e-12:
                continue
            rec = float(d[dev_pos].mean())
            key = (rec, fpr, -a - b)
            if best is None or key > best[0]:
                best = (key, float(a), float(b), rec, fpr)
    if best is None:
        a, b = t_joint, t_joint
        d_grid = s_max >= t_joint
        dev_grid = {"recall": float(d_grid[dev_pos].mean()), "fpr": float(d_grid[dev_neg].mean())}
    else:
        _, a, b, rec, fpr = best
        d_grid = (p41 >= a) | (pmain >= b)
        dev_grid = {"recall": rec, "fpr": fpr}

    def ev(decision):
        return {
            "dev": eval_decision(labels, is_fraud, cohorts, dev, decision),
            "gate": eval_decision(labels, is_fraud, cohorts, gate, decision),
            "external": eval_decision(labels, is_fraud, cohorts, external, decision),
        }

    results = {
        "task": "4.1 head + all-high-risk main head (new gold)",
        "thresholds": {"t41": t41, "tmain": tmain, "tjoint_max": t_joint,
                       "t41_grid": a, "tmain_grid": b},
        "head41": {"eval": ev(d41)},
        "main": {"eval": ev(dmain)},
        "or_unconstrained": {"eval": ev(d_or)},
        "joint_max": {"eval": ev(s_max >= t_joint)},
        "joint_grid": {"dev_selected": dev_grid, "eval": ev(d_grid)},
    }
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def cell(evd, split, key):
        m = evd.get(split, {})
        if key in ("recall", "fpr"):
            v = m.get(key)
            return "—" if v is None else f"{v:.3f}"
        bt = (m.get("by_type") or {}).get(key, {})
        return f"{bt.get('n', '—')} / {bt.get('recall', float('nan')):.3f}"

    lines = [
        "# 4.1 专用头 + 全高风险主头：OR / 联合阈值（新 gold）",
        "",
        f"- t41 {t41:.4f}；tmain {tmain:.4f}；"
        f"joint_max {t_joint:.4f}；2D OR t41={a:.4f}, tmain={b:.4f}",
        "",
        "| 规则 | dev FPR | gate recall | gate FPR | gate 4.2 | gate 4.1 | "
        "external recall | external FPR | external 4.2 | external 4.1 |",
        "|---|---:|---:|---:|---|---|---:|---:|---|---|",
    ]
    for name, key in (
        ("4.1 head alone", "head41"),
        ("main head alone", "main"),
        ("OR @individual FPR10", "or_unconstrained"),
        ("joint max-score @dev FPR10", "joint_max"),
        ("joint 2D OR @dev FPR10", "joint_grid"),
    ):
        e = results[key]["eval"]
        lines.append(
            f"| {name} | {cell(e, 'dev', 'fpr')} | {cell(e, 'gate', 'recall')} | "
            f"{cell(e, 'gate', 'fpr')} | {cell(e, 'gate', '4.2_fraud')} | "
            f"{cell(e, 'gate', '4.1_high')} | {cell(e, 'external', 'recall')} | "
            f"{cell(e, 'external', 'fpr')} | {cell(e, 'external', '4.2_fraud')} | "
            f"{cell(e, 'external', '4.1_high')} |"
        )
    lines += ["", "## 关键结果 CI（joint 2D OR @dev FPR10）", ""]
    joint = results["joint_grid"]["eval"]
    for split in ("gate", "external"):
        m = joint[split]
        def ci(v):
            return "—" if not v else f"[{v[0]:.3f}, {v[1]:.3f}]"
        f42 = (m.get("by_type") or {}).get("4.2_fraud", {})
        f41 = (m.get("by_type") or {}).get("4.1_high", {})
        lines.append(
            f"- **{split}**：overall {m['recall']:.3f} {ci(m.get('recall_ci95'))}，"
            f"FPR {m['fpr']:.3f} {ci(m.get('fpr_ci95'))}；"
            f"4.2 {f42.get('recall', float('nan')):.3f} {ci(f42.get('recall_ci95'))}；"
            f"4.1高 {f41.get('recall', float('nan')):.3f} {ci(f41.get('recall_ci95'))}。"
        )
    lines += [
        "",
        "## 判读",
        "",
        "- OR（各自 dev FPR10）仅作对照；其组合 FPR 可能超过 10%。",
        "- 联合阈值在 dev 组合非高风险 FPR≤10% 下选点；gate/external 的 FPR 是实测值。",
        "- 4.2 / 4.1 分列是 `is_fraud=1` / `is_fraud=0` 的高风险子集。",
    ]
    text = "\n".join(lines) + "\n"
    Path(args.report).write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {args.out} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
