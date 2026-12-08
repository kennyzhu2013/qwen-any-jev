#!/usr/bin/env python
"""Next-round triage head: clearability re-ranking on flagged calls.

Objective (2026-12-07 business decision):
  * Stage 1 stays frozen (OR at t41/tmain);
  * train a second-stage head on **flagged cal calls** with target
    ``keep = high-risk`` (safety) vs ``clearable = non-high-risk``;
  * select the head layer/L2/class-weight on **dev only** by fixing the final
    review volume and minimizing **TP cleared**; ties break on cleared
    precision, then review precision;
  * gate is confirmation only.  external 11/15-11/25 is NOT used for
    selection anymore; the final check needs a post-11/26 batch.

Outputs ``runs/v2/triage_clearability.json`` and
``runs/v2/triage_clearability_report.md``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.metrics import wilson_ci  # noqa: E402
from eval.heads import fit_logistic, predict, standardize  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def fmt(v, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def split_metrics(labels, is_fraud, mask, keep, stage1_mask,
                  total_high, total_42, total_41):
    y = labels[mask] == "高风险"
    k = keep[mask]
    stage1_in_split = stage1_mask[mask]
    stage1_tp = int((stage1_in_split & y).sum())
    kept_tp = int((k & y).sum())
    tp_cleared = int((stage1_in_split & (~k) & y).sum())
    cleared_fp = int((stage1_in_split & (~k) & (~y)).sum())
    review = int(k.sum())
    out = {
        "n": int(mask.sum()),
        "stage1_recall": stage1_tp / max(total_high, 1),
        "final_recall": kept_tp / max(total_high, 1),
        "tp_cleared": tp_cleared,
        "cleared_fp": cleared_fp,
        "cleared_precision": (
            tp_cleared / max(tp_cleared + cleared_fp, 1)
            if (tp_cleared + cleared_fp) else None
        ),
        "review": review,
        "review_rate": review / max(mask.sum(), 1),
        "review_precision": kept_tp / max(review, 1),
        "by_type": {},
    }
    for name, sel, total in (
        ("4.2_fraud", mask & (is_fraud == 1) & (labels == "高风险"), total_42),
        ("4.1_high", mask & (is_fraud == 0) & (labels == "高风险"), total_41),
    ):
        kept = int((keep[sel]).sum())
        cleared = int((stage1_mask[sel] & (~keep[sel])).sum())
        out["by_type"][name] = {
            "n": int(sel.sum()),
            "final_recall": kept / max(total, 1),
            "recall_ci95": list(wilson_ci(kept, total)) if total else None,
            "tp_cleared": cleared,
        }
    return out


def keep_top_n(scores: np.ndarray, mask: np.ndarray, n_keep: int):
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(-scores[idx], kind="stable")]
    keep = np.zeros_like(mask)
    keep[order[:min(n_keep, len(order))]] = True
    threshold = float(scores[order[min(n_keep, len(order)) - 1]]) if len(order) else 1.0
    return keep, threshold


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="runs/v2/features_highrisk_v2.npz")
    ap.add_argument("--goldens", default="eval_v2/goldens_highrisk_v2.jsonl")
    ap.add_argument("--p41", default="runs/v2/probe_41high_v2/predictions.jsonl")
    ap.add_argument("--main", default="runs/v2/probe_highrisk_v2/predictions.jsonl")
    ap.add_argument("--gate41", default="runs/v2/gate_results_41high_v2.json")
    ap.add_argument("--gate-main", default="runs/v2/gate_results_highrisk_v2.json")
    ap.add_argument("--out", default="runs/v2/triage_clearability.json")
    ap.add_argument("--report", default="runs/v2/triage_clearability_report.md")
    ap.add_argument("--l2", default="1e-4,1e-3,1e-2,1e-1,1.0")
    ap.add_argument("--class-weight", default="none,balanced")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--review-rate", type=float, default=0.381,
                    help="target final review rate on dev (current frozen 0.10 "
                         "config: 972/2548=0.381)")
    ap.add_argument("--budgets", default="0.30,0.35,0.381,0.40",
                    help="descriptive review-rate budgets on dev, selected config")
    args = ap.parse_args()

    data = np.load(args.features, allow_pickle=True)
    feats = data["feats"]
    ids = data["ids"].astype(str)
    layers = [int(x) for x in data["layers"]]
    rows = {r["id"]: r for r in load_jsonl(Path(args.goldens))}
    labels = np.asarray([rows[i]["label"] for i in ids])
    is_fraud = np.asarray([int(rows[i].get("is_fraud") or 0) for i in ids])
    splits = np.asarray([rows[i]["split"] for i in ids])
    cohorts = np.asarray([str(rows[i].get("cohort") or "") for i in ids])

    p41_map = {r["id"]: float(r["p41"]) for r in load_jsonl(Path(args.p41))}
    pmain_map = {r["id"]: float(r["probs"][1]) for r in load_jsonl(Path(args.main))}
    t41 = float(json.loads(Path(args.gate41).read_text())["head41"]["selection"]["threshold_41_fpr10"])
    tmain = float(json.loads(Path(args.gate_main).read_text())["selection"]["thresholds"]["fpr_10"])
    p41 = np.asarray([p41_map[i] for i in ids])
    pmain = np.asarray([pmain_map[i] for i in ids])
    score = np.maximum(p41, pmain)
    d_or = (p41 >= t41) | (pmain >= tmain)

    split_masks = {"dev": splits == "dev", "gate": splits == "gate"}
    totals = {}
    for split, m in split_masks.items():
        totals[split] = {
            "high": int(((labels == "高风险") & m).sum()),
            "42": int(((labels == "高风险") & (is_fraud == 1) & m).sum()),
            "41": int(((labels == "高风险") & (is_fraud == 0) & m).sum()),
        }

    train_mask = (splits == "cal") & d_or
    dev_mask = (splits == "dev") & d_or
    y = (labels == "高风险").astype(np.int64)
    n_keep_dev = int(round(args.review_rate * (splits == "dev").sum()))
    print(f"train flagged cal={train_mask.sum()} "
          f"high={int((train_mask & (y == 1)).sum())}; "
          f"dev flagged={dev_mask.sum()} keep={n_keep_dev}", flush=True)

    score_feats = np.stack([p41, pmain, score], axis=1)
    grid = []
    best = None
    for layer in layers:
        x_hidden = feats[:, layers.index(layer), :]
        x_all = np.concatenate([x_hidden, score_feats], axis=1)
        z_train, z_dev, _, _ = standardize(x_all[train_mask], x_all[dev_mask])
        y_train = y[train_mask]
        for cw, l2 in itertools.product(
            [x.strip() for x in args.class_weight.split(",") if x.strip()],
            [float(x) for x in args.l2.split(",") if x.strip()],
        ):
            model, _ = fit_logistic(z_train, y_train, k=2, l2=l2,
                                    class_weight=cw, max_iter=args.max_iter,
                                    seed=args.seed)
            dev_probs = predict(model, z_dev)[:, 1]
            keep_dev, threshold = keep_top_n(dev_probs, np.ones(len(dev_probs), dtype=bool),
                                             n_keep_dev)
            # keep_top_n was over dev flagged; map back to global indices for metrics.
            dev_idx = np.flatnonzero(dev_mask)
            keep_global = np.zeros(len(ids), dtype=bool)
            keep_global[dev_idx[keep_dev]] = True
            met = split_metrics(labels, is_fraud, split_masks["dev"], keep_global,
                                d_or, totals["dev"]["high"], totals["dev"]["42"],
                                totals["dev"]["41"])
            row = {
                "layer": layer, "l2": l2, "class_weight": cw,
                "threshold": threshold,
                "dev_tp_cleared": met["tp_cleared"],
                "dev_cleared_fp": met["cleared_fp"],
                "dev_cleared_precision": met["cleared_precision"],
                "dev_review": met["review"],
                "dev_review_precision": met["review_precision"],
                "dev_final_recall": met["final_recall"],
                "dev_42_final_recall": met["by_type"]["4.2_fraud"]["final_recall"],
                "dev_41_final_recall": met["by_type"]["4.1_high"]["final_recall"],
            }
            grid.append(row)
            # minimize TP cleared; tie-break cleared precision then review precision
            key = (
                row["dev_tp_cleared"],
                -(row["dev_cleared_precision"] or 0.0),
                -(row["dev_review_precision"] or 0.0),
            )
            if best is None or key < best[0]:
                best = (key, layer, l2, cw, threshold, row)
            print(f"[triage] layer={layer:>2} l2={l2:<6g} cw={cw:<8} "
                  f"tp_cleared={row['dev_tp_cleared']} "
                  f"cleared_fp={row['dev_cleared_fp']} "
                  f"review={row['dev_review']} "
                  f"final_recall={row['dev_final_recall']:.3f} "
                  f"cleared_prec={fmt(row['dev_cleared_precision'])}",
                  flush=True)

    _, layer, l2, cw, threshold, best_row = best
    x_all = np.concatenate([feats[:, layers.index(layer), :], score_feats], axis=1)
    z_train, z_all, mean, std = standardize(x_all[train_mask], x_all)
    model, _ = fit_logistic(z_train, y[train_mask], k=2, l2=l2,
                            class_weight=cw, max_iter=args.max_iter, seed=args.seed)
    probs = predict(model, z_all)[:, 1]
    keep = probs >= threshold
    # Re-apply exact top-N on dev for the dev metrics (ties).
    dev_idx = np.flatnonzero(dev_mask)
    keep_dev, threshold = keep_top_n(probs[dev_idx], np.ones(len(dev_idx), dtype=bool),
                                     n_keep_dev)
    keep = np.zeros(len(ids), dtype=bool)
    keep[dev_idx[keep_dev]] = True
    # Gate: apply the same score threshold **only to Stage-1 flagged calls**;
    # never create review entries from unflagged calls.
    gate_keep = split_masks["gate"] & d_or & (probs >= threshold)
    keep = np.where(split_masks["gate"], gate_keep, keep)

    dev_met = split_metrics(labels, is_fraud, split_masks["dev"], keep, d_or,
                            totals["dev"]["high"], totals["dev"]["42"], totals["dev"]["41"])
    gate_met = split_metrics(labels, is_fraud, split_masks["gate"], keep, d_or,
                             totals["gate"]["high"], totals["gate"]["42"], totals["gate"]["41"])

    # Descriptive budget curve using the selected head, dev only (no re-selection).
    budget_rows = []
    for b in [float(x) for x in args.budgets.split(",") if x.strip()]:
        n = int(round(b * (splits == "dev").sum()))
        kd, _ = keep_top_n(probs[dev_idx], np.ones(len(dev_idx), dtype=bool), n)
        kg = np.zeros(len(ids), dtype=bool)
        kg[dev_idx[kd]] = True
        met = split_metrics(labels, is_fraud, split_masks["dev"], kg, d_or,
                            totals["dev"]["high"], totals["dev"]["42"],
                            totals["dev"]["41"])
        budget_rows.append({"budget": b, **met})
    budget_rows = sorted(budget_rows, key=lambda r: r["budget"])

    results = {
        "task": "clearability re-ranking on flagged calls (dev-selected)",
        "selection": {
            "layer": layer, "l2": l2, "class_weight": cw,
            "threshold": threshold, "target_review_rate": args.review_rate,
            "dev_n_keep": n_keep_dev, "dev_metrics": best_row,
            "selection_objective": "min TP cleared at fixed dev review volume; "
                                   "tie-break cleared precision, review precision",
        },
        "stage1": {"t41": t41, "tmain": tmain,
                   "dev_recall": dev_met["stage1_recall"],
                   "gate_recall": gate_met["stage1_recall"]},
        "dev": dev_met,
        "gate_confirmation": gate_met,
        "budget_curve_dev": budget_rows,
        "grid": sorted(grid, key=lambda r: (
            r["dev_tp_cleared"], -(r["dev_cleared_precision"] or 0.0),
            -(r["dev_review_precision"] or 0.0))),
        "notes": [
            "gate is confirmation only; it was not used for selection.",
            "external 11/15-11/25 is not used; final check needs a post-11/26 batch.",
            "This is a gold-label dry run; shadow cleared-stream labels are still "
            "needed for the real next-round safety examples.",
        ],
    }
    out_dir = Path(args.out).parent / "triage_clearability"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "probe_head.npz",
        weight=model.weight.detach().cpu().numpy(),
        bias=model.bias.detach().cpu().numpy(),
        mean=mean, std=std, layer=np.asarray(layer),
        l2=np.asarray(l2), class_weight=np.asarray(cw),
        threshold=np.asarray(threshold),
    )
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for i, row_id in enumerate(ids):
            fh.write(json.dumps({
                "id": row_id, "split": splits[i], "label": labels[i],
                "is_fraud": int(is_fraud[i]), "stage1_flagged": bool(d_or[i]),
                "p_keep": float(probs[i]), "review_keep": bool(keep[i]),
            }, ensure_ascii=False) + "\n")
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")

    lines = [
        "# 下一轮：clearability 二阶段头（dev 选型，gate 确认）",
        "",
        f"- 选型目标：dev 固定复核量（{n_keep_dev} 条，{args.review_rate:.1%}）下最小化 TP 清除数；并列最大化清除 precision，再看复核 precision。",
        f"- 选中：layer {layer} / L2 {l2} / cw {cw} / threshold {threshold:.6f}",
        "",
        "## Dev（选型）",
        "",
        f"- Stage 1 recall：{dev_met['stage1_recall']:.3f}",
        f"- 复核量：{dev_met['review']}（{dev_met['review_rate']:.1%}），复核 precision：{dev_met['review_precision']:.3f}",
        f"- TP 清除：{dev_met['tp_cleared']}；清除 FP：{dev_met['cleared_fp']}；清除 precision：{fmt(dev_met['cleared_precision'])}",
        f"- 最终 recall：{dev_met['final_recall']:.3f}（4.2 {dev_met['by_type']['4.2_fraud']['final_recall']:.3f} / 4.1高 {dev_met['by_type']['4.1_high']['final_recall']:.3f}）",
        "",
        "## Gate（只确认，未参与选型）",
        "",
        f"- Stage 1 recall：{gate_met['stage1_recall']:.3f}",
        f"- 复核量：{gate_met['review']}（{gate_met['review_rate']:.1%}），复核 precision：{gate_met['review_precision']:.3f}",
        f"- TP 清除：{gate_met['tp_cleared']}；清除 FP：{gate_met['cleared_fp']}；清除 precision：{fmt(gate_met['cleared_precision'])}",
        f"- 最终 recall：{gate_met['final_recall']:.3f}（4.2 {gate_met['by_type']['4.2_fraud']['final_recall']:.3f} / 4.1高 {gate_met['by_type']['4.1_high']['final_recall']:.3f}）",
        "",
        "## Dev 复核预算敏感性（选中头，不再选配置）",
        "",
        "| 复核率预算 | 复核量 | TP 清除 | 清除 FP | 清除 precision | 复核 precision | 最终 recall | 4.2 | 4.1高 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in budget_rows:
        lines.append(
            f"| {r['budget']:.1%} | {r['review']} | {r['tp_cleared']} | "
            f"{r['cleared_fp']} | {fmt(r['cleared_precision'])} | "
            f"{r['review_precision']:.3f} | {r['final_recall']:.3f} | "
            f"{r['by_type']['4.2_fraud']['final_recall']:.3f} | "
            f"{r['by_type']['4.1_high']['final_recall']:.3f} |"
        )
    lines += [
        "",
        "## 说明",
        "",
        "- gate 只确认，未参与选型；external 11/15–11/25 未使用，最终检查需 11/26 之后的新批次。",
        "- 这是 gold 标签的 dev 干跑；真正的下一轮还需要影子清除流的人工标签作为安全难例。",
        "- 选型按「固定复核量下最小化 TP 清除」；没有看 loan recall/precision。",
    ]
    text = "\n".join(lines) + "\n"
    Path(args.report).write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {args.out} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
