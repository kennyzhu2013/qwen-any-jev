#!/usr/bin/env python
"""Train a loan-vs-rest scene router and simulate two-stage triage.

Stage 1: existing OR of the 4.1 head and the all-high-risk main head at their
dev FPR10 thresholds (high recall).
Stage 2: route flagged calls by a learned scene router.  Only flagged calls
predicted as ``贷款相关`` are subject to a score threshold; all other scene
categories are kept for review.  This mirrors the gold-category analysis,
but uses **predicted** categories, which is the deployment-honest version.

Outputs ``runs/v2/scene_router.json`` and ``runs/v2/scene_router_report.md``.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import wilson_ci  # noqa: E402
from eval.probe import fit_logistic, predict, standardize  # noqa: E402

TARGET_FPR = 0.10


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def fit_binary(feats, layers, y, train_mask, dev_mask, args):
    grid = []
    best = None
    for layer in layers:
        x_all = feats[:, layers.index(layer), :]
        z_train, z_dev, _, _ = standardize(x_all[train_mask], x_all[dev_mask])
        y_train, y_dev = y[train_mask], y[dev_mask]
        for cw, l2 in itertools.product(
            [x.strip() for x in args.class_weight.split(",") if x.strip()],
            [float(x) for x in args.l2.split(",") if x.strip()],
        ):
            model, _ = fit_logistic(z_train, y_train, k=2, l2=l2,
                                    class_weight=cw, max_iter=args.max_iter,
                                    seed=args.seed)
            dev_probs = predict(model, z_dev)[:, 1]
            pred = dev_probs >= 0.5
            tp = int((pred & (y_dev == 1)).sum())
            fn = int(((~pred) & (y_dev == 1)).sum())
            fp = int((pred & (y_dev == 0)).sum())
            tn = int(((~pred) & (y_dev == 0)).sum())
            recall = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
            acc = (tp + tn) / max(tp + tn + fp + fn, 1)
            bal = (recall + (1.0 - fpr)) / 2.0
            row = {"layer": layer, "l2": l2, "class_weight": cw,
                   "dev_recall": recall, "dev_fpr": fpr,
                   "dev_accuracy": acc, "dev_balanced_accuracy": bal}
            grid.append(row)
            key = (bal, recall, -fpr)
            if best is None or key > best[0]:
                best = (key, layer, l2, cw, row)
            print(f"[router] layer={layer:>2} l2={l2:<6g} cw={cw:<8} "
                  f"bal={bal:.4f} acc={acc:.4f} loan_recall={recall:.4f} "
                  f"fp={fpr:.4f}", flush=True)
    _, layer, l2, cw, row = best
    x_all = feats[:, layers.index(layer), :]
    z_train, z_all, mean, std = standardize(x_all[train_mask], x_all)
    model, _ = fit_logistic(z_train, y[train_mask], k=2, l2=l2,
                            class_weight=cw, max_iter=args.max_iter,
                            seed=args.seed)
    probs = predict(model, z_all)[:, 1]
    return {
        "model": model, "probs": probs, "mean": mean, "std": std,
        "layer": layer, "l2": l2, "class_weight": cw, "best": row,
        "grid": grid,
    }


def router_metrics(route_true, route_pred, mask):
    y = route_true[mask]
    p = route_pred[mask]
    tp = int((p & y).sum())
    fn = int(((~p) & y).sum())
    fp = int((p & (~y)).sum())
    tn = int(((~p) & (~y)).sum())
    return {
        "n": int(mask.sum()),
        "loan_support": tp + fn,
        "loan_recall": tp / max(tp + fn, 1),
        "loan_recall_ci95": list(wilson_ci(tp, tp + fn)) if (tp + fn) else None,
        "loan_precision": tp / max(tp + fp, 1),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def triage_metrics(labels, is_fraud, mask, keep, total_high, total_42, total_41):
    y = labels[mask] == "高风险"
    k = keep[mask]
    tp = int((k & y).sum())
    fn = int(((~k) & y).sum())
    fp = int((k & (~y)).sum())
    tn = int(((~k) & (~y)).sum())
    out = {
        "n": int(mask.sum()),
        "review": int(k.sum()),
        "review_rate": float(k.sum() / max(mask.sum(), 1)),
        "review_precision": tp / max(tp + fp, 1),
        "review_precision_ci95": list(wilson_ci(tp, tp + fp)) if (tp + fp) else None,
        "recall": tp / max(total_high, 1),
        "recall_ci95": list(wilson_ci(tp, total_high)) if total_high else None,
        "by_type": {},
    }
    for name, sel, total in (
        ("4.2_fraud", mask & (is_fraud == 1) & (labels == "高风险"), total_42),
        ("4.1_high", mask & (is_fraud == 0) & (labels == "高风险"), total_41),
    ):
        tpc = int((keep[sel]).sum())
        out["by_type"][name] = {
            "n": int(sel.sum()),
            "recall": tpc / max(total, 1),
            "recall_ci95": list(wilson_ci(tpc, total)) if total else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="runs/v2/features_highrisk_v2.npz")
    ap.add_argument("--goldens", default="eval_v2/goldens_highrisk_v2.jsonl")
    ap.add_argument("--p41", default="runs/v2/probe_41high_v2/predictions.jsonl")
    ap.add_argument("--main", default="runs/v2/probe_highrisk_v2/predictions.jsonl")
    ap.add_argument("--gate41", default="runs/v2/gate_results_41high_v2.json")
    ap.add_argument("--gate-main", default="runs/v2/gate_results_highrisk_v2.json")
    ap.add_argument("--out", default="runs/v2/scene_router.json")
    ap.add_argument("--report", default="runs/v2/scene_router_report.md")
    ap.add_argument("--l2", default="1e-4,1e-3,1e-2,1e-1,1.0")
    ap.add_argument("--class-weight", default="none,balanced")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--external-split", default="external")
    ap.add_argument("--train-mode", choices=["all", "flagged"], default="all",
                    help="all: train on all cal route rows; flagged: train on "
                         "cal rows flagged by Stage 1 (hard-example training)")
    args = ap.parse_args()

    data = np.load(args.features, allow_pickle=True)
    feats = data["feats"]
    ids = data["ids"].astype(str)
    splits = data["splits"].astype(str)
    layers = [int(x) for x in data["layers"]]
    rows = {r["id"]: r for r in load_jsonl(Path(args.goldens))}
    labels = np.asarray([rows[i]["label"] for i in ids])
    is_fraud = np.asarray([int(rows[i].get("is_fraud") or 0) for i in ids])
    categories = np.asarray([str(rows[i].get("category") or "") for i in ids])
    cohorts = np.asarray([str(rows[i].get("cohort") or "") for i in ids])

    # Stage-1 OR and the two head scores.  Needed before router training when
    # ``--train-mode flagged`` uses the flagged set as hard examples.
    p41 = {r["id"]: float(r["p41"]) for r in load_jsonl(Path(args.p41))}
    pmain = {r["id"]: float(r["probs"][1]) for r in load_jsonl(Path(args.main))}
    t41 = float(json.loads(Path(args.gate41).read_text())["head41"]["selection"]["threshold_41_fpr10"])
    tmain = float(json.loads(Path(args.gate_main).read_text())["selection"]["thresholds"]["fpr_10"])
    p41a = np.asarray([p41[i] for i in ids])
    pmaina = np.asarray([pmain[i] for i in ids])
    d_or = (p41a >= t41) | (pmaina >= tmain)
    score = np.maximum(p41a, pmaina)

    # Router training: only rows with a concrete scene category; exclude the
    # compliant/empty class because triage is applied to flagged calls.
    route_rows = (categories != "") & (categories != "正常")
    is_loan = (categories == "贷款相关").astype(np.int64)
    if args.train_mode == "flagged":
        train_mask = (splits == "cal") & route_rows & d_or
        dev_mask = (splits == "dev") & route_rows & d_or
    else:
        train_mask = (splits == "cal") & route_rows
        dev_mask = (splits == "dev") & route_rows
    head = fit_binary(feats, layers, is_loan, train_mask, dev_mask, args)
    p_loan = head["probs"]
    pred_loan = p_loan >= 0.5

    split_masks = {
        "dev": splits == "dev",
        "gate": splits == "gate",
        "external": splits == args.external_split,
    }
    totals = {}
    for split, m in split_masks.items():
        totals[split] = {
            "high": int(((labels == "高风险") & m).sum()),
            "42": int(((labels == "高风险") & (is_fraud == 1) & m).sum()),
            "41": int(((labels == "高风险") & (is_fraud == 0) & m).sum()),
        }

    router = {}
    for split, m in split_masks.items():
        router[split] = router_metrics(is_loan.astype(bool), pred_loan, m & route_rows)
        router[split]["flagged"] = router_metrics(
            is_loan.astype(bool), pred_loan, m & d_or
        )

    # Triage thresholds (illustrative; report the full curve).
    curves = []
    for loan_th in (0.10, 0.15, 0.20, 0.25, 0.30):
        for split, m in split_masks.items():
            clear = m & d_or & pred_loan & (score < loan_th)
            keep = m & d_or & ~clear
            met = triage_metrics(labels, is_fraud, m, keep,
                                 totals[split]["high"], totals[split]["42"],
                                 totals[split]["41"])
            gold_clear = m & d_or & (categories == "贷款相关") & (score < loan_th)
            gold_keep = m & d_or & ~gold_clear
            gold_met = triage_metrics(labels, is_fraud, m, gold_keep,
                                      totals[split]["high"], totals[split]["42"],
                                      totals[split]["41"])
            curves.append({
                "loan_threshold": loan_th, "split": split,
                "predicted_route": met, "gold_route_upper_bound": gold_met,
                "cleared_total": int(clear.sum()),
                "cleared_fp": int((clear & (labels == "非高风险")).sum()),
                "cleared_tp": int((clear & (labels == "高风险")).sum()),
            })

    results = {
        "task": "scene router + two-stage triage (predicted routes)",
        "router": {
            "selection": {"layer": head["layer"], "l2": head["l2"],
                          "class_weight": head["class_weight"],
                          "train_mode": args.train_mode,
                          "dev_metrics": head["best"]},
            "grid": head["grid"],
            "metrics": router,
        },
        "stage1": {
            "thresholds": {"t41": t41, "tmain": tmain},
            "by_split": {
                split: {
                    "n": int(m.sum()),
                    "flagged": int((d_or & m).sum()),
                    "flag_rate": float((d_or & m).sum() / max(m.sum(), 1)),
                    "tp": int((d_or & m & (labels == "高风险")).sum()),
                    "fp": int((d_or & m & (labels == "非高风险")).sum()),
                }
                for split, m in split_masks.items()
            },
        },
        "curves": curves,
    }
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")

    def pct(v):
        return f"{v:.1%}"

    lines = [
        "# 场景路由 + 二阶段分诊（预测类别）",
        "",
        f"- 路由头（{args.train_mode}）：layer {head['layer']} / L2 {head['l2']} / "
        f"cw {head['class_weight']}；dev bal {head['best']['dev_balanced_accuracy']:.3f}，"
        f"acc {head['best']['dev_accuracy']:.3f}，loan recall {head['best']['dev_recall']:.3f}",
        f"- Stage 1 OR：t41 {t41:.4f} / tmain {tmain:.4f}",
        "",
        "## 路由头准确率",
        "",
        "| split | n | loan recall | loan precision | accuracy | flagged n | flagged loan recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, m in router.items():
        f = m["flagged"]
        lines.append(
            f"| {split} | {m['n']} | {m['loan_recall']:.3f} | "
            f"{m['loan_precision']:.3f} | {m['accuracy']:.3f} | "
            f"{f['n']} | {f['loan_recall']:.3f} |"
        )
    lines += [
        "",
        "## 二阶段分诊（贷款相关按分数自动清除，其余保留）",
        "",
        "| split | loan 阈值 | 复核量 | 复核率 | 总 recall | 4.2 | 4.1高 | 清除 TP/FP | 金标类别上界复核量 / recall |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for c in curves:
        m = c["predicted_route"]
        g = c["gold_route_upper_bound"]
        lines.append(
            f"| {c['split']} | {c['loan_threshold']:.2f} | {m['review']} | "
            f"{pct(m['review_rate'])} | {m['recall']:.3f} | "
            f"{m['by_type']['4.2_fraud']['recall']:.3f} | "
            f"{m['by_type']['4.1_high']['recall']:.3f} | "
            f"{c['cleared_tp']}/{c['cleared_fp']} | "
            f"{g['review']} / {g['recall']:.3f} |"
        )
    lines += [
        "",
        "## 注意",
        "",
        "- 路由头只用 cal 训练、dev 选型；gate/external 只评一次。",
        "- `predicted_route` 是部署口径；`gold_route_upper_bound` 是金标类别上界，二者差距即类别预测误差的代价。",
        "- 自动清除的 TP 是静默漏判；阈值需按复核容量和 4.1 召回目标选择，并在目标流量上复核。",
    ]
    text = "\n".join(lines) + "\n"
    Path(args.report).write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {args.out} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
