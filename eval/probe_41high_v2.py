#!/usr/bin/env python
"""Train a dedicated 4.1 high-risk head and combine it with a 4.2 head.

Rebuilt for the 2026-12-01 high-risk gold:

  * 4.1 head: trained only on ``is_fraud==0`` rows; positive = 4.1 high-risk,
    negative = normal + low/medium 4.1.  Threshold on dev 4.1 non-high FPR<=10%.
  * 4.2 head: trained on all cal rows; positive = ``is_fraud==1``, negative =
    everything else.  Threshold on dev non-4.2 FPR<=10%.
  * combinations:
      - OR at each head's own dev FPR10 threshold (unconstrained combined FPR);
      - joint max-score threshold calibrated on dev combined non-high FPR<=10%;
      - 2D OR threshold grid on dev, constrained to combined FPR<=10%.
    Gate and external (11/15-11/25) are evaluated once at the dev-frozen rules.

Outputs ``runs/v2/probe_41high_v2/`` and
``runs/v2/gate_results_41high_v2.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.fileio import load_features, write_jsonl  # noqa: E402
from eval.heads import (  # noqa: E402
    fit_head, grid_search, parse_grid, save_head, threshold_for_fpr,
)

TARGET_FPR = 0.10
TARGET_RECALL = 0.90


def select_head(feats, layers, y, train_mask, dev_mask, args, name, options):
    """Select layer/L2/cw on dev recall at dev-negative FPR<=10%."""
    def evaluate(dev_probs, y_dev):
        neg = y_dev == 0
        if not neg.any() or (y_dev == 1).sum() == 0:
            return None
        th = threshold_for_fpr(dev_probs[neg, 1], TARGET_FPR)
        pred = dev_probs[:, 1] >= th
        tp = int((pred & (y_dev == 1)).sum())
        fn = int(((~pred) & (y_dev == 1)).sum())
        fp = int((pred & neg).sum())
        tn = int(((~pred) & neg).sum())
        return {
            "threshold_fpr10": float(th),
            "dev_recall": float(tp / max(tp + fn, 1)),
            "dev_fpr": float(fp / max(fp + tn, 1)),
        }

    result = grid_search(
        feats, layers, y, train_mask, dev_mask,
        configs=parse_grid(args.l2, args.class_weight), evaluate=evaluate,
        key=lambda r: (r["dev_recall"], -abs(r["dev_fpr"] - TARGET_FPR), -float(r["l2"])),
        max_iter=args.max_iter, seed=args.seed,
        log=lambda r: (f"[{name}] layer={r['layer']:>2} l2={r['l2']:<6g} "
                       f"cw={r['class_weight']:<8} "
                       f"recall={r['dev_recall']:.4f} fpr={r['dev_fpr']:.4f}"),
    )
    if result.best is None:
        raise SystemExit(f"{name}: no valid config")
    best = result.best
    head, probs = fit_head(feats, layers, y, train_mask, layer=best["layer"], l2=best["l2"],
                           class_weight=best["class_weight"], max_iter=args.max_iter,
                           seed=args.seed, options=options)
    dev_neg = dev_mask & (y == 0)
    threshold = threshold_for_fpr(probs[dev_neg, 1], TARGET_FPR)
    return {
        "head": head, "probs": probs,
        "layer": best["layer"], "l2": best["l2"], "class_weight": best["class_weight"],
        "threshold": float(threshold), "grid": result.grid, "best": best,
    }


def eval_decision(labels, is_fraud, cohorts, mask, decision, score=None):
    """Overall and 4.2/4.1 split for a binary decision."""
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
        "fpr": float(fpr),
        "balanced_accuracy": float((recall + (1.0 - fpr)) / 2.0),
        "by_type": {},
        "by_cohort": {},
    }
    for name, sel in (("4.2_fraud", mask & (is_fraud == 1) & (labels == "高风险")),
                      ("4.1_high", mask & (is_fraud == 0) & (labels == "高风险"))):
        if sel.any():
            out["by_type"][name] = {
                "n": int(sel.sum()),
                "recall": float(decision[sel].mean()),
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
            "fpr": float(fpc / max(fpc + tnc, 1)) if (fpc + tnc) else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="runs/v2/features_highrisk_v2.npz")
    ap.add_argument("--goldens", default="eval_v2/goldens_highrisk_v2.jsonl")
    ap.add_argument("--out-dir", default="runs/v2/probe_41high_v2")
    ap.add_argument("--gate-results", default="runs/v2/gate_results_41high_v2.json")
    ap.add_argument("--l2", default="1e-4,1e-3,1e-2,1e-1,1.0")
    ap.add_argument("--class-weight", default="none,balanced")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--external-split", default="external")
    args = ap.parse_args()

    data = load_features(args.features)
    feats = data["feats"]
    ids = data["ids"].astype(str)
    labels = data["labels"].astype(str)
    splits = data["splits"].astype(str)
    cohorts = data["cohorts"].astype(str)
    layers = [int(x) for x in data["layers"]]
    options = [str(x) for x in data["options"]]
    if options != ["非高风险", "高风险"]:
        raise SystemExit(f"unexpected options: {options}")

    meta = {}
    for line in Path(args.goldens).open(encoding="utf-8"):
        r = json.loads(line)
        meta[r["id"]] = r
    is_fraud = np.asarray([int(meta[i].get("is_fraud") or 0) for i in ids])
    y = np.asarray([1 if v == "高风险" else 0 for v in labels], dtype=np.int64)

    # 4.1 head: only non-4.2 rows; positive = 4.1 high.
    mask41 = is_fraud == 0
    train41 = (splits == "cal") & mask41
    dev41 = (splits == "dev") & mask41
    gate41_mask = (splits == "gate") & mask41
    ext41_mask = (splits == args.external_split) & mask41
    head41 = select_head(feats, layers, y, train41, dev41, args, "4.1", options)

    # 4.2 head: all rows; positive = is_fraud.
    train42 = splits == "cal"
    dev42 = splits == "dev"
    head42 = select_head(feats, layers, is_fraud, train42, dev42, args, "4.2", options)

    p41 = head41["probs"][:, 1]
    p42 = head42["probs"][:, 1]
    t41, t42 = head41["threshold"], head42["threshold"]

    dev_mask = splits == "dev"
    gate_mask = splits == "gate"
    external_mask = splits == args.external_split
    dev_neg = dev_mask & (labels == "非高风险")
    dev_pos = dev_mask & (labels == "高风险")

    # OR at each head's own dev FPR10 threshold.
    d_or = (p41 >= t41) | (p42 >= t42)
    # Joint max score, calibrated on dev combined non-high FPR.
    s_max = np.maximum(p41, p42)
    t_joint = threshold_for_fpr(s_max[dev_neg], TARGET_FPR)
    d_joint = s_max >= t_joint

    # 2D OR threshold grid, constrained to dev combined FPR <= 10%.
    qs = np.linspace(0.80, 0.9995, 60)
    cand41 = np.unique(np.quantile(p41[dev_neg], qs))
    cand42 = np.unique(np.quantile(p42[dev_neg], qs))
    best_grid = None
    for a in cand41:
        for b in cand42:
            d = (p41 >= a) | (p42 >= b)
            fpr = float(d[dev_neg].mean())
            if fpr > TARGET_FPR + 1e-12:
                continue
            recall = float(d[dev_pos].mean())
            key = (recall, fpr, -a - b)
            if best_grid is None or key > best_grid[0]:
                best_grid = (key, float(a), float(b), recall, fpr)
    if best_grid is None:
        d_grid = d_joint.copy()
        grid_params = {"fallback": "joint_max", "t41": t_joint, "t42": t_joint}
        grid_dev = {"recall": float(d_grid[dev_pos].mean()),
                    "fpr": float(d_grid[dev_neg].mean())}
    else:
        _, a, b, recall, fpr = best_grid
        d_grid = (p41 >= a) | (p42 >= b)
        grid_params = {"t41": a, "t42": b}
        grid_dev = {"recall": recall, "fpr": fpr}

    def evaluate(decision, score=None):
        return {
            "dev": eval_decision(labels, is_fraud, cohorts, dev_mask, decision, score),
            "gate": eval_decision(labels, is_fraud, cohorts, gate_mask, decision, score),
            "external": eval_decision(labels, is_fraud, cohorts, external_mask, decision, score),
        }

    results = {
        "task": "4.1_high + 4.2 head combination (new gold)",
        "features": args.features,
        "head41": {
            "selection": {"layer": head41["layer"], "l2": head41["l2"],
                          "class_weight": head41["class_weight"],
                          "threshold_41_fpr10": t41,
                          "dev_metrics": head41["best"]},
            "grid": head41["grid"],
            "eval": evaluate(d41 := (p41 >= t41)),
        },
        "head42": {
            "selection": {"layer": head42["layer"], "l2": head42["l2"],
                          "class_weight": head42["class_weight"],
                          "threshold_42_fpr10": t42,
                          "dev_metrics": head42["best"]},
            "grid": head42["grid"],
            "eval": evaluate(d42 := (p42 >= t42)),
        },
        "or_unconstrained": {
            "thresholds": {"t41": t41, "t42": t42},
            "eval": evaluate(d_or),
        },
        "joint_max": {
            "threshold": float(t_joint),
            "eval": evaluate(d_joint, s_max),
        },
        "joint_grid": {
            "thresholds": grid_params,
            "dev_selected": grid_dev,
            "eval": evaluate(d_grid),
        },
        "criteria": {
            "dev_combined_fpr_le_0.10": bool(grid_dev["fpr"] <= TARGET_FPR),
            "gate_recall_ge_0.90": bool(
                evaluate(d_grid)["gate"]["recall"] >= TARGET_RECALL
            ),
            "external_recall_ge_0.90": bool(
                evaluate(d_grid)["external"]["recall"] >= TARGET_RECALL
            ),
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, head in (("41", head41), ("42", head42)):
        save_head(out_dir / f"probe_head_{name}.npz", head["head"])
    write_jsonl(out_dir / "predictions.jsonl", ({
        "id": row_id, "split": splits[i], "label": labels[i],
        "is_fraud": int(is_fraud[i]),
        "p41": float(p41[i]), "p42": float(p42[i]),
        "decision_head41": bool(p41[i] >= t41),
        "decision_head42": bool(p42[i] >= t42),
        "decision_or": bool(d_or[i]),
        "decision_joint_max": bool(d_joint[i]),
        "decision_joint_grid": bool(d_grid[i]),
    } for i, row_id in enumerate(ids)))
    Path(args.gate_results).write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\nhead41 layer={head41['layer']} l2={head41['l2']} "
          f"cw={head41['class_weight']} t41={t41:.4f}")
    print(f"head42 layer={head42['layer']} l2={head42['l2']} "
          f"cw={head42['class_weight']} t42={t42:.4f}")
    print(f"joint_max t={t_joint:.4f}; joint_grid {grid_params}")
    for name, ev in (("head41", results["head41"]["eval"]),
                     ("head42", results["head42"]["eval"]),
                     ("or", results["or_unconstrained"]["eval"]),
                     ("joint_max", results["joint_max"]["eval"]),
                     ("joint_grid", results["joint_grid"]["eval"])):
        g, e = ev["gate"], ev["external"]
        print(f"{name:>10}: gate recall={g['recall']:.3f} fpr={g['fpr']:.3f} "
              f"4.2={g['by_type'].get('4.2_fraud', {}).get('recall', float('nan')):.3f} "
              f"4.1={g['by_type'].get('4.1_high', {}).get('recall', float('nan')):.3f} | "
              f"external recall={e['recall']:.3f} fpr={e['fpr']:.3f} "
              f"4.2={e['by_type'].get('4.2_fraud', {}).get('recall', float('nan')):.3f} "
              f"4.1={e['by_type'].get('4.1_high', {}).get('recall', float('nan')):.3f}")
    print(f"wrote {args.gate_results} and {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
