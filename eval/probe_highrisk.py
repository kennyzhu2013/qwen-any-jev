#!/usr/bin/env python
"""Train the all-high-risk linear probe (4.2 fraud + 4.1 high-risk).

Target: ``risk_level=高风险`` (label ``高风险``); negative population:
normal + low/medium risk.  Model selection and threshold calibration use
``dev`` only: for each config the decision threshold is the largest threshold
whose dev non-high-risk FPR is <= 10%, and the config is ranked by dev
high-risk recall at that threshold.  Gate is evaluated once.

Outputs ``runs/v2/gate_results_highrisk.json`` and a frozen head in
``runs/v2/probe_highrisk/``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.fileio import load_features  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from eval.probe import fit_logistic, predict, standardize, threshold_for_fpr  # noqa: E402

TARGET_FPR = 0.10
TARGET_RECALL = 0.90


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="runs/v2/features_highrisk.npz")
    ap.add_argument("--goldens", default="eval_v2/goldens_highrisk.jsonl")
    ap.add_argument("--out-dir", default="runs/v2/probe_highrisk")
    ap.add_argument("--gate-results", default="runs/v2/gate_results_highrisk.json")
    ap.add_argument("--l2", default="1e-4,1e-3,1e-2,1e-1,1.0")
    ap.add_argument("--class-weight", default="none,balanced")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--external-split", default="external",
                    help="held-out split to report (use '' to disable)")
    ap.add_argument("--primary-cohort", default=None,
                    help="optional cohort for a secondary gate report")
    args = ap.parse_args()

    data = load_features(args.features)
    feats = data["feats"]
    ids = data["ids"].astype(str)
    labels = data["labels"].astype(str)
    splits = data["splits"].astype(str)
    layers = [int(x) for x in data["layers"]]
    options = [str(x) for x in data["options"]]
    if options != ["非高风险", "高风险"]:
        raise SystemExit(f"unexpected options: {options}")
    y = np.asarray([1 if v == "高风险" else 0 for v in labels], dtype=np.int64)

    meta = {}
    for line in Path(args.goldens).open(encoding="utf-8"):
        r = json.loads(line)
        meta[r["id"]] = r
    is_fraud = np.asarray([int(meta[i].get("is_fraud") or 0) for i in ids])
    cohorts = np.asarray([str(meta[i].get("cohort") or "") for i in ids])

    train_mask = splits == "cal"
    dev_mask = splits == "dev"
    gate_mask = splits == "gate"
    external_mask = splits == args.external_split if args.external_split else np.zeros_like(gate_mask)
    print(f"rows cal={train_mask.sum()} dev={dev_mask.sum()} gate={gate_mask.sum()} "
          f"external={external_mask.sum()} high={int(y.sum())} layers={layers}",
          flush=True)

    grid = []
    best = None
    for layer in layers:
        x_all = feats[:, layers.index(layer), :]
        z_train, z_dev, _, _ = standardize(x_all[train_mask], x_all[dev_mask])
        y_train, y_dev = y[train_mask], y[dev_mask]
        labels_dev = labels[dev_mask].tolist()
        for cw, l2 in itertools.product(
            [x.strip() for x in args.class_weight.split(",") if x.strip()],
            [float(x) for x in args.l2.split(",") if x.strip()],
        ):
            model, _ = fit_logistic(z_train, y_train, k=2, l2=l2,
                                    class_weight=cw, max_iter=args.max_iter,
                                    seed=args.seed)
            dev_probs = predict(model, z_dev)
            normal_dev = dev_probs[y_dev == 0, 1]
            th = threshold_for_fpr(normal_dev, TARGET_FPR)
            answers = ["高风险" if p[1] >= th else "非高风险" for p in dev_probs]
            m = summarize_binary(labels_dev, answers, dev_probs, options)
            row = {
                "layer": layer, "l2": l2, "class_weight": cw,
                "threshold_fpr10": float(th),
                "dev_high_recall": float(m["fraud_recall"]),
                "dev_nonhigh_tnr": float(m["normal_recall_tnr"]),
                "dev_nonhigh_fpr": 1.0 - float(m["normal_recall_tnr"]),
                "dev_balanced_accuracy": float(m["balanced_accuracy"]),
                "dev_ece": float(m["ece_10bin"]),
            }
            grid.append(row)
            key = (row["dev_high_recall"], row["dev_balanced_accuracy"],
                   -row["dev_ece"])
            if best is None or key > best[0]:
                best = (key, layer, l2, cw, row)
            print(f"layer={layer:>2} l2={l2:<6g} cw={cw:<8} "
                  f"recall={row['dev_high_recall']:.4f} "
                  f"fpr={row['dev_nonhigh_fpr']:.4f} "
                  f"bal={row['dev_balanced_accuracy']:.4f}", flush=True)

    _, best_layer, best_l2, best_cw, best_row = best
    print(f"\nselected layer={best_layer} l2={best_l2} cw={best_cw} "
          f"dev recall={best_row['dev_high_recall']:.4f} "
          f"dev FPR={best_row['dev_nonhigh_fpr']:.4f}", flush=True)

    x_all = feats[:, layers.index(best_layer), :]
    z_train, z_all, mean, std = standardize(x_all[train_mask], x_all)
    model, _ = fit_logistic(z_train, y[train_mask], k=2, l2=best_l2,
                            class_weight=best_cw, max_iter=args.max_iter,
                            seed=args.seed)
    probs_all = predict(model, z_all)
    threshold = threshold_for_fpr(probs_all[dev_mask][y[dev_mask] == 0, 1],
                                  TARGET_FPR)
    thresholds = {"argmax": 0.5, "fpr_10": float(threshold)}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "probe_head.npz",
        weight=model.weight.detach().cpu().numpy(),
        bias=model.bias.detach().cpu().numpy(),
        mean=mean, std=std, layer=np.asarray(best_layer),
        l2=np.asarray(best_l2), class_weight=np.asarray(best_cw),
        options=np.asarray(options),
    )
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for i, row_id in enumerate(ids):
            fh.write(json.dumps({
                "id": row_id, "split": splits[i], "label": labels[i],
                "probs": [float(v) for v in probs_all[i]],
                "answer": options[int(probs_all[i].argmax())],
            }, ensure_ascii=False) + "\n")

    def subset_metrics(mask: np.ndarray, th: float) -> dict:
        answers = ["高风险" if p[1] >= th else "非高风险"
                   for p in probs_all[mask]]
        m = summarize_binary(labels[mask].tolist(), answers, probs_all[mask],
                             options)
        neg = m["support"].get(options[0], 0)
        pos = m["support"].get(options[1], 0)
        return {
            "n": m["n"], "support": m["support"], "confusion": m["confusion"],
            "recall": m["fraud_recall"] if pos else None,
            "recall_ci95": m["fraud_recall_ci95"] if pos else None,
            "tnr": m["normal_recall_tnr"] if neg else None,
            "tnr_ci95": m["normal_recall_ci95"] if neg else None,
            "fpr": (1.0 - m["normal_recall_tnr"]) if neg else None,
            "balanced_accuracy": (
                m["balanced_accuracy"] if pos and neg else None
            ),
            "ece_10bin": m["ece_10bin"],
        }

    def split_high(mask: np.ndarray, th: float) -> dict:
        out = {}
        high = y == 1
        for name, sel in (("4.2_fraud", high & (is_fraud == 1)),
                          ("4.1_high", high & (is_fraud == 0))):
            m2 = mask & sel
            if m2.sum():
                answers = ["高风险" if p[1] >= th else "非高风险"
                           for p in probs_all[m2]]
                mm = summarize_binary(labels[m2].tolist(), answers,
                                      probs_all[m2], options)
                out[name] = {
                    "n": mm["n"], "recall": mm["fraud_recall"],
                    "recall_ci95": mm["fraud_recall_ci95"],
                }
        return out

    def cohort_breakdown(mask: np.ndarray, th: float) -> dict:
        out = {}
        for cohort in sorted(set(cohorts[mask].tolist())):
            cm = mask & (cohorts == cohort)
            if not cm.any():
                continue
            out[cohort] = subset_metrics(cm, th)
            out[cohort]["by_type"] = split_high(cm, th)
        return out

    gate_metrics = subset_metrics(gate_mask, threshold)
    gate_metrics["by_type"] = split_high(gate_mask, threshold)
    gate_metrics["by_cohort"] = cohort_breakdown(gate_mask, threshold)
    gate_argmax = subset_metrics(gate_mask, 0.5)
    gate_argmax["by_type"] = split_high(gate_mask, 0.5)

    external_metrics = None
    external_argmax = None
    if external_mask.any():
        external_metrics = subset_metrics(external_mask, threshold)
        external_metrics["by_type"] = split_high(external_mask, threshold)
        external_metrics["by_cohort"] = cohort_breakdown(external_mask, threshold)
        external_argmax = subset_metrics(external_mask, 0.5)
        external_argmax["by_type"] = split_high(external_mask, 0.5)

    primary_metrics = None
    if args.primary_cohort:
        primary_mask = gate_mask & (cohorts == args.primary_cohort)
        if primary_mask.any():
            primary_metrics = subset_metrics(primary_mask, threshold)
            primary_metrics["by_type"] = split_high(primary_mask, threshold)

    criteria = [
        ("高风险 recall ≥ 0.90", gate_metrics["recall"] >= TARGET_RECALL,
         f"{gate_metrics['recall']:.3f}"),
        ("非高风险 FPR ≤ 0.10", gate_metrics["fpr"] <= TARGET_FPR,
         f"{gate_metrics['fpr']:.3f}"),
        ("ECE ≤ 0.10", gate_metrics["ece_10bin"] <= 0.10,
         f"{gate_metrics['ece_10bin']:.3f}"),
    ]
    results = {
        "task": "high_risk (risk_level=高风险)",
        "features": args.features,
        "selection": {
            "layer": best_layer, "l2": best_l2, "class_weight": best_cw,
            "thresholds": thresholds, "dev_metrics": best_row,
            "target_fpr": TARGET_FPR, "target_recall": TARGET_RECALL,
        },
        "grid": grid,
        "gate": gate_metrics,
        "gate_argmax": gate_argmax,
        "external": external_metrics,
        "external_argmax": external_argmax,
        "gate_primary_cohort": primary_metrics,
        "criteria": [
            {"criterion": c, "pass": bool(ok), "value": v}
            for c, ok, v in criteria
        ],
        "gate_pass": all(ok for _, ok, _ in criteria),
    }
    Path(args.gate_results).write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"gate recall={gate_metrics['recall']:.3f} "
          f"FPR={gate_metrics['fpr']:.3f} "
          f"ECE={gate_metrics['ece_10bin']:.3f} pass={results['gate_pass']}")
    for name, m in (gate_metrics.get("by_type") or {}).items():
        print(f"  gate {name}: n={m['n']} recall={m['recall']:.3f} "
              f"CI={m['recall_ci95']}")
    if external_metrics:
        print(f"external recall={external_metrics['recall']:.3f} "
              f"FPR={external_metrics['fpr']:.3f} "
              f"ECE={external_metrics['ece_10bin']:.3f}")
        for name, m in (external_metrics.get("by_type") or {}).items():
            print(f"  external {name}: n={m['n']} recall={m['recall']:.3f} "
                  f"CI={m['recall_ci95']}")
    print(f"wrote {args.gate_results} and {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
