#!/usr/bin/env python
"""Train a dedicated 4.1 high-risk head and combine it with the 4.2 head.

The combined decision flags a call as high-risk if either head fires:

    (p_4.2 >= t_4.2) OR (p_4.1_high >= t_4.1)

where t_4.2 comes from ``runs/v2/gate_results.json`` (FPR10) and t_4.1 is
calibrated on dev 4.1 non-high-risk rows to FPR<=10%.  This tests whether a
specialised 4.1 head closes the gap left by the single all-high-risk head.

Outputs ``runs/v2/probe_41high/`` and ``runs/v2/gate_results_41high.json``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.fileio import load_features  # noqa: E402
from eval.metrics import summarize_binary  # noqa: E402
from eval.heads import fit_logistic, predict, standardize, threshold_for_fpr  # noqa: E402

TARGET_FPR = 0.10
TARGET_RECALL = 0.90


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="runs/v2/features_highrisk.npz")
    ap.add_argument("--goldens", default="eval_v2/goldens_highrisk.jsonl")
    ap.add_argument("--head42-predictions", default="runs/v2/probe/predictions.jsonl")
    ap.add_argument("--gate42", default="runs/v2/gate_results.json")
    ap.add_argument("--out-dir", default="runs/v2/probe_41high")
    ap.add_argument("--gate-results", default="runs/v2/gate_results_41high.json")
    ap.add_argument("--l2", default="1e-4,1e-3,1e-2,1e-1,1.0")
    ap.add_argument("--class-weight", default="none,balanced")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261201)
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

    meta = {}
    for line in Path(args.goldens).open(encoding="utf-8"):
        r = json.loads(line)
        meta[r["id"]] = r
    is_fraud = np.asarray([int(meta[i].get("is_fraud") or 0) for i in ids])
    y = np.asarray([1 if v == "高风险" else 0 for v in labels], dtype=np.int64)
    # Train the 4.1 head only on non-4.2 rows.
    mask41 = is_fraud == 0

    train_mask = (splits == "cal") & mask41
    dev_mask = (splits == "dev") & mask41
    gate_mask = (splits == "gate") & mask41
    print(f"4.1 rows cal={train_mask.sum()} dev={dev_mask.sum()} gate={gate_mask.sum()} "
          f"(high cal={(train_mask & (y == 1)).sum()} "
          f"dev={(dev_mask & (y == 1)).sum()} gate={(gate_mask & (y == 1)).sum()})",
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
                "dev_41_recall": float(m["fraud_recall"]),
                "dev_nonhigh_fpr": 1.0 - float(m["normal_recall_tnr"]),
                "dev_balanced_accuracy": float(m["balanced_accuracy"]),
                "dev_ece": float(m["ece_10bin"]),
            }
            grid.append(row)
            key = (row["dev_41_recall"], row["dev_balanced_accuracy"], -row["dev_ece"])
            if best is None or key > best[0]:
                best = (key, layer, l2, cw, row)
            print(f"layer={layer:>2} l2={l2:<6g} cw={cw:<8} "
                  f"recall41={row['dev_41_recall']:.4f} "
                  f"fpr={row['dev_nonhigh_fpr']:.4f}", flush=True)

    _, best_layer, best_l2, best_cw, best_row = best
    x_all = feats[:, layers.index(best_layer), :]
    z_train, z_all, mean, std = standardize(x_all[train_mask], x_all)
    model, _ = fit_logistic(z_train, y[train_mask], k=2, l2=best_l2,
                            class_weight=best_cw, max_iter=args.max_iter,
                            seed=args.seed)
    probs_all = predict(model, z_all)
    t41 = threshold_for_fpr(probs_all[dev_mask][y[dev_mask] == 0, 1], TARGET_FPR)

    # 4.2 head probabilities and its FPR10 threshold.
    p42 = {}
    for line in Path(args.head42_predictions).open(encoding="utf-8"):
        r = json.loads(line)
        p42[r["id"]] = float(r["probs"][1])
    gate42 = json.loads(Path(args.gate42).read_text(encoding="utf-8"))
    t42 = float(gate42["selection"]["thresholds"]["fpr_10"])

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

    def metrics_at(sel: np.ndarray, decision: np.ndarray) -> dict:
        answers = ["高风险" if v else "非高风险" for v in decision[sel]]
        m = summarize_binary(labels[sel].tolist(), answers, probs_all[sel], options)
        return {
            "n": m["n"], "support": m["support"], "confusion": m["confusion"],
            "recall": m["fraud_recall"], "recall_ci95": m["fraud_recall_ci95"],
            "tnr": m["normal_recall_tnr"], "tnr_ci95": m["normal_recall_ci95"],
            "fpr": 1.0 - m["normal_recall_tnr"],
            "balanced_accuracy": m["balanced_accuracy"],
            "ece_10bin": m["ece_10bin"],
        }

    gate_all = splits == "gate"
    d41 = probs_all[:, 1] >= t41
    d42 = np.asarray([p42.get(i, 0.0) >= t42 for i in ids])
    dcomb = d41 | d42
    gate41 = metrics_at(gate_mask, d41)
    gate42_high = metrics_at(gate_all & (y == 1) & (is_fraud == 1), d42)
    gatecomb = metrics_at(gate_all, dcomb)

    # By-type recall on the combined decision.
    def type_recall(mask: np.ndarray, decision: np.ndarray) -> dict:
        out = {}
        for name, sel in (("4.2_fraud", gate_all & (y == 1) & (is_fraud == 1)),
                          ("4.1_high", gate_all & (y == 1) & (is_fraud == 0))):
            if sel.any():
                out[name] = {"n": int(sel.sum()),
                             "recall": float(decision[sel].mean())}
        return out

    results = {
        "task": "4.1_high (risk_level=高, is_fraud=0) + 4.2 head",
        "selection": {
            "layer": best_layer, "l2": best_l2, "class_weight": best_cw,
            "threshold_41_fpr10": float(t41), "threshold_42_fpr10": t42,
            "dev_metrics": best_row, "target_fpr": TARGET_FPR,
        },
        "grid": grid,
        "gate_41": gate41,
        "gate_42_high_at_t42": gate42_high,
        "gate_combined": gatecomb,
        "gate_combined_by_type": type_recall(gate_all, dcomb),
        "criteria": [
            {"criterion": "combined high-risk recall ≥ 0.90",
             "pass": bool(gatecomb["recall"] >= TARGET_RECALL),
             "value": f"{gatecomb['recall']:.3f}"},
            {"criterion": "combined non-high FPR ≤ 0.10",
             "pass": bool(gatecomb["fpr"] <= TARGET_FPR),
             "value": f"{gatecomb['fpr']:.3f}"},
        ],
    }
    results["gate_pass"] = all(c["pass"] for c in results["criteria"])
    Path(args.gate_results).write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"selected layer={best_layer} l2={best_l2} cw={best_cw} t41={t41:.4f} t42={t42:.4f}")
    print(f"gate 4.1 head: recall={gate41['recall']:.3f} FPR={gate41['fpr']:.3f}")
    print(f"gate combined: recall={gatecomb['recall']:.3f} FPR={gatecomb['fpr']:.3f} "
          f"pass={results['gate_pass']}")
    print(f"wrote {args.gate_results} and {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
