#!/usr/bin/env python
"""Train the self-implemented linear probe (the M0.5 off-ramp candidate).

The probe is a multinomial logistic head on cached last-position hidden
states.  It is deliberately small and closed-form-ish: layer, L2 strength and
class weighting are selected on `dev`; `gate` is never used for selection.

AnyJev 0.3.0 does not ship this head (the docs call it L2); this is the
self-implemented replacement described in Plan.md.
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
from eval.metrics import summarize_binary, summarize_multiclass  # noqa: E402
from eval.task import CATEGORY_OPTIONS, OPTIONS  # noqa: E402


def accuracy_metrics(labels, probs, options, task: str) -> dict:
    answers = [options[int(i)] for i in probs.argmax(axis=1)]
    if task == "binary":
        return summarize_binary(labels, answers, probs, options)
    return summarize_multiclass(labels, answers, probs, options)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="runs/m0.5/features_binary.npz")
    ap.add_argument("--out-dir", default="runs/m0.5/probe")
    ap.add_argument("--task", choices=["binary", "category"], default="binary")
    ap.add_argument("--l2", default="1e-4,1e-3,1e-2,1e-1,1.0")
    ap.add_argument("--class-weight", default="none,balanced")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261103)
    args = ap.parse_args()

    data = load_features(args.features)
    feats = data["feats"]
    ids = data["ids"].astype(str)
    labels = data["labels"].astype(str)
    splits = data["splits"].astype(str)
    layers = [int(x) for x in data["layers"]]
    options = list(data["options"]) if "options" in data else (
        OPTIONS if args.task == "binary" else CATEGORY_OPTIONS
    )
    if args.task == "binary":
        # v2 uses ['非涉诈', '涉诈']; any two-option negative/fraud task is
        # compatible as long as the positive option is '涉诈'.
        assert len(options) == 2 and options[1] == "涉诈", options
        k = 2
    else:
        assert options == CATEGORY_OPTIONS, options
        k = len(CATEGORY_OPTIONS)
    label_index = {o: i for i, o in enumerate(options)}
    y = np.asarray([label_index[v] for v in labels], dtype=np.int64)

    train_mask = splits == "cal"
    dev_mask = splits == "dev"
    gate_mask = splits == "gate"
    if not train_mask.any() or not dev_mask.any():
        raise SystemExit("need cal and dev splits in features")
    print(f"rows cal={train_mask.sum()} dev={dev_mask.sum()} gate={gate_mask.sum()} "
          f"layers={layers} options={options}", flush=True)

    labels_dev = labels[dev_mask].tolist()

    def evaluate(dev_probs, _y_dev):
        metrics = accuracy_metrics(labels_dev, dev_probs, options, args.task)
        score = (
            metrics["balanced_accuracy"] if args.task == "binary"
            else metrics["macro_f1"]
        )
        return {
            "dev_score": float(score),
            "dev_accuracy": float(metrics["accuracy"]),
            "dev_macro_tpr": float(metrics.get("macro_tpr", metrics.get("macro_recall", 0))),
            "dev_fraud_recall": metrics.get("fraud_recall"),
            "dev_normal_recall": metrics.get("normal_recall_tnr"),
            "dev_ece": metrics.get("ece_10bin"),
            "dev_nll": metrics.get("nll"),
        }, metrics

    result = grid_search(
        feats, layers, y, train_mask, dev_mask,
        configs=parse_grid(args.l2, args.class_weight), evaluate=evaluate,
        # Rank by balanced accuracy / macro F1, then fraud recall, then -ECE.
        key=lambda r: (r["dev_score"], r["dev_fraud_recall"] or 0.0, -r["dev_ece"]),
        k=k, max_iter=args.max_iter, seed=args.seed,
        log=lambda r: (f"layer={r['layer']:>2} l2={r['l2']:<6g} cw={r['class_weight']:<8} "
                       f"score={r['dev_score']:.4f} acc={r['dev_accuracy']:.4f} "
                       f"fraud_recall={r['dev_fraud_recall']} "
                       f"normal_recall={r['dev_normal_recall']}"),
    )
    grid = result.grid
    best_layer, best_l2, best_cw = (result.best["layer"], result.best["l2"],
                                    result.best["class_weight"])
    best_dev_metrics = result.best_payload
    print(f"\nselected layer={best_layer} l2={best_l2} cw={best_cw}")
    print(f"dev metrics: {json.dumps(best_dev_metrics, ensure_ascii=False)[:1000]}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def refit(layer: int, l2: float, cw: str):
        head, probs_all = fit_head(feats, layers, y, train_mask, layer=layer, l2=l2,
                                   class_weight=cw, k=k, max_iter=args.max_iter,
                                   seed=args.seed, options=options)
        thresholds = {"argmax": 0.5}
        if args.task == "binary":
            normal_dev = probs_all[dev_mask][y[dev_mask] == 0, 1]
            for target in (0.05, 0.10):
                thresholds[f"fpr_{int(target * 100)}"] = threshold_for_fpr(normal_dev, target)
        return head, probs_all, thresholds

    def save_predictions(path: Path, probs_all):
        write_jsonl(path, ({
            "id": row_id,
            "split": splits[i],
            "label": labels[i],
            "probs": [float(x) for x in probs_all[i]],
            "answer": options[int(probs_all[i].argmax())],
        } for i, row_id in enumerate(ids)))

    head, probs_all, thresholds = refit(best_layer, best_l2, best_cw)
    save_head(out_dir / "probe_head.npz", head)
    save_predictions(out_dir / "predictions.jsonl", probs_all)

    # Secondary, risk-first operating point: among configs whose dev fraud
    # recall is already >= 0.95, maximize normal recall.  This is reported
    # separately; it does not change the primary balanced-accuracy selection.
    risk_first = None
    if args.task == "binary":
        candidates = [r for r in grid if (r["dev_fraud_recall"] or 0.0) >= 0.95]
        if candidates:
            rf = max(candidates, key=lambda r: (
                r["dev_normal_recall"] or 0.0, r["dev_score"], -r["dev_ece"]))
            rf_head, rf_probs, rf_thresholds = refit(
                rf["layer"], rf["l2"], rf["class_weight"])
            rf_metrics = accuracy_metrics(labels_dev, rf_probs[dev_mask], options, args.task)
            save_head(out_dir / "probe_head_riskfirst.npz", rf_head)
            save_predictions(out_dir / "predictions_riskfirst.jsonl", rf_probs)
            risk_first = {
                "layer": rf["layer"], "l2": rf["l2"],
                "class_weight": rf["class_weight"], "thresholds": rf_thresholds,
                "dev_metrics": rf_metrics,
            }
            print(f"risk-first: layer={rf['layer']} l2={rf['l2']} cw={rf['class_weight']} "
                  f"dev fraud_recall={rf_metrics['fraud_recall']:.4f} "
                  f"normal_recall={rf_metrics['normal_recall_tnr']:.4f}")

    (out_dir / "probe_grid.json").write_text(json.dumps({
        "task": args.task,
        "features": args.features,
        "grid": grid,
        "selected": {"layer": best_layer, "l2": best_l2,
                     "class_weight": best_cw, "thresholds": thresholds},
        "dev_metrics": best_dev_metrics,
        "selected_riskfirst": risk_first,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Dev-only metrics are printed; gate metrics are computed by the report
    # step, after all configurations are frozen.
    dev_probs = probs_all[dev_mask]
    dev_metrics = accuracy_metrics(labels_dev, dev_probs, options, args.task)
    print(f"\ndev metrics (refit on cal): {json.dumps(dev_metrics, ensure_ascii=False)[:1000]}")
    for name, t in thresholds.items():
        if args.task != "binary" or name == "argmax":
            continue
        pred = (probs_all[dev_mask][:, 1] >= t).astype(int)
        ans = [options[int(x)] for x in pred]
        m = summarize_binary(labels_dev, ans, np.eye(2)[pred], options)
        print(f"dev {name}: threshold={t:.4f} acc={m['accuracy']:.4f} "
              f"fraud_recall={m['fraud_recall']:.4f} normal_recall={m['normal_recall_tnr']:.4f}")
    print(f"wrote {out_dir}/probe_grid.json, probe_head.npz, predictions.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
