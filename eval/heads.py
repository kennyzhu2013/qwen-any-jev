"""Linear probe heads on cached hidden states: fit, grid-search, persist, apply.

Every probe script shares the same mechanics -- standardise one layer on
``cal``, fit a logistic head with LBFGS, pick (layer, L2, class weight) on
``dev``, refit the winner and save it as ``probe_head.npz``.  Only the dev
selection rule differs per task, so ``grid_search`` takes it as callbacks.

Training uses torch (float32); ``head_probs`` applies a saved head in numpy
so the shadow-scoring path does not need torch.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

STD_FLOOR = 1e-6
Z_CLIP = 10.0


def standardize(train_x: np.ndarray, other_x: np.ndarray, clip: float = Z_CLIP):
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std = np.maximum(std, STD_FLOOR)
    z_train = np.clip((train_x - mean) / std, -clip, clip)
    z_other = np.clip((other_x - mean) / std, -clip, clip)
    return z_train, z_other, mean.squeeze(0), std.squeeze(0)


def fit_logistic(x: np.ndarray, y: np.ndarray, *, k: int, l2: float,
                 class_weight: str, max_iter: int = 300, seed: int = 20261103):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    x_t = torch.as_tensor(x, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.long)
    model = torch.nn.Linear(x.shape[1], k)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    if class_weight == "balanced":
        counts = np.bincount(y, minlength=k).astype(np.float64)
        w = len(y) / (k * np.maximum(counts, 1.0))
        weight = torch.as_tensor(w, dtype=torch.float32)
    else:
        weight = None
    opt = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=max_iter, history_size=10,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        logits = model(x_t)
        loss = F.cross_entropy(logits, y_t, weight=weight)
        loss = loss + 0.5 * l2 * (model.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        probs = torch.softmax(model(x_t), dim=-1).cpu().numpy().astype(np.float64)
    return model, probs


def predict(model, x: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        logits = model(torch.as_tensor(x, dtype=torch.float32))
        return torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)


def threshold_for_fpr(normal_scores: np.ndarray, max_fpr: float) -> float:
    """Largest threshold whose empirical FPR on normal dev scores is <= max_fpr."""
    scores = np.sort(np.asarray(normal_scores, dtype=float))
    n = len(scores)
    if n == 0:
        return 0.5
    # Allow at most floor(max_fpr*n) false positives; threshold just above the
    # (n - allowed)-th largest normal score.
    allowed = int(np.floor(max_fpr * n))
    idx = n - allowed - 1
    if idx < 0:
        return 0.5
    if idx >= n - 1:
        return float(scores[-1] + 1e-9)
    return float((scores[idx] + scores[idx + 1]) / 2.0)


def parse_grid(l2: str, class_weight: str) -> list[tuple[str, float]]:
    """CLI ``--class-weight a,b`` x ``--l2 x,y`` -> [(cw, l2), ...], cw-major."""
    return list(itertools.product(
        [x.strip() for x in class_weight.split(",") if x.strip()],
        [float(x) for x in l2.split(",") if x.strip()],
    ))


@dataclass
class GridResult:
    grid: list[dict]
    best: dict | None
    best_payload: Any = None


Evaluate = Callable[[np.ndarray, np.ndarray], "dict | tuple[dict, Any] | None"]


def grid_search(feats: np.ndarray, layers: Sequence[int], y: np.ndarray,
                train_mask: np.ndarray, dev_mask: np.ndarray, *,
                configs: Sequence[tuple[str, float]],
                evaluate: Evaluate,
                key: Callable[[dict], tuple],
                k: int = 2, max_iter: int = 300, seed: int,
                log: Callable[[dict], str] | None = None) -> GridResult:
    """Fit every (layer, cw, l2) on ``train_mask`` and score it on ``dev_mask``.

    ``evaluate(dev_probs, y_dev)`` returns the grid-row fields, optionally with
    a payload kept for the best row, or ``None`` to skip the config.  The best
    row maximises ``key(row)``; ties keep the earliest config.
    """
    grid: list[dict] = []
    best = None
    for layer in layers:
        x_all = feats[:, list(layers).index(layer), :]
        z_train, z_dev, _, _ = standardize(x_all[train_mask], x_all[dev_mask])
        y_train, y_dev = y[train_mask], y[dev_mask]
        for cw, l2 in configs:
            model, _ = fit_logistic(z_train, y_train, k=k, l2=l2, class_weight=cw,
                                    max_iter=max_iter, seed=seed)
            out = evaluate(predict(model, z_dev), y_dev)
            if out is None:
                continue
            fields, payload = out if isinstance(out, tuple) else (out, None)
            row = {"layer": layer, "l2": l2, "class_weight": cw, **fields}
            grid.append(row)
            row_key = key(row)
            if best is None or row_key > best[0]:
                best = (row_key, row, payload)
            if log is not None:
                print(log(row), flush=True)
    if best is None:
        return GridResult(grid, None)
    return GridResult(grid, best[1], best[2])


@dataclass
class Head:
    weight: np.ndarray
    bias: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    layer: int
    l2: float
    class_weight: str
    options: list[str] | None = None
    extra: dict[str, np.ndarray] = field(default_factory=dict)


def fit_head(feats: np.ndarray, layers: Sequence[int], y: np.ndarray,
             train_mask: np.ndarray, *, layer: int, l2: float, class_weight: str,
             k: int = 2, max_iter: int = 300, seed: int,
             options: Sequence[str] | None = None) -> tuple[Head, np.ndarray]:
    """Refit one config on ``train_mask``; return the head and probs for all rows."""
    x_all = feats[:, list(layers).index(layer), :]
    z_train, z_all, mean, std = standardize(x_all[train_mask], x_all)
    model, _ = fit_logistic(z_train, y[train_mask], k=k, l2=l2,
                            class_weight=class_weight, max_iter=max_iter, seed=seed)
    probs = predict(model, z_all)
    head = Head(
        weight=model.weight.detach().cpu().numpy(),
        bias=model.bias.detach().cpu().numpy(),
        mean=mean, std=std, layer=int(layer), l2=l2, class_weight=class_weight,
        options=list(options) if options is not None else None,
    )
    return head, probs


def save_head(path: Path | str, head: Head) -> None:
    arrays = {
        "weight": head.weight, "bias": head.bias, "mean": head.mean, "std": head.std,
        "layer": np.asarray(head.layer), "l2": np.asarray(head.l2),
        "class_weight": np.asarray(head.class_weight),
    }
    if head.options is not None:
        arrays["options"] = np.asarray(head.options)
    arrays.update({k: np.asarray(v) for k, v in head.extra.items()})
    np.savez_compressed(path, **arrays)


_HEAD_KEYS = {"weight", "bias", "mean", "std", "layer", "l2", "class_weight", "options"}


def load_head(path: Path | str) -> Head:
    with np.load(path, allow_pickle=True) as h:
        files = set(h.files)
        return Head(
            weight=h["weight"], bias=h["bias"], mean=h["mean"], std=h["std"],
            layer=int(h["layer"]),
            l2=float(h["l2"]) if "l2" in files else float("nan"),
            class_weight=str(h["class_weight"]) if "class_weight" in files else "",
            options=[str(x) for x in h["options"]] if "options" in files else None,
            extra={k: h[k] for k in files - _HEAD_KEYS},
        )


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def head_probs(head: Head, feats: np.ndarray, layers: Sequence[int],
               dtype=np.float64) -> np.ndarray:
    """Apply a saved head to an [N, layers, H] feature cache in numpy."""
    layers = list(layers)
    if head.layer not in layers:
        raise ValueError(f"head layer {head.layer} not in feature layers {layers}")
    x = feats[:, layers.index(head.layer), :].astype(dtype)
    mean = head.mean.astype(dtype)
    std = np.maximum(head.std.astype(dtype), STD_FLOOR)
    z = np.clip((x - mean) / std, -Z_CLIP, Z_CLIP)
    logits = z @ head.weight.astype(dtype).T + head.bias.astype(dtype)
    return softmax(logits)
