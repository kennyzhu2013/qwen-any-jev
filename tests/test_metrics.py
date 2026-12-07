import math

import numpy as np
import pytest

from eval.metrics import average_precision, ece, recall_at_fpr, roc_auc, wilson_ci
from eval.probe import threshold_for_fpr


def brute_recall_at_fpr(y, score, max_fpr):
    best = None
    for t in np.unique(score):
        pred = score >= t
        fpr = pred[y == 0].mean()
        if fpr <= max_fpr + 1e-12:
            recall = pred[y == 1].mean()
            if best is None or recall > best[1] or (recall == best[1] and t < best[0]):
                best = (t, recall, fpr)
    return best


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("max_fpr", [0.0, 0.01, 0.05, 0.10, 0.5])
def test_recall_at_fpr_matches_brute_force(seed, max_fpr):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 200))
    y = rng.integers(0, 2, size=n)
    y[0], y[1] = 0, 1
    score = np.round(rng.normal(size=n) + y, 1)
    got = recall_at_fpr(y, score, max_fpr)
    ref = brute_recall_at_fpr(y, score, max_fpr)
    assert got["fpr"] <= max_fpr + 1e-12
    if ref is None:
        assert got["recall"] == 0.0
    else:
        assert got["threshold"] == pytest.approx(ref[0])
        assert got["recall"] == pytest.approx(ref[1])
        assert got["fpr"] == pytest.approx(ref[2])


def test_recall_at_fpr_separable():
    y = np.array([0, 0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    out = recall_at_fpr(y, score, 0.0)
    assert out["recall"] == 1.0
    assert out["threshold"] == pytest.approx(0.8)


def test_recall_at_fpr_degenerate():
    assert recall_at_fpr(np.array([1, 1]), np.array([0.1, 0.2]), 0.1)["recall"] is None


def test_threshold_for_fpr_respects_budget():
    rng = np.random.default_rng(0)
    normal = rng.normal(size=1000)
    for max_fpr in (0.01, 0.05, 0.10):
        t = threshold_for_fpr(normal, max_fpr)
        assert (normal >= t).mean() <= max_fpr
        assert (normal >= t).mean() > max_fpr - 0.002


def test_wilson_ci():
    lo, hi = wilson_ci(325, 348)
    assert lo == pytest.approx(0.903, abs=1e-3)
    assert hi == pytest.approx(0.956, abs=1e-3)
    assert wilson_ci(0, 10)[0] == pytest.approx(0.0)
    assert wilson_ci(10, 10)[1] == pytest.approx(1.0)
    assert all(math.isnan(v) for v in wilson_ci(0, 0))


def test_ece_perfect_and_worst():
    assert ece(np.array([1.0, 1.0]), np.array([1, 1])) == pytest.approx(0.0)
    assert ece(np.array([1.0, 1.0]), np.array([0, 0])) == pytest.approx(1.0)


def test_auc_and_ap():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert average_precision(y, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
