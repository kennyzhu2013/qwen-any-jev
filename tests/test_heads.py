import numpy as np
import pytest

from eval.heads import Head, head_probs, load_head, parse_grid, save_head, softmax


def make_head(h=8, k=2, layer=24, options=("非高风险", "高风险")):
    rng = np.random.default_rng(0)
    return Head(
        weight=rng.normal(size=(k, h)).astype(np.float32),
        bias=rng.normal(size=k).astype(np.float32),
        mean=rng.normal(size=h).astype(np.float32),
        std=np.abs(rng.normal(size=h)).astype(np.float32) + 0.1,
        layer=layer, l2=0.01, class_weight="none",
        options=list(options) if options else None,
    )


def test_parse_grid_is_class_weight_major():
    assert parse_grid("1e-2, 1", "none,balanced") == [
        ("none", 0.01), ("none", 1.0), ("balanced", 0.01), ("balanced", 1.0)]


def test_save_load_roundtrip(tmp_path):
    head = make_head()
    head.extra = {"threshold": 0.25}
    save_head(tmp_path / "h.npz", head)
    back = load_head(tmp_path / "h.npz")
    for name in ("weight", "bias", "mean", "std"):
        np.testing.assert_array_equal(getattr(back, name), getattr(head, name))
    assert (back.layer, back.l2, back.class_weight) == (24, 0.01, "none")
    assert back.options == ["非高风险", "高风险"]
    assert float(back.extra["threshold"]) == 0.25


def test_load_head_without_options(tmp_path):
    save_head(tmp_path / "h.npz", make_head(options=None))
    assert load_head(tmp_path / "h.npz").options is None


def test_head_probs_selects_layer_and_normalises():
    head = make_head(layer=24)
    feats = np.random.default_rng(1).normal(size=(5, 3, 8)).astype(np.float32)
    probs = head_probs(head, feats, [8, 24, 32])
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    z = np.clip((feats[:, 1, :].astype(np.float64) - head.mean) / head.std, -10, 10)
    np.testing.assert_allclose(probs, softmax(z @ head.weight.T.astype(np.float64)
                                              + head.bias), rtol=1e-12)
    with pytest.raises(ValueError):
        head_probs(head, feats, [8, 16, 32])


def test_grid_search_and_fit_head_match_torch_predict():
    pytest.importorskip("torch")
    from eval.heads import fit_head, grid_search

    rng = np.random.default_rng(0)
    n, h = 400, 6
    y = rng.integers(0, 2, size=n)
    feats = rng.normal(size=(n, 2, h)).astype(np.float32)
    feats[:, 1, 0] += 2.0 * y
    train = np.arange(n) < 300
    dev = ~train

    calls = []

    def evaluate(dev_probs, y_dev):
        calls.append(1)
        if len(calls) == 1:
            return None
        acc = float(((dev_probs[:, 1] >= 0.5) == y_dev).mean())
        return {"acc": acc}, {"payload": acc}

    result = grid_search(feats, [8, 16], y, train, dev,
                         configs=parse_grid("0.01,1", "none"), evaluate=evaluate,
                         key=lambda r: (r["acc"],), seed=1)
    assert len(calls) == 4 and len(result.grid) == 3
    assert list(result.grid[0]) == ["layer", "l2", "class_weight", "acc"]
    assert result.best["layer"] == 16
    assert result.best_payload == {"payload": result.best["acc"]}

    head, probs = fit_head(feats, [8, 16], y, train, layer=16, l2=0.01,
                           class_weight="none", seed=1)
    assert probs.shape == (n, 2)
    np.testing.assert_allclose(head_probs(head, feats, [8, 16]), probs, atol=1e-6)


def test_grid_search_ties_keep_first_config():
    pytest.importorskip("torch")
    from eval.heads import grid_search

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=60)
    feats = rng.normal(size=(60, 2, 3)).astype(np.float32)
    train = np.arange(60) < 40
    result = grid_search(feats, [8, 16], y, train, ~train,
                         configs=parse_grid("0.1,1", "none,balanced"),
                         evaluate=lambda p, yd: {"s": 0.0}, key=lambda r: (r["s"],), seed=0)
    assert len(result.grid) == 8
    assert (result.best["layer"], result.best["class_weight"], result.best["l2"]) == \
        (8, "none", 0.1)
