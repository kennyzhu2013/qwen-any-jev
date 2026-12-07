import hashlib

import numpy as np

from eval.fileio import load_features, load_jsonl, sha256_file, write_jsonl


def test_jsonl_roundtrip(tmp_path):
    rows = [{"id": "1", "state": "涉诈"}, {"id": "2", "state": ""}]
    path = tmp_path / "x.jsonl"
    write_jsonl(path, rows)
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert load_jsonl(path) == rows


def test_sha256_file(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"risk-jev")
    assert sha256_file(path) == hashlib.sha256(b"risk-jev").hexdigest()


def test_load_features_upcasts_float16(tmp_path):
    path = tmp_path / "f.npz"
    feats = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
    np.savez_compressed(path, feats=feats, ids=np.asarray(["a", "b"]))
    data = load_features(path)
    assert data["feats"].dtype == np.float32
    np.testing.assert_array_equal(data["feats"], feats.astype(np.float32))
    assert list(data["ids"]) == ["a", "b"]
