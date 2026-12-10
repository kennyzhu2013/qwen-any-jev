import hashlib

import numpy as np
import pytest

from eval import fileio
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


def test_load_by_id_later_rows_win_and_missing_ok(tmp_path):
    path = tmp_path / "p.jsonl"
    fileio.write_jsonl(path, [{"id": "a", "v": 1}, {"id": "b", "v": 2}, {"id": "a", "v": 3}])
    assert fileio.load_by_id(path) == {"a": {"id": "a", "v": 3}, "b": {"id": "b", "v": 2}}
    assert fileio.load_by_id(tmp_path / "absent.jsonl", missing_ok=True) == {}
    with pytest.raises(FileNotFoundError):
        fileio.load_by_id(tmp_path / "absent.jsonl")


@pytest.mark.parametrize("encoding", ["utf-8-sig", "gbk"])
def test_load_csv_falls_back_to_gbk(tmp_path, encoding):
    path = tmp_path / "x.csv"
    path.write_bytes("data_id,content\n1,您好\n".encode(encoding))
    rows, header = fileio.load_csv_with_header(path)
    assert header == ["data_id", "content"]
    assert rows == [{"data_id": "1", "content": "您好"}]
    assert fileio.load_csv(path) == rows


def test_load_csv_header_only_and_undecodable(tmp_path):
    path = tmp_path / "h.csv"
    path.write_text("a,b\n", encoding="utf-8")
    assert fileio.load_csv_with_header(path) == ([], ["a", "b"])
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"\xff\xfe\x00\x81")
    with pytest.raises(SystemExit):
        fileio.load_csv(bad, encodings=("utf-8",))
