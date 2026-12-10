"""Shared file helpers for the eval scripts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def load_jsonl(path: Path | str) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_by_id(path: Path | str, missing_ok: bool = False) -> dict[str, dict]:
    """JSONL rows keyed by ``id``; later duplicates win."""
    if missing_ok and not Path(path).exists():
        return {}
    return {r["id"]: r for r in load_jsonl(path)}


CSV_ENCODINGS = ("utf-8-sig", "gb18030", "gbk")


def load_csv_with_header(path: Path | str,
                         encodings: tuple[str, ...] = CSV_ENCODINGS) -> tuple[list[dict], list[str]]:
    """Read a CSV as dicts, trying each encoding in turn (Excel exports are often GBK)."""
    for encoding in encodings:
        try:
            with Path(path).open(encoding=encoding, newline="") as fh:
                reader = csv.DictReader(fh)
                return list(reader), list(reader.fieldnames or [])
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"cannot decode {path} as any of {', '.join(encodings)}")


def load_csv(path: Path | str, encodings: tuple[str, ...] = CSV_ENCODINGS) -> list[dict]:
    return load_csv_with_header(path, encodings)[0]


def write_jsonl(path: Path | str, rows) -> None:
    with Path(path).open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_features(path: Path | str) -> dict[str, np.ndarray]:
    """Load a feature cache written by ``eval/features.py``.

    Caches may be stored as float16 to save space; ``feats`` is always
    returned as float32 so standardisation and probe fitting do not run in
    half precision.
    """
    with np.load(path, allow_pickle=True) as data:
        out = {k: data[k] for k in data.files}
    out["feats"] = out["feats"].astype(np.float32, copy=False)
    return out
