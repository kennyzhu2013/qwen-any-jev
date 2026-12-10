"""run_shadow.py: CSV -> goldens conversion and pipeline wiring (no model run)."""
import csv
import json
from pathlib import Path

import pytest

from eval import run_shadow


@pytest.fixture
def batch_csv(tmp_path):
    path = tmp_path / "CQ_batch.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["data_id", "content", "cq_agent_is_fraud",
                                           "cq_agent_scene_category"])
        w.writeheader()
        w.writerow({"data_id": "20261201a", "content": "x", "cq_agent_is_fraud": "1",
                    "cq_agent_scene_category": "贷款"})
        w.writerow({"data_id": "20261201a", "content": "dup", "cq_agent_is_fraud": "0"})
        w.writerow({"data_id": "20261202b", "content": "y", "cq_agent_is_fraud": "0"})
    return path


def test_triage_goldens_do_not_carry_agent_labels_as_gold(batch_csv):
    rows = run_shadow.csv_to_goldens(batch_csv, "b", "triage")
    assert [r["id"] for r in rows] == ["20261201a", "20261202b"]
    assert {r["label"] for r in rows} == {"未标注"}
    assert all("is_fraud" not in r for r in rows)
    assert rows[0]["agent_is_fraud"] == 1
    assert rows[0]["source_date"] == "20261201"
    assert rows[0]["split"] == rows[0]["cohort"] == "b"


def test_legacy_goldens_keep_agent_label(batch_csv):
    rows = run_shadow.csv_to_goldens(batch_csv, "b", "legacy")
    assert [r["label"] for r in rows] == ["agent_涉诈", "agent_非涉诈"]


def test_source_date_column_preferred(tmp_path):
    path = tmp_path / "batch.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["data_id", "content", "source_date"])
        w.writeheader()
        w.writerow({"data_id": "not-a-date", "content": "x", "source_date": "2026-12-01"})
    rows = run_shadow.csv_to_goldens(path, "b", "triage")
    assert rows[0]["source_date"] == "2026-12-01"


def test_overlap_check_rejects_frozen_reference(tmp_path):
    ref = tmp_path / "ref.jsonl"
    ref.write_text(json.dumps({"id": "x", "state": "hello"}) + "\n", encoding="utf-8")
    rows = [{"id": "x", "state": "hello"}]
    with pytest.raises(SystemExit):
        run_shadow.check_reference_overlap(rows, reference=ref)
    run_shadow.check_reference_overlap(rows, allow=True, reference=ref)


def test_validate_features_checks_ids_and_layers(tmp_path):
    import numpy as np

    path = tmp_path / "f.npz"
    np.savez_compressed(
        path,
        feats=np.zeros((2, 2, 3), dtype=np.float16),
        ids=np.asarray(["a", "b"]),
        layers=np.asarray([24, 32]),
    )
    rows = [{"id": "a"}, {"id": "b"}]
    run_shadow.validate_features(path, rows, [24, 32])
    with pytest.raises(SystemExit):
        run_shadow.validate_features(path, [{"id": "b"}, {"id": "a"}], [24, 32])
    with pytest.raises(SystemExit):
        run_shadow.validate_features(path, rows, [8])


@pytest.mark.parametrize("pipeline,steps", [
    ("triage", ["features.py", "score_triage.py", "make_triage_shadow_workbook.py"]),
    ("legacy", ["features.py", "score_external.py", "make_shadow_workbook.py"]),
])
def test_pipeline_steps(tmp_path, monkeypatch, batch_csv, pipeline, steps):
    calls = []
    monkeypatch.setattr(run_shadow, "ROOT", tmp_path)
    monkeypatch.setattr(run_shadow, "run", calls.append)
    assert run_shadow.main(["--source", str(batch_csv), "--name", "b",
                            "--pipeline", pipeline, "--device", "cpu"]) == 0
    assert [Path(c[1]).name for c in calls] == steps
    task = calls[0][calls[0].index("--task") + 1]
    assert task == ("highrisk" if pipeline == "triage" else "v2")
    out_dir = tmp_path / ("runs/v2/shadow" if pipeline == "triage" else "runs/external_cq")
    golden_lines = (out_dir / "b.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(golden_lines) == 2 and json.loads(golden_lines[0])["id"] == "20261201a"
