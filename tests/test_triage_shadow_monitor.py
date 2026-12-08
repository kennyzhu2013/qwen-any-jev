"""End-to-end settlement of a synthetic triage shadow workbook."""
import json

import pytest

openpyxl = pytest.importorskip("openpyxl")

from eval import triage_shadow_monitor as mon  # noqa: E402

COLS = ["id", "source_date", "cohort", "score_band", "sample_weight",
        "复核_is_fraud", "复核_risk_level", "复核_scene"]


def _rows(prefix, n, weight, labels, band="", date="20261201", cohort="c"):
    """labels: list of (is_fraud, risk) for the first rows; the rest are 0/合规."""
    out = []
    for i in range(n):
        f, risk = labels[i] if i < len(labels) else (0, "合规")
        out.append({"id": f"{prefix}{i}", "source_date": date, "cohort": cohort,
                    "score_band": band, "sample_weight": weight,
                    "复核_is_fraud": f, "复核_risk_level": risk,
                    "复核_scene": "s" if risk == "高" else ""})
    return out


def _write(tmp_path, streams, pops, dry_run=False):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, sheet in mon.STREAMS.items():
        ws = wb.create_sheet(sheet)
        ws.append(COLS)
        for r in streams[name]:
            ws.append([r[c] for c in COLS])
    path = tmp_path / "shadow_workbook.xlsx"
    wb.save(path)
    summary = {"dry_run": dry_run,
               "samples": {n: {"population": p} for n, p in pops.items()}}
    (tmp_path / "sampling_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return path


def _base():
    return {
        "cleared": _rows("c", 10, 1.0, [(1, "高")], band="[0.02,0.05)"),
        "kept": _rows("k", 20, 1.0, [(1, "高")] * 3 + [(0, "高")] * 2),
        "unflagged": _rows("u", 10, 10.0, [(0, "高")]),
    }, {"cleared": 10, "kept": 20, "unflagged": 100}


def _run(tmp_path, *extra):
    out = tmp_path / "monitor.json"
    code = mon.main(["--workbook", str(tmp_path / "shadow_workbook.xlsx"), "--out", str(out),
                     "--report", str(tmp_path / "r.md"), "--draws", "200", *extra])
    return code, (json.loads(out.read_text(encoding="utf-8")) if code == 0 else None)


def test_point_estimates_follow_protocol_definitions(tmp_path):
    streams, pops = _base()
    _write(tmp_path, streams, pops)
    code, r = _run(tmp_path, "--max-tp-clear-rate", "0.03", "--min-stage1-recall", "0.5")
    assert code == 0
    m = r["metrics"]
    # high: cleared 1 (4.2) + kept 5 (3x 4.2, 2x 4.1高) + unflagged 1/10 x 100 = 10 (4.1高)
    assert m["high_total[all]"] == pytest.approx(16)
    assert m["high_total[4.2]"] == pytest.approx(4)
    assert m["high_total[4.1高]"] == pytest.approx(12)
    assert m["tp_clear_rate[all]"] == pytest.approx(1 / 16)
    assert m["clear_precision"] == pytest.approx(1 / 10)
    assert m["stage1_recall[all]"] == pytest.approx(6 / 16)
    assert m["final_recall[all]"] == pytest.approx(5 / 16)
    assert m["review_precision"] == pytest.approx(5 / 20)
    assert m["review_rate"] == pytest.approx(20 / 130)
    # census streams are fixed; only the sampled unflagged stream varies
    assert r["ci95"]["tp_cleared[all]"] == pytest.approx([1, 1])
    lo, hi = r["ci95"]["unflagged_high[all]"]
    assert lo < 10 < hi
    checks = {c["metric"]: c for c in r["checks"]}
    assert checks["tp_clear_rate[all]"]["pass_point"] is False
    assert checks["stage1_recall[all]"]["pass_point"] is False


def test_zero_positive_sample_still_has_upper_bound(tmp_path):
    streams, pops = _base()
    streams["unflagged"] = _rows("u", 10, 10.0, [])
    _write(tmp_path, streams, pops)
    code, r = _run(tmp_path)
    assert code == 0
    assert r["metrics"]["unflagged_high[all]"] == 0
    assert r["ci95"]["unflagged_high[all]"][1] > 1


@pytest.mark.parametrize("mutate", [
    lambda s: s["kept"][0].update({"复核_risk_level": None}),       # only one label filled
    lambda s: s["kept"][0].update({"复核_risk_level": "中"}),        # 4.2 must be 高
    lambda s: s["kept"][0].update({"复核_risk_level": "极高"}),      # unknown value
    lambda s: s["unflagged"][0].update({"sample_weight": 5.0}),     # mixed weights
])
def test_invalid_labels_fail(tmp_path, mutate):
    streams, pops = _base()
    mutate(streams)
    _write(tmp_path, streams, pops)
    assert _run(tmp_path)[0] == 2


def test_population_mismatch_fails(tmp_path):
    streams, pops = _base()
    _write(tmp_path, streams, {**pops, "unflagged": 120})
    assert _run(tmp_path)[0] == 2


def test_unreviewed_rows_need_allow_incomplete(tmp_path):
    streams, pops = _base()
    streams["unflagged"][-1].update({"复核_is_fraud": None, "复核_risk_level": None})
    _write(tmp_path, streams, pops)
    assert _run(tmp_path)[0] == 2
    code, r = _run(tmp_path, "--allow-incomplete")
    assert code == 0
    assert r["unreviewed"] == {"unflagged": 1}
    assert r["metrics"]["unflagged_high[all]"] == pytest.approx(100 / 9)
