"""score_triage.py hardcodes the frozen Stage 1 rule; keep it in sync with the gate JSONs."""
import json
from pathlib import Path

import pytest

from eval import score_triage

ROOT = Path(__file__).resolve().parents[1]
GATE41 = ROOT / "runs/v2/gate_results_41high_v2.json"
GATE_MAIN = ROOT / "runs/v2/gate_results_highrisk_v2.json"

pytestmark = pytest.mark.skipif(not (GATE41.exists() and GATE_MAIN.exists()),
                                reason="gate results absent")


def test_t41_matches_41_head_dev_fpr10():
    gate = json.loads(GATE41.read_text(encoding="utf-8"))
    assert score_triage.T41 == gate["head41"]["selection"]["threshold_41_fpr10"]


def test_tmain_matches_main_head_dev_fpr10():
    gate = json.loads(GATE_MAIN.read_text(encoding="utf-8"))
    assert score_triage.TMAIN == gate["selection"]["thresholds"]["fpr_10"]


def test_clear_threshold_implies_main_head_protection():
    # clear requires max(p41, pmain) < TCLEAR, so pmain >= TMAIN can never be cleared.
    assert score_triage.TCLEAR <= score_triage.TMAIN
