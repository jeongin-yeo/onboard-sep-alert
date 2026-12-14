# Tests of start/end hysteresis in the action-point state machine (tau_start/tau_end, release counts) and of re-alert scoring.
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import numpy as np
import pandas as pd
import pytest

import match
from onboard_detector.actionpoint import Actionpoint, APConfig, ALERT, PRE_ALERT, NOMINAL
from onboard_detector import rule


def advance(ap, p, watch=rule.TRUE, value=5., gap=False):
    return ap.step(watch, {"x": value}, {"x": 1.}, lambda: p, gap, gap)


def test_ai_hysteresis_neutral_breaks_consecutive_count_and_keeps_alert():
    ap = Actionpoint(APConfig("always_on_classifier", 1, 2, release_m=3, tau_start=.8, tau_end=.3))
    assert advance(ap, .8).state == NOMINAL
    assert advance(ap, .7).state == NOMINAL
    assert advance(ap, .9).state == NOMINAL
    assert advance(ap, .8).state == ALERT
    advance(ap, .3)
    advance(ap, .2)
    assert advance(ap, .5).state == ALERT
    assert ap.n_rel == 0
    advance(ap, .3)
    advance(ap, .3)
    assert advance(ap, .3).state == NOMINAL


def test_latch_ignores_false_rule_and_uses_end_count_before_alert():
    ap = Actionpoint(APConfig("gated", 2, 2, gate_close="classifier", release_m=3, tau_start=.8, tau_end=.3))
    advance(ap, .1)
    assert advance(ap, .3).state == PRE_ALERT
    assert advance(ap, .3, rule.FALSE).state == PRE_ALERT
    assert advance(ap, .3, rule.FALSE).state == NOMINAL
    advance(ap, .9)
    assert advance(ap, .9).state == PRE_ALERT
    assert advance(ap, .9, rule.FALSE).state == ALERT


def test_fsm_uses_stored_threshold_and_independent_end_count():
    ap = Actionpoint(APConfig("always_on_rule", 2, 1, release_n=3))
    advance(ap, None)
    assert advance(ap, None).state == ALERT
    advance(ap, None, rule.FALSE, .5)
    advance(ap, None, rule.FALSE, .5)
    assert advance(ap, None, rule.FALSE, .5).state == NOMINAL


def test_invalid_or_boolean_probability_cannot_silently_change_policy():
    with pytest.raises(ValueError):
        APConfig("gated", 2, 2, tau_start=.8, tau_end=.8)
    ap = Actionpoint(APConfig("always_on_classifier", 1, 2, tau_start=.8, tau_end=.3))
    with pytest.raises(TypeError):
        advance(ap, True)


def test_missing_probability_freezes_then_raw_gap_resets_counter():
    ap = Actionpoint(APConfig("always_on_classifier", 1, 2, tau_start=.8, tau_end=.3))
    advance(ap, .9)
    advance(ap, None)
    assert ap.n_cls == 1
    advance(ap, None, gap=True)
    assert ap.n_cls == 0


def test_late_first_is_not_discounted_as_realert():
    h = 3_600_000
    refs = pd.DataFrame({"ref_id": [1], "onset_ms": [0], "end_ms": [100*h]})
    alerts = pd.DataFrame({"alert_id": [0, 1, 2], "alert_ms": [30*h, 40*h, 110*h],
                           "cleared_ms": [31*h, 41*h, 111*h]})
    al, _, _ = match.score(alerts, refs, "hand_labels", {"obs_days": 10})
    log, s = match.split_realerts(alerts, refs, al, 10)
    assert list(log.alarm_role) == ["in_event_first_unmatched", "in_event_realert", "outside_event_fp"]
    assert (s["tp"], s["fp"], s["fn"]) == (0, 3, 1)
    assert s["realert_excluded_f1"] == 0


def test_preonset_match_allows_inside_realert_but_not_outside_duplicate():
    h = 3_600_000
    refs = pd.DataFrame({"ref_id": [1], "onset_ms": [24*h], "end_ms": [80*h]})
    alerts = pd.DataFrame({"alert_id": [0, 1, 2], "alert_ms": [23*h, 23*h+1, 40*h],
                           "cleared_ms": [23*h+1, 24*h, 41*h]})
    al, _, _ = match.score(alerts, refs, "hand_labels", {"obs_days": 10})
    log, s = match.split_realerts(alerts, refs, al, 10)
    assert list(log.alarm_role) == ["matched_first", "outside_event_fp", "in_event_realert"]
    assert s["strict_f1"] == .5
    assert s["realert_excluded_f1"] == pytest.approx(2/3)
