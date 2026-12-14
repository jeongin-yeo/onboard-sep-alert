"""Tests of the unified missing-data rule: alert expiry after a missing run, background-freeze limit, table parsing.
통일 결측 규칙 시험: 결측 만료(actionpoint expire_missing, step.Tick.missing_run), 고정 상한(classifier freeze_max),
표 해석(alert_expire_missing, ai_background_freeze_max). C 코어와의 tick 일치는 code/mcu/core/check_core.py 가 본다."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

from types import SimpleNamespace

import numpy as np
import pytest

from onboard_detector import actionpoint as apm, classifier as clm, resample as rs, rule, tables as tbm
from onboard_detector.actionpoint import APConfig, Actionpoint
from onboard_detector.step import ChannelParams, Detector

BIN = 15 * 60 * 1000
NOMINAL = rs.nominal_samples(BIN, 2_000)
T0 = 1_546_300_800_000                          # 2019-01-01T00:00Z
NAN = float("nan")


def window_rule(expire=None):
    return APConfig("always_on_rule", gate_n=5, alert_m=4, persistence="window", entry_window=4, entry_fraction=0.5,
                    release_window=4, release_fraction=0.0, observed_fraction=0.75, expire_missing=expire)


def run(det, xs):
    return [det.step_tick(T0 + (i + 1) * BIN, {"c": x}) for i, x in enumerate(xs)]


def series(gap):
    """첫날 배경 1 #/s(96 tick), 다음 날 사건 10 #/s 8 tick, 그다음 결측 gap tick, 그 뒤 배경."""
    return [1.0] * 96 + [10.0] * 8 + [NAN] * gap + [1.0] * 8


def test_missing_run_counts_watchpoint_gap():
    det = Detector({"c": ChannelParams(1, 0.0, 0.001, space="log10")}, window_rule(), BIN, NOMINAL)
    ticks = run(det, [1.0, NAN, NAN, NAN, 1.0])
    assert [t.missing_run for t in ticks] == [0, 1, 2, 3, 0]


@pytest.mark.parametrize("expire", [None, 5])
def test_expire_ends_alert_after_missing_run(expire):
    det = Detector({"c": ChannelParams(1, 0.0, 0.001, space="log10")}, window_rule(expire), BIN, NOMINAL)
    ticks = run(det, series(gap=10))
    i_on = next(i for i, t in enumerate(ticks) if t.ap.state == apm.ALERT)
    assert 96 <= i_on < 104
    gap0 = 104
    states = [t.ap.state for t in ticks[gap0:gap0 + 10]]
    if expire is None:
        assert states == [apm.ALERT] * 10                         # 결측 동안 창 관측이 모자라 해제 못 함(만료 없음)
    else:
        assert states[:expire - 1] == [apm.ALERT] * (expire - 1)
        t = ticks[gap0 + expire - 1]                              # missing_run == expire 인 tick 에서 끝남
        assert t.missing_run == expire and t.ap.state == apm.NOMINAL
        assert apm.ALERT_CLEARED in t.ap.events and f"{apm.ALERT}->{apm.NOMINAL}" in t.ap.events
        assert states[expire:] == [apm.NOMINAL] * (10 - expire)


def test_expire_consecutive_gated_keeps_short_gaps():
    cfg = APConfig("gated", gate_n=1, alert_m=1, gate_close="classifier", release_m=2, expire_missing=3)
    ap = Actionpoint(cfg)
    r = ap.step(rule.TRUE, {"c": 10.0}, {"c": 2.0}, classifier=lambda: True, missing_run=0)
    assert r.state == apm.ALERT
    for run_ in (1, 2):
        r = ap.step(rule.STALE, {"c": NAN}, {"c": 2.0}, classifier=lambda: None, missing_run=run_)
        assert r.state == apm.ALERT                               # 3번째 결측 tick 전에는 유지
    r = ap.step(rule.STALE, {"c": NAN}, {"c": 2.0}, classifier=lambda: None, missing_run=3)
    assert r.state == apm.NOMINAL and apm.ALERT_CLEARED in r.events and (r.n_rule, r.n_classifier, r.n_release) == (0, 0, 0)
    assert ap.stored_thr == {}


def test_expire_validation():
    with pytest.raises(ValueError):
        APConfig("gated", 1, 1, expire_missing=0)


def _clf(freeze_max):
    return clm.ClassifierWrapper(model=lambda w: 0.5, channels=["c"], tau=0.5, window_len=2, space="log10", floors={"c": 0.001},
                                 freeze="gate_open", freeze_max=freeze_max)


def _tick(m):
    return SimpleNamespace(channels={"c": SimpleNamespace(m=m, s=0.1, value=1.0)})


def test_freeze_max_releases_and_stays_released_until_alert_ends():
    c = _clf(3)
    c.observe(_tick(0.0), SimpleNamespace(state="PRE_ALERT"))         # 게이트 열림: 배경 0.0 기억
    c.observe(_tick(0.1), SimpleNamespace(state="ALERT"))             # 진입 tick: 고정(age 0)
    assert c._frozen == {"c": (0.0, 0.1)}
    for k in (1, 2):
        c.observe(_tick(0.2 * k), SimpleNamespace(state="ALERT"))
        assert c._frozen is not None
    c.observe(_tick(0.9), SimpleNamespace(state="ALERT"))             # age 3 = freeze_max → 매일 배경
    assert c._frozen is None and c._frz_done
    c.observe(_tick(1.0), SimpleNamespace(state="ALERT"))
    assert c._frozen is None                                          # 같은 경보에서 다시 고정하지 않음
    c.observe(_tick(1.0), SimpleNamespace(state="NOMINAL"))
    assert not c._frz_done
    c.observe(_tick(2.0), SimpleNamespace(state="PRE_ALERT"))
    c.observe(_tick(2.1), SimpleNamespace(state="ALERT"))
    assert c._frozen == {"c": (2.0, 0.1)}                             # 새 경보는 다시 고정


def test_freeze_max_none_is_previous_behaviour():
    c = _clf(None)
    c.observe(_tick(0.0), SimpleNamespace(state="ALERT"))
    for _ in range(1000):
        c.observe(_tick(5.0), SimpleNamespace(state="ALERT"))
    assert c._frozen == {"c": (0.0, 0.1)}


def test_freeze_max_requires_freeze():
    with pytest.raises(ValueError):
        clm.ClassifierWrapper(model=lambda w: 0.5, channels=["c"], tau=0.5, freeze=None, freeze_max=3)


def _tables(ap_extra, mode="gated"):
    def d(v, u):
        return {"value": v, "unit": u, "status": "decided", "note": "시험"}
    w = {"table": "watchpoint", "sample_interval_s": d(2, "s"),
         "watchpoints": {"c": {"bg_window_days": d(1, "day"), "k": d(0.0, "dimensionless"), "quantum": d(0.5, "#/s"),
                               "floor": d(0.5 * 2 / 900, "#/s"), "background_space": d("log10", None), "bg_carry_days": d(1, "day")}}}
    a = {"table": "actionpoint", "bin_minutes": d(15, "min"), "watchpoints": d(["c"], None), "combine": d("OR", None),
         "gate_n": d(5, "tick"), "alert_m": d(6, "tick"), "tau": d(0.97, "dimensionless"), "alert_by": d("classifier", None),
         "gate_close": d("classifier", None), "release_m": d(2, "tick"), "tau_start": d(0.97, "dimensionless"), "tau_end": d(0.6, "dimensionless"),
         **{k: d(v, u) for k, (v, u) in ap_extra.items()}}
    return tbm.from_tables(w, a, mode)


def test_tables_parse_gap_rule():
    tb = _tables({"ai_background_freeze": ("gate_open", None), "alert_expire_missing": (96, "tick"), "ai_background_freeze_max": (288, "tick")})
    assert tb.ap.expire_missing == 96 and tb.ai_freeze_max == 288 and tb.channels["c"].bg_carry_days == 1
    clf = clm.from_tables(lambda w: 0.5, tb, {"window_len": 40})
    assert clf.freeze_max == 288
    tb0 = _tables({})
    assert tb0.ap.expire_missing is None and tb0.ai_freeze_max is None
    with pytest.raises(ValueError):                                   # 고정 없이 상한만
        _tables({"ai_background_freeze_max": (288, "tick")})
