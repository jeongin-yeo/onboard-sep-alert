"""Tests of loading new parameter tables by telecommand into a running detector (onboard_detector.table_load).
TC 에 의한 table load 테스트: k·W 감소는 즉시, W 증가 중에는 이전 W·k 로 판정이 이어지고
버퍼가 새 W 의 3/4 를 채우면 새 W·k 로 전환(시작·완료 기록), 켜진 ALERT 유지·카운터 0, actionpoint 값과 τ 는 즉시, 바꿀 수 없는 값은 거부."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import dataclasses

import numpy as np
import pytest

from onboard_detector import background as bgm
from onboard_detector import table_load as tlm
from onboard_detector.actionpoint import ALERT, NOMINAL, APConfig
from onboard_detector.classifier import ClassifierWrapper
from onboard_detector.step import ChannelParams, Detector
from onboard_detector.tables import Tables

BIN = 15 * 60 * 1000
DAY = 86_400_000
T0 = 1_640_995_200_000 - 10 * DAY          # 2021-12-22 00:00
CH = "omni_p6"
FLOOR = 0.0011111111111111111


def tables(w=1, k=3.0, gate_n=2, mode="always_on_rule", tau=0.5):
    return Tables({CH: ChannelParams(w, k, FLOOR)}, APConfig(mode, gate_n, 2), BIN, 450, tau, [], None, [CH], [CH])


def series(n, seed=0):
    rng = np.random.default_rng(seed)
    x = 1.0 + 0.1 * rng.standard_normal(n) + 0.3 * np.sin(np.arange(n) / 300)
    x[500:530] = 8.0
    x[700:720] = 8.0
    return x


def run(x, loads=(), t0=tables()):
    """loads: [(tick 번호, 새 Tables)] — 그 tick 을 처리하기 직전에 적용."""
    det = Detector(dict(t0.channels), t0.ap, BIN, 450)
    out, log, todo = [], [], dict(loads)
    for i, v in enumerate(x):
        t = T0 + (i + 1) * BIN
        if i in todo:
            log += tlm.load_detector(det, todo[i], t)
        out.append(det.step_tick(t, {CH: float(v)}))
    return det, out, log


def thr(ticks):
    return np.array([t.channels[CH].threshold for t in ticks])


def test_same_table_resets_counters_only():
    x = series(900)
    _, a, _ = run(x)
    _, b, log = run(x, [(600, tables())])
    np.testing.assert_array_equal(thr(a), thr(b))
    assert log[0]["changes"] == {} and log[1]["counters"] == "reset"


def test_k_change_applies_from_load_tick():
    x = series(900)
    _, a, _ = run(x)
    _, b, log = run(x, [(600, tables(k=7.0))])
    np.testing.assert_array_equal(thr(a)[:600], thr(b)[:600])
    c = b[600].channels[CH]
    assert c.threshold == pytest.approx(max(c.m + 7.0 * c.s, FLOOR))
    assert log[0]["changes"][CH]["applied"] == "즉시"


def test_w_decrease_applies_immediately():
    x = series(1200)
    _, _, log = run(x, [(800, tables(w=1))], t0=tables(w=3))
    _, fresh, _ = run(x, t0=tables(w=1))
    _, b, _ = run(x, [(800, tables(w=1))], t0=tables(w=3))
    np.testing.assert_array_equal(thr(b)[800:], thr(fresh)[800:])      # 오늘 배경부터 새 W 로 다시 계산
    assert log[0]["changes"][CH]["applied"] == "즉시"


def test_w_increase_keeps_old_wk_until_buffer_fills_then_switches():
    x = series(1500)
    load = 605                                                          # 6.3일째(자정 아님)
    det, b, log = run(x, [(load, tables(w=3, k=5.0))])
    _, old, _ = run(x)
    _, new, _ = run(x, t0=tables(w=3, k=5.0))
    ev = det.table_events
    assert len(ev) == 1 and ev[0]["event"] == "W 전환 완료" and ev[0]["after"]["bg_window_days"] == 3
    sw = (ev[0]["t_ms"] - T0) // BIN - 1                               # 전환 tick 번호
    d_load = (T0 + (load + 1) * BIN) // DAY * DAY                       # 적용 직전 00:00(버퍼는 W1 만큼)
    need = bgm.min_valid_bins(3, BIN)                                   # 새 W 의 3/4 = 216 bin
    first_ok = next(d for d in range(d_load + DAY, d_load + 10 * DAY, DAY) if (d - (d_load - DAY)) // BIN >= need)
    assert ev[0]["t_ms"] == first_ok                                    # 버퍼가 새 W 의 3/4 를 채운 첫 00:00
    np.testing.assert_array_equal(thr(b)[:sw], thr(old)[:sw])           # 전환 전: 이전 W·k 로 판정(경보 멈추지 않음)
    assert np.isfinite(thr(b)[load:sw]).all()
    np.testing.assert_array_equal(thr(b)[sw:], thr(new)[sw:])           # 전환 뒤: 새 W·k(처음부터 새 표인 실행과 같음)
    w = log[0]["changes"][CH]["w_transition"]
    assert w["event"] == "W 전환 시작" and (w["from_w"], w["to_w"]) == (1, 3)
    assert det._bg[CH].span_days() <= 3 + 1                             # 버퍼는 새 W 만큼만


def test_w_increase_then_restore_cancels_transition():
    x = series(1500)
    det, b, log = run(x, [(605, tables(w=3, k=5.0)), (650, tables())])
    _, a, _ = run(x)
    assert det.table_events == [] and log[2]["changes"][CH]["w_transition"] == "취소"
    np.testing.assert_array_equal(thr(a), thr(b))


def test_alert_kept_counters_reset_ap_values_immediate():
    x = series(900)
    _, a, _ = run(x)
    i = next(j for j, t in enumerate(a) if t.ap.state == ALERT) + 2
    _, b, log = run(x, [(i, tables(gate_n=3))])
    ap = log[1]["changes"]
    assert ap["before"]["state"] == ALERT and ap["after"]["state"] == ALERT and log[1]["alert"] == "kept"
    assert (ap["after"]["n_rule"], ap["after"]["n_release"], ap["after"]["cfg"]["gate_n"]) == (0, 0, 3)
    assert b[i].ap.state == ALERT
    j = next(k for k, t in enumerate(a) if t.ap.state != ALERT and k > i) - 1     # 같은 표면 끝났을 해제 tick
    assert any(t.ap.state == ALERT for t in b[i:j + 1])


def test_pre_alert_returns_to_nominal():
    t0 = tables(mode="gated")
    det = Detector(dict(t0.channels), t0.ap, BIN, 450, classifier=lambda tick: None, watchpoints=[CH])
    det._ap.state, det._ap.n_rule = "PRE_ALERT", 2
    log = tlm.load_detector(det, tables(mode="gated", gate_n=4), T0)
    assert det._ap.state == NOMINAL and det._ap.n_rule == 0 and det._ap.cfg.gate_n == 4 and log[1]["alert"] == "none"


def test_classifier_tau_change_keeps_buffer():
    clf = ClassifierWrapper(model=lambda w: 0.6, channels=[CH], tau=0.5, window_len=2)
    t0 = tables(mode="gated")
    det = Detector(dict(t0.channels), t0.ap, BIN, 450, classifier=clf, watchpoints=[CH])
    for i in range(5):
        det.step_tick(T0 + (i + 1) * BIN, {CH: 1.0})
    n = clf.n_updates
    log = tlm.load_detector(det, dataclasses.replace(t0, tau=0.7), T0 + 6 * BIN)
    assert clf.tau == 0.7 and clf.n_updates == n and len(clf._buf) == 2
    assert log[-1]["changes"]["tau"] == {"before": 0.5, "after": 0.7} and log[-1]["input_buffer"] == "kept"


@pytest.mark.parametrize("bad", [
    lambda t: dataclasses.replace(t, channels={**t.channels, "pro_tel0_p5": ChannelParams(1, 3.0, 0.0022)}),
    lambda t: dataclasses.replace(t, bin_ms=10 * 60 * 1000),
    lambda t: dataclasses.replace(t, ap=APConfig("gated", 2, 2)),
    lambda t: dataclasses.replace(t, channels={CH: ChannelParams(1, 3.0, FLOOR, 2)}),
])
def test_unloadable_changes_are_refused(bad):
    t0 = tables()
    det = Detector(dict(t0.channels), t0.ap, BIN, 450)
    with pytest.raises(ValueError):
        tlm.load_detector(det, bad(t0), T0)
