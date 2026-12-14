"""Tests of the log10 background, log z-score and gate-time background freeze used by the final operating point.
log 배경·log z·게이트 시점 배경 고정 선택지(최종 운용점 탑재용).
log 배경 스트리밍 = 평가 배열(bg_methods madlog: 날 = (끝 시각 − 1 ms) 의 날짜, 지난 W일 3/4 이상, median·1.4826·MAD),
임계 = max(10^(m + k s), floor), 선형 배경(기본)은 space 를 주지 않을 때와 같다, 고정은 ALERT 다음 tick 부터 해제 tick 까지 게이트 열린 tick 의 배경."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import math

import numpy as np

from onboard_detector import rule
from onboard_detector.actionpoint import ALERT, APConfig
from onboard_detector.background import Background
from onboard_detector.classifier import ClassifierWrapper, zscore_log
from onboard_detector.step import ChannelParams, Detector

DAY = 86_400_000
BIN = 900_000
FL = 0.0011111111111111111


def series(days=6, seed=0):
    rng = np.random.default_rng(seed)
    t = (np.arange(days * 96, dtype=np.int64) + 1) * BIN          # bin 끝 시각, 첫 bin 은 00:15
    x = rng.lognormal(0.0, 1.0, len(t))
    x[rng.random(len(t)) < 0.05] = np.nan
    x[200:230] = np.nan                                            # 긴 결측
    x[rng.random(len(t)) < 0.05] = 0.0                             # 0 계수(floor 로 올림)
    return t, x


def eval_madlog(t, x, W):
    """bg_methods.compute 의 madlog 경로와 같은 계산(기준 구현)."""
    y = np.log10(np.maximum(x, FL))
    day = (t - 1) // DAY
    m = np.full(len(t), np.nan); s = np.full(len(t), np.nan)
    for d in np.unique(day):
        cur = np.flatnonzero(day == d)
        lo, hi = np.searchsorted(day, d - W), np.searchsorted(day, d)
        win = np.arange(lo, hi)
        ok = win[np.isfinite(y[win])]
        if len(ok) < 0.75 * W * 96:
            continue
        med = np.median(y[ok])
        m[cur], s[cur] = med, 1.4826 * np.median(np.abs(y[ok] - med))
    return m, s


def test_log_background_equals_eval_arrays():
    t, x = series()
    for W in (1, 2):
        m_e, s_e = eval_madlog(t, x, W)
        bg = Background(W, BIN, "log10", FL)
        m_c, s_c = np.full(len(t), np.nan), np.full(len(t), np.nan)
        for i in range(len(t)):
            bg.update_if_due(int(t[i]))
            m_c[i], s_c[i] = bg.m, bg.s
            bg.push(int(t[i]), float(x[i]))
        assert np.allclose(m_c, m_e, equal_nan=True, rtol=0, atol=1e-12)
        assert np.allclose(s_c, s_e, equal_nan=True, rtol=0, atol=1e-12)


def test_linear_background_unchanged():
    t, x = series()
    a, b = Background(1, BIN), Background(1, BIN, "linear", FL)
    for i in range(len(t)):
        a.update_if_due(int(t[i])); b.update_if_due(int(t[i]))
        assert (a.m == b.m or (math.isnan(a.m) and math.isnan(b.m)))
        a.push(int(t[i]), float(x[i])); b.push(int(t[i]), float(x[i]))


def test_log_threshold():
    assert rule.threshold(0.0, 0.5, 2.0, FL, "log10") == 10.0
    assert rule.threshold(-9.0, 0.0, 1.0, FL, "log10") == FL
    assert rule.threshold(1.0, 0.5, 2.0, FL) == 2.0


def test_gate_freeze_uses_gate_open_background():
    """게이트가 열린 날의 배경이 ALERT 다음 tick 부터 해제 tick 까지 z 에 쓰이고, 해제 다음 tick 부터 매일 배경으로 돌아간다."""
    t, _ = series(days=4, seed=1)
    rng = np.random.default_rng(2)
    x = rng.lognormal(0.0, 0.3, len(t))
    ev = (t > int(1.8 * DAY)) & (t <= int(2.5 * DAY))              # 자정을 넘는 이벤트
    x[ev] *= 100.0
    def model(w):
        return 0.99 if w[0, -1] > 2.0 else 0.01

    ap = APConfig("gated", gate_n=2, alert_m=2, gate_close="classifier", release_m=3, tau_start=0.9, tau_end=0.1)
    clf = ClassifierWrapper(model, ["c"], 0.9, window_len=4, space="log10", floors={"c": FL}, freeze="gate_open")
    det = Detector({"c": ChannelParams(1.0, 1.0, FL, 1, "log10")}, ap, BIN, 450, classifier=clf)
    ticks = [det.step_tick(int(ti), {"c": float(xi)}) for ti, xi in zip(t, x)]
    st = [tk.ap.state for tk in ticks]
    a = next(i for i in range(len(st)) if st[i] == ALERT)
    g = next(i for i in range(a, -1, -1) if not ticks[i].ap.gate_open) + 1
    b = next(i for i in range(a, len(st)) if st[i] != ALERT)
    mg, sg = ticks[g].channels["c"].m, ticks[g].channels["c"].s
    zz = []
    for i, tk in enumerate(ticks):
        frozen = a < i <= b
        m, s = (mg, sg) if frozen else (tk.channels["c"].m, tk.channels["c"].s)
        zz.append(zscore_log(tk.channels["c"].value, m, s, FL))
    # 고정 구간에 날이 바뀌어 매일 배경과 다른 z 가 실제로 있어야 시험이 의미가 있다
    day_change = [i for i in range(a + 1, b + 1) if ticks[i].channels["c"].m != mg]
    assert day_change
    # 래퍼가 그 tick 에 받은 z 를 다시 만든다(고정 상태를 같은 규칙으로 재생)
    clf3 = ClassifierWrapper(lambda w: 0.0, ["c"], 0.9, window_len=1, space="log10", floors={"c": FL}, freeze="gate_open")
    got = []
    for tk in ticks:
        clf3.update(tk)
        got.append(clf3._buf[-1][0])
        clf3.observe(tk, tk.ap)
    assert np.allclose(got, zz, equal_nan=True)
