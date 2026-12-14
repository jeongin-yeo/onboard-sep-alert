"""Test that the gate-time background-freeze evaluation engine gives the same alert ticks as the onboard core closed loop.
게이트 시점 배경 고정 평가 엔진(freeze_engine_gate.EngineGate) = 탑재 코어 폐루프.
합성 자료: 자정을 넘는 이벤트와 짧은 간격으로 이어지는 경보(입력 window 안에 이전 고정 구간이 둘 이상 걸리는 경우).
여러 후보를 Provider 하나로 차례로 돌려도(격자와 같은 사용) 후보마다 새로 만든 것과 같고, 코어(Detector + ClassifierWrapper)와
경보 진입·해제 tick 이 같아야 한다."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import numpy as np

import freeze_engine_gate as E2
from onboard_detector.actionpoint import ALERT, APConfig
from onboard_detector.classifier import ClassifierWrapper
from onboard_detector.step import ChannelParams, Detector
from operating import Replay

DAY, BIN, FL = 86_400_000, 900_000, 0.0011111111111111111
L = 10


def madlog(t, x, W=1):
    y = np.log10(np.maximum(x, FL))
    day = (t - 1) // DAY
    m = np.full(len(t), np.nan); s = np.full(len(t), np.nan)
    for d in np.unique(day):
        cur = np.flatnonzero(day == d)
        lo, hi = np.searchsorted(day, d - W), np.searchsorted(day, d)
        ok = np.arange(lo, hi)[np.isfinite(y[lo:hi])]
        if len(ok) < 0.75 * W * 96:
            continue
        med = np.median(y[ok])
        m[cur], s[cur] = med, 1.4826 * np.median(np.abs(y[ok] - med))
    return m, s


def model_p(w):
    """window(…, L) → 확률. window 평균을 써서 이전 고정 구간의 z 가 결과를 바꾸게 한다."""
    w = np.asarray(w, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-3.0 * (0.7 * w[..., -1] + 0.3 * w.mean(axis=-1) - 0.8)))


def data(seed=0, days=8):
    rng = np.random.default_rng(seed)
    t = (np.arange(days * 96, dtype=np.int64) + 1) * BIN
    x = rng.lognormal(0.0, 0.35, len(t))
    for d0, d1, amp in ((1.7, 2.6, 30.0), (3.3, 3.45, 8.0), (3.55, 3.7, 9.0), (3.8, 3.95, 8.0), (5.6, 6.8, 15.0)):
        k = (t > d0 * DAY) & (t <= d1 * DAY)
        x[k] *= amp
    for i in rng.choice(len(t), 25, replace=False):          # 짧은 스파이크
        x[i] *= 20.0
    x[(t > 4 * DAY) & (t <= 5 * DAY)] *= 6.0               # 4일째만 높게 → 5일째 배경이 4일째 배경과 크게 다름
    j = 478                                                # 자정(tick 479 끝) 앞뒤로 3 tick 높음·1 tick 낮음 → 경보가 짧은 간격으로
    for r in range(14):                                    # 이어지고, 자정을 넘는 고정 구간이 다음 경보의 입력 window 에 걸린다
        x[j + 4 * r: j + 4 * r + 3] *= 40.0
    x[300:304] = np.nan                                     # 결측
    return t, x


def engine_run(rep, prov, c):
    a, b, _ = E2.EngineGate(rep, prov, c).run()
    return list(map(int, a)), list(map(int, np.minimum(b, rep.n)))


def core_run(t, x, c, k):
    ap = APConfig("gated", gate_n=c["ns"], alert_m=c["ms"], gate_close="classifier", release_m=c["me"],
                  tau_start=c["ts"], tau_end=c["te"])
    clf = ClassifierWrapper(lambda w: float(model_p(w[0])), ["c"], c["ts"], window_len=L, space="log10", floors={"c": FL},
                            freeze="gate_open")
    det = Detector({"c": ChannelParams(1.0, k, FL, 1, "log10")}, ap, BIN, 450, classifier=clf)
    starts, ends, prev = [], [], None
    for i in range(len(t)):
        tk = det.step_tick(int(t[i]), {"c": float(x[i])})
        if tk.ap.state == ALERT and prev != ALERT:
            starts.append(i)
        if "ALERT_CLEARED" in tk.ap.events:
            ends.append(i)
        prev = tk.ap.state
    if len(ends) < len(starts):
        ends.append(len(t))
    return starts, ends


def test_engine_equals_core_with_shared_provider():
    E2.set_window(L)
    try:
        t, x = data()
        m, s = madlog(t, x)
        y = np.log10(np.maximum(x, FL))
        z = np.clip((y - m) / np.maximum(s, 0.05), -10, 10)
        w = np.lib.stride_tricks.sliding_window_view(z, L)
        p = np.full(len(t), np.nan)
        good = np.isfinite(w).all(axis=1)
        p[np.flatnonzero(good) + L - 1] = model_p(w[good])
        infer = lambda ends, ww: model_p(ww)
        k = 0.5
        rep = Replay(t, x, np.maximum(10 ** (m + k * np.maximum(s, 0)), FL), p)
        shared = E2.ProviderLog(rep, m, s, infer, FL)
        cands = [dict(mode="gated", gc="latch", ns=ns, ne=ns, ms=ms, me=me, ts=ts, te=te)
                 for ns in (1, 2) for ms in (1, 2) for me in (1, 3) for ts, te in ((0.6, 0.4), (0.8, 0.3))]
        multi = 0
        for c in cands:
            rep.hi.clear(); rep.lo.clear()
            got_shared = engine_run(rep, shared, c)
            got_fresh = engine_run(rep, E2.ProviderLog(rep, m, s, infer, FL), c)
            got_core = core_run(t, x, c, k)
            assert got_shared == got_fresh, c
            assert got_fresh == got_core, (c, got_fresh, got_core)
            a, b = got_core
            multi += sum(1 for i in range(2, len(a)) if a[i] - b[i - 2] < L)   # window 에 이전 구간 둘이 걸리는 경보
        assert multi > 0                      # 시험이 겨냥한 경우(짧은 간격 연속 경보)를 실제로 지나간다
    finally:
        E2.set_window(14)
