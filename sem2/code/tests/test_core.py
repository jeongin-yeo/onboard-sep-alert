"""Tests of the decision core (background, gap rule, release, STALE freeze, causality, ALERT definition, parameter tables).
판정 코어 테스트: 배경(과거 bin 만, 3/4 기준, 결측 제외), 결측 순차 규칙(채움 없음),
해제(저장 임계, 진입과 같은 연속 횟수), STALE 동결, 인과성, ALERT 정의, 파라미터 표."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import math

import numpy as np
import pytest

from onboard_detector import actionpoint as apm, background as bgm, gap as gapm, resample as rs, rule
from onboard_detector.actionpoint import APConfig, Actionpoint
from onboard_detector.step import ChannelParams, Detector

DAY = bgm.DAY_MS
BIN = 15 * 60 * 1000
NOMINAL = rs.nominal_samples(BIN, 2_000)        # 450
T0 = 1_546_300_800_000                          # 2019-01-01T00:00Z


def run_ticks(det, values, t0=T0 + BIN, clf=None):
    return [det.step_tick(t0 + i * BIN, {"c": v}) for i, v in enumerate(values)]


# ── 배경 ─────────────────────────────────────────────────────
def test_robust_scale_eq1():
    m, s = bgm.background_stats([1, 2, 3, 4, 100] * 3, 1)
    assert m == 3 and math.isclose(s, 1.4826 * 1.0)


def test_background_min_bins_three_quarters():
    assert bgm.min_valid_bins(7, BIN) == 504 and bgm.min_valid_bins(30, BIN) == 2160
    assert bgm.min_valid_bins(1, BIN) == 72


@pytest.mark.parametrize("n_obs,has_bg", [(72, True), (71, False)])
def test_background_three_quarter_boundary(n_obs, has_bg):
    bg = bgm.Background(1, BIN)                  # W1: 96 bin 중 72 필요
    for i in range(1, 97):
        t = T0 + i * BIN
        bg.update_if_due(t)
        bg.push(t, 1.0 if i <= n_obs else float("nan"))   # 결측 bin 은 넣지 않음
    bg.update_if_due(T0 + DAY + BIN)              # 다음날 00:00 이후 첫 tick 에서 이미 갱신됨
    assert bg.updated_at_ms == T0 + DAY
    assert np.isfinite(bg.m) == has_bg


def test_background_uses_past_bins_only():
    bg = bgm.Background(1, BIN)
    for i in range(1, 97):                       # 00:15 ~ 다음날 00:00
        t = T0 + i * BIN
        bg.update_if_due(t)
        bg.push(t, 1.0 if t < T0 + DAY else 1000.0)
    assert bg.updated_at_ms == T0 + DAY and bg.m == 1.0   # 00:00 에 끝나는 bin(1000)은 창에 없음


def test_background_lost_then_recovers():
    bg = bgm.Background(1, BIN)
    got = {}
    vals = np.ones(96 * 5)
    vals[96 * 2: 96 * 2 + 40] = np.nan           # 셋째 날 10시간 결측 -> 넷째 날 00:00 배경 없음
    for i, v in enumerate(vals, 1):
        t = T0 + i * BIN
        if bg.update_if_due(t):
            got[(t - T0) // DAY] = np.isfinite(bg.m)
        bg.push(t, v)
    assert got[1] and got[2] and not got[3] and got[4]


def test_stream_background_equals_daily_background():
    rng = np.random.default_rng(1)
    n = 96 * 12
    t = T0 + BIN * np.arange(1, n + 1)
    v = rng.gamma(0.7, 2.0, n)
    v[rng.random(n) < 0.05] = np.nan
    v[96 * 5: 96 * 6] = np.nan
    bg = bgm.Background(3, BIN)
    got = {}
    for tt, vv in zip(t, v):
        if bg.update_if_due(int(tt)):
            got[bg.updated_at_ms] = (bg.m, bg.s)
        bg.push(int(tt), vv)
    d = bgm.daily_background(t, v, 3, BIN)
    for day, m, s in zip(d["day_ms"], d["m"], d["s"]):
        gm, gs = got[int(day)]
        assert (np.isnan(m) and np.isnan(gm)) or (m == gm and s == gs)


# ── 결측 순차 규칙(채움 없음) ─────────────────────────────────
def test_gap_counter_no_fill_reset_on_third():
    g = gapm.GapCounter()
    r = [g.step(v) for v in [5.0, np.nan, np.nan, np.nan, np.nan, 7.0]]
    assert [x.observed for x in r] == [True, False, False, False, False, True]
    assert [x.reset for x in r] == [False, False, False, True, False, False]


def test_detector_missing_tick_is_stale_and_freezes():
    det = Detector({"c": ChannelParams(1, 3.0, 0.001)}, APConfig("always_on_rule", gate_n=3, alert_m=9), BIN, NOMINAL)
    base = list(np.linspace(1.0, 2.0, 96))                    # 첫날: 배경 쌓기(s > 0, 임계 약 2.6)
    ticks = run_ticks(det, base + [100.0, 100.0, float("nan"), 100.0])
    a, b, c, d = ticks[-4:]
    assert c.channels["c"].watch == rule.STALE and not c.channels["c"].observed and not c.inferable
    assert (a.ap.n_rule, b.ap.n_rule, c.ap.n_rule, d.ap.n_rule) == (1, 2, 2, 3)   # 결측 tick 동결
    assert d.ap.state == apm.ALERT


def test_detector_third_missing_resets_counters_keeps_alert():
    det = Detector({"c": ChannelParams(1, 3.0, 0.001)}, APConfig("always_on_rule", gate_n=2, alert_m=9), BIN, NOMINAL)
    ticks = run_ticks(det, list(np.linspace(1.0, 2.0, 96)) + [100.0, 100.0] + [float("nan")] * 3 + [100.0])
    assert ticks[97].ap.state == apm.ALERT
    third = ticks[100]
    assert third.gap_reset and third.ap.n_rule == 0 and third.ap.state == apm.ALERT
    assert ticks[101].ap.n_rule == 1


def test_detector_classifier_not_called_on_missing_tick():
    calls = []
    det = Detector({"c": ChannelParams(1, 3.0, 0.001)}, APConfig("gated", gate_n=1, alert_m=9), BIN, NOMINAL,
                   classifier=lambda tick: calls.append(tick.t_end_ms) or False)
    ticks = run_ticks(det, list(np.linspace(1.0, 2.0, 96)) + [100.0, float("nan"), 100.0])
    assert ticks[-2].ap.state == apm.PRE_ALERT and not ticks[-2].ap.classifier_ran
    assert calls == [ticks[-3].t_end_ms, ticks[-1].t_end_ms]


def test_gap_reset_in_actionpoint():
    ap = Actionpoint(APConfig("gated", gate_n=3, alert_m=2))
    for _ in range(3):
        ap.step(rule.TRUE, {}, {}, classifier=lambda: False)
    assert ap.state == apm.PRE_ALERT
    r = ap.step(rule.STALE, {}, {}, gap_reset=True)
    assert r.n_rule == 0 and r.state == apm.NOMINAL


# ── STALE ────────────────────────────────────────────────────
def test_stale_is_not_negative_for_rule_or_classifier():
    ap = Actionpoint(APConfig("always_on_rule", gate_n=3, alert_m=3))
    for w in [rule.TRUE, rule.TRUE, rule.STALE, rule.TRUE]:
        r = ap.step(w, {}, {})
    assert r.n_rule == 3 and r.state == apm.ALERT
    ap2 = Actionpoint(APConfig("always_on_classifier", gate_n=1, alert_m=2))
    for p in [True, True]:
        ap2.step(None, {}, {}, classifier=lambda p=p: p)
    assert ap2.state == apm.ALERT
    for p in [False, None, None, False]:                       # None(분류기 못 돎)은 세지 않음
        r = ap2.step(None, {}, {}, classifier=lambda p=p: p)
    assert r.state == apm.NOMINAL and apm.ALERT_CLEARED in r.events


# ── 해제: 저장 임계, 진입과 같은 연속 횟수 ───────────────────
def test_rule_release_uses_stored_threshold_and_gate_n():
    ap = Actionpoint(APConfig("always_on_rule", gate_n=3, alert_m=99))
    for _ in range(3):
        r = ap.step(rule.TRUE, {"c": 10.0}, {"c": 5.0})
    assert r.state == apm.ALERT and ap.stored_thr == {"c": 5.0}
    # 임계가 20 으로 올라도 해제는 저장 임계 5 기준, gate_n(3) 연속
    seq = [(6.0, 20.0), (4.0, 20.0), (4.0, 20.0), (6.0, 20.0), (4.0, 20.0), (4.0, 20.0), (4.0, 20.0)]
    states = [ap.step(rule.FALSE, {"c": v}, {"c": th}).state for v, th in seq]
    assert states == [apm.ALERT] * 6 + [apm.NOMINAL]


def test_rule_release_multichannel_same_combine():
    ap = Actionpoint(APConfig("always_on_rule", gate_n=1, alert_m=9, combine="OR"))
    ap.step(rule.TRUE, {"a": 9.0, "b": 0.0}, {"a": 5.0, "b": 5.0})
    r = ap.step(rule.FALSE, {"a": 6.0, "b": 0.0}, {"a": 5.0, "b": 5.0})   # OR: 한 채널이 위면 해제 아님
    assert r.state == apm.ALERT
    r = ap.step(rule.FALSE, {"a": 1.0, "b": 0.0}, {"a": 5.0, "b": 5.0})
    assert r.state == apm.NOMINAL


def test_or_release_channels_are_entry_contributors_nan_channel():
    """OR 진입 때 배경이 없던 채널(임계 nan)은 해제 판정에서 빠진다(빼지 않으면 STALE 이 남아 해제되지 않는다)."""
    ap = Actionpoint(APConfig("always_on_rule", gate_n=2, alert_m=9, combine="OR"))
    for _ in range(2):
        r = ap.step(rule.TRUE, {"a": 9.0, "b": 3.0}, {"a": 5.0, "b": float("nan")})
    assert r.state == apm.ALERT and ap.stored_thr == {"a": 5.0}
    states = [ap.step(rule.STALE, {"a": 1.0, "b": 3.0}, {"a": 5.0, "b": float("nan")}).state for _ in range(2)]
    assert states == [apm.ALERT, apm.NOMINAL]


def test_or_release_ignores_channel_below_threshold_at_entry():
    """진입 tick 에 임계 아래였던 채널은 뒤에 올라가도 해제를 막지 않는다(진입 tick 기준)."""
    ap = Actionpoint(APConfig("always_on_rule", gate_n=1, alert_m=9, combine="OR"))
    ap.step(rule.TRUE, {"a": 9.0, "b": 1.0}, {"a": 5.0, "b": 2.0})
    assert ap.stored_thr == {"a": 5.0}
    r = ap.step(rule.TRUE, {"a": 1.0, "b": 8.0}, {"a": 5.0, "b": 2.0})
    assert r.state == apm.NOMINAL and apm.ALERT_CLEARED in r.events


def test_and_release_stores_all_channels():
    ap = Actionpoint(APConfig("always_on_rule", gate_n=1, alert_m=9, combine="AND"))
    ap.step(rule.TRUE, {"a": 9.0, "b": 3.0}, {"a": 5.0, "b": 2.0})
    assert ap.stored_thr == {"a": 5.0, "b": 2.0}
    assert ap.step(rule.FALSE, {"a": 6.0, "b": 3.0}, {"a": 5.0, "b": 2.0}).state == apm.ALERT
    assert ap.step(rule.FALSE, {"a": 6.0, "b": 1.0}, {"a": 5.0, "b": 2.0}).state == apm.NOMINAL   # AND: 하나만 아래여도 FALSE


def test_detector_or_with_late_background_channel_releases():
    """W 가 다른 두 채널 OR: 긴 W 채널은 배경이 늦게 생겨 진입 때 임계 nan. 그래도 해제된다(코어 경로 전체)."""
    det = Detector({"a": ChannelParams(1, 3.0, 0.0), "b": ChannelParams(3, 3.0, 0.0)},
                   APConfig("always_on_rule", 2, 9, "OR"), BIN, 450)
    x = [1.0, 2.0, 3.0] * 32 + [1.0] * 10 + [50.0] * 4 + [1.0] * 10
    ticks = [det.step_tick(T0 + (i + 1) * BIN, {"a": v, "b": v}) for i, v in enumerate(x)]
    states = [t.ap.state for t in ticks]
    assert "ALERT" in states and states[-1] == "NOMINAL"


def test_detector_watchpoints_combine_only_gate_channels():
    """watchpoints 가 있으면 규칙 판정은 그 채널만 결합하고, 나머지 채널은 배경·값만 tick 에 남는다(게이트 C1)."""
    x = [1.0, 2.0, 3.0] * 32 + [1.0] * 5 + [1.0] * 5
    y = [1.0, 2.0, 3.0] * 32 + [50.0] * 5 + [1.0] * 5            # 입력 채널만 오름
    p = {"g": ChannelParams(1, 3.0, 0.0), "i": ChannelParams(1, 3.0, 0.0)}
    det = Detector(p, APConfig("always_on_rule", 2, 9, "OR"), BIN, 450, watchpoints=["g"])
    both = Detector(p, APConfig("always_on_rule", 2, 9, "OR"), BIN, 450)
    tw = [det.step_tick(T0 + (i + 1) * BIN, {"g": a, "i": b}) for i, (a, b) in enumerate(zip(x, y))]
    tb = [both.step_tick(T0 + (i + 1) * BIN, {"g": a, "i": b}) for i, (a, b) in enumerate(zip(x, y))]
    assert all(t.ap.state == "NOMINAL" for t in tw) and set(tw[-1].channels) == {"g", "i"}
    assert any(t.ap.state == "ALERT" for t in tb)
    with pytest.raises(ValueError):
        Detector(p, APConfig("gated", 2, 2), BIN, 450, watchpoints=["z"])


def test_rerun_ap_equals_step_tick_with_stored_classifier():
    """step.rerun_ap 는 step_tick 과 같은 actionpoint 호출이다(gated 선택에 쓰는 경로)."""
    from onboard_detector import classifier as clm
    from onboard_detector.step import rerun_ap
    rng = np.random.default_rng(0)
    x = list(1.0 + rng.random(96)) + list(1.0 + rng.random(200))
    x[120:126] = [30.0] * 6
    x[170] = float("nan")
    probs = {T0 + (i + 1) * BIN: float(v) for i, v in enumerate(rng.random(len(x)))}
    p = {"c": ChannelParams(1, 3.0, 0.0)}
    for mode, n, m in (("gated", 2, 2), ("always_on_rule", 3, 9)):
        det = Detector(p, APConfig(mode, n, m), BIN, 450, classifier=clm.StoredClassifier(probs, 0.4))
        ticks = run_ticks(det, x)
        again = rerun_ap(ticks, APConfig(mode, n, m), clm.StoredClassifier(probs, 0.4), ["c"])
        assert [r.state for r in again] == [t.ap.state for t in ticks]
        assert [r.events for r in again] == [t.ap.events for t in ticks]
    with pytest.raises(ValueError):
        rerun_ap(ticks, APConfig("gated", 2, 2), clm.ClassifierWrapper(lambda w: 0.0, ["c"], 0.5), ["c"])


def test_classifier_release_uses_alert_m():
    ap = Actionpoint(APConfig("always_on_classifier", gate_n=1, alert_m=2))
    for _ in range(2):
        ap.step(None, {}, {}, classifier=lambda: True)
    states = [ap.step(None, {}, {}, classifier=lambda: False).state for _ in range(2)]
    assert states == [apm.ALERT, apm.NOMINAL]


@pytest.mark.parametrize("mode,expect", [("always_on_rule", 3), ("always_on_classifier", 4), ("gated", 4)])
def test_entry_count_per_mode(mode, expect):
    assert APConfig(mode, gate_n=3, alert_m=4).entry_count == expect


# ── ALERT 정의 ───────────────────────────────────────────────
@pytest.mark.parametrize("mode,inputs,expect_alert_tick", [
    ("always_on_rule", [rule.TRUE] * 3, 2),               # 규칙 N=2 연속 -> ALERT
    ("always_on_classifier", [None] * 4, 3),              # 분류기 M=3 연속 -> ALERT
    ("gated", [rule.TRUE] * 6, 4),                        # N=2 -> PRE_ALERT, 게이트 안 M=3 -> ALERT
])
def test_alert_by_classifier_per_mode(mode, inputs, expect_alert_tick):
    ap = Actionpoint(APConfig(mode, gate_n=2, alert_m=3))
    first = None
    for i, w in enumerate(inputs, 1):
        r = ap.step(w, {}, {}, classifier=lambda: True)
        if r.state == apm.ALERT and first is None:
            first = i
    assert first == expect_alert_tick


@pytest.mark.parametrize("alert_by,expect_tick", [("rule", 4), ("classifier", 3)])
def test_gated_alert_definitions(alert_by, expect_tick):
    ap = Actionpoint(APConfig("gated", gate_n=2, alert_m=4 if alert_by == "rule" else 2, alert_by=alert_by))
    calls = []
    first_alert = None
    for i in range(1, 7):
        r = ap.step(rule.TRUE, {"c": 9.0}, {"c": 1.0}, classifier=lambda: calls.append(1) or True)
        if r.state == apm.ALERT and first_alert is None:
            first_alert = i
    assert first_alert == expect_tick
    assert len(calls) == 5                                  # tick 2부터 게이트 열림


def test_gated_classifier_run_breaks_when_gate_closes():
    ap = Actionpoint(APConfig("gated", gate_n=1, alert_m=2))
    ap.step(rule.TRUE, {}, {}, classifier=lambda: True)
    r = ap.step(rule.FALSE, {}, {}, classifier=lambda: True)
    assert not r.classifier_ran and r.n_classifier == 0
    assert ap.step(rule.TRUE, {}, {}, classifier=lambda: True).state == apm.PRE_ALERT


def test_decided_defaults():
    assert apm.ALERT_BY == "classifier"
    assert rule.watch(1.0, 1.0) == rule.TRUE                # 비교 연산자 >=
    assert set(APConfig.__dataclass_fields__) == {"mode", "gate_n", "alert_m", "combine", "alert_by", "gate_close",
                                                 "release_n", "release_m", "tau_start", "tau_end",
                                                 "persistence", "entry_window", "entry_fraction", "release_window",
                                                 "release_fraction", "observed_fraction",       # fraction-of-window
                                                 "expire_missing"}                              # 결측 만료
    assert APConfig("gated", 1, 1).persistence == "consecutive"                                # 기본값 = 기존 동작
    assert APConfig("gated", 1, 1).expire_missing is None                                      # 기본값 = 만료 없음
    cfg = APConfig("gated", 2, 3)
    assert cfg.release_count == 3 and cfg.tau_start is None
    assert APConfig("gated", 1, 1).gate_close == "rule"                # 기본값 = 기존 동작


# ── 인과성 ───────────────────────────────────────────────────
def test_causality_future_does_not_change_past():
    rng = np.random.default_rng(3)
    vals = rng.gamma(0.8, 2.0, 96 * 6)
    vals[300:320] *= 50
    cut = 400
    mk = lambda: Detector({"c": ChannelParams(2, 3.0, 0.1)}, APConfig("always_on_rule", 2, 3), BIN, NOMINAL)
    a = run_ticks(mk(), vals)
    b_vals = vals.copy()
    b_vals[cut:] = rng.gamma(5.0, 20.0, len(vals) - cut)
    b = run_ticks(mk(), b_vals)
    for x, y in zip(a[:cut], b[:cut]):
        tx, ty = x.channels["c"].threshold, y.channels["c"].threshold
        assert x.ap.state == y.ap.state and (tx == ty or (math.isnan(tx) and math.isnan(ty)))


def test_detector_sample_path_equals_tick_path():
    """원래 표본 경로(push_sample)와 bin 값 경로(step_tick)가 같은 판정을 낸다."""
    rng = np.random.default_rng(5)
    t = T0 + 1_000 + 2_000 * np.arange(0, 3 * 43_200, dtype=np.int64)        # 3일
    v = rng.gamma(0.6, 2.0, len(t))
    f = np.where(np.arange(len(t)) % 16 == 12, 0, -1)
    mk = lambda: Detector({"c": ChannelParams(1, 2.0, 0.1)}, APConfig("always_on_rule", 2, 3), BIN, NOMINAL)
    d1 = mk()
    ticks1 = [x for a, b, c in zip(t, v, f) for x in d1.push_sample(int(a), {"c": float(b)}, int(c))] + d1.flush()
    bins = rs.resample_batch(t, v, f, BIN, NOMINAL)
    d2 = mk()
    ticks2 = [d2.step_tick(int(te), {"c": m}) for te, m in zip(bins["t_end_ms"], bins["mean"])]
    assert [x.t_end_ms for x in ticks1] == [x.t_end_ms for x in ticks2]
    assert [x.ap.state for x in ticks1] == [x.ap.state for x in ticks2]


# ── 파라미터 표 ──────────────────────────────────────────────
def test_tables_load_and_floor_check():
    import copy
    poes_io = pytest.importorskip("poes_io")
    from onboard_detector import tables
    t = poes_io.load_tables()
    r = tables.from_tables(t["watchpoint"], t["actionpoint"], "gated")
    assert r.bin_ms == BIN and r.nominal == 450 and r.ap.alert_by == "classifier"
    assert set(t["actionpoint"]) == {"table", "bin_minutes", "watchpoints", "classifier_inputs", "combine", "gate_n", "alert_m",
                                     "tau", "alert_by", "gate_close"}
    assert r.watchpoints == ["omni_p6"] and r.classifier_inputs == ["omni_p6"]
    assert abs(r.channels["omni_p6"].floor - 0.5 / 450) < 1e-15
    assert "actionpoint.gate_n" in r.undecided and "actionpoint.alert_by" not in r.undecided
    a2 = copy.deepcopy(t["actionpoint"]); a2["bin_minutes"]["value"] = 10
    with pytest.raises(ValueError, match="1계수 해상도"):
        tables.from_tables(t["watchpoint"], a2, "gated")
    w2 = copy.deepcopy(t["watchpoint"]); w2["watchpoints"]["omni_p6"]["floor"]["unit"] = "counts"
    with pytest.raises(ValueError, match="단위"):
        tables.from_tables(w2, t["actionpoint"], "gated")


def test_tables_channel_sample_interval():
    import copy
    poes_io = pytest.importorskip("poes_io")
    from onboard_detector import tables
    t = poes_io.load_tables()
    w = copy.deepcopy(t["watchpoint"])
    e = w["watchpoints"]["omni_p6"]
    e["sample_interval_s"] = {"value": 4, "unit": "s", "status": "decided", "note": "시험"}
    with pytest.raises(ValueError, match="1계수 해상도"):        # floor 는 채널 누적 간격으로 다시 계산해야 함
        tables.from_tables(w, t["actionpoint"], "always_on_rule")
    e["floor"]["value"] = e["quantum"]["value"] * 4 / 900
    r = tables.from_tables(w, t["actionpoint"], "always_on_rule")
    assert r.channels["omni_p6"].sample_ratio == 2 and poes_io.sample_ratio("omni_p6", {**t, "watchpoint": w}) == 2
    e["sample_interval_s"]["value"] = 3
    with pytest.raises(ValueError, match="정수배"):
        tables.from_tables(w, t["actionpoint"], "always_on_rule")


def test_sample_ratio_matches_core_and_decision():
    poes_io = pytest.importorskip("poes_io")
    from onboard_detector import tables
    t = poes_io.load_tables()
    r = tables.from_tables(t["watchpoint"], t["actionpoint"], "always_on_rule")
    for ch, p in r.channels.items():
        assert p.sample_ratio == poes_io.sample_ratio(ch, t), ch
    assert {c: poes_io.sample_ratio(c, t) for c in ("omni_p6", "omni_p7", "omni_p8", "omni_p9", "pro_tel0_p5")} == \
        {"omni_p6": 1, "omni_p7": 1, "omni_p8": 2, "omni_p9": 2, "pro_tel0_p5": 1}


# ── 최소 ALERT 유지 시간 X 는 쓰지 않는다 ─────
def test_min_hold_removed():
    """X 와 그 표 키는 없다. 표에 alert_min_hold_h 가 남아 있으면 멈춘다."""
    import copy
    poes_io = pytest.importorskip("poes_io")
    from onboard_detector import tables
    t = poes_io.load_tables()
    assert "alert_min_hold_h" not in t["actionpoint"] and not hasattr(Actionpoint(APConfig("gated", 1, 1)), "entry_ms")
    a = copy.deepcopy(t["actionpoint"])
    a["alert_min_hold_h"] = {"value": 0, "unit": "h", "status": "decided", "note": ""}
    with pytest.raises(ValueError, match="폐기"):
        tables.from_tables(t["watchpoint"], a, "always_on_rule")


# ── 결측 카운터 초기화 범위 ─────────
C5_CH = ["omni_p6", "pro_tel0_p5", "pro_tel90_p5", "ele_tel0_e3", "ele_tel90_e3"]
COMBO = {"C1": C5_CH[:1], "C3": C5_CH[:3], "C5": C5_CH}


def _scope_run(cfg, inputs, missing=(), watchpoints=("omni_p6",), tau=0.3):
    """5채널 자료, 게이트 omni_p6, AI 입력 inputs. missing 채널은 tick 100~104 결측(3 tick 이상 연속)."""
    from onboard_detector import classifier as clm
    rng = np.random.default_rng(7)
    n = 220
    x = {c: list(1.0 + rng.random(n)) for c in C5_CH}
    x["omni_p6"][120:140] = [40.0] * 20
    for c in missing:
        x[c][100:105] = [np.nan] * 5
    probs = {T0 + (i + 1) * BIN: float(v) for i, v in enumerate(rng.random(n))}
    det = Detector({c: ChannelParams(1, 3.0, 0.0) for c in C5_CH}, cfg, BIN, 450,
                   classifier=clm.StoredClassifier(probs, tau) if cfg.mode != "always_on_rule" else None,
                   watchpoints=list(watchpoints), classifier_inputs=list(inputs))
    return [det.step_tick(T0 + (i + 1) * BIN, {c: x[c][i] for c in C5_CH}) for i in range(n)]


@pytest.mark.parametrize("combo", ["C1", "C3", "C5"])
def test_unused_channel_missing_does_not_change_state(combo):
    """게이트(omni_p6)와 AI 입력(combo) 어디에도 쓰지 않는 채널만 결측이면 gated 상태·카운터가 그대로다."""
    unused = [c for c in C5_CH if c not in COMBO[combo]]
    cfg = APConfig("gated", 2, 2)
    base = _scope_run(cfg, COMBO[combo])
    if unused:
        miss = _scope_run(cfg, COMBO[combo], missing=unused)
        assert [(t.ap.state, t.ap.n_rule, t.ap.n_classifier, t.ap.n_release) for t in base] == \
               [(t.ap.state, t.ap.n_rule, t.ap.n_classifier, t.ap.n_release) for t in miss]
        assert not any(t.gap_reset or t.gap_reset_classifier for t in miss)
    # AI 입력에만 쓰는 채널의 결측: 분류기 카운터만 초기화, 규칙 카운터는 그대로
    ai_only = [c for c in COMBO[combo] if c != "omni_p6"]
    if ai_only:
        m2 = _scope_run(cfg, COMBO[combo], missing=ai_only)
        assert [t.ap.n_rule for t in base] == [t.ap.n_rule for t in m2]
        assert any(t.gap_reset_classifier for t in m2) and not any(t.gap_reset for t in m2)


def test_rule_counter_uses_watchpoint_channels_only():
    """always_on_rule C3 OR: 결합하지 않는 ele 채널의 결측은 규칙 상태를 바꾸지 않는다."""
    cfg = APConfig("always_on_rule", 3, 9, "OR")
    base = _scope_run(cfg, COMBO["C3"], watchpoints=COMBO["C3"])
    miss = _scope_run(cfg, COMBO["C3"], missing=["ele_tel0_e3", "ele_tel90_e3"], watchpoints=COMBO["C3"])
    assert [(t.ap.state, t.ap.n_rule) for t in base] == [(t.ap.state, t.ap.n_rule) for t in miss]
    m3 = _scope_run(cfg, COMBO["C3"], missing=["pro_tel0_p5"], watchpoints=COMBO["C3"])
    assert any(t.gap_reset for t in m3)                                  # 결합 채널의 결측은 초기화
