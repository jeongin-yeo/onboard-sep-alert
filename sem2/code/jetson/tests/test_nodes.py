"""Tests of the Jetson node logic without ROS 2: node-path replay equals the single-Detector replay, table loads, SC rules, state save/restore.

Jetson 노드 로직 테스트(Jetson 없이): 녹화 입력(합성 L1a 표본)을 노드 로직으로 재생하면 한 프로세스 리플레이와
경보 목록·분류기 확률이 같다(토픽 사이 도착 순서를 섞어도), TC 에 의한 table load 가 같은 tick 부터 적용된다,
SC 는 현재 tick 판정만 쓴다, 상태 저장·복구 뒤 이어 돌린 결과가 끊김 없는 실행과 같다."""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import copy
import math

import numpy as np
import pytest

import _node_common as nc
import node_replay_check as nrc
from ap_fsm_node import ApCore
from onboard_detector import tables as tbm
from sc_offboard_node import STATE_HOLD, STATE_LANDING, STATE_TRACKING, ScFsmCore

T0 = 1_640_995_200_000                      # 2022-01-01
DAY = 86_400_000
CH = "omni_p6"


def table_dicts(mode="gated", w=1, k=3, gate_n=2, alert_m=2, tau=0.5):
    d = (_EW / "sem2/data/params/metop01")
    wd, ad, _ = nc.read_table_files(d / "watchpoint_table.yaml", d / "actionpoint_table_always_on_rule.yaml")
    wd["watchpoints"][CH]["bg_window_days"]["value"] = w
    wd["watchpoints"][CH]["k"]["value"] = k
    ad["gate_n"]["value"], ad["alert_m"]["value"], ad["tau"]["value"] = gate_n, alert_m, tau
    return wd, ad, mode


def tables(**kw):
    wd, ad, mode = table_dicts(**kw)
    return tbm.from_tables(wd, ad, mode)


def samples(days=4, seed=0):
    """2초 표본, 배경 ≈ 1 #/s(0.5 #/s 양자화), 이벤트 둘과 짧은 스파이크 하나, 한 시간 결측 하나."""
    rng = np.random.default_rng(seed)
    t = T0 + np.arange(days * 43_200, dtype=np.int64) * 2_000
    x = np.round(rng.poisson(2.0, len(t)) / 2.0 * 2) / 2
    for a, b, amp in ((1.6, 1.9, 12.0), (2.5, 2.55, 8.0), (3.2, 3.6, 10.0)):
        k = (t >= T0 + a * DAY) & (t < T0 + b * DAY)
        x[k] = amp + rng.poisson(1.0, k.sum())
    gap = (t >= T0 + 2.8 * DAY) & (t < T0 + 2.8 * DAY + 3_600_000)
    return [(int(ti), -1, {CH: float(xi)}) for ti, xi, g in zip(t, x, gap) if not g]


def model(w):
    return 1.0 / (1.0 + math.exp(-(float(w[0, -1]) - 3.0)))


@pytest.fixture(scope="module")
def data():
    return samples()


@pytest.mark.parametrize("mode", ["always_on_rule", "always_on_classifier", "gated"])
@pytest.mark.parametrize("shuffle,seed", [(False, 0), (True, 1), (True, 2)])
def test_nodes_equal_replay(data, mode, shuffle, seed):
    t = tables(mode=mode)
    ref, probs = nrc.replay_episodes(t, data, model)
    got, p = nrc.node_episodes(t, data, model, batch=97, shuffle=shuffle, seed=seed)
    assert ref == got and len(ref) >= 2
    pv = {v["t_end_ms"]: v["p"] for v in p.verdicts if v["p"] is not None}
    assert pv == {int(k): v for k, v in probs.items()}
    assert [d["t_end_ms"] for d in p.decisions] == sorted(d["t_end_ms"] for d in p.decisions)


@pytest.mark.parametrize("mode", ["always_on_rule", "gated"])
def test_tc_table_load_applies_from_same_tick(data, mode):
    t = tables(mode=mode)
    wd, ad, _ = table_dicts(mode=mode, w=3, k=5, gate_n=3, alert_m=3, tau=0.7)
    t_tc = T0 + int(2.2 * DAY) + 37_000
    ref, _ = nrc.replay_episodes(t, data, model, tc=(t_tc, tbm.from_tables(wd, ad, mode)))
    got, p = nrc.node_episodes(t, data, model, batch=97, shuffle=True, seed=3, tc=(t_tc, wd, ad, mode))
    assert ref == got
    base, _ = nrc.replay_episodes(t, data, model)
    assert base != ref                                           # TC 가 결과를 바꾸는 구간
    assert p.ap.ap.cfg.gate_n == 3 and len(p.ap.tc_log) == 1
    if p.ai is not None:
        assert p.ai.clf.tau == 0.7 and len(p.ai.tc_log) == 1


def test_ap_waits_for_same_tick_verdict(data):
    t = tables(mode="always_on_classifier")
    wp_msgs = []
    from wp_poes_node import WpCore
    wp = WpCore(t)
    for i in range(0, 60_000, 500):
        wp_msgs += wp.on_samples(data[i:i + 500])
    ap = ApCore(t)
    first = next(i for i, m in enumerate(wp_msgs) if m["inferable"])
    out = []
    for m in wp_msgs[:first + 3]:
        out += ap.on_wp(nc.loads(nc.dumps(m)))
    gates = [o for o in out if o["phase"] == nc.PHASE_GATE]
    assert len(gates) == 1 and gates[0]["t_end_ms"] == wp_msgs[first]["t_end_ms"] and len(ap.queue) == 3
    out = ap.on_verdict({"t_end_ms": wp_msgs[first]["t_end_ms"], "positive": False})
    assert out[0]["phase"] == nc.PHASE_DECISION and out[0]["t_end_ms"] == wp_msgs[first]["t_end_ms"]


def test_sc_uses_only_current_tick_decision():
    sc = ScFsmCore(passive=True)
    dec = lambda t, s: {"phase": nc.PHASE_DECISION, "t_end_ms": t, "ap_state": s}
    assert sc.on_decision({"phase": nc.PHASE_GATE, "t_end_ms": 1}, 0.0) == []
    assert "ALERT_TRIGGER" in sc.on_decision(dec(10, "ALERT"), 0.0) and sc.state == STATE_TRACKING
    assert sc.on_decision(dec(10, "NOMINAL"), 0.1) == ["STALE_DECISION_DROPPED"]       # 같은 tick 다시 옴
    assert sc.on_decision(dec(5, "NOMINAL"), 0.2) == ["STALE_DECISION_DROPPED"] and sc.state == STATE_TRACKING
    ev = [e for i in range(12) for e in sc.tick_control(0.3 + i * 0.1)]
    assert ev == ["OFFBOARD_MODE_CMD", "ARM_CMD"] and sc.commands_suppressed == ["OFFBOARD_MODE_CMD", "ARM_CMD"]
    assert "LAND_CMD" in sc.on_decision(dec(11, "NOMINAL"), 2.0) and sc.state == STATE_LANDING
    assert "LANDED_CONFIRMED" in sc.on_land_detected(True, 3.0) and sc.state == STATE_HOLD
    assert not hasattr(sc, "last_p_event")                                              # AI 판정을 따로 보관하지 않음


def test_state_save_restore_continues_identically(tmp_path, data):
    t = tables(mode="gated")
    ref, _ = nrc.replay_episodes(t, data, model)
    cut = len(data) // 2
    p = nrc.Pipeline(t, model)
    p.feed(data[:cut], 97)
    for name in ("wp", "ap", "ai"):
        nc.save_state(getattr(p, name), tmp_path / f"{name}.pkl")
    q = nrc.Pipeline(t, model)
    for name in ("wp", "ap", "ai"):
        setattr(q, name, nc.restore_state(tmp_path / f"{name}.pkl"))
    q.decisions = copy.deepcopy(p.decisions)
    q.feed(data[cut:], 97)
    q.end()
    assert q.episodes() == ref
    (tmp_path / "ap.pkl").write_bytes(b"broken")
    assert nc.restore_state(tmp_path / "ap.pkl") is None                                  # 해시가 다르면 콜드 스타트


def test_tick_message_roundtrip_keeps_nan():
    t = tables(mode="gated")
    from wp_poes_node import WpCore
    wp = WpCore(t)
    msgs = wp.on_samples(samples(days=1)[:5000])
    m = nc.loads(nc.dumps(msgs[0]))
    tick = nc.msg_to_tick(m)
    assert math.isnan(tick.channels[CH].m) and tick.t_end_ms == msgs[0]["t_end_ms"]
    assert nc.tick_to_msg(tick).keys() <= m.keys()


@pytest.mark.parametrize("shuffle,seed", [(False, 0), (True, 4)])
def test_nodes_equal_replay_latch_gate(data, shuffle, seed):
    """게이트 닫힘 방식 classifier(래치)도 노드와 리플레이의 경보 목록·확률이 같다."""
    wd, ad, mode = table_dicts(mode="gated")
    ad["gate_close"] = {"value": "classifier", "unit": None, "status": "decided", "note": "시험"}
    t = tbm.from_tables(wd, ad, mode)
    assert t.ap.gate_close == "classifier"
    ref, probs = nrc.replay_episodes(t, data, model)
    got, p = nrc.node_episodes(t, data, model, batch=97, shuffle=shuffle, seed=seed)
    assert ref == got and len(ref) >= 1
    assert {v["t_end_ms"]: v["p"] for v in p.verdicts if v["p"] is not None} == {int(k): v for k, v in probs.items()}


def log_model(w):
    return 1.0 / (1.0 + math.exp(-2.0 * (float(w[0, -1]) - 2.0)))


def samples_multiday(seed=0):
    """자정을 넘는 이벤트(1.7 ~ 2.4일): 게이트가 열린 날과 다음 날 배경이 달라 고정이 z 를 바꾼다."""
    rng = np.random.default_rng(seed)
    t = T0 + np.arange(4 * 43_200, dtype=np.int64) * 2_000
    x = np.round(rng.poisson(2.0, len(t)) / 2.0 * 2) / 2
    k = (t >= T0 + 1.7 * DAY) & (t < T0 + 2.4 * DAY)
    x[k] = 12.0 + rng.poisson(1.0, k.sum())
    return [(int(ti), -1, {CH: float(xi)}) for ti, xi in zip(t, x)]


@pytest.mark.parametrize("shuffle,seed", [(False, 0), (True, 5)])
def test_nodes_equal_replay_log_freeze(shuffle, seed):
    """최종 운용점 선택지: log 배경·log z, 입력 길이(meta), 게이트 시점 배경 고정, 진입·해제 분리(τ_start/τ_end,
    AP 노드가 AI 확률을 받음)도 노드와 리플레이가 같다."""
    wd, ad, mode = table_dicts(mode="gated", k=1)
    wd["watchpoints"][CH]["background_space"] = {"value": "log10", "unit": None, "status": "decided", "note": "시험"}
    ad["gate_close"] = {"value": "classifier", "unit": None, "status": "decided", "note": "시험"}
    ad["ai_background_freeze"] = {"value": "gate_open", "unit": None, "status": "decided", "note": "시험"}
    ad["tau_start"] = {"value": 0.6, "unit": "dimensionless", "status": "decided", "note": "시험(진입·해제 분리)"}
    ad["tau_end"] = {"value": 0.3, "unit": "dimensionless", "status": "decided", "note": "시험"}
    ad["release_m"] = {"value": 3, "unit": "tick", "status": "decided", "note": "시험"}
    t = tbm.from_tables(wd, ad, mode)
    assert t.channels[CH].space == "log10" and t.ai_freeze == "gate_open" and t.ap.tau_end == 0.3
    meta = {"window_len": 6}
    data = samples_multiday()
    ref, probs = nrc.replay_episodes(t, data, log_model, meta=meta)
    got, p = nrc.node_episodes(t, data, log_model, batch=97, shuffle=shuffle, seed=seed, meta=meta)
    assert ref == got and len(ref) >= 1
    assert {v["t_end_ms"]: v["p"] for v in p.verdicts if v["p"] is not None} == {int(k): v for k, v in probs.items()}
    ad2 = copy.deepcopy(ad)
    ad2["ai_background_freeze"]["value"] = "none"
    _, probs2 = nrc.replay_episodes(tbm.from_tables(wd, ad2, mode), data, log_model, meta=meta)
    assert probs2 != probs                     # 고정이 실제로 z 를 바꾼다


@pytest.mark.parametrize("victim", ["ai_a", "ai_wp"])
def test_ai_raises_on_dropped_message(data, victim):
    """토픽 큐 넘침으로 AI 가 메시지를 잃으면 멈춰 기다리지 않고 TopicDropError(전체 기간 E2E 가 멈추는 것을 막는다)."""
    from ai_tcn_node import TopicDropError
    p = nrc.Pipeline(tables(mode="always_on_classifier"), model)
    pub, n = p.bus.publish, {"k": 0}

    def drop_one(topic, msg):
        s = nc.dumps(msg)
        for name, _ in p.bus.subs.get(topic, []):
            if name == victim and (topic != nc.TOPIC_ALERT or msg["phase"] == nc.PHASE_DECISION):
                n["k"] += 1
                if n["k"] == 50:
                    continue
            p.bus.queues[name].append((topic, s))
    p.bus.publish = drop_one
    with pytest.raises(TopicDropError):
        p.feed(data, 450)
        p.end()
    p.bus.publish = pub


@pytest.mark.parametrize("mode", ["always_on_classifier", "gated"])
def test_ai_node_state_does_not_grow(data, mode):
    """AI 노드는 tick 마다 쌓이는 기록을 남기지 않는다(전체 기간 E2E 에서 코어 probs 가 24만 개 쌓이면 RSS 가 늘어난다)."""
    p = nrc.Pipeline(tables(mode=mode), model)
    p.feed(data, 450)
    p.end()
    assert any(v["p"] is not None for v in p.verdicts)
    assert len(p.ai.clf.probs) == 0 and len(p.ai.ap_msgs) == 0 and len(p.ap.verdicts) == 0


def test_bench_arm_core_same_rule_as_board_module():
    """벤치 시동: 보드 모듈 feed arm 과 같게 경보 켜짐 → ARM, 풀림 → DISARM, 지난·같은 tick 판정은 버림"""
    from sc_offboard_node import BenchArmCore
    b = BenchArmCore()
    seq = ["NOMINAL", "PRE_ALERT", "ALERT", "ALERT", "NOMINAL", "NOMINAL", "ALERT", "NOMINAL"]
    out = [b.on_decision({"phase": "decision", "t_end_ms": 900_000 * (i + 1), "ap_state": st}) for i, st in enumerate(seq)]
    assert out == [None, None, "ARM_CMD", None, "DISARM_CMD", None, "ARM_CMD", "DISARM_CMD"]
    assert b.on_decision({"phase": "decision", "t_end_ms": 900_000, "ap_state": "ALERT"}) is None     # 지난 tick
    assert b.on_decision({"phase": "gate", "t_end_ms": 900_000 * 99, "ap_state": "ALERT"}) is None    # 판정이 아닌 메시지


def test_wp_batch_time_split_over_ticks():
    """표본 묶음 하나가 tick 여러 개를 닫으면 묶음 처리 시간을 tick 수로 나눠 싣는다(합 = 묶음 시간)."""
    from wp_poes_node import WpCore
    wp = WpCore(tables())
    s = samples(days=2)
    first = wp.on_samples(s[:10])
    gap = [x for x in s if x[0] > s[10][0] + 6 * 3_600_000][:1]          # 6 시간 공백 뒤 표본 하나 → tick 여러 개
    out = wp.on_samples(gap)
    assert len(out) > 1
    assert all(m["wp_batch_ticks"] == len(out) for m in out)
    assert abs(sum(m["wp_eval_ms"] for m in out) - out[0]["wp_batch_ms"]) < 1e-9


def test_wp_tick_input_same_as_core_step_tick():
    """WP 노드의 tick 입력은 같은 코어의 step_tick 과 같은 판정(보드 e1·QEMU tick 입력과 같은 입력 경로)."""
    from onboard_detector.step import Detector
    from wp_poes_node import WpCore
    t = tables()
    wp = WpCore(t)
    ref = Detector(dict(t.channels), t.ap, t.bin_ms, t.nominal, watchpoints=t.watchpoints,
                   classifier_inputs=t.classifier_inputs, zero_frame_channel=t.zero_frame_channel)
    rng = np.random.default_rng(1)
    rows = [(T0 + (i + 1) * 900_000, float(rng.poisson(1.0) + (20.0 if 300 < i < 330 else 0.0))) for i in range(500)]
    out = []
    for i in range(0, len(rows), 7):
        out += wp.on_ticks(rows[i:i + 7], CH)
    exp = [ref.step_tick(tt, {CH: x}) for tt, x in rows]
    assert [m["watch"] for m in out] == [k.watch for k in exp]
    assert [m["channels"][CH]["threshold"] for m in out] == pytest.approx([k.channels[CH].threshold for k in exp], nan_ok=True)
