"""Tests of the two gate-closing modes (gate_close = "rule" or "classifier" latch).
게이트 닫힘 방식(gate_close): rule = 기본(규칙 FALSE 면 닫힘), classifier = 래치(분류기 음성
alert_m 연속이면 닫힘). STALE 은 음성으로 세지 않음, 결측 초기화는 두 방식이 같다."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import copy
import dataclasses
import importlib

import numpy as np
import pandas as pd
import pytest

import training as trm
from onboard_detector import step as stm
from onboard_detector import tables as tbm
from onboard_detector.actionpoint import ALERT, NOMINAL, PRE_ALERT, APConfig
from onboard_detector.classifier import StoredClassifier
from onboard_detector.step import ChannelParams

BIN = 15 * 60 * 1000
T0 = 1_640_995_200_000
CH = "omni_p6"


def synthetic(seed, n=6000):
    rng = np.random.default_rng(seed)
    x = 1.0 + 0.2 * rng.standard_normal(n)
    for a in rng.integers(200, n - 200, 12):                    # 궤도 변조처럼 높낮이가 번갈아 나오는 이벤트
        x[a:a + 120] = np.where(np.arange(120) % 7 < 4, 8.0, 0.9)
    x[rng.integers(0, n, 40)] = np.nan                           # 결측(STALE, 3 연속이면 초기화)
    x[3000:3004] = np.nan
    t = T0 + (np.arange(n) + 1) * BIN
    ticks = trm.wp_ticks(t, {CH: x}, {CH: ChannelParams(1, 3.0, 0.0011)}, BIN, 450)
    p = np.clip(0.5 + 0.4 * np.sin(np.arange(n) / 17) + 0.2 * rng.standard_normal(n), 0, 1)
    probs = {int(tt): float(pp) for tt, pp, k in zip(t, p, rng.random(n)) if k > 0.05}     # 일부 tick 은 분류기 출력 없음
    return ticks, probs


def test_latch_differs_from_rule_on_flicker():
    ticks, probs = synthetic(0)
    a = stm.rerun_ap(ticks, APConfig("gated", 1, 3), StoredClassifier(probs, 0.6), [CH])
    b = stm.rerun_ap(ticks, APConfig("gated", 1, 3, gate_close="classifier"), StoredClassifier(probs, 0.6), [CH])
    assert sum(r.gate_open for r in b) > sum(r.gate_open for r in a)


def _step(ap, watch, pos, gap=False, gapc=False):
    return ap.step(watch, {CH: 5.0}, {CH: 1.0}, (lambda: pos), gap, gapc)


def test_latch_rules_one_by_one():
    from onboard_detector.actionpoint import Actionpoint
    ap = Actionpoint(APConfig("gated", 2, 2, gate_close="classifier"))
    assert _step(ap, "TRUE", None).state == NOMINAL
    assert _step(ap, "TRUE", False).state == PRE_ALERT            # 규칙 2 연속으로 열림, 음성 1
    assert _step(ap, "FALSE", None).state == PRE_ALERT            # 규칙 FALSE 로는 닫지 않음, 출력 없음은 세지 않음
    r = _step(ap, "FALSE", False)                                  # 음성 2 연속 → 닫힘
    assert r.state == NOMINAL and (ap.n_rule, ap.n_cls, ap.n_rel) == (0, 0, 0)
    assert _step(ap, "TRUE", None).state == NOMINAL                # 다시 열리려면 규칙 2 연속 새로
    assert _step(ap, "TRUE", True).state == PRE_ALERT
    assert _step(ap, "FALSE", True).state == ALERT                 # 양성 2 연속 → ALERT
    b = Actionpoint(APConfig("gated", 1, 3, gate_close="classifier"))
    _step(b, "TRUE", False)
    assert _step(b, "FALSE", False, gap=True).state == NOMINAL     # 규칙 채널 결측 3번째 tick: PRE_ALERT 닫힘(rule 방식과 같음)
    assert b.n_rel == 0


def test_tables_gate_close():
    import poes_io
    t = poes_io.load_tables()
    assert tbm.from_tables(t["watchpoint"], t["actionpoint"], "gated").ap.gate_close == "rule"
    a = copy.deepcopy(t["actionpoint"])
    a["gate_close"]["value"] = "classifier"
    assert tbm.from_tables(t["watchpoint"], a, "gated").ap.gate_close == "classifier"
    a.pop("gate_close")
    assert tbm.from_tables(t["watchpoint"], a, "gated").ap.gate_close == "rule"     # 키가 없는 표
    with pytest.raises(ValueError):
        APConfig("gated", 1, 1, gate_close="latch")


def test_search_both_methods_and_rule_first_on_exact_tie():
    ticks, probs = synthetic(1, n=3000)
    refs = pd.DataFrame({"ref_id": [1], "onset_ms": [T0 + 500 * BIN], "end_ms": [float(T0 + 600 * BIN)],
                         "n_peaks": [1], "unsure": [False]})
    rows = pd.DataFrame(trm.search_rows(ticks, probs, refs, BIN, "gated", gate_n_grid=[1], m_grid=[2], tau_grid=[0.5]))
    assert sorted(rows["gate_close"]) == ["classifier", "rule"]
    tie = pd.concat([rows.iloc[[0]].assign(gate_close="classifier"), rows.iloc[[0]].assign(gate_close="rule")], ignore_index=True)
    _, best = trm.pool_select(tie)
    assert best["gate_close"] == "rule"
    g, _ = trm.pool_select(rows)
    assert set(g["gate_close"]) == {"rule", "classifier"} and "gate_close_rank" in g


def test_rule_mode_identical_to_default_config():
    ticks, probs = synthetic(2)
    a = stm.rerun_ap(ticks, APConfig("gated", 2, 3), StoredClassifier(probs, 0.5), [CH])
    b = stm.rerun_ap(ticks, dataclasses.replace(APConfig("gated", 2, 3), gate_close="rule"), StoredClassifier(probs, 0.5), [CH])
    assert [r.state for r in a] == [r.state for r in b]
