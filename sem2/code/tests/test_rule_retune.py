"""Tests of re-tuning the Rule (FSM) parameters on the fine-tuning periods (rule_retune).
파인튜닝 구간 FSM 재튜닝 테스트: 이벤트 없는 구간은 건너뜀, 연속 실행·구간 채점이 직접 실행과 같음,
선택은 소스 선택과 같은 규칙."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import importlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

import match  # noqa: E402
import replay  # noqa: E402
from onboard_detector.actionpoint import APConfig  # noqa: E402
from onboard_detector.step import ChannelParams, Detector  # noqa: E402

rt = importlib.import_module("rule_retune")
sw = importlib.import_module("rule_sweep")
BIN = 15 * 60 * 1000
DAY = 86_400_000
H = 3_600_000
T0 = 1_546_300_800_000                          # 2019-01-01
CH = "omni_p6"


def refs(onsets_ms):
    return pd.DataFrame({"ref_id": np.arange(1, len(onsets_ms) + 1), "onset_ms": np.asarray(onsets_ms, dtype=np.int64)})


def test_conditions_without_events_are_skipped():
    p = rt.condition_periods()
    r = refs([rt.ft.ms("2021-03-01"), rt.ft.ms("2021-01-01") + 5 * H])       # 하나는 2021 경계 ±24 h
    st = rt.condition_status(r, p).set_index("condition")
    assert list(st["status"]) == [rt.SKIPPED, rt.SKIPPED, "재튜닝", "재튜닝"]
    assert st.loc["2021", "n_events_main"] == 1 and st.loc["2021", "n_boundary_excluded"] == 1
    assert st.loc["2020", "n_boundary_excluded"] == 1 and st.loc["2020", "n_events_main"] == 0


def synthetic(n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    n = n_days * 96
    t = T0 + (np.arange(n) + 1) * BIN
    x = 1.0 + 0.1 * rng.standard_normal(n)
    on = []
    for d, amp, length in ((12, 9.0, 40), (30, 2.0, 6), (45, 6.0, 30)):
        i = d * 96 + 30
        x[i:i + length] = amp
        on.append(int(t[i]))
    x[20 * 96 + 5: 20 * 96 + 9] = 5.0                                         # 짧은 스파이크(작은 N 이면 FP)
    return t, x, refs(on)


def test_wk_rows_equal_direct_runs_per_period():
    t, x, r = synthetic()
    periods = {"a": (T0, T0 + 35 * DAY), "b": (T0 + 25 * DAY, T0 + 60 * DAY)}
    p = ChannelParams(1, 3.0, 0.0011111111111111111)
    rows = rt.wk_rows(t, x, CH, p, BIN, 450, r, periods, "catalogue", n_grid=[2, 4])
    assert len(rows) == 4
    for row in rows:
        det = Detector({CH: p}, APConfig("always_on_rule", row["gate_n"], 1), BIN, 450)
        rec = replay.run_bins(det, t, {CH: x}, replay.Recorder(BIN, period=periods[row["condition"]]))
        _, _, s, _ = match.score_period(rec.alerts(), r, "catalogue", rec.summary(), *periods[row["condition"]])
        assert (row["tp"], row["fp"], row["fn"], row["obs_days"]) == (s["tp"], s["fp"], s["fn"], s["obs_days"])


def test_selection_uses_source_rule():
    t, x, r = synthetic()
    periods = {"c": (T0, T0 + 60 * DAY)}
    rows = []
    for w, k in ((1, 0.0), (1, 3.0), (3, 3.0)):
        rows += rt.wk_rows(t, x, CH, ChannelParams(w, k, 0.0011111111111111111), BIN, 450, r, periods, "catalogue",
                           n_grid=[1, 2, 4])
    g = pd.DataFrame(rows)
    best = sw.select(g, ["condition", "channel"]).reset_index().iloc[0]
    top = g.sort_values(sw.SELECT_ORDER, ascending=sw.SELECT_ASC, na_position="last", kind="stable").iloc[0]
    assert (best.bg_window_days, best.k, best.gate_n) == (top.bg_window_days, top.k, top.gate_n)
    assert best.f1 == g["f1"].max()


def test_retune_reads_only_up_to_2022():
    assert rt.RUN_START == "2019-01-01" and rt.RUN_END == "2022-01-01"
