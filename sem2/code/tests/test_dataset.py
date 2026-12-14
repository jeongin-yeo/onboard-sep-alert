"""Tests of the training data set builder (same z-scores and windows as the core input buffer, nowcast target rule).
학습 자료 테스트: 코어 입력 버퍼와 같은 z·window, 결측 window 제외, 이진 nowcast 표적의 bin 규칙."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import numpy as np
import pandas as pd
import pytest

import dataset as dsm
from onboard_detector import classifier as clm
from onboard_detector.actionpoint import APConfig
from onboard_detector.step import ChannelParams, Detector

BIN = 15 * 60 * 1000
T0 = 1_546_300_800_000                          # 2019-01-01T00:00Z
PARAMS = {"a": ChannelParams(1, 3.0, 0.0), "b": ChannelParams(3, 3.0, 0.0)}


def series(n=500):
    rng = np.random.default_rng(1)
    x = {"a": 1.5 + 0.3 * rng.standard_normal(n), "b": 0.5 + 0.1 * rng.standard_normal(n)}
    x["a"][150] = np.nan
    x["b"][300:302] = np.nan
    return x


def test_tick_z_windows_equal_classifier_buffer():
    """학습 window 가 코어 입력 버퍼(ClassifierWrapper.window)와 같은 tick·같은 값이다."""
    x, t = series(), T0 + BIN * np.arange(1, 501)
    z = dsm.z_matrix(dsm.tick_z(t, x, PARAMS, BIN, 450), ["a", "b"])
    ends = dsm.window_ends(z)
    w = dsm.windows(z, ends)
    wrap = clm.ClassifierWrapper(lambda v: 0.0, ["a", "b"], tau=0.5)
    det = Detector(PARAMS, APConfig("always_on_classifier", 1, 1), BIN, 450, classifier=wrap)
    live = {}
    for i, ti in enumerate(t.tolist()):
        det.step_tick(ti, {"a": x["a"][i], "b": x["b"][i]})
        if wrap.window() is not None:
            live[i] = wrap.window()
    assert sorted(live) == ends.tolist() and len(ends) > 0
    for j, i in enumerate(ends):
        np.testing.assert_array_equal(w[j], live[i].astype(np.float32))


def test_window_ends_exclude_missing_ticks():
    z = np.ones((60, 2))
    z[20, 1] = np.nan
    ends = dsm.window_ends(z, 14)
    assert ends[0] == 13 and not any(20 <= e <= 33 for e in ends) and 34 in ends


def test_check_grid_requires_continuous_ticks():
    dsm.check_grid(np.array([0, BIN, 2 * BIN]), BIN)
    with pytest.raises(ValueError):
        dsm.check_grid(np.array([0, BIN, 3 * BIN]), BIN)


def labels(onset, end):
    return pd.DataFrame({"event_id": ["1"], "onset": [onset], "end": [end], "peaks": [""], "unsure": ["false"]})


def test_nowcast_target_uses_scoring_bin_rule():
    """라벨 원래 시각이 든 bin(종료 시각)부터 end 가 든 bin 까지 1. bin 은 [t_end − 15분, t_end)."""
    refs = dsm.event_refs(labels("2019-01-01T01:07:00.000Z", "2019-01-01T02:00:00.000Z"), BIN)
    t = T0 + BIN * np.arange(1, 13)                                     # 00:15 ~ 03:00
    y = dsm.nowcast_target(t, refs)
    on = pd.to_datetime(t[y == 1], unit="ms").strftime("%H:%M").tolist()
    assert on == ["01:15", "01:30", "01:45", "02:00", "02:15"]


def test_event_refs_requires_end():
    with pytest.raises(ValueError):
        dsm.event_refs(labels("2019-01-01T01:07:00.000Z", ""), BIN)
