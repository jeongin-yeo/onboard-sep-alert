"""Tests of the Rule parameter sweep (rule_sweep): selection order and the development period.
규칙 스윕 테스트: 선택 규칙(F1 → FP/유효 관측일 → N 작음 → W 짧음 → k 작음), 개발 구간은 연속 한 덩어리(2013-01-01 ~ 2019-01-01)."""
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import importlib

import numpy as np
import pandas as pd

sw = importlib.import_module("rule_sweep")


def grid(rows):
    return pd.DataFrame(rows, columns=["channel", "bg_window_days", "k", "gate_n", "f1", "fp_per_obs_day"])


def test_select_rule_order():
    g = grid([("a", 7, 7, 2, 0.30, 1.0), ("a", 30, 10, 4, 0.40, 2.0), ("a", 1, 3, 1, 0.40, 0.5),   # FP/일
              ("b", 1, 3, 3, 0.20, 1.0), ("b", 30, 5, 2, 0.20, 1.0), ("b", 1, 0, 5, np.nan, 0.1),   # N 작은 쪽, NaN 뒤
              ("c", 10, 1, 4, 0.50, 1.0), ("c", 3, 7, 4, 0.50, 1.0),                                # W 짧은 쪽
              ("d", 5, 10, 4, 0.50, 1.0), ("d", 5, 3, 4, 0.50, 1.0)])                               # k 작은 쪽
    b = sw.select(g, ["channel"])
    assert tuple(b.loc["a", sw.KEYS]) == (1, 3, 1) and not b.loc["a", "tie_after_fp"]
    assert tuple(b.loc["b", sw.KEYS]) == (30, 5, 2) and b.loc["b", "tie_after_fp"]
    assert tuple(b.loc["c", sw.KEYS]) == (3, 7, 4)
    assert tuple(b.loc["d", sw.KEYS]) == (5, 3, 4)


def test_dev_segments_is_one_continuous_chunk():
    segs = sw.dev_segments()
    iso = [(n, pd.Timestamp(a, unit="ms").strftime("%Y-%m-%d"), pd.Timestamp(b, unit="ms").strftime("%Y-%m-%d"))
           for n, a, b in segs]
    assert iso == [("development", "2013-01-01", "2019-01-01")]
