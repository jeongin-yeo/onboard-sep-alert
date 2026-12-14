"""Tests of the classifier input buffer and classifier wrapper (per-tick update, gate controls inference only).
AI 입력 버퍼와 분류기 래퍼 테스트: 게이트와 무관한 매 tick 갱신, 게이트는 추론 호출만 제어,
저장한 확률로 다시 돌린 gated 결과가 실제 추론 gated 결과와 같음(gated 선택 방법의 근거)."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import numpy as np

from onboard_detector import classifier as clm
from onboard_detector.actionpoint import APConfig
from onboard_detector.step import ChannelParams, Detector

BIN = 15 * 60 * 1000
T0 = 1_546_300_800_000                          # 2019-01-01T00:00Z


def series():
    """첫날 배경용 96 tick 뒤, 짧은 스파이크(SAA 비슷)와 긴 증가(이벤트 비슷), 결측 1 tick."""
    rng = np.random.default_rng(3)
    x = list(np.linspace(1.0, 2.0, 96)) + list(1.5 + 0.1 * rng.standard_normal(200))
    x[150:152] = [80.0, 80.0]                    # 2 tick 스파이크
    x[220:260] = list(np.linspace(20.0, 200.0, 40))
    x[180] = np.nan
    return x


def model(w):
    """결정적 장난감 모델: 마지막 tick z 의 최댓값이 클수록 확률이 큼."""
    return float(1.0 / (1.0 + np.exp(-(w[:, -1].max() - 5.0))))


def run(mode, clf, gate_n=2, alert_m=2):
    det = Detector({"c": ChannelParams(1, 3.0, 0.0)}, APConfig(mode, gate_n, alert_m), BIN, 450, classifier=clf)
    return [det.step_tick(T0 + (i + 1) * BIN, {"c": v}) for i, v in enumerate(series())]


def test_buffer_updates_every_tick_gate_controls_inference():
    w = clm.ClassifierWrapper(model, ["c"], tau=0.5)
    ticks = run("gated", w)
    assert w.n_updates == len(ticks)                                  # 게이트가 닫혀 있어도 매 tick 갱신
    ran = sum(t.ap.classifier_ran for t in ticks)
    gate = sum(t.ap.gate_open for t in ticks)
    assert w.n_infer == ran and 0 < ran <= gate < len(ticks)           # 추론은 게이트가 열린 tick 에서만


def test_first_gate_tick_has_full_window():
    w = clm.ClassifierWrapper(model, ["c"], tau=0.5)
    ticks = run("gated", w)
    first = next(i for i, t in enumerate(ticks) if t.ap.gate_open)
    assert ticks[first].ap.classifier_ran                             # 열리는 순간 바로 추론(버퍼가 이미 참)


def test_window_with_missing_tick_gives_no_output():
    w = clm.ClassifierWrapper(model, ["c"], tau=0.5)
    ticks = run("always_on_classifier", w)
    for i in range(180, 180 + clm.WINDOW_LEN):                       # 결측 tick 이 window 안에 있는 동안
        assert ticks[i].ap.classifier_positive is None
    assert ticks[180 + clm.WINDOW_LEN].ap.classifier_positive is not None


def test_stored_probabilities_reproduce_gated_run():
    full = clm.ClassifierWrapper(model, ["c"], tau=0.5)
    run("always_on_classifier", full)                                 # 모든 판정 가능한 tick 의 확률을 한 번 계산
    live = run("gated", clm.ClassifierWrapper(model, ["c"], tau=0.5))
    stored = run("gated", clm.StoredClassifier(full.probs, tau=0.5))
    assert [t.ap.state for t in live] == [t.ap.state for t in stored]
    assert [t.ap.events for t in live] == [t.ap.events for t in stored]
    assert any(t.ap.state == "ALERT" for t in live)


def test_zscore_guard_and_clip():
    """Z_EPS = 1.0 #/s, Z_CLIP = 10: s < Z_EPS 이면 Z_EPS 로 나누고 ±Z_CLIP 에서 자른다."""
    assert (clm.Z_EPS, clm.Z_CLIP) == (1.0, 10.0)
    assert clm.zscore(5.0, 1.0, 0.1) == 4.0
    assert clm.zscore(1000.0, 1.0, 2.0) == clm.Z_CLIP and np.isnan(clm.zscore(np.nan, 1.0, 1.0))
