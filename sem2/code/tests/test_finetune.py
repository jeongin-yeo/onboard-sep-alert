"""Tests of TCN fine-tuning and of switching the model at a fixed time while the detector state continues.
2차 절차 테스트: 전 층 파인튜닝(lr 1e-4, 조기종료 없음, 원래 모델은 그대로), 대조군(무작위 초기화),
양성 없는 구간은 파인튜닝 불가, 시험에서 정한 시각에 AI 모델만 바꾸고 입력 버퍼·검출기 상태는 이어짐."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import importlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tcn  # noqa: E402
import training as trm  # noqa: E402
from onboard_detector.actionpoint import APConfig  # noqa: E402
from onboard_detector.step import ChannelParams, Detector  # noqa: E402

ft4 = importlib.import_module("finetune")
BIN = 15 * 60 * 1000
T0 = 1_546_300_800_000


def data(seed=0, n=400, pos=True):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 1, 14)).astype(np.float32)
    y = np.zeros(n, int)
    if pos:
        y[: n // 5] = 1
        X[: n // 5, 0, -3:] += 3.0
    return X, y


def weights(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])


def test_finetune_all_layers_keeps_source_model():
    X, y = data()
    src = tcn.train_epochs(X, y, 2, seed=0)
    before = weights(src).clone()
    ft = tcn.finetune(src, *data(1), epochs=2, seed=0)
    assert torch.equal(weights(src), before)                              # 원래 배포 모델은 그대로
    changed = [not torch.equal(a, b) for a, b in zip(src.parameters(), ft.parameters())]
    assert all(changed) and tcn.FINETUNE_LR == 1e-4                      # 전 층이 바뀜
    again = tcn.finetune(src, *data(1), epochs=2, seed=0)
    assert torch.equal(weights(ft), weights(again))                       # 같은 시드면 같다


def test_no_positive_means_no_finetune():
    X, y = data(pos=False)
    src = tcn.train_epochs(*data(), 1, seed=0)
    with pytest.raises(tcn.NoPositiveError):
        tcn.finetune(src, X, y, 1, seed=0)
    ft, sc, status = ft4.run_condition(src, 1, X, y, 0)
    assert ft is None and sc is None and status == "파인튜닝 불가(1차 모델 그대로)"
    ft, sc, status = ft4.run_condition(src, 1, *data(2), 0)
    assert ft is not None and sc is not None and status == "학습함"


def test_switch_wrapper_changes_only_model_at_time():
    """2022-01-01 에 해당하는 시각에 모델만 바뀌고, 입력 버퍼는 이어서 갱신된다(분리 실행과 같은 확률)."""
    a = tcn.train_epochs(*data(0), 1, seed=0)
    b = tcn.train_epochs(*data(3), 1, seed=1)
    rng = np.random.default_rng(5)
    x = list(1.0 + rng.random(300))
    switch = T0 + 200 * BIN
    p = {"c": ChannelParams(1, 3.0, 0.0)}
    sw = trm.SwitchClassifierWrapper([(T0, a), (switch, b)], ["c"], tau=0.5)
    only_a = trm.SwitchClassifierWrapper([(T0, a)], ["c"], tau=0.5)
    only_b = trm.SwitchClassifierWrapper([(T0, b)], ["c"], tau=0.5)
    for w in (sw, only_a, only_b):
        det = Detector(p, APConfig("always_on_classifier", 1, 2), BIN, 450, classifier=w)
        for i, v in enumerate(x):
            det.step_tick(T0 + (i + 1) * BIN, {"c": v})
    assert sw.n_updates == len(x)
    assert all(sw.probs[t] == only_a.probs[t] for t in sw.probs if t < switch)
    assert all(sw.probs[t] == only_b.probs[t] for t in sw.probs if t >= switch)
    assert any(t >= switch for t in sw.probs) and any(t < switch for t in sw.probs)
