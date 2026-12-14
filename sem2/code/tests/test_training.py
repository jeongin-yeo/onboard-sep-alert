"""Tests of the TCN training pipeline (out-of-fold probabilities, determinism, stored-probability replay, selection order).
학습 파이프라인 테스트. 합성 자료와 테스트 안에서만 쓰는 합성 라벨이며 파일로 남기지 않는다.
OOF 확률이 그 tick 을 학습하지 않은 fold 모델에서 나오는지, 같은 시드면 같은 결과인지, 저장 확률로 코어 actionpoint 를
다시 돌린 gated 결과가 실제 gated 리플레이(입력 버퍼 + fold 모델 추론)와 같은지 확인한다."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import functools

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import dataset as dsm  # noqa: E402
import folds as fdm  # noqa: E402
import replay  # noqa: E402
import tcn  # noqa: E402
import training as trm  # noqa: E402
from onboard_detector.actionpoint import APConfig  # noqa: E402
from onboard_detector.step import ChannelParams, Detector  # noqa: E402

BIN = 15 * 60 * 1000
DAY = fdm.DAY_MS
A = 1_356_998_400_000                          # 2013-01-01T00:00Z
N_DAYS = 24
CH = ["omni_p6", "pro_tel0_p5"]
PARAMS = {"omni_p6": ChannelParams(1, 3.0, 0.0), "pro_tel0_p5": ChannelParams(1, 3.0, 0.0)}
EVENT_DAYS = [3, 7, 11, 15, 19]
FAST = functools.partial(tcn.train, max_epochs=2, patience=0)


def synth(seed):
    """이벤트 날짜에 두 채널이 함께 오르는 합성 계열과, 그 구간을 표적 1 로 둔 합성 refs."""
    rng = np.random.default_rng(seed)
    n = N_DAYS * 96
    t = A + BIN * np.arange(1, n + 1)
    x = {"omni_p6": 1.0 + 0.2 * rng.random(n), "pro_tel0_p5": 0.3 + 0.05 * rng.random(n)}
    on, off = [], []
    for d in EVENT_DAYS:
        i = d * 96 + int(rng.integers(0, 40))
        x["omni_p6"][i:i + 30] += np.linspace(5, 1, 30)
        x["pro_tel0_p5"][i:i + 30] += np.linspace(1, 0.2, 30)
        on.append(t[i])
        off.append(t[i + 29])
    x["omni_p6"][500] = np.nan
    return t, x, pd.DataFrame({"onset_ms": on, "end_ms": off})


@pytest.fixture(scope="module")
def setup():
    data = {s: synth(i) for i, s in enumerate(["sat1", "sat2"])}
    iv = [(r.onset_ms, r.end_ms) for _, _, refs in data.values() for r in refs.itertuples()]
    blocks = fdm.calendar_blocks(iv, A, A + N_DAYS * DAY, BIN, pad_days=1, quiet_days=2)
    ticks = {}
    for s, (t, x, refs) in data.items():
        df = dsm.tick_z(t, x, PARAMS, BIN, 450)
        df["y"] = dsm.nowcast_target(df["t_end_ms"].to_numpy(), refs)
        ticks[s] = trm.attach_blocks(df, blocks)
    X, y, meta = trm.source_windows(ticks, CH)
    blocks, meta = trm.assign_window_folds(blocks, meta, y)
    oof, models, logs = trm.run_oof(X, y, meta, blocks, 0, BIN, train_fn=FAST)
    return data, blocks, X, y, meta, oof, models, logs


def test_oof_covers_every_window_with_held_out_model(setup):
    _, blocks, X, y, meta, oof, models, logs = setup
    assert oof["p"].notna().all() and len(models) == fdm.K
    assert sum(g["n_val"] for g in logs) == len(X)
    for g in logs:
        assert g["n_train"] + g["n_val"] + g["n_excluded_boundary"] == len(X)
        assert g["n_train_pos"] > 0


def test_training_is_deterministic_for_seed(setup):
    _, blocks, X, y, meta, oof, _, _ = setup
    again, _, _ = trm.run_oof(X, y, meta, blocks, 0, BIN, train_fn=FAST)
    np.testing.assert_array_equal(oof["p"].to_numpy(), again["p"].to_numpy())


def test_stored_oof_probabilities_reproduce_live_gated_replay(setup):
    data, blocks, _, _, _, oof, models, _ = setup
    t, x, _ = data["sat1"]
    o = oof[oof["sat"] == "sat1"]
    probs = dict(zip(o["t_end_ms"].astype(int).tolist(), o["p"].tolist()))
    tau = float(np.median(o["p"]))
    ticks = trm.wp_ticks(t, x, PARAMS, BIN, 450)

    def fold_of_tick(tm):
        i = fdm.block_of([tm], blocks)[0]
        return None if i < 0 else int(blocks.at[i, "fold"])

    for n, m in ((2, 1), (3, 2)):
        cfg = APConfig("gated", n, m)
        stored, n_open, _ = trm.ap_run(ticks, cfg, probs, tau, BIN)
        clf = trm.RoutedClassifierWrapper(models, fold_of_tick, CH, tau)
        live = replay.run_bins(Detector(PARAMS, cfg, BIN, 450, classifier=clf, watchpoints=trm.GATE_CHANNELS),
                               t, x, replay.Recorder(BIN))
        a, b = stored.alerts(), live.alerts()
        assert len(a) > 0 and a["alert_ms"].tolist() == b["alert_ms"].tolist()
        assert np.array_equal(a["cleared_ms"].to_numpy(), b["cleared_ms"].to_numpy(), equal_nan=True)
        assert all(probs[k] == p for k, p in clf.probs.items()) and 0 < n_open < len(ticks)


def test_always_on_rerun_matches_detector_obs_days(setup):
    """always-on AI 재실행의 유효 관측일은 실제 always_on_classifier 실행(규칙 판정 없음)과 같다."""
    data, _, _, _, _, oof, _, _ = setup
    t, x, _ = data["sat2"]
    o = oof[oof["sat"] == "sat2"]
    probs = dict(zip(o["t_end_ms"].astype(int).tolist(), o["p"].tolist()))
    cfg = APConfig("always_on_classifier", 1, 2)
    stored, _, _ = trm.ap_run(trm.wp_ticks(t, x, PARAMS, BIN, 450), cfg, probs, 0.5, BIN)
    from onboard_detector.classifier import StoredClassifier
    live = replay.run_bins(Detector(PARAMS, cfg, BIN, 450, classifier=StoredClassifier(probs, 0.5)), t, x,
                           replay.Recorder(BIN))
    assert stored.summary() == live.summary()
    assert stored.alerts()["alert_ms"].tolist() == live.alerts()["alert_ms"].tolist()


def test_pool_select_order():
    rows = pd.DataFrame([
        {"mode": "gated", "gate_n": 3, "alert_m": 1, "tau": 0.5, "tp": 5, "fp": 1, "fn": 1, "obs_days": 100.0},
        {"mode": "gated", "gate_n": 2, "alert_m": 4, "tau": 0.5, "tp": 5, "fp": 1, "fn": 1, "obs_days": 100.0},
        {"mode": "gated", "gate_n": 2, "alert_m": 1, "tau": 0.6, "tp": 5, "fp": 1, "fn": 1, "obs_days": 100.0},
        {"mode": "gated", "gate_n": 2, "alert_m": 1, "tau": 0.4, "tp": 5, "fp": 1, "fn": 1, "obs_days": 100.0},
        {"mode": "gated", "gate_n": 6, "alert_m": 6, "tau": 0.9, "tp": 5, "fp": 1, "fn": 1, "obs_days": 200.0},
    ])
    rows = rows.assign(n_alert_ticks=1, n_ticks=10, n_gate_open_ticks=1, n_classifier_outputs=1, offsets=[[1.0]] * 5,
                       fp_duplicate=0, fp_during_event=1, fp_no_event=0)
    g, best = trm.pool_select(rows)
    assert (g["fp_during_event"] == 1).all()                                       # FP 사유 코드도 더한다
    assert (best["gate_n"], best["alert_m"], best["tau"]) == (6, 6, 0.9)          # FP/유효 관측일이 가장 낮음
    _, best = trm.pool_select(rows.iloc[:4])
    assert (best["gate_n"], best["alert_m"], best["tau"]) == (2, 1, 0.6)          # gate_n → M → τ 높음


def test_deploy_epochs_is_mean_best_epoch():
    assert trm.deploy_epochs([{"best_epoch": e} for e in (10, 11, 12, 13, 14)]) == 12
    assert trm.deploy_epochs([{"best_epoch": e} for e in (10, 11)]) == 11


def test_tau_grid_union():
    assert trm.TAU_GRID[0] == 0.5 and trm.TAU_GRID[-1] == 0.999 and 0.85 in trm.TAU_GRID and len(trm.TAU_GRID) == 20   # τ 격자는 0.5 이상
