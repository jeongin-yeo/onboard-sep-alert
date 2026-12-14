"""Tests of the all-zero-frame rule: a bin whose reference-channel samples are all zero is missing for every channel.
계수 0 frame 결측 규칙 테스트: 기준 채널(omni_p6) bin 의 유효 표본이 모두 0이면 그 tick 은 모든 채널 결측.
일부만 0인 bin 과 p5 채널의 0 은 유효. 0 구간은 배경 계산에서 빠진다. 스트리밍 코어와 집계 캐시가 같다."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import poes_io
from onboard_detector import background as bgm, resample as rs
from onboard_detector.actionpoint import APConfig
from onboard_detector.step import ChannelParams, Detector

BIN = 15 * 60 * 1000
DT = 2_000
T0 = 1_546_300_800_000                          # 2019-01-01T00:00Z
P = {"omni_p6": ChannelParams(1, 3.0, 0.0), "pro_tel0_p5": ChannelParams(1, 3.0, 0.0)}


def samples(n_bins, zero_bins=(), p5_zero_bins=(), seed=0):
    """2초 표본: omni_p6 는 0이 섞인 계수(Poisson), zero_bins 에서는 모두 0. pro_tel0_p5 는 p5_zero_bins 에서 모두 0."""
    rng = np.random.default_rng(seed)
    n = n_bins * BIN // DT
    t = T0 + DT * np.arange(n)
    omni = rng.poisson(1.0, n) * 0.5
    p5 = rng.poisson(0.5, n) * 1.0 + 1.0
    b = (t - T0) // BIN
    omni[np.isin(b, zero_bins)] = 0.0
    p5[np.isin(b, p5_zero_bins)] = 0.0
    p5[np.isin(b, zero_bins)] = 7.0                # 같은 tick 다른 채널은 정상 값이어도 결측이 된다
    return t, omni, p5


def stream(t, omni, p5):
    det = Detector(P, APConfig("always_on_rule", 2, 4), BIN, BIN // DT, zero_frame_channel="omni_p6")
    ticks = []
    for i in range(len(t)):
        ticks += det.push_sample(int(t[i]), {"omni_p6": float(omni[i]), "pro_tel0_p5": float(p5[i])}, -1)
    return ticks + det.flush()


def test_zero_frame_function():
    assert rs.zero_frame(0.0) and not rs.zero_frame(0.3) and not rs.zero_frame(np.nan)
    assert rs.zero_frame([0.0, 0.5, np.nan]).tolist() == [True, False, False]


def test_all_zero_bin_makes_every_channel_missing():
    t, omni, p5 = samples(4, zero_bins=[1], p5_zero_bins=[2])
    ticks = stream(t, omni, p5)
    by = {(tk.t_end_ms - T0) // BIN - 1: tk for tk in ticks}
    assert by[1].zero_frame and all(not c.observed for c in by[1].channels.values())          # 전체 0 → 전 채널 결측
    assert not by[0].zero_frame and by[0].channels["omni_p6"].observed                        # 일부만 0 → 유효
    assert (omni[(t - T0) // BIN == 0] == 0).any()
    assert by[2].channels["pro_tel0_p5"].observed and by[2].channels["pro_tel0_p5"].value == 0.0   # p5 의 0 → 유효


def test_zero_frame_bins_excluded_from_background():
    t, omni, p5 = samples(96 + 4, zero_bins=list(range(10, 25)))
    ticks = stream(t, omni, p5)
    day2 = [tk for tk in ticks if tk.t_end_ms > T0 + 86_400_000][0]
    x = rs.resample_batch(t, omni, np.full(len(t), -1), BIN, BIN // DT)
    masked = np.where(rs.zero_frame(x["mean"]), np.nan, x["mean"])
    db = bgm.daily_background(x["t_end_ms"], masked, 1, BIN)
    full = bgm.daily_background(x["t_end_ms"], x["mean"], 1, BIN)
    k = list(db["day_ms"]).index(T0 + 86_400_000)
    assert np.isfinite(db["m"][k]) and db["m"][k] != full["m"][k]          # 0 구간을 넣으면 배경이 달라진다
    assert day2.channels["omni_p6"].m == db["m"][k] and day2.channels["omni_p6"].s == db["s"][k]


def test_cache_applies_rule_to_all_channels(tmp_path, monkeypatch):
    """집계 캐시(load_agg)도 기준 채널의 계수 0 frame 을 모든 채널에 적용하고 zero_frame 열에 표시한다(스트리밍과 같음)."""
    monkeypatch.setattr(poes_io, "DATA_ROOT", tmp_path)
    t, omni, p5 = samples(96 * 31, zero_bins=[5, 6, 7], seed=1)
    d = poes_io.l1a_parquet_dir("metop03")
    d.mkdir(parents=True)
    tb = pa.table({"time": t.astype(np.uint64), poes_io.nc_var("omni_p6"): omni.astype(np.float32),
                   poes_io.nc_var("pro_tel0_p5"): p5.astype(np.float32), "mep_IFC_on": np.full(len(t), -1, np.int8)})
    pq.write_table(tb, poes_io.l1a_parquet_path("metop03", "201901"))
    (d / "_l1a_parquet_manifest.json").write_text(json.dumps({"partitions": {"201901": {"sha256": "x"}}}), encoding="utf-8")
    tables = poes_io.load_tables()
    a = poes_io.load_agg("metop03", "pro_tel0_p5", tables)
    o = poes_io.load_agg("metop03", "omni_p6", tables)
    assert a["zero_frame"].to_numpy()[[5, 6, 7]].all() and a["zero_frame"].sum() == 3
    assert np.isnan(a["mean"].to_numpy()[[5, 6, 7]]).all() and np.isnan(o["mean"].to_numpy()[[5, 6, 7]]).all()
    live = {tk.t_end_ms: tk for tk in stream(t[:len(t) // 31 * 2], omni[:len(t) // 31 * 2], p5[:len(t) // 31 * 2])}
    for i in range(10):
        tm = int(a.index.asi8[i] // 10**6)
        v = live[tm].channels["pro_tel0_p5"].value
        assert (np.isnan(v) and np.isnan(a["mean"].iat[i])) or v == pytest.approx(a["mean"].iat[i])
