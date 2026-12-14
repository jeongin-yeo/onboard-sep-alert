"""Tests of onboard_detector.resample: 2 s samples to 15 min bins, in-flight-calibration exclusion, stream = batch.
onboard_detector.resample 테스트: bin 규칙, IFC 제외(32초 frame 확장), 결측 bin 보존,
스트리밍(Resampler)과 배열(resample_batch) 결과가 같은지, 인과성(미래 표본이 확정된 bin 을 바꾸지 않음)."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import numpy as np
import pytest

from onboard_detector import resample as rs

T0 = 1_546_300_800_000            # 2019-01-01T00:00:00Z [ms]
BIN = 15 * 60 * 1000                 # 실험값 15분
NOMINAL = rs.nominal_samples(BIN, 2_000)  # 450
ANY = 1                              # 구조 시험용 명목 표본 수(표본 1개만 있어도 유효)


def frames(n_frames, t_start=T0 + 1_000, ifc_on=()):
    """32초 frame 을 흉내 낸 합성 표본: frame 마다 2초 간격 16개, 13번째(index 12)에 플래그."""
    t, flag = [], []
    for k in range(n_frames):
        for i in range(16):
            t.append(t_start + (k * 16 + i) * 2_000)
            flag.append((1 if k in ifc_on else 0) if i == 12 else -1)
    return np.array(t, dtype=np.int64), np.array(flag, dtype=np.int8)


def stream(t, v, f, nominal=ANY):
    r = rs.Resampler(BIN, nominal)
    out = []
    for a, b, c in zip(t, v, f):
        out += r.push(int(a), float(b), int(c))
    out += r.flush()
    return out


def as_arrays(bins):
    return {"t_end_ms": np.array([b.t_end_ms for b in bins]), "mean": np.array([b.mean for b in bins]),
            "n_used": np.array([b.n_used for b in bins]), "n_total": np.array([b.n_total for b in bins]),
            "n_ifc": np.array([b.n_ifc for b in bins]), "n_invalid": np.array([b.n_invalid for b in bins]),
            "n_unflagged": np.array([b.n_unflagged for b in bins])}


def assert_same(a, b):
    for k in ("t_end_ms", "n_used", "n_total", "n_ifc", "n_invalid", "n_unflagged"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    np.testing.assert_array_equal(a["mean"], b["mean"])          # NaN 위치 포함 비트 단위로 같음


def test_bin_end_rule():
    # [t_end - 15분, t_end): 경계 시각의 표본은 다음 bin 에 들어간다
    assert rs.bin_end(T0, BIN) == T0 + BIN
    assert rs.bin_end(T0 + BIN - 1, BIN) == T0 + BIN
    assert rs.bin_end(T0 + BIN, BIN) == T0 + 2 * BIN


def test_mean_and_units_passthrough():
    t, f = frames(10)
    v = np.full(len(t), 3.5)                                     # #/s
    out = rs.resample_batch(t, v, f, BIN, ANY)
    assert out["mean"][0] == 3.5 and out["n_used"][0] == len(t)


def test_ifc_frame_is_excluded_whole():
    t, f = frames(10, ifc_on={3})
    v = np.ones(len(t))
    v[3 * 16:4 * 16] = 2000.0                                    # 교정 펄스
    ifc = rs.ifc_mask(t, f)
    assert (ifc[3 * 16:4 * 16] == 1).all() and (ifc[:3 * 16] == 0).all() and (ifc[4 * 16:] == 0).all()
    out = rs.resample_batch(t, v, f, BIN, ANY)
    assert out["mean"][0] == 1.0 and out["n_ifc"][0] == 16


def test_missing_flag_is_unknown():
    t, f = frames(3)
    f[16 + 12] = -1                                              # 두 번째 frame 의 플래그 결측
    ifc = rs.ifc_mask(t, f)
    # 두 번째 frame 앞 12개는 덮는 플래그가 없음(-1). 뒤 3개는 첫 frame 의 플래그 뒤 창 밖이므로 -1.
    assert (ifc[16:32] == -1).all()


def test_gap_bins_are_kept():
    t1, f1 = frames(2)
    t2, f2 = frames(2, t_start=T0 + 3 * BIN + 1_000)
    t, f = np.concatenate([t1, t2]), np.concatenate([f1, f2])
    out = rs.resample_batch(t, np.ones(len(t)), f, BIN, ANY)
    assert list((out["t_end_ms"] - T0) // BIN) == [1, 2, 3, 4]
    assert np.isnan(out["mean"][1]) and np.isnan(out["mean"][2]) and out["n_total"][1] == 0


def test_invalid_values_counted_not_used():
    t, f = frames(2)
    v = np.ones(len(t))
    v[0], v[1] = np.nan, -5.0
    out = rs.resample_batch(t, v, f, BIN, ANY)
    assert out["n_invalid"][0] == 2 and out["n_used"][0] == len(t) - 2


@pytest.mark.parametrize("ifc_on", [(), (0,), (27, 28), (55,)])
def test_stream_equals_batch_synthetic(ifc_on):
    # 60 frame = 32분, bin 경계를 frame 이 가로지른다(frame 28 은 900 s 경계를 포함)
    t, f = frames(60, ifc_on=set(ifc_on))
    rng = np.random.default_rng(0)
    v = rng.gamma(0.5, 2.0, len(t))
    assert_same(as_arrays(stream(t, v, f)), rs.resample_batch(t, v, f, BIN, ANY))


def test_stream_is_causal():
    # 표본을 k 개까지만 넣었을 때 확정된 bin 은, 뒤 표본을 모두 넣은 뒤의 같은 bin 과 같다
    t, f = frames(90, ifc_on={40})
    v = np.arange(len(t), dtype=float) % 7
    full = {b.t_end_ms: b for b in stream(t, v, f)}
    r = rs.Resampler(BIN, ANY)
    for i, (a, b, c) in enumerate(zip(t, v, f)):
        for binr in r.push(int(a), float(b), int(c)):
            assert binr == full[binr.t_end_ms], i
            assert binr.t_end_ms <= a                            # 종료 시각 전에는 확정하지 않음


def test_stream_equals_batch_real_month():
    """metop03 2019-01 의 L1a parquet 로 두 형태가 같은지 확인(ele_tel0_e3: 교정 펄스가 큰 채널)."""
    poes_io = pytest.importorskip("poes_io")
    if not poes_io.l1a_parquet_path("metop03", "201901").exists():
        pytest.skip("L1a parquet 없음")
    df = poes_io.load_l1a("metop03", columns=["ele_tel0_e3", "mep_IFC_on"], start="20190101", end="20190107")
    t = df["time"].to_numpy().astype(np.int64)
    v = df["mep_ele_tel0_cps_e3"].to_numpy()
    f = df["mep_IFC_on"].to_numpy()
    b = rs.resample_batch(t, v, f, BIN, NOMINAL)
    s = as_arrays(stream(t, v, f, NOMINAL))
    assert_same(s, b)
    assert b["n_ifc"].sum() > 0                                 # 01-01 09:39 교정이 이 구간에 있음


def test_agg_chunked_equals_whole():
    """poes_io.load_agg 의 월별 계산(이웃 표본 CONTEXT_MS 포함)이 전체를 한 번에 계산한 것과 같은지."""
    poes_io = pytest.importorskip("poes_io")
    if not poes_io.l1a_parquet_path("metop03", "201902").exists():
        pytest.skip("L1a parquet 없음")
    agg = poes_io.load_agg("metop03", "ele_tel0_e3")
    df = poes_io.load_l1a("metop03", columns=["ele_tel0_e3", "mep_IFC_on"], start="20190101", end="20190228")
    t = df["time"].to_numpy().astype(np.int64)
    whole = rs.resample_batch(t, df["mep_ele_tel0_cps_e3"].to_numpy(), df["mep_IFC_on"].to_numpy(), BIN, NOMINAL,
                              t_first_end_ms=T0 + BIN, t_last_end_ms=int(t[-1] // BIN + 1) * BIN)
    sub = agg.loc[:pd_ts(whole["t_end_ms"][-1])]
    np.testing.assert_array_equal(sub.index.asi8 // 10**6, whole["t_end_ms"])
    np.testing.assert_array_equal(sub["mean"].to_numpy(), whole["mean"])
    np.testing.assert_array_equal(sub["n_ifc"].to_numpy(), whole["n_ifc"])


def pd_ts(ms):
    import pandas as pd
    return pd.Timestamp(int(ms), unit="ms", tz="UTC")


def test_agg_keeps_months_without_l1a_file():
    """L1a parquet 파일이 없는 달(metop03 2019-12, L1a nc 가 11-29~12-31 없음)도 결측 bin 으로 격자에 남아야 한다."""
    poes_io = pytest.importorskip("poes_io")
    if not poes_io.l1a_parquet_path("metop03", "201911").exists():
        pytest.skip("L1a parquet 없음")
    agg = poes_io.load_agg("metop03", "omni_p6")
    d = np.diff(agg.index.asi8 // 10**6)
    assert (d == BIN).all()                                      # 연속 격자
    dec = agg.loc["2019-12-01":"2019-12-31", "mean"]
    assert len(dec) == 31 * 96 and dec.isna().all()


def test_required_is_three_quarters_of_nominal_minus_ifc():
    assert NOMINAL == 450 and rs.required_samples(NOMINAL, 0) == 338              # 337.5 -> 338
    assert rs.required_samples(rs.nominal_samples(10 * 60 * 1000, 2_000), 0) == 225
    assert rs.required_samples(rs.nominal_samples(5 * 60 * 1000, 2_000), 0) == 113
    assert rs.required_samples(NOMINAL, 192) == 194                               # (450-192)×3/4 = 193.5
    assert rs.required_samples(NOMINAL, 500) == 0


@pytest.mark.parametrize("n_keep,valid", [(338, True), (337, False)])
def test_bin_valid_boundary(n_keep, valid):
    t, f = frames(29)                                              # 464 표본, 첫 bin 에 450개
    keep = np.r_[np.arange(n_keep), np.arange(450, len(t))]       # 첫 bin 에서 n_keep 개만 남김
    t, f = t[keep], f[keep]
    f[(np.arange(len(t)) % 16) == 12] = 0
    v = np.ones(len(t))
    b = rs.resample_batch(t, v, f, BIN, NOMINAL, t_first_end_ms=T0 + BIN, t_last_end_ms=T0 + BIN)
    assert b["n_used"][0] == n_keep and (b["mean"][0] == 1.0) == valid and np.isnan(b["mean"][0]) != valid
    sb = [x for x in stream(t, v, f, NOMINAL) if x.t_end_ms == T0 + BIN][0]
    assert (sb.mean == 1.0) == valid


@pytest.mark.parametrize("n_keep,valid", [(194, True), (193, False)])
def test_ifc_samples_leave_the_denominator(n_keep, valid):
    """첫 bin 에 IFC frame 12개(192 표본): 기준 = ceil(3/4 × (450 - 192)) = 194."""
    t, f = frames(29, ifc_on=set(range(12)))
    keep = np.r_[np.arange(192), np.arange(192, 192 + n_keep), np.arange(450, len(t))]
    t, f = t[keep], f[keep]
    v = np.ones(len(t))
    b = rs.resample_batch(t, v, f, BIN, NOMINAL, t_first_end_ms=T0 + BIN, t_last_end_ms=T0 + BIN)
    assert b["n_ifc"][0] == 192 and b["n_used"][0] == n_keep
    assert np.isfinite(b["mean"][0]) == valid
    sb = [x for x in stream(t, v, f, NOMINAL) if x.t_end_ms == T0 + BIN][0]
    assert np.isfinite(sb.mean) == valid


def test_out_of_valid_range_is_missing():
    t, f = frames(29)
    v = np.ones(len(t))
    v[:200] = -1.0                                                 # valid_range 밖
    b = rs.resample_batch(t, v, f, BIN, NOMINAL, t_first_end_ms=T0 + BIN, t_last_end_ms=T0 + BIN)
    assert b["n_invalid"][0] == 200 and b["n_used"][0] == 250 and np.isnan(b["mean"][0])


def test_unflagged_frame_samples_are_used_and_counted():
    t, f = frames(29)
    f[16 + 12] = -1                                                # 두 번째 frame 의 플래그 표본 결측
    v = np.ones(len(t))
    b = rs.resample_batch(t, v, f, BIN, NOMINAL, t_first_end_ms=T0 + BIN, t_last_end_ms=T0 + BIN)
    assert b["n_used"][0] == 450 and b["n_unflagged"][0] == 16 and b["mean"][0] == 1.0
    sb = [x for x in stream(t, v, f, NOMINAL) if x.t_end_ms == T0 + BIN][0]
    assert sb.n_unflagged == 16


def test_four_second_channel_nominal():
    # omni p8·p9: 누적 4초라 표본이 하나 걸러 -1. 15분 225개 중 169개가 기준
    assert rs.required_samples(NOMINAL, 0, 2) == 169 and rs.required_samples(NOMINAL, 16, 2) == 163
    t, f = frames(29)                                            # 첫 bin 에 464개 중 450개
    v = np.where(np.arange(len(t)) % 2 == 0, 0.25, -1.0)          # #/s
    for ratio, valid in ((1, False), (2, True)):
        out = rs.resample_batch(t, v, f, BIN, NOMINAL, ratio=ratio)
        assert np.isfinite(out["mean"][0]) == valid
    assert out["mean"][0] == 0.25 and out["n_used"][0] == 225 and out["n_invalid"][0] == 225


@pytest.mark.parametrize("keep_every", [2, 3])
def test_four_second_stream_equals_batch(keep_every):
    t, f = frames(60, ifc_on=(5, 6))
    v = np.where(np.arange(len(t)) % keep_every == 0, 1.0, -1.0)
    r = rs.Resampler(BIN, NOMINAL, ratio=2)
    out = []
    for a, b, c in zip(t, v, f):
        out += r.push(int(a), float(b), int(c))
    out += r.flush()
    assert_same(as_arrays(out), rs.resample_batch(t, v, f, BIN, NOMINAL, ratio=2))


def test_ifc_wait_cap_25s():
    """대기 상한 25 s: 플래그가 빠진 동안에도 bin 이 25 s 남짓 안에 확정되고, 값은 배열 결과와 같다."""
    assert rs.IFC_WAIT_MAX_MS == 25_000
    t, f = frames(60)
    f = f.copy()
    gap = (t > T0 + 840_000) & (t < T0 + 1_140_000)                 # bin 경계(900 s)를 덮는 5분 동안 플래그가 빠짐
    f[gap] = -1
    v = np.full(len(t), 2.0)
    r = rs.Resampler(BIN, ANY)
    emitted = {}
    out = []
    for a, b, c in zip(t, v, f):
        for x in r.push(int(a), float(b), int(c)):
            emitted[x.t_end_ms] = int(a)
            out.append(x)
    out += r.flush()
    assert r.n_timeouts > 0
    assert_same(as_arrays(out), rs.resample_batch(t, v, f, BIN, ANY))
    assert emitted[T0 + BIN] - (T0 + BIN) <= rs.IFC_WAIT_MAX_MS + 2_000     # 플래그가 돌아오기(1140 s) 전에 확정
