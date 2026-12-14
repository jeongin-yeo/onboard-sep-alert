"""Remove the orbital-frequency component from the 1-min omni P6 rate, rebuild 15-min ticks and run the Rule on that channel.

궤도 주파수 제거 입력으로 Rule 판정(궤도 주파수만 빼면 포락선이 남는지 확인하는 실험).
15분 평균에서는 궤도 고조파가 나이퀴스트(48 회/일)에 걸려 3차까지만 뺄 수 있으므로(harm 배경), 1분 평균에서 빼고 15분으로 묶는다.

  1  2초 L1a 표본(IFC·유효 범위 밖 제외, 코어와 같은 규칙) → 1분 평균 x, y = log10(max(x, FLOOR))
  2  매일 00 UTC, 지난 W일의 1분 y(현재 날 제외, 1분 칸의 3/4 이상 있어야 함)로
       a. 궤도 주파수: 균일 1분 격자의 고조파 합 스펙트럼(DFT, h ≤ 30)이 13.8–14.5 회/일에서 가장 큰 곳(0.0002 회/일 간격)
       b. 궤도·하루 주파수 성분: h·f_orb + n·f_day (h = 1…H, n = −D…D) 와 n·f_day 의 cos·sin 을 최소제곱으로 맞춤
          (W = 3일: D = 3, 하루 주기 1–3 회/일. W = 1일: 분해능이 1 회/일이라 D = 0, 하루 주기 1 회/일만)
          (= FFT 노치로 지우는 선들을 정확한 주파수로 맞춘 것. 균일 격자 FFT 는 W일 주기로만 연장되므로 다음 날 예측에는 이 형태를 쓴다)
       c. 그날 1분마다 r = y − (맞춘 주기 성분 − 상수항)  → 궤도·하루 주기만 빼고 평균 수준은 남김(포락선)
  3  15분 칸마다 r 의 중앙값(1분 칸 8개 이상) → 새 채널 x' = 10^r
  4  bg_channel.py 파이프라인 그대로(log 중앙값/MAD·선형 중앙값/MAD 배경, 같은 k·진입/해제 후보·선택·채점), omni P6 와 비교
     (compute·fsm·select 명령은 bg_channel.py 의 main 을 이 모듈의 채널·출력 폴더로 실행한다)
설정: W ∈ {1, 3}일, H ∈ {10, 30}.  미래 자료는 쓰지 않는다(인과적).
Usage (from sem2/): python code/lib/fft_orbit.py minutes [workers] | channels [workers] | compute [workers] | fsm [workers] | select
Output: data/fft_orbit_1030/{min,cache}/…, results/fft_orbit_1030/{bg,grid,selected.csv,selected_eval.csv}
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
import bg_channel as BC  # noqa: E402
import bg_methods as B16  # noqa: E402

DATA = ACTA / "data" / "fft_orbit_1030"
FLOOR = 0.0011111111111111111
MIN, BIN, DAY = 60_000, 900_000, 86_400_000
SATS = BC.SATS
CFGS = [dict(W=1, H=10), dict(W=1, H=30), dict(W=3, H=10), dict(W=3, H=30)]
CH = {f"op6orb_W{c['W']}H{c['H']}": c for c in CFGS}

BC.OUT = ACTA / "results" / "fft_orbit_1030"
BC.CHANNELS = ["omni_p6"] + list(CH)
B16.CONFIGS = {"madlog": [dict(W=1), dict(W=3), dict(W=7)], "mad": [dict(W=1), dict(W=3), dict(W=7)]}
_floor0 = BC.floor
BC.floor = lambda ch: FLOOR if ch in CH else _floor0(ch)
_raw0 = BC.raw


def _raw(sat, ch, bounds):
    if ch not in CH:
        return _raw0(sat, ch, bounds)
    d = pd.read_parquet(DATA / "cache" / f"{sat}_{ch}_15min.parquet")
    keep = (d.t_end_ms > bounds[0]) & (d.t_end_ms <= bounds[1])
    return d.loc[keep, "t_end_ms"].to_numpy(np.int64), d.loc[keep, "mean"].to_numpy(float)


BC.raw = _raw


def span(sat):
    a, b = BC.bounds(sat)
    return a - 4 * DAY, b                                   # 앞쪽 W일(최대 3일) + 여유


def minutes(sat):
    """2초 표본 → 1분 평균(코어와 같은 IFC·유효 범위 규칙). data/fft_orbit_1030/min/<sat>.parquet"""
    import pyarrow.parquet as pq
    import poes_io
    from onboard_detector import resample as rs
    out = DATA / "min" / f"{sat}.parquet"
    if out.exists():
        return str(out), 0.0
    t0 = time.time()
    a, b = span(sat)
    var, parts = poes_io.nc_var("omni_p6"), []
    for ym in poes_io._months(pd.Timestamp(a, unit="ms").strftime("%Y%m%d"), pd.Timestamp(b - 1, unit="ms").strftime("%Y%m%d")):
        f = poes_io.l1a_parquet_path(sat, ym)
        if not f.exists():
            continue
        g = pq.read_table(f, columns=["time", var, "mep_IFC_on"]).to_pandas().sort_values("time")
        t = g["time"].to_numpy(np.int64)
        v, fl = g[var].to_numpy(float), g["mep_IFC_on"].to_numpy()
        ok = (rs.ifc_mask(t, fl) != 1) & np.isfinite(v) & (v >= rs.VALID_RANGE[0]) & (v <= rs.VALID_RANGE[1]) & (t >= a) & (t < b)
        m = pd.DataFrame({"t_ms": t[ok] // MIN * MIN, "x": v[ok]}).groupby("t_ms", as_index=False)["x"].mean()
        parts.append(m)
    d = pd.concat(parts, ignore_index=True).groupby("t_ms", as_index=False)["x"].mean()
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out, index=False)
    return str(out), time.time() - t0


def _hsum(yi, g, freqs, H):
    """고조파 합 스펙트럼: Σ_h |Σ_t y(t) e^{-2πi h f t}| (균일 1분 격자에서 그 주파수의 DFT 를 직접 계산)."""
    out = np.zeros(len(freqs))
    for h in range(1, H + 1):
        E = np.exp(-2j * np.pi * h * np.outer(freqs, g))
        out += np.abs(E @ yi)
    return out


def f_orb_fft(th_day, y):
    """궤도 주파수: 결측을 선형 보간한 균일 1분 격자에서 고조파 합 스펙트럼(DFT)이 가장 큰 곳.
    13.8–14.5 회/일을 0.005 간격(h ≤ 10)으로 찾고, 그 ±0.01 을 0.0002 간격(h ≤ 30)으로 다시 찾는다.
    (30차 고조파를 3일 동안 맞추려면 주파수 오차가 약 0.001 회/일보다 작아야 한다.)"""
    g = np.arange(th_day[0], th_day[-1] + 0.5 / 1440, 1 / 1440)
    yi = np.interp(g, th_day, y)
    yi = yi - yi.mean()
    f1 = np.arange(13.8, 14.5001, 0.005)
    c = f1[np.argmax(_hsum(yi, g, f1, 10))]
    f2 = np.arange(c - 0.01, c + 0.01001, 0.0002)
    return float(f2[np.argmax(_hsum(yi, g, f2, 30))])


def design(tt, fo, H, D):
    """D = 측파대 차수. 1일 창은 주파수 분해능이 1 회/일이라 측파대(±1 회/일)를 가를 수 없어 D = 0."""
    fr = [h * fo + n for h in range(1, H + 1) for n in range(-D, D + 1)] + ([1.0, 2.0, 3.0] if D else [1.0])
    fr = [q for q in fr if 0 < q < 719]
    cols = [np.ones_like(tt)]
    for q in fr:
        w = 2 * np.pi * q * tt
        cols += [np.cos(w), np.sin(w)]
    return np.column_stack(cols)


def channel(args):
    sat, name = args
    c = CH[name]
    out = DATA / "cache" / f"{sat}_{name}_15min.parquet"
    if out.exists():
        return str(out), 0.0, {}
    t0 = time.time()
    d = pd.read_parquet(DATA / "min" / f"{sat}.parquet")
    t = d.t_ms.to_numpy(np.int64)
    y = np.log10(np.maximum(d.x.to_numpy(float), FLOOR))
    day = t // DAY
    a, b = BC.bounds(sat)
    r = np.full(len(t), np.nan)
    fos, n_fail = [], 0
    for dd in range(a // DAY, (b - 1) // DAY + 1):
        cur = np.flatnonzero(day == dd)
        if not len(cur):
            continue
        lo, hi = np.searchsorted(day, dd - c["W"]), np.searchsorted(day, dd)
        if hi - lo < 0.75 * c["W"] * 1440:
            continue
        th = (t[lo:hi] - (dd - c["W"]) * DAY) / DAY
        yy = y[lo:hi]
        try:
            assert np.isfinite(yy).all() and np.isfinite(th).all()
            fo = f_orb_fft(th, yy)
            A = design(th, fo, c["H"], 0 if c["W"] == 1 else 3)
            coef = scipy.linalg.lstsq(A, yy, lapack_driver="gelsy")[0]          # 피벗 QR(SVD 비수렴 회피)
        except (np.linalg.LinAlgError, AssertionError, ValueError):
            n_fail += 1                                          # 그날은 배경 없음(결측과 같게)
            continue
        fos.append(fo)
        tn = (t[cur] - (dd - c["W"]) * DAY) / DAY
        r[cur] = y[cur] - (design(tn, fo, c["H"], 0 if c["W"] == 1 else 3) @ coef - coef[0])
    grid = np.arange((a // BIN) * BIN + BIN, b + 1, BIN)            # 15분 칸 끝(cache_agg 와 같은 격자)
    tb = (t // BIN) * BIN + BIN
    s = pd.DataFrame({"t_end_ms": tb, "r": r}).dropna().groupby("t_end_ms")["r"].agg(["median", "size"])
    s = s[s["size"] >= 8]
    x = (10 ** s["median"]).reindex(grid)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"t_end_ms": grid, "mean": x.to_numpy()}).to_parquet(out, index=False)
    fo = np.array(fos)
    return str(out), time.time() - t0, dict(n_fail=n_fail, f_orb_median=float(np.median(fo)), f_orb_p05=float(np.percentile(fo, 5)),
                                            f_orb_p95=float(np.percentile(fo, 95)), days=len(fo))


def seed_reference():
    old = ACTA / "results" / "bg_channel_1026"
    for m, cfgs in B16.CONFIGS.items():
        for c in cfgs:
            g = old / "grid" / f"omni_p6_{m}_{B16.cfg_name(c)}.parquet"
            if g.exists() and not BC.grid_path("omni_p6", m, c).exists():
                BC.grid_path("omni_p6", m, c).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(g, BC.grid_path("omni_p6", m, c))
            for sat in SATS:
                src = old / "bg" / "omni_p6" / f"bg_{m}_{B16.cfg_name(c)}_{sat}.npz"
                if src.exists() and not BC.bg_path("omni_p6", m, c, sat).exists():
                    BC.bg_path("omni_p6", m, c, sat).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, BC.bg_path("omni_p6", m, c, sat))


if __name__ == "__main__":
    import json
    import multiprocessing as mp
    cmd = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    t0 = time.time()
    if cmd == "minutes":
        with mp.get_context("spawn").Pool(workers) as p:
            for path, dt in p.imap_unordered(minutes, SATS):
                print(path, f"{dt:.0f}s", flush=True)
    elif cmd == "channels":
        info = {}
        with mp.get_context("spawn").Pool(workers) as p:
            for path, dt, inf in p.imap_unordered(channel, [(s, n) for s in SATS for n in CH]):
                info[Path(path).stem] = inf
                print(path, f"{dt:.0f}s", inf, flush=True)
        (DATA / "f_orb.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    else:
        if cmd == "compute":
            seed_reference()
        src = open(BC.__file__, encoding="utf-8").read()
        main_src = src[src.index('if __name__ == "__main__":'):].replace('if __name__ == "__main__":', "if True:", 1)
        exec(compile(main_src, BC.__file__, "exec"), BC.__dict__)
    print(cmd, "done", f"{time.time() - t0:.0f}s", flush=True)
