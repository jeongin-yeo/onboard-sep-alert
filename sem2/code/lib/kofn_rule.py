"""Grid search of the k-of-N (window-fraction) persistence Rule on 15-, 5- and 1-min inputs and on each channel; scores on dev and Metop-C.

k-of-N 지속 규칙으로 bin 길이 비교(1분 자료는 '연속 N tick' 을 못 채우므로 k-of-N 으로 세고, N 을 30 tick 이상까지 본다).
저궤도에서 SEP 는 극지방 통과 때만 보여 1분 자료에서는 궤도마다 깜빡인다(임계 연속 초과 최장 중앙값 22분, bg_fine.py 결과).
그래서 '최근 T 분 중 임계를 넘은 비율'로 지속을 센다. 정의는 시간 단위라 bin 길이와 무관하다.

  진입  최근 T 분(n = T / RES tick)에서 관측이 3/4 이상이고, 그중 x ≥ 임계 인 비율 ≥ q            → 그 tick 에 경보 시작
  해제  경보 중, 최근 Te 분에서 x ≥ (진입 tick 의 임계) 인 비율 ≤ qe (관측 3/4 이상)               → 그 tick 에 해제
        (관측 3/4 하한: 15분 bin, T = 75, q = 1, Te = 75, qe = 0 이 연속 5 tick 규칙과 거의 같게 되는 값)
  임계  전날 UTC 하루 log 중앙값 / MAD (15분 bin 배경과 같은 식, bin 만 RES 분): 10^(m + k s)
  격자  k ∈ {0, 0.5, 1, 1.5, 2, 3, 4, 6}, T ∈ {15, 30, 45, 60, 90, 120, 180, 240, 360, 480} 분, q ∈ {0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0}
        해제는 먼저 Te = 240 분, qe = 0.1 로 고정해 진입 격자를 훑고, 개발 F1 상위 10 진입 조합에서 Te ∈ {60, 120, 240, 480}, qe ∈ {0, 0.1, 0.2} 를 다시 훑는다.
  비교  15분 bin(data/cache_agg) / 5분 bin / 1분 bin / 1분 궤도 제거 채널(omni_p6_orbres) — 같은 라벨·같은 채점(operating.score_arrays, pool)
        선택 = 개발 5기 합산 손라벨 F1(같으면 유효 관측일당 FP, T, Te 짧은 순). 시험(Metop-C)은 보기만.
  참고: 15분 bin 에서 T = 75 분, q = 1.0 은 연속 지속 규칙(5 tick 연속)과 같다.
  채널: 입력 이름 ch15_<채널> 은 그 채널의 15분 집계로 같은 격자를 돈다(채널 선택, Supplement S1). 출력은 results/kofn_channel_1211.
Usage (from sem2/): python code/lib/kofn_rule.py prep5 | run <input>[,<input>...] [workers] | run channels [workers] | report | report_channels
       (<input> = 15min, 5min, 1min, 1min_orbres 또는 ch15_<채널>)
Output: results/kofn_1030/{grid_<name>.parquet, selected.csv}, results/kofn_channel_1211/{grid_ch15_<채널>.parquet, selected.csv}
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
import sweep_full as S  # noqa: E402
import operating as OV  # noqa: E402
import bg_channel as BC  # noqa: E402
from onboard_detector.background import daily_background  # noqa: E402

OUT = ACTA / "results" / "kofn_1030"
FINE = ACTA / "data" / "bg_fine"
K = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
TS = [15, 30, 45, 60, 90, 120, 180, 240, 360, 480]
QS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
TE0, QE0 = 240, 0.1
TES, QES = [60, 120, 240, 480], [0.0, 0.1, 0.2]
TOP = 10                                                 # 해제 격자를 도는 진입 상위 개수(표 생성기도 이 상수를 읽는다)
FLOOR = 0.0011111111111111111
OBS = float(os.environ.get("KOFN_OBS", "0.75"))   # 창 안 관측 비율 하한(배경의 3/4 규칙과 같게)
INPUTS = {"15min": (15, "cache"), "5min": (5, "omni_p6"), "1min": (1, "omni_p6"), "1min_orbres": (1, "omni_p6_orbres")}


# ---------------------------------------------------------------- 입력
CH = "ch15_"                                             # 채널 선택(Supplement S1)도 이 k-of-N 격자로 한다 — 입력 이름 ch15_<채널>(15분 cache_agg)
CH_OUT = ACTA / "results" / "kofn_channel_1211"


def res_of(name):
    return 15 if name.startswith(CH) else INPUTS[name][0]


def series(name, sat):
    if name.startswith(CH):                              # 채널 입력: 그 채널의 15분 집계, 하한 = 그 채널의 1계수 해상도(bg_channel 과 같음)
        ch = name[len(CH):]
        res, kind = 15, "cache"
    else:
        ch = "omni_p6"
        res, kind = INPUTS[name]
    if kind == "cache":
        d = pd.read_parquet(S.poes_io.agg_file(sat, ch))[["t_end_ms", "mean"]]   # data/cache_agg(없으면 만든다)
    else:
        d = pd.read_parquet(FINE / f"{res}min" / f"{sat}_{kind}.parquet")
    a, b = BC.bounds(sat)
    d = d[(d.t_end_ms > a - 2 * 86_400_000) & (d.t_end_ms <= b)]
    t, x = d.t_end_ms.to_numpy(np.int64), d["mean"].to_numpy(float)
    floor = BC.floor(ch) if name.startswith(CH) else (1e-3 if kind == "omni_p6_orbres" else FLOOR)
    bg = daily_background(t, np.log10(np.maximum(x, floor)), 1.0, res * 60_000)
    j = np.searchsorted(bg["day_ms"], t, side="right") - 1
    m = np.where(j >= 0, bg["m"][np.maximum(j, 0)], np.nan)
    s = np.where(j >= 0, bg["s"][np.maximum(j, 0)], np.nan)
    keep = t > a
    return t[keep], x[keep], m[keep], s[keep], floor


@functools.lru_cache(maxsize=None)
def refs():
    dev = {}
    for sat in S.sel.TRAIN_SOURCES["all5"]:
        _, _, hand, cat = S.src_raw(sat)                     # 15분 bin 평가와 같은 라벨(onset ms)
        dev[sat] = (hand, cat)
    _, _, hand, exh, cat, exc, period = S.test_raw()
    return dev, (hand, exh, cat, exc, period)


class Lite:
    """score_arrays 가 쓰는 속성만(t, p, x, threshold, score_cache)."""
    def __init__(self, t, x, thr):
        self.t, self.x, self.threshold = t, x, thr
        self.p = np.full(len(t), np.nan)
        self.score_cache = {}


# ---------------------------------------------------------------- k-of-N 판정
def roll(v, n):
    c = np.r_[0, np.cumsum(v, dtype=np.int64)]
    out = np.zeros(len(v), np.int64)
    out[n - 1:] = c[n:] - c[:-n]
    out[:n - 1] = c[1:n]
    return out


def run_kofn(x, thr, obs_n, above_n, n, q, ne, qe):
    """진입 조건이 참인 첫 tick 에서 시작, 진입 임계 기준 비율 ≤ qe 인 첫 tick 에서 해제. 반환 (starts, ends) tick 번호."""
    N = len(x)
    entry = (obs_n >= np.ceil(OBS * n)) & (above_n >= q * obs_n - 1e-9) & (above_n > 0)
    cand = np.flatnonzero(entry)
    starts, ends = [], []
    pos = 0
    obs = np.isfinite(x)
    while True:
        i = np.searchsorted(cand, pos)
        if i >= len(cand):
            break
        a = int(cand[i])
        st = thr[a]
        b, step = None, max(ne * 8, 2000)
        lo = a + 1
        while lo < N:
            hi = min(N, lo + step)
            seg0 = max(0, lo - ne + 1)
            ab = np.where(obs[seg0:hi], x[seg0:hi] >= st, False)
            ob = obs[seg0:hi]
            ca = np.r_[0, np.cumsum(ab, dtype=np.int64)]; co = np.r_[0, np.cumsum(ob, dtype=np.int64)]
            idx = np.arange(lo, hi)
            l0 = np.maximum(idx - ne + 1, seg0) - seg0
            r1 = idx - seg0 + 1
            na, no = ca[r1] - ca[l0], co[r1] - co[l0]
            ok = (no >= np.ceil(OBS * ne)) & (na <= qe * no + 1e-9)
            f = np.flatnonzero(ok)
            if len(f):
                b = int(idx[f[0]]); break
            lo = hi
        starts.append(a)
        ends.append(N if b is None else b)
        if b is None:
            break
        pos = b + 1
    return np.asarray(starts, int), np.asarray(ends, int)


def evaluate(parts, k, T, q, Te, qe):
    """parts: [(Lite, x, m, s, floor, res, (hand, cat), ex, period)] → 손라벨·NOAA pool 지표."""
    rh, rc = [], []
    for P in parts:
        lite, x, m, s, floor, res, (hand, cat), ex, period = P
        thr = np.maximum(10 ** (m + k * np.maximum(s, 0)), floor)
        thr = np.where(np.isfinite(m), thr, np.nan)
        n, ne = T // res, Te // res
        valid = np.isfinite(x) & np.isfinite(thr)
        key = (k, n)
        if key not in lite.score_cache.setdefault("_roll", {}):
            lite.score_cache["_roll"][key] = (roll(valid, n), roll(valid & (x >= thr), n))
        obs_n, above_n = lite.score_cache["_roll"][key]
        a, b = run_kofn(x, thr, obs_n, above_n, n, q, ne, qe)
        lite.threshold = thr
        rh.append(OV.score_arrays(lite, a, b, [], hand, ex, period))
        rc.append(OV.score_arrays(lite, a, b, [], cat, ex if period is None else ex, period))
    return OV.pool(rh, "fsm"), OV.pool(rc, "fsm")


def parts_of(name, which):
    dev, (hand, exh, cat, exc, period) = refs()
    out = []
    sats = list(dev) if which == "dev" else ["metop03"]
    for sat in sats:
        t, x, m, s, floor = series(name, sat)
        res = res_of(name)
        lite = Lite(t, x, np.full(len(t), np.nan))
        if which == "dev":
            out.append((lite, x, m, s, floor, res, dev[sat], np.empty(0, np.int64), None))
        else:
            out.append((lite, x, m, s, floor, res, (hand, cat), exh, period))
    return out


METRICS = ["strict_f1", "strict_pod", "strict_far", "strict_fp_per_obs_day", "tp", "fp", "fn", "delays_median_h"]


def grid(name):
    """진입 격자(해제 고정) → 상위 TOP 진입에서 해제 격자. results/kofn_1030/grid_<name>.parquet(채널 입력은 results/kofn_channel_1211)"""
    path = (CH_OUT if name.startswith(CH) else OUT) / f"grid_{name}.parquet"
    if path.exists():
        return str(path), 0.0
    t0 = time.time()
    parts = parts_of(name, "dev")
    rows = []
    for k in K:
        for T in TS:
            for q in QS:
                h, c = evaluate(parts, k, T, q, TE0, QE0)
                rows.append(dict(k=k, T=T, q=q, Te=TE0, qe=QE0, **{m: h[m] for m in METRICS}, **{"cat_" + m: c[m] for m in METRICS}))
        for P in parts:
            P[0].score_cache.pop("_roll", None)
    g = pd.DataFrame(rows)
    top = g.sort_values(["strict_f1", "strict_fp_per_obs_day", "T"], ascending=[False, True, True]).head(TOP)
    if name.startswith(CH):                              # 채널 선택은 NOAA 목록 기준도 고르므로 그 기준 상위 10 진입도 해제 격자에(omni_p6 손라벨 행은 15min 과 같음)
        top = pd.concat([top, g.sort_values(["cat_strict_f1", "cat_strict_fp_per_obs_day", "T"], ascending=[False, True, True]).head(TOP)]).drop_duplicates(["k", "T", "q"])
    for _, r in top.iterrows():
        for Te in TES:
            for qe in QES:
                if Te == TE0 and qe == QE0:
                    continue
                h, c = evaluate(parts, r.k, int(r["T"]), r.q, Te, qe)
                rows.append(dict(k=r.k, T=int(r["T"]), q=r.q, Te=Te, qe=qe, **{m: h[m] for m in METRICS}, **{"cat_" + m: c[m] for m in METRICS}))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    return str(path), time.time() - t0


def select_and_test(name):
    g = pd.read_parquet((CH_OUT if name.startswith(CH) else OUT) / f"grid_{name}.parquet")
    out = []
    for basis, f1c, fpc in (("hand", "strict_f1", "strict_fp_per_obs_day"), ("catalogue", "cat_strict_f1", "cat_strict_fp_per_obs_day")):
        r = g.sort_values([f1c, fpc, "T", "Te", "k"], ascending=[False, True, True, True, True], kind="stable").iloc[0]
        h, c = evaluate(parts_of(name, "test"), r.k, int(r["T"]), r.q, int(r["Te"]), r.qe)
        out.append(dict(input=name, basis=basis, k=r.k, T=int(r["T"]), q=r.q, Te=int(r["Te"]), qe=r.qe,
                        dev_h_f1=r.strict_f1, dev_h_pod=r.strict_pod, dev_h_far=r.strict_far, dev_c_f1=r.cat_strict_f1,
                        dev_delay_h=r.delays_median_h,
                        test_h_f1=h["strict_f1"], test_h_pod=h["strict_pod"], test_h_far=h["strict_far"], test_delay_h=h["delays_median_h"],
                        test_c_f1=c["strict_f1"]))
    return out


def prep5():
    """5분 bin: 2초 표본에서(3/4 규칙). 궤도 제거 채널은 만들지 않음(1분 입력만)."""
    os.environ["BG_FINE_RES"] = "5"
    import importlib
    sys.argv = ["bg_fine.py", "5", "noop"]
    sys.path.insert(0, str((_EW / "sem2/code/lib")))
    F = importlib.import_module("bg_fine")
    import pyarrow.parquet as pq
    import poes_io
    from onboard_detector import resample as rs
    BIN = 300_000
    for sat in F.BC.SATS:
        a, b = F.BC.bounds(sat)
        a0 = a - 8 * 86_400_000
        var, parts = poes_io.nc_var("omni_p6"), []
        for ym in poes_io._months(pd.Timestamp(a0, unit="ms").strftime("%Y%m%d"), pd.Timestamp(b - 1, unit="ms").strftime("%Y%m%d")):
            f = poes_io.l1a_parquet_path(sat, ym)
            if not f.exists():
                continue
            g = pq.read_table(f, columns=["time", var, "mep_IFC_on"]).to_pandas().sort_values("time")
            t = g["time"].to_numpy(np.int64)
            v, fl = g[var].to_numpy(float), g["mep_IFC_on"].to_numpy()
            ok = (rs.ifc_mask(t, fl) != 1) & np.isfinite(v) & (v >= rs.VALID_RANGE[0]) & (v <= rs.VALID_RANGE[1]) & (t >= a0) & (t < b)
            parts.append(pd.DataFrame({"t_end_ms": t[ok] // BIN * BIN + BIN, "x": v[ok]}))
        d = pd.concat(parts, ignore_index=True).groupby("t_end_ms")["x"].agg(["sum", "size"])
        mean = (d["sum"] / d["size"]).where(d["size"] >= 0.75 * 150)
        grid_ = np.arange((a0 // BIN) * BIN + BIN, b + 1, BIN, dtype=np.int64)
        (FINE / "5min").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"t_end_ms": grid_, "mean": mean.reindex(grid_).to_numpy()}).to_parquet(FINE / "5min" / f"{sat}_omni_p6.parquet", index=False)
        print("prep5", sat, flush=True)


if __name__ == "__main__":
    import multiprocessing as mp
    cmd = sys.argv[1]
    t0 = time.time()
    if cmd == "prep5":
        prep5()
    elif cmd == "run":
        names = [CH + c for c in BC.floors()] if sys.argv[2] == "channels" else sys.argv[2].split(",")   # run channels <workers> = 모든 채널(BC.floors())
        w = int(sys.argv[3]) if len(sys.argv) > 3 else len(names)
        with mp.get_context("spawn").Pool(w) as p:
            for path, dt in p.imap_unordered(grid, names):
                print(path, f"{dt:.0f}s", flush=True)
    elif cmd == "report_channels":                       # 채널마다 기준(손라벨·NOAA)별 선택 → results/kofn_channel_1211/selected.csv
        rows = []
        for c in BC.floors():
            for r in select_and_test(CH + c):
                rows.append({"channel": c, **r})
        d = pd.DataFrame(rows)
        d.to_csv(CH_OUT / "selected.csv", index=False, lineterminator="\n")
        pd.set_option("display.width", 250)
        print(d.sort_values(["basis", "dev_c_f1"], ascending=[True, False]).round(3).to_string())
    elif cmd == "report":
        rows = []
        for name in INPUTS:
            if (OUT / f"grid_{name}.parquet").exists():
                rows += select_and_test(name)
        d = pd.DataFrame(rows)
        d.to_csv(OUT / "selected.csv", index=False)
        pd.set_option("display.width", 250)
        print(d.round(3).to_string())
    print(cmd, "done", f"{time.time() - t0:.0f}s", flush=True)
