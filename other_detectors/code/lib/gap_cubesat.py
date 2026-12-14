"""Apply the gap-handling rules found on masked Metop-C data unchanged to two LEO CubeSats (CSSWE, CIRBE) and score against the NOAA SEP list.
결측 처리 시험 4단계: Metop-C 에서 얻은 결측 규칙을 저궤도 큐브위성(CSSWE, CIRBE)에 그대로 적용한다.

Metop-C 의 가린 자료 시험에서: 설계 결측 규칙(bin 3/4, 하루 배경 3/4)은 가린 자료에서 경보를 거의 못 냈고, bin 1/8·하루 배경 1/4·
  carry 3일로 낮추고 고위도만 관측하면(|λm| ≥ 45°·60°) 배경이 매끄러워져(s 0.05·0.03 dex) k 를 다시 고르면 회복됐다.
  고른 k × 하루 흩어짐 s 는 0.08–0.10 dex 로 비슷했다(앞 기간에서 고름).
여기서 하는 것(결과를 보기 전에 고정):
  자료: CSSWE REPTile P1·P2·P3(6 s), CIRBE REPTile-2 PEN·RNG·D1(1–2 s). 위치는 같은 파일의 위경도 → 쌍극자 자기위도(saa_map.maglat).
  관측 마스크: none, lat45, lat60(그 밖 표본을 무효로). bin 유효 비율 3/4(설계)·1/8 로 15분 tick(코어 resample_batch).
  적용(운용점은 Metop Rule 묶음, 바꾸는 것만 적음):
    design     설계 결측 규칙, k 0.5, N 5(지난 시험 '그대로'와 같은 조건, 마스크·bin 만 다름)
    relaxed    bin 1/8, 하루 배경 1/4, carry 3일, reset 3, k 0.5, N 5
    k_rule     relaxed + k = 0.09 dex ÷ (자료 전체 하루 s 중앙값)(라벨 없이 자료만으로 정함; 0.09 = Metop lat45·lat60 의 k×s 평균)
    best       relaxed + k ∈ {0.5,1,1.5,2,3,4,5}, N ∈ {3,5,8} 중 NOAA F1 최대(같은 목록으로 고르고 채점, 낙관적 상한)
채점: NOAA SWPC 목록 ±24 h(apply_tune 과 같음). 손라벨 없음, 큐브위성 기간이 짧아 사건 수가 적다(CSSWE 12, CIRBE 21).
Usage (from other_detectors/; 입구 code/0_data/16_gap_cubesat.py 로 돌려도 같다):
       python code/lib/gap_cubesat.py build   → data/gap/cubesat/<det>_<mask>_bf<a>-<b>.parquet, code/lib/coverage_cubesat_1023.csv
       python code/lib/gap_cubesat.py eval    → code/lib/results_cubesat_1023.csv, code/lib/cubesat_1023.md
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import dataclasses
import glob
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
for _p in (str((_EW / "other_detectors/code/lib")), str(ACTA), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import apply_tune as AT  # noqa: E402
import gap_eval as G  # noqa: E402  (결측 규칙 패치: carry)
from saa_map import maglat  # noqa: E402
from operating import Replay, score_arrays, pool, prepare_refs  # noqa: E402

DATA = MULTI / "data"
OUT = DATA / "gap" / "cubesat"
BIN_MS = 900_000
DETS = {"csswe": ["P1", "P2", "P3"], "cirbe": ["PEN", "RNG", "D1"]}
MASKS = ["none", "lat45", "lat60"]
BFS = [(3, 4), (1, 8)]
KS_RULE_DEX = 0.09
GRID_K, GRID_N = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0], [3, 5, 8]


def read_csswe():
    import cdflib
    rows = []
    for f in sorted(glob.glob(str(DATA / "csswe" / "reptile" / "counts" / "*" / "*.cdf"))):
        c = cdflib.CDF(f)
        t = cdflib.cdfepoch.to_datetime(c.varget("Epoch")).astype("datetime64[ms]").astype(np.int64)
        d = pd.DataFrame({"t_ms": t, "lat": np.asarray(c.varget("Latitude"), float), "lon": np.asarray(c.varget("Longitude"), float)})
        ok = np.asarray(c.varget("Valid")) == 0
        for ch in DETS["csswe"]:
            v = np.asarray(c.varget(f"{ch}counts"), np.float64)
            d[ch] = np.where(ok & (v >= 0) & np.isfinite(v), v / 6.0, np.nan)
        rows.append(d)
    return pd.concat(rows, ignore_index=True), 150


def read_cirbe():
    import netCDF4 as nc
    rows = []
    for f in sorted(glob.glob(str(DATA / "cirbe" / "l1_v3" / "data" / "*.nc"))):
        z = nc.Dataset(f)
        z.set_auto_mask(True)
        g = lambda v: np.ma.filled(z[v][:].astype(float), np.nan)
        ep, dt = g("Epoch"), g("IntePrd") / 1000.0
        ok = np.ma.filled(z["invalid_data_flag"][:].astype(float), 1) == 0
        val = {"PEN": g("Pbins_PEN").sum(axis=1), "RNG": g("Pbins_RNG").sum(axis=1), "D1": g("D1")}
        lat, lon = g("Lat"), g("Lon")
        z.close()
        good = np.isfinite(ep)
        d = pd.DataFrame({"t_ms": (pd.Timestamp("2000-01-01").value // 10**6 + np.round(ep[good] * 1000)).astype(np.int64),
                          "lat": lat[good], "lon": lon[good]})
        for name, v in val.items():
            v = v[good] / dt[good]
            d[name] = np.where(ok[good] & np.isfinite(v) & (v >= 0), v, np.nan)
        rows.append(d)
    s = pd.concat(rows, ignore_index=True)
    step = np.median(np.diff(np.sort(s.t_ms.to_numpy()))) / 1000.0
    return s, int(round(900 / step))


def build():
    from onboard_detector import resample as rs
    OUT.mkdir(parents=True, exist_ok=True)
    cov = []
    for det, chans in DETS.items():
        s, nominal = {"csswe": read_csswe, "cirbe": read_cirbe}[det]()
        s = s.sort_values("t_ms", kind="stable").drop_duplicates("t_ms", keep="first").reset_index(drop=True)
        t = s.t_ms.to_numpy(np.int64)
        lon = ((s.lon.to_numpy() + 180) % 360) - 180
        ml = maglat(s.lat.to_numpy(), lon)
        lo, hi = (int(t[0]) // BIN_MS + 1) * BIN_MS, (int(t[-1]) // BIN_MS + 1) * BIN_MS
        for mask, bf in itertools.product(MASKS, BFS):
            rs.MIN_VALID_FRACTION = bf
            hide = np.zeros(len(t), bool) if mask == "none" else ~(np.abs(ml) >= float(mask[3:]))   # 위치 없음(nan)도 가림
            out = None
            for ch in chans:
                v = np.where(hide, np.nan, s[ch].to_numpy(np.float64))
                r = rs.resample_batch(t, v, np.zeros(len(t), np.int8), BIN_MS, nominal, lo, hi)
                out = pd.DataFrame({"t_end_ms": r["t_end_ms"]}) if out is None else out
                out[ch] = r["mean"]
            out.to_parquet(OUT / f"{det}_{mask}_bf{bf[0]}-{bf[1]}.parquet", index=False)
            cov.append({"det": det, "mask": mask, "bin_frac": f"{bf[0]}/{bf[1]}", "kept_samples": float((~hide).mean()),
                        **{f"valid_{c}": float(out[c].notna().mean()) for c in chans}})
            print(cov[-1], flush=True)
    rs.MIN_VALID_FRACTION = (3, 4)
    pd.DataFrame(cov).to_csv(HERE / "coverage_cubesat_1023.csv", index=False, lineterminator="\n")


def median_s(x, floor):
    """자료 전체의 하루 log10 흩어짐(1.4826·MAD) 중앙값 [dex]. 하루 유효 tick 이 8개 이상인 날만."""
    y = np.log10(np.maximum(x, floor))
    d = pd.DataFrame({"d": _G["t"] // 86_400_000, "y": y}).dropna()
    s = d.groupby("d").y.agg(lambda v: 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) >= 8 else np.nan).dropna()
    return float(s.median()) if len(s) else float("nan")


_G = {}


def _tables(k, n):
    tb = AT.tables("always_on_rule")
    tb.channels[AT.SLOT] = dataclasses.replace(tb.channels[AT.SLOT], k=float(k))
    tb.ap = dataclasses.replace(tb.ap, gate_n=int(n), release_n=int(n))
    return tb


def _run(x, k, n, relaxed):
    G.gapm.RESET_AFTER_TICKS = 3
    G.bgm.MIN_VALID_FRACTION = (1, 4) if relaxed else (3, 4)
    G._CARRY["days"] = 3 if relaxed else 0
    r = AT.run(_tables(k, n), "always_on_rule", _G["t"], x)
    rep = Replay(_G["t"], x, r["thr"], r["p"])
    P = pool([score_arrays(rep, r["starts"], r["ends"], [], _G["refs"], _G["exc"], _G["period"])], "fsm")
    return {"n_alerts": int(len(r["starts"])), "tp": P["tp"], "fp": P["fp"], "fn": P["fn"], "f1": P["strict_f1"],
            "pod": P["strict_pod"], "far": P["strict_far"], "bg_valid": float(np.isfinite(r["thr"]).mean())}


def job(arg):
    det, ch, mask, bf = arg
    d, te = AT.load_ticks(OUT / f"{det}_{mask}_bf{bf[0]}-{bf[1]}.parquet", None, None)
    _G["t"] = te
    _G["period"] = (int(te[0]), int(te[-1]))
    _G["refs"], _G["exc"] = prepare_refs(AT.catalogue(_G["period"][0], _G["period"][1], OUT / f"noaa_{det}_{ch}_{mask}_{bf[0]}-{bf[1]}.csv"), _G["period"])
    x = d[ch].to_numpy(np.float64)
    floor = AT.tables("always_on_rule").channels[AT.SLOT].floor
    s_med = median_s(x, floor)
    base = {"det": det, "channel": ch, "mask": mask, "bin_frac": f"{bf[0]}/{bf[1]}", "valid_tick": float(np.isfinite(x).mean()),
            "n_cat": int(len(_G["refs"])), "s_med_dex": s_med}
    rows = [{**base, "set": "design", "k": 0.5, "n": 5, **_run(x, 0.5, 5, False)},
            {**base, "set": "relaxed", "k": 0.5, "n": 5, **_run(x, 0.5, 5, True)}]
    if np.isfinite(s_med) and s_med > 0:
        k = KS_RULE_DEX / s_med
        rows.append({**base, "set": "k_rule", "k": k, "n": 5, **_run(x, k, 5, True)})
    grid = [{**base, "set": "best", "k": k, "n": n, **_run(x, k, n, True)} for k, n in itertools.product(GRID_K, GRID_N)]
    rows.append(sorted(grid, key=lambda r: (r["f1"] if r["f1"] == r["f1"] else -1, r["pod"] if r["pod"] == r["pod"] else -1))[-1])
    return rows


def evaluate():
    args = [(det, ch, m, bf) for det, chans in DETS.items() for ch in chans for m in MASKS for bf in BFS]
    rows = []
    with Pool(4) as p:
        for rr in p.imap_unordered(job, args):
            rows += rr
            print(rr[0]["det"], rr[0]["channel"], rr[0]["mask"], rr[0]["bin_frac"], [(r["set"], round(r["f1"], 2) if r["f1"] == r["f1"] else None) for r in rr], flush=True)
    d = pd.DataFrame(rows).sort_values(["det", "channel", "mask", "bin_frac", "set"])
    d.to_csv(HERE / "results_cubesat_1023.csv", index=False, lineterminator="\n")
    L = ["| 검출기 | 채널 | 관측 | bin | 유효 tick | s 중앙값 | 설계 F1 | 완화 F1 | k 규칙(k) F1 | 최고(k, N) F1 낙관 | NOAA |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "-" if v != v else f"{v:.2f}"
    for (det, ch, m, b), g in d.groupby(["det", "channel", "mask", "bin_frac"], sort=False):
        r = {s: g[g.set == s].iloc[0] if (g.set == s).any() else None for s in ("design", "relaxed", "k_rule", "best")}
        kr = r["k_rule"]
        L.append(f"| {det} | {ch} | {m} | {b} | {r['design'].valid_tick:.2f} | {f(r['design'].s_med_dex)} | {f(r['design'].f1)} | {f(r['relaxed'].f1)} | "
                 f"{'-' if kr is None else f(kr.f1) + f' ({kr.k:.1f})'} | {f(r['best'].f1)} ({r['best'].k:g}, {r['best'].n}) | {r['design'].n_cat} |")
    (HERE / "cubesat_1023.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
