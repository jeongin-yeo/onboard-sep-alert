"""Aggregate the LANL GPS CXD proton count rates (P1–P5, 4-minute samples) of one satellite into a 15-minute tick parquet with a manifest.
GPS(LANL CXD) 양성자 계수율 → 15분 tick. 다른 검출기 적용 시험용.
입력: data/gps/<nsNN>/nsNN_<yymmdd>_v1.10.ascii(code/0_data/08_download_gps.py). JSON 머리말(# 로 시작)이 열 위치를 준다.
  rate_proton_measured = CXD 양성자 채널 P1–P5 의 측정 계수율 [Hz](플럭스 맞춤 값이 아님). 공칭 대역 P1 6–10, P2 10–50, P3 16–128,
  P4 57–75, P5 > 75 MeV(Chen et al. 2020, arXiv:2001.02752), P3 은 상대론적 전자에도 반응(설명서 gps_readme_v1.10rev2 2 절).
  시각 = year + decimal_day(GPS 시각) → UTC 로 윤초 보정(GPS − UTC: 1999 13 s, 2006 14, 2009 15, 2012-07 16, 2015-07 17, 2017 18 s).
유효 표본(결과를 보기 전에 고정): dropped_data = 0, 유한, 0 이상, 채우기 값 아님.
tick: 판정 코어의 resample_batch 그대로(15분 끝 시각 bin, 명목 표본 수 = 900 s ÷ 표본 간격 중앙값(240 s) 반올림 = 4, 그 3/4 = 3 이상).
출력: data/gps/<nsNN>_15min.parquet(열 P1–P5), _manifest.json
Usage (from other_detectors/): python code/0_data/09_build_gps_15min.py [ns56 ...] [--workers 6]
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
sys.path.insert(0, str(ACTA))
DATA = MULTI / "data" / "gps"
BIN_MS = 900_000
LEAP = [("1999-01-01", 13), ("2006-01-01", 14), ("2009-01-01", 15), ("2012-07-01", 16), ("2015-07-01", 17), ("2017-01-01", 18)]


def gps_minus_utc_ms(t_gps_ms):
    off = np.zeros(len(t_gps_ms), np.int64)
    for d, s in LEAP:
        off[t_gps_ms >= pd.Timestamp(d).value // 10**6] = s * 1000
    return off


def one(path):
    try:
        hdr = "".join(l[1:] for l in open(path, encoding="latin-1") if l.startswith("#"))
        meta = json.loads(hdr)
        a = np.loadtxt(path, comments="#", ndmin=2)
    except Exception as e:
        return path.name, None, f"bad {e}"
    if len(a) == 0:
        return path.name, None, "empty"
    col = lambda k: meta[k]["START_COLUMN"]
    fill = meta["rate_proton_measured"].get("FILL_VALUE", -1.0)
    yr = a[:, col("year")].astype(int)
    dd = a[:, col("decimal_day")]
    y0 = pd.to_datetime(pd.Series(yr).astype(str) + "-01-01").astype("int64").to_numpy() // 10**6
    t = y0 + np.round((dd - 1.0) * 86_400_000).astype(np.int64)
    t = t - gps_minus_utc_ms(t)
    p = a[:, col("rate_proton_measured"):col("rate_proton_measured") + 5]
    drop = a[:, col("dropped_data")]
    ok = (drop == 0)[:, None] & np.isfinite(p) & (p >= 0) & (p != fill)
    p = np.where(ok, p, np.nan)
    d = pd.DataFrame(p, columns=[f"P{i}" for i in range(1, 6)])
    d.insert(0, "t_ms", t)
    return path.name, d, None


def build(sv, workers):
    from onboard_detector.resample import resample_batch
    t0 = time.time()
    files = sorted((DATA / sv).glob(f"{sv}_*.ascii"))
    with Pool(workers) as pool:
        res = pool.map(one, files, chunksize=8)
    bad = [(n, e) for n, d, e in res if d is None]
    s = pd.concat([d for _, d, _ in res if d is not None], ignore_index=True)
    s = s.sort_values("t_ms", kind="stable").drop_duplicates("t_ms", keep="first").reset_index(drop=True)
    t = s.t_ms.to_numpy(np.int64)
    step_s = float(np.median(np.diff(t))) / 1000.0
    nominal = max(1, int(round(BIN_MS / 1000.0 / step_s)))
    lo = (int(t[0]) // BIN_MS + 1) * BIN_MS
    hi = (int(t[-1]) // BIN_MS + 1) * BIN_MS
    out = None
    for ch in [f"P{i}" for i in range(1, 6)]:
        r = resample_batch(t, s[ch].to_numpy(np.float64), np.zeros(len(t), np.int8), BIN_MS, nominal, lo, hi)
        if out is None:
            out = pd.DataFrame({"t_end_ms": r["t_end_ms"]})
        out[ch] = r["mean"]
    path = DATA / f"{sv}_15min.parquet"
    out.to_parquet(path, index=False)
    man = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "sat": sv, "n_files": len(files), "n_bad_files": len(bad), "bad": bad[:20],
           "n_samples": int(len(s)), "first_utc": str(pd.Timestamp(int(t[0]), unit="ms")), "last_utc": str(pd.Timestamp(int(t[-1]), unit="ms")),
           "n_ticks": int(len(out)), "valid_frac": {c: round(float(out[c].notna().mean()), 4) for c in out.columns if c != "t_end_ms"},
           "median_step_s": step_s, "nominal_per_bin": nominal, "seconds": round(time.time() - t0, 1),
           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (DATA / f"{sv}_15min_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "bad"}, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sats", nargs="*", default=["ns56"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for sv in a.sats:
        build(sv, a.workers)


if __name__ == "__main__":
    main()
