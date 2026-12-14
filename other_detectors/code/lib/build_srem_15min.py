"""Aggregate the ESA SREM daily count-rate CDF files of one mission into a 15-minute tick parquet with a manifest.
ESA SREM 계수율 → 15분 tick. 다른 검출기 적용 시험용. 미션: PROBA1(저궤도 태양동기 약 600 km, 기본),
Integral(IREM, 고타원 궤도), Rosetta(행성간), Herschel·Planck(L2).

입력: data/srem/<미션>/<년>/*_PACC_<날짜>.cdf.gz(ESA SEDAT V0, 하루 하나). COUNTRATE = 데드타임 보정 계수율 [#/s],
  계수기 15개(TC1, S12–S15, TC2, S25, C1–C4, TC3, S32–S34), 약 30 초 간격. 플럭스(FPDO 등)는 쓰지 않는다.
유효 표본(결과를 보기 전에 고정): 유한하고 0 이상, VALIDMAX(4294967295)의 절반보다 작은 값. 같은 시각이 둘이면 앞의 것.
tick: 판정 코어의 resample_batch 그대로(15분 끝 시각 bin, 명목 표본 수의 3/4 이상, 교정 표본 없음).
  명목 표본 수 = 900 s ÷ 그 미션 표본 간격의 중앙값(PROBA-1 30 s → 30. 모든 미션에 30 을 쓰면
  기록 간격이 긴 INTEGRAL·Rosetta·Herschel·Planck 의 유효 tick 이 거의 0 이 된다).
Usage (from other_detectors/): python code/0_data/02_build_srem_15min.py [--mission PROBA1] [--workers 8] [--day-nominal]
  → data/srem/<미션 소문자>_15min[_daynom].parquet, <같은 이름>_manifest.json
  (INTEGRAL 은 2025 년부터 기록 간격이 40·300 s 로 바뀌어 미션 전체 중앙값 60 s 명목 수로는 2026-03 이후가 모두 결측이 된다
   → --day-nominal 로 날마다 명목 수를 정한 파일을 따로 만든다. 논문 숫자의 입력 파일은 _15min.parquet 이다)
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import gzip
import hashlib
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
sys.path.insert(0, str(ACTA))
DATA = MULTI / "data" / "srem"
BIN_MS, DT_S = 900_000, 30
NOMINAL = BIN_MS // (DT_S * 1000)
BAD = 4294967295 / 2


def one(path):
    import cdflib
    fd, tmp = tempfile.mkstemp(suffix=".cdf")
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            f.write(gzip.open(path).read())
        c = cdflib.CDF(tmp)
        t = (cdflib.cdfepoch.to_datetime(c.varget("EPOCH")).astype("datetime64[ms]").astype(np.int64))
        lab = [str(x).strip() for x in c.varget("label_COUNTERS")]
        r = np.asarray(c.varget("COUNTRATE"), np.float64)
        L = np.asarray(c.varget("LSHELL"), np.float64) if "LSHELL" in c.cdf_info().zVariables else np.full(len(t), np.nan)   # 행성간·L2 미션은 L 없음
        del c
    except Exception as e:                                   # 깨진 파일은 건너뛰고 기록
        return path.name, None, str(e)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    d = pd.DataFrame(r, columns=lab)
    d.insert(0, "t_ms", t)
    d["L"] = L
    return path.name, d, None


def main():
    from onboard_detector.resample import resample_batch
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mission", default="PROBA1")
    ap.add_argument("--day-nominal", action="store_true", help="명목 표본 수를 날마다 그날 간격으로(INTEGRAL 은 2025 년부터 40·300 s 로 바뀜) → *_15min_daynom.parquet")
    a = ap.parse_args()
    t0 = time.time()
    files = sorted((DATA / a.mission).rglob("*_PACC_*.cdf.gz"))
    with Pool(a.workers) as p:
        res = p.map(one, files, chunksize=16)
    bad = [(n, e) for n, d, e in res if d is None]
    s = pd.concat([d for _, d, _ in res if d is not None], ignore_index=True)
    s = s.sort_values("t_ms", kind="stable").drop_duplicates("t_ms", keep="first").reset_index(drop=True)
    chans = [c for c in s.columns if c not in ("t_ms", "L")]
    t = s.t_ms.to_numpy(np.int64)
    step_s = float(np.median(np.diff(t))) / 1000.0
    nominal = max(1, int(round(BIN_MS / 1000.0 / step_s)))
    lo = (int(t[0]) // BIN_MS + 1) * BIN_MS
    hi = (int(t[-1]) // BIN_MS + 1) * BIN_MS
    out = None
    day_nom = {}
    if a.day_nominal:                                        # 날마다 그날 표본 간격 중앙값으로 명목 수(기록 간격이 바뀌는 미션)
        dkey = t // 86_400_000
        for dd, idx in pd.Series(np.arange(len(t))).groupby(dkey):
            tt = t[idx.to_numpy()]
            st = float(np.median(np.diff(tt))) / 1000.0 if len(tt) > 2 else step_s
            day_nom[int(dd)] = max(1, int(round(BIN_MS / 1000.0 / st)))
    for ch in chans:
        v = s[ch].to_numpy(np.float64)
        v = np.where(np.isfinite(v) & (v >= 0) & (v < BAD), v, np.nan)
        if a.day_nominal:
            parts = []
            for dd, nom in sorted(day_nom.items()):
                d0, d1 = dd * 86_400_000, (dd + 1) * 86_400_000
                i0, i1 = np.searchsorted(t, d0 - BIN_MS), np.searchsorted(t, d1 + BIN_MS)
                parts.append(pd.DataFrame(resample_batch(t[i0:i1], v[i0:i1], np.zeros(i1 - i0, np.int8), BIN_MS, nom, d0 + BIN_MS, d1))[["t_end_ms", "mean"]])
            r = pd.concat(parts, ignore_index=True).drop_duplicates("t_end_ms").set_index("t_end_ms").reindex(np.arange(lo, hi + 1, BIN_MS)).reset_index()
            r = {"t_end_ms": r["t_end_ms"].to_numpy(np.int64), "mean": r["mean"].to_numpy(np.float64)}
        else:
            r = resample_batch(t, v, np.zeros(len(t), np.int8), BIN_MS, nominal, lo, hi)
        if out is None:
            out = pd.DataFrame({"t_end_ms": r["t_end_ms"]})
        out[ch] = r["mean"]
    path = DATA / f"{a.mission.lower()}_15min{'_daynom' if a.day_nominal else ''}.parquet"
    out.to_parquet(path, index=False)
    man = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "n_files": len(files), "n_bad_files": len(bad), "bad": bad[:20],
           "n_samples": int(len(s)), "first_utc": str(pd.Timestamp(int(t[0]), unit="ms")), "last_utc": str(pd.Timestamp(int(t[-1]), unit="ms")),
           "n_ticks": int(len(out)), "valid_frac": {c: float(out[c].notna().mean()) for c in chans}, "median_step_s": step_s, "nominal_per_bin": nominal,
           "seconds": round(time.time() - t0, 1), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (DATA / f"{path.stem}_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "bad"}, indent=1))


if __name__ == "__main__":
    main()
