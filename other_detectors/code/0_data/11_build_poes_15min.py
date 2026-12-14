"""Aggregate POES/Metop SEM-2 omni P6 (>16 MeV protons) from daily L1a netCDF / L2 CDF files into one 15-minute tick parquet per satellite.
POES·Metop SEM-2 전방위 >16 MeV 양성자(omni P6) 15분 tick — 위성마다 전체 기록(저궤도 원자료 전수 점검).
입력(날짜마다 하나, l1a 가 있으면 l1a)
  l1a  sem2/data/l1a_nc/<위성>/<연>/ 와 other_detectors/data/poes/l1a_nc/<위성>/<연>/ 의 poes_<코드>_<날짜>_raw.nc
       time(ms), mep_omni_cps_p6(#/s, 2 s), mep_IFC_on → 판정 코어 resample_batch(명목 450, 3/4, IFC 제외) = sem2 의 Metop-C 시험 계열과 같은 집계
  l2   other_detectors/data/poes/l2_cdf/<위성>/<연>/poes_<nXX>_<날짜>.cdf  EPOCH(ms since 0 AD), mepOmni[:,0](c/s, 16 s 평균, 채움 -999.99)
       → 같은 resample_batch(명목 56 = 900/16, 3/4, IFC 플래그 없음)
  계수 0 bin(rs.zero_frame)은 결측(sem2 와 같음). 날짜 경계의 IFC frame 문맥은 쓰지 않는다(그날 파일만).
겹치는 날(2012–2014)은 둘 다 집계해 비(l2/l1a)를 overlap.csv 에 남긴다(같은 양인지 확인용).
Usage (from other_detectors/): python code/0_data/11_build_poes_15min.py [위성 ...] [--workers N]
Output: data/poes/ticks/<위성>_omni_p6_15min.parquet(t_end_ms, omni_p6, src 1=l1a 2=l2), data/poes/ticks/overlap.csv, manifest.json
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
sys.path.insert(0, str(ACTA))
DATA = MULTI / "data" / "poes"
OUT = DATA / "ticks"
BIN, DAY = 900_000, 86_400_000
EPOCH0 = 62_167_219_200_000          # CDF_EPOCH(0 AD) → 1970
SATS = ["noaa15", "noaa16", "noaa17", "noaa18", "noaa19", "metop02", "metop01", "metop03"]
NAME = {"noaa15": "NOAA-15", "noaa16": "NOAA-16", "noaa17": "NOAA-17", "noaa18": "NOAA-18", "noaa19": "NOAA-19",
        "metop02": "Metop-A", "metop01": "Metop-B", "metop03": "Metop-C"}


def files(sat):
    """{날짜 'YYYYMMDD': (l1a 경로 또는 None, l2 경로 또는 None)}"""
    out = {}
    for root in (ACTA / "data" / "l1a_nc" / sat, DATA / "l1a_nc" / sat):
        for p in root.rglob("poes_*_raw.nc"):
            d = p.name.split("_")[2]
            out.setdefault(d, [None, None])[0] = p
    for p in (DATA / "l2_cdf" / sat).rglob("poes_*.cdf"):
        d = p.stem.split("_")[2]
        out.setdefault(d, [None, None])[1] = p
    return out


def day_l1a(p, d0):
    import netCDF4 as nc
    from onboard_detector import resample as rs
    ds = nc.Dataset(str(p))
    ds.set_auto_mask(False)
    t = np.asarray(ds.variables["time"][:], np.int64)
    v = np.asarray(ds.variables["mep_omni_cps_p6"][:], np.float64)
    f = np.asarray(ds.variables["mep_IFC_on"][:], np.int8)
    ds.close()
    o = np.argsort(t, kind="stable")
    t, v, f = t[o], v[o], f[o]
    k = np.r_[True, np.diff(t) > 0]
    r = rs.resample_batch(t[k], v[k], f[k], BIN, 450, d0 + BIN, d0 + DAY)
    return np.where(rs.zero_frame(r["mean"]), np.nan, r["mean"])


def day_l2(p, d0):
    import cdflib
    from onboard_detector import resample as rs
    c = cdflib.CDF(str(p))
    t = (np.asarray(c.varget("EPOCH"), np.float64) - EPOCH0).astype(np.int64)
    v = np.asarray(c.varget("mepOmni"), np.float64)[:, 0]
    del c
    n = min(len(t), len(v))                 # 몇몇 날 파일은 EPOCH 와 mepOmni 길이가 다름 → 앞에서부터 짝지은 만큼만
    if n == 0:                              # 서버 파일이 비어 있는 날(레코드 0)
        return np.full(96, np.nan)
    t, v = t[:n], v[:n]
    v = np.where(v >= 0, v, np.nan)
    o = np.argsort(t, kind="stable")
    t, v = t[o], v[o]
    k = np.r_[True, np.diff(t) > 0]
    r = rs.resample_batch(t[k], v[k], np.zeros(int(k.sum()), np.int8), BIN, 56, d0 + BIN, d0 + DAY)
    return np.where(rs.zero_frame(r["mean"]), np.nan, r["mean"])


def job(arg):
    sat, d, a, b = arg
    d0 = int(pd.Timestamp(d, tz="UTC").value // 10**6)
    xa = xb = None
    err = ""
    try:
        if a is not None:
            xa = day_l1a(a, d0)
        if b is not None and (a is None or d0 < int(pd.Timestamp("2015-01-01", tz="UTC").value // 10**6)):
            xb = day_l2(b, d0)
    except Exception as e:
        err = repr(e)[:80]
    return sat, d, d0, xa, xb, err


def main(sats, workers):
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    man, ov = {}, []
    for sat in sats:
        t0 = time.time()
        fs = files(sat)
        args = [(sat, d, a, b) for d, (a, b) in sorted(fs.items())]
        with Pool(workers) as p:
            res = p.map(job, args, chunksize=8)
        rows, errs = [], []
        for _, d, d0, xa, xb, err in res:
            if err:
                errs.append((d, err))
            ends = d0 + BIN * np.arange(1, 97)
            if xa is not None:
                rows.append(pd.DataFrame({"t_end_ms": ends, "omni_p6": xa, "src": 1}))
            elif xb is not None:
                rows.append(pd.DataFrame({"t_end_ms": ends, "omni_p6": xb, "src": 2}))
            if xa is not None and xb is not None:
                ok = np.isfinite(xa) & np.isfinite(xb) & (xa > 0) & (xb > 0)
                if ok.sum() >= 24:
                    ov.append(dict(sat=sat, date=d, n=int(ok.sum()), med_ratio=float(np.median(xb[ok] / xa[ok])),
                                   med_l1a=float(np.median(xa[ok])), med_l2=float(np.median(xb[ok]))))
        if not rows:
            print(sat, "no files", flush=True)
            continue
        df = pd.concat(rows, ignore_index=True).sort_values("t_end_ms").drop_duplicates("t_end_ms")
        grid = np.arange(df.t_end_ms.min(), df.t_end_ms.max() + BIN, BIN, dtype=np.int64)
        df = df.set_index("t_end_ms").reindex(grid)
        df.index.name = "t_end_ms"
        df = df.reset_index()
        path = OUT / f"{sat}_omni_p6_15min.parquet"
        df.to_parquet(path, index=False)
        man[sat] = dict(name=NAME[sat], days=len(fs), l1a_days=sum(a is not None for a, _ in fs.values()), l2_days=sum(b is not None for _, b in fs.values()),
                        start=str(pd.Timestamp(int(grid[0]), unit="ms")), end=str(pd.Timestamp(int(grid[-1]), unit="ms")),
                        valid=float(df.omni_p6.notna().mean()), errors=len(errs), first_errors=errs[:5], seconds=round(time.time() - t0, 1))
        print(sat, man[sat], flush=True)
    pd.DataFrame(ov).to_csv(OUT / "overlap.csv", index=False)
    old = json.loads((OUT / "manifest.json").read_text(encoding="utf-8")) if (OUT / "manifest.json").exists() else {}
    old.update(man)
    (OUT / "manifest.json").write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv[1:]
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 12
    a = [v for k, v in enumerate(a) if v != "--workers" and (k == 0 or a[k - 1] != "--workers")]
    main(a or SATS, w)
