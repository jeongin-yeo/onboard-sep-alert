"""Tag each 15-min bin of each satellite with the number of samples inside the SAA (IGRF |B| < 25,000 nT), for scoring only.
SAA is reported with POD/FAR to support the claim that the detectors filter SAA; it is never a detector input.
Same definition as poes_io.saa_at: IGRF |B| < 25,000 nT, IGRF epoch = the 15th of each month.
Positions: source satellites from the L1a parquet (lat, lon, alt); metop03 from the L1a nc files
(its parquet was built without position variables; the existing parquet is not touched).
Every 16th L1a sample (32 s) is used. Bins follow the core: time stamp = bin end, samples in [t_end - bin, t_end).
Output: data/saa_cache/<sat>_15min.parquet with t_end_ms, n_geo (samples with a valid position), n_saa.
Usage (from sem2/): python code/lib/saa_cache.py [sat ...]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import poes_io

BIN_MS = 15 * 60 * 1000
STEP = 16
OUT = poes_io.DATA_ROOT / "saa_cache"
SATS = ["noaa15", "noaa18", "noaa19", "metop01", "metop02", "metop03"]


def month_frames_parquet(sat):
    for f in sorted(poes_io.l1a_parquet_dir(sat).glob(f"{sat}_*.parquet")):
        g = pq.read_table(f, columns=["time", *poes_io.GEO_VARS]).to_pandas()
        yield f.stem.split("_")[-1], g.iloc[::STEP]


def month_frames_nc(sat):
    import netCDF4 as nc
    files = sorted(poes_io.l1a_nc_dir(sat).glob("*/*_raw.nc"))
    by_month = {}
    for fp in files:
        by_month.setdefault(fp.name.split("_")[2][:6], []).append(fp)
    for ym, fps in sorted(by_month.items()):
        parts = []
        for fp in fps:
            try:
                ds = nc.Dataset(str(fp))
            except OSError as e:                            # unreadable days are already missing in the audit
                print("skip", fp.name, e, flush=True)       # (results/audit/l1a_missing_days.csv)
                continue
            try:
                ds.set_auto_mask(False)
                parts.append(pd.DataFrame({v: np.asarray(ds.variables[v][::STEP]) for v in ["time", *poes_io.GEO_VARS]}))
            finally:
                ds.close()
        yield ym, pd.concat(parts, ignore_index=True)


def tag(sat):
    import ppigrf
    path = OUT / f"{sat}_15min.parquet"
    if path.exists():
        return
    src = month_frames_nc(sat) if sat == "metop03" else month_frames_parquet(sat)
    rows = []
    for ym, g in src:
        g = g.astype(float)
        ok = (g.lat.between(-90, 90)) & (g.lon.between(-180, 360)) & (g.alt.between(100, 2000)) & (g.time > 0)
        g = g[ok]
        if g.empty:
            continue
        be, bn, bu = ppigrf.igrf(g.lon.to_numpy(), g.lat.to_numpy(), g.alt.to_numpy(), dt.datetime(int(ym[:4]), int(ym[4:]), 15))
        b = np.sqrt(np.asarray(be) ** 2 + np.asarray(bn) ** 2 + np.asarray(bu) ** 2).reshape(-1)
        t_end = (g.time.to_numpy().astype(np.int64) // BIN_MS + 1) * BIN_MS
        d = pd.DataFrame({"t_end_ms": t_end, "n_geo": 1, "n_saa": (b < poes_io.SAA_BMAG_NT).astype(int)})
        rows.append(d.groupby("t_end_ms", as_index=False).sum())
        print(sat, ym, len(g), flush=True)
    out = pd.concat(rows).groupby("t_end_ms", as_index=False).sum()
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)


if __name__ == "__main__":
    t0 = time.time()
    for sat in (sys.argv[1:] or SATS):
        tag(sat)
        print("done", sat, f"{time.time() - t0:.0f}s", flush=True)
