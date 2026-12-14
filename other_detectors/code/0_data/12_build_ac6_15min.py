"""Aggregate the AeroCube-6 A/B dosimeter L2 daily CDF files (1 s survey rates) into 15-minute tick parquet files.
AeroCube-6 A·B 선량계 15분 tick(저궤도 큐브위성 원자료 전수 점검). CDAWeb aaa_smallsats_cubesats/aerocube/aerocube-6 L2 일별 CDF.
변수(1 s survey): dos1rate(>43 keV e, >370 keV p), dos2rate(>530 keV p), dos3rate(A: >860 keV e·12 MeV p, B: >11 MeV p) [#/s].
유효 표본(결과를 보기 전에 고정): 유한, 0 이상, flag 의 1(지상 교신 송신 잡음)·2(위성 간 링크 잡음)·16(dos3-A 잡음 날) 비트가 꺼짐.
  자세(4)·궤도 요소(8) 비트는 전방위 선량계 계수율에 영향이 없어 쓴다. 10 Hz 변수는 쓰지 않는다.
tick: 판정 코어 resample_batch(15분 끝 시각, 명목 900 표본의 3/4, 교정 표본 없음). 자료는 하루 몇 시간씩 덩어리로 내려와 듬성하다.
Usage (from other_detectors/): python code/0_data/12_build_ac6_15min.py [A B] [--workers N]   → data/aerocube/ac6{a,b}_15min.parquet
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

MULTI = (_EW / "other_detectors")
sys.path.insert(0, str(MULTI.parent / "sem2"))
DATA = MULTI / "data" / "aerocube"
BIN, DAY = 900_000, 86_400_000
BAD_FLAG = 1 | 2 | 16


def one(p):
    import cdflib
    from onboard_detector.resample import resample_batch
    try:
        c = cdflib.CDF(str(p))
        t = cdflib.cdfepoch.to_datetime(c.varget("Epoch")).astype("datetime64[ms]").astype(np.int64)
        fl = np.asarray(c.varget("flag"), np.int64)
        v = {k: np.asarray(c.varget(f"{k}rate"), np.float64) for k in ("dos1", "dos2", "dos3")}
        del c
    except Exception as e:
        return p.name, None, repr(e)[:80]
    if len(t) == 0:
        return p.name, None, "empty"
    o = np.argsort(t, kind="stable")
    t, fl = t[o], fl[o]
    k = np.r_[True, np.diff(t) > 0]
    t, fl = t[k], fl[k]
    d0 = int(pd.Timestamp(p.name.split("_")[3], tz="UTC").value // 10**6)      # 파일 이름의 날짜(aerocube-6-a_dosimeter_l2_YYYYMMDD_...)
    out = {"t_end_ms": d0 + BIN * np.arange(1, 97)}
    for name, a in v.items():
        a = a[o][k]
        a = np.where(np.isfinite(a) & (a >= 0) & ((fl & BAD_FLAG) == 0), a, np.nan)
        sel = (t >= d0) & (t < d0 + DAY)
        r = resample_batch(t[sel], a[sel], np.zeros(int(sel.sum()), np.int8), BIN, 900, d0 + BIN, d0 + DAY)
        out[name] = r["mean"]
    return p.name, pd.DataFrame(out), ""


def main(sats, workers):
    for s in sats:
        files = sorted((DATA / "aerocube-6" / f"aerocube6-{s.lower()}" / "dosimeter-cdf").rglob("*.cdf"))
        with Pool(workers) as p:
            res = p.map(one, files, chunksize=8)
        parts = [d for _, d, _ in res if d is not None]
        bad = [(n, e) for n, d, e in res if d is None]
        df = pd.concat(parts, ignore_index=True).groupby("t_end_ms", as_index=False).first()
        grid = np.arange(df.t_end_ms.min(), df.t_end_ms.max() + BIN, BIN, dtype=np.int64)
        df = df.set_index("t_end_ms").reindex(grid).rename_axis("t_end_ms").reset_index()
        path = DATA / f"ac6{s.lower()}_15min.parquet"
        df.to_parquet(path, index=False)
        print(path.name, len(files), "files", len(bad), "bad", pd.Timestamp(int(grid[0]), unit="ms"), pd.Timestamp(int(grid[-1]), unit="ms"),
              {c: round(float(df[c].notna().mean()), 3) for c in ("dos1", "dos2", "dos3")}, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 12
    a = [v for k, v in enumerate(a) if v != "--workers" and (k == 0 or a[k - 1] != "--workers")]
    main(a or ["A", "B"], w)
