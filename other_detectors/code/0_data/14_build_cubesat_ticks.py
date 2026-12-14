"""Aggregate CSSWE REPTile, CIRBE REPTile-2 or PSP EPI-Hi HET count files into a 15-minute tick parquet with a manifest.
저궤도 큐브위성 계수 자료(및 PSP) → 15분 tick. 다른 검출기 적용 시험용. 판정 코어 resample_batch 그대로(3/4 규칙).

csswe  CSSWE REPTile L1 6초 계수(data/csswe/reptile/counts/<년>/*.cdf, 2012-09 ~ 2014-08, 저궤도 약 480×790 km 경사 65°).
       채널: P1(양성자 9–18 MeV), P2(18–30 MeV), P3(30–40 MeV), E1(전자 0.58–1.63 MeV, 참고). 값 = counts/6 s ÷ 6 [#/s].
       유효: Valid = 0, 값 ≥ 0(채움값 -1e31 제외). 명목 150 표본/bin.
cirbe  CIRBE REPTile-2 L1 v3(data/cirbe/l1_v3/data/*.nc, 2023-04 ~ 2024-09, 저궤도 약 500 km 극궤도, 2024-05 파일 없음).
       채널: PEN(관통 양성자 Pbins_PEN 10개 합), RNG(범위 양성자 Pbins_RNG 50개 합), D1(앞쪽 검출기 단일 계수).
       값 = counts ÷ (IntePrd/1000 s) [#/s]. 유효: invalid_data_flag = 0, 채움값 제외. 표본 간격이 1–2 초로 고르지 않아
       명목 표본 수는 자료의 표본 간격 중앙값으로 정한다(900 s ÷ 중앙값).
psp    Parker Solar Probe IS☉IS EPI-Hi HET 60초 계수율(data/psp_isois/het_rates1min/<년>/*.cdf, 2018-09 ~, 0.05–1 AU).
       채널: H(양성자 15 bin 7–83 MeV, A·B 면 계수율 합), H15(14.7 MeV 이상 bin 의 합). 값 = counts/s 그대로.
       유효: 채움값(-1e31)·음수 제외(bin 하나라도 무효면 그 표본 무효). 명목 15 표본/bin.
같은 시각이 둘이면 앞의 것. 결과를 보기 전에 고정.
bin 유효 표본 비율(--bin-frac): 설계 3/4. 큐브위성은 내려받은 자료가 듬성듬성해(3/4 이면 유효 bin CSSWE 15 %, CIRBE 9 %)
  1/4 판도 만든다(SAMPEX 조정 격자의 가장 느슨한 값과 같음). 코어 파일은 그대로, 이 프로세스 안에서만 resample.MIN_VALID_FRACTION 을 바꾼다.
Usage (from other_detectors/): python code/0_data/14_build_cubesat_ticks.py csswe|cirbe|psp [--bin-frac 1/4]
  → data/<검출기>/<검출기>_15min[_bin1of4].parquet, _manifest.json
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "other_detectors/code/lib")
MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
sys.path.insert(0, str(ACTA))
DATA = MULTI / "data"
BIN_MS = 900_000


def read_csswe():
    import cdflib
    rows = []
    for f in sorted(glob.glob(str(DATA / "csswe" / "reptile" / "counts" / "*" / "*.cdf"))):
        c = cdflib.CDF(f)
        t = cdflib.cdfepoch.to_datetime(c.varget("Epoch")).astype("datetime64[ms]").astype(np.int64)
        d = pd.DataFrame({"t_ms": t})
        ok = np.asarray(c.varget("Valid")) == 0
        for ch in ("P1", "P2", "P3", "E1"):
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
        ep = np.ma.filled(z["Epoch"][:].astype(float), np.nan)
        dt = np.ma.filled(z["IntePrd"][:].astype(float), np.nan) / 1000.0
        ok = np.ma.filled(z["invalid_data_flag"][:].astype(float), 1) == 0
        pen = np.ma.filled(z["Pbins_PEN"][:].astype(float), np.nan).sum(axis=1)
        rng = np.ma.filled(z["Pbins_RNG"][:].astype(float), np.nan).sum(axis=1)
        d1 = np.ma.filled(z["D1"][:].astype(float), np.nan)
        z.close()
        good = np.isfinite(ep)
        t = (pd.Timestamp("2000-01-01").value // 10**6 + np.round(ep[good] * 1000)).astype(np.int64)
        d = pd.DataFrame({"t_ms": t})
        for name, v in (("PEN", pen), ("RNG", rng), ("D1", d1)):
            v = v[good] / dt[good]
            d[name] = np.where(ok[good] & np.isfinite(v) & (v >= 0), v, np.nan)
        rows.append(d)
    s = pd.concat(rows, ignore_index=True)
    step = np.median(np.diff(np.sort(s.t_ms.to_numpy()))) / 1000.0
    return s, int(round(900 / step))


def read_psp():
    import cdflib
    rows = []
    for f in sorted(glob.glob(str(DATA / "psp_isois" / "het_rates1min" / "*" / "*.cdf"))):
        try:
            c = cdflib.CDF(f)
            t = cdflib.cdfepoch.to_datetime(c.varget("Epoch")).astype("datetime64[ms]").astype(np.int64)   # TT2000 → UTC
            a, b = np.asarray(c.varget("A_H_Rate"), np.float64), np.asarray(c.varget("B_H_Rate"), np.float64)
        except Exception:
            continue
        r = a + b
        bad = ~np.isfinite(r) | (r < 0) | (a < -1e30) | (b < -1e30)
        r[bad] = np.nan
        rows.append(pd.DataFrame({"t_ms": t, "H": np.where(np.isnan(r).any(axis=1), np.nan, r.sum(axis=1)),
                                  "H15": np.where(np.isnan(r[:, 4:]).any(axis=1), np.nan, r[:, 4:].sum(axis=1))}))
    return pd.concat(rows, ignore_index=True), 15


def main(det, bin_frac="3/4"):
    from onboard_detector import resample as rs
    from onboard_detector.resample import resample_batch
    fa, fb = (int(v) for v in bin_frac.split("/"))
    rs.MIN_VALID_FRACTION = (fa, fb)
    tag = "" if (fa, fb) == (3, 4) else f"_bin{fa}of{fb}"
    t0 = time.time()
    s, nominal = {"csswe": read_csswe, "cirbe": read_cirbe, "psp": read_psp}[det]()
    s = s.sort_values("t_ms", kind="stable").drop_duplicates("t_ms", keep="first").reset_index(drop=True)
    t = s.t_ms.to_numpy(np.int64)
    lo, hi = (int(t[0]) // BIN_MS + 1) * BIN_MS, (int(t[-1]) // BIN_MS + 1) * BIN_MS
    out = None
    chans = [c for c in s.columns if c != "t_ms"]
    for ch in chans:
        r = resample_batch(t, s[ch].to_numpy(np.float64), np.zeros(len(t), np.int8), BIN_MS, nominal, lo, hi)
        if out is None:
            out = pd.DataFrame({"t_end_ms": r["t_end_ms"]})
        out[ch] = r["mean"]
    path = DATA / det / f"{det}_15min{tag}.parquet"
    out.to_parquet(path, index=False)
    man = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "n_samples": int(len(s)), "nominal_per_bin": nominal, "bin_valid_fraction": [fa, fb],
           "first_utc": str(pd.Timestamp(int(t[0]), unit="ms")), "last_utc": str(pd.Timestamp(int(t[-1]), unit="ms")), "n_ticks": int(len(out)),
           "valid_frac": {c: float(out[c].notna().mean()) for c in chans}, "seconds": round(time.time() - t0, 1),
           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (DATA / det / f"{det}_15min{tag}_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--bin-frac" else "3/4")
