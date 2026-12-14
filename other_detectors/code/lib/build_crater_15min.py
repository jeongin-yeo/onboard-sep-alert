"""Average the LRO CRaTER L2 SEC 1-second count files into 15-minute bins and write crater_15min.parquet with a manifest.
LRO CRaTER L2 SEC(1초 계수) → 15분 bin 평균. 다른 검출기 적용 가능성 시험용.

입력: data/lro_crater/data-der-sec/<년>/CRAT_L2_SEC_<년><일>_V01.TAB(PDS4, 하루 86,400 행, 열 정의는 같은 이름 .xml).
값: 검출기별 단일 계수 SINGLE 1–6(D1–D6), GOOD·REJECT·TOTAL 사건 계수. 1초 누적이므로 값 = #/s. 플럭스 변환 없음.
유효 초(결과를 보기 전에 고정): 검출기 바이어스 켜짐(BIASCMD = 1), 내부 교정 펄서 꺼짐(CALLOW = CALHIGH = 0),
  그 검출기 처리 켜짐(PROCDFLAG n = 1, GOOD·REJECT·TOTAL 은 여섯 개 모두), 값이 0 이상.
bin: 15분(끝 시각 기준, 코어와 같음), 명목 900 초의 3/4 = 675 초 이상 유효하면 평균, 아니면 NaN(코어 resample 의 3/4 규칙과 같음).
Usage (from other_detectors/): python code/0_data/03_build_crater_15min.py [--workers 8]
  → data/lro_crater/crater_15min.parquet, crater_15min_manifest.json
(manifest 의 "rules" 칸은 이 설명의 '유효 초' 문단을 그대로 옮겨 적는다 — 그 문단 앞에 '유효 초', 뒤에 'Usage' 낱말이 있어야 한다.)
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
DATA = (_EW / "other_detectors/data/lro_crater")
SRC = DATA / "data-der-sec"
COLS = ["SECONDS", "FRACT", "TIME", "BIASCNTRL", "BIASCMD", "CALLOW", "CALHIGH", "CALRATE", "P1", "P2", "P3", "P4", "P5", "P6",
        "LASTCMD", "LASTVALUE", "DTHIN", "DTHICK", "M1", "M2", "D1", "D2", "D3", "D4", "D5", "D6", "GOOD", "REJECT", "TOTAL",
        "X", "Y", "Z"]
CH = ["D1", "D2", "D3", "D4", "D5", "D6", "GOOD", "REJECT", "TOTAL"]
BIN_S, NOMINAL = 900, 900
MIN_VALID = NOMINAL * 3 // 4


def read_day(path):
    """하루 TAB → (표, 초 [s]). 시각을 못 읽은 행은 뺀다."""
    d = pd.read_csv(path, header=None, names=COLS, usecols=["TIME", "BIASCMD", "CALLOW", "CALHIGH", "P1", "P2", "P3", "P4", "P5", "P6", *CH])
    t = pd.to_datetime(d.TIME, format="%Y-%m-%dT%H:%M:%S", errors="coerce", utc=True)
    ok_t = t.notna().to_numpy()
    d, t = d[ok_t], t[ok_t]
    return d, (t.astype("int64") // 10**9).to_numpy()


def valid_mask(d, c):
    """채널 c 의 유효 초(모듈 설명): 바이어스 켜짐, 교정 펄서 꺼짐, 처리 플래그 켜짐(GOOD·REJECT·TOTAL 은 여섯 개 모두), 0 이상."""
    base = (d.BIASCMD.to_numpy() == 1) & (d.CALLOW.to_numpy() == 0) & (d.CALHIGH.to_numpy() == 0)
    if c.startswith("D"):
        proc = d[f"P{c[1]}"].to_numpy() == 1
    else:
        proc = np.ones(len(d), bool)
        for i in range(1, 7):
            proc &= d[f"P{i}"].to_numpy() == 1
    return base & (d[c].to_numpy(np.float64) >= 0) & proc


def raw_day(path, c):
    """손라벨 GUI 용: 하루 파일에서 채널 c 의 유효 1초 표본 (t [ms], #/s). bin 과 같은 유효 기준(valid_mask)."""
    d, sec = read_day(path)
    ok = valid_mask(d, c)
    return sec[ok].astype(np.int64) * 1000, d[c].to_numpy(np.float64)[ok]


def one_day(path):
    d, sec = read_day(path)
    end = (sec // BIN_S + 1) * BIN_S                         # bin 끝(초): (end-900, end]
    end = np.where(sec % BIN_S == 0, sec, end)               # 끝 시각과 같은 초는 그 bin 에(코어 (lo, hi] 규칙)
    out = {"t_end_ms": None}
    ends = np.unique(end)
    idx = np.searchsorted(ends, end)
    for c in CH:
        v = d[c].to_numpy(np.float64)
        ok = valid_mask(d, c)
        s = np.bincount(idx, weights=np.where(ok, v, 0.0), minlength=len(ends))
        n = np.bincount(idx, weights=ok.astype(float), minlength=len(ends))
        out[c] = np.where(n >= MIN_VALID, s / np.maximum(n, 1), np.nan)
        out[f"n_{c}"] = n.astype(np.int32)
    out["t_end_ms"] = ends.astype(np.int64) * 1000
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = sorted(SRC.rglob("CRAT_L2_SEC_*_V01.TAB"))
    t0 = time.time()
    with Pool(a.workers) as p:
        parts = p.map(one_day, files, chunksize=8)
    df = pd.concat(parts, ignore_index=True)
    # 하루 경계의 bin 은 두 파일에 걸칠 수 있어 합친다(유효 초 가중 평균)
    agg = {}
    for c in CH:
        df[f"s_{c}"] = df[c].fillna(0) * df[f"n_{c}"].where(df[c].notna(), 0)
        df[f"m_{c}"] = df[f"n_{c}"].where(df[c].notna(), 0)
    g = df.groupby("t_end_ms", sort=True)
    res = pd.DataFrame({"t_end_ms": g.size().index.to_numpy(np.int64)})
    for c in CH:
        n_all = g[f"n_{c}"].sum().to_numpy()
        s = g[f"s_{c}"].sum().to_numpy()
        m = g[f"m_{c}"].sum().to_numpy()
        res[c] = np.where(n_all >= MIN_VALID, s / np.maximum(m, 1), np.nan)
        res[f"n_{c}"] = n_all.astype(np.int32)
    out = DATA / "crater_15min.parquet"
    res.to_parquet(out, index=False)
    man = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "n_files": len(files), "first": files[0].name, "last": files[-1].name,
           "n_bins": int(len(res)), "valid_frac": {c: float(res[c].notna().mean()) for c in CH}, "bin_s": BIN_S, "min_valid_s": MIN_VALID,
           "rules": __doc__.split("유효 초")[1].split("Usage")[0].strip(), "seconds": round(time.time() - t0, 1),
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    (DATA / "crater_15min_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    main()
