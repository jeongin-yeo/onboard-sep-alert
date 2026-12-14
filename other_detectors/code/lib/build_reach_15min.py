"""Aggregate the REACH L1c dosimeter dose rates (32 sensors x 2 dosimeters, 5 s samples) into one 15-minute tick parquet with a manifest.
REACH 선량계 선량률 → 15분 tick. 다른 검출기 적용 시험용.
입력: data/reach/prelim/<연>/reach_all_l1c_prelim_*.cdf(code/0_data/06_download_reach.py). dose_rate[시각, 센서 32, 선량계 2] [rad/s], 5 초 간격.
선량계 종류(flavor)는 파일의 dosimeter_flavors 에서 읽는다. W = 높은 전자 문턱(1 MeV 증착)의 HiLET 선량계로 전자에 거의 반응하지 않고
  양성자 등가 문턱 10.5 MeV(O'Brien, Looper, Mazur 2019, Aerospace TOR-2019-02016 Table 1). 다른 종류(X, Y, Z, U, V)는 전자도 셈.
유효 표본(결과를 보기 전에 고정): 유한, 0 이상, 채우기 값(−1e31) 아님, obQuality 가 유한하고 비트 1(시험 모드)·2·4(온도 자체 계수)·16(VID 163
  문제)이 없음(8 = 중복 패킷은 씀). 플래그 정의는 Aerospace TOR-2021-01076 2.6 절.
tick: 판정 코어의 resample_batch 그대로(15분 끝 시각 bin, 명목 표본 수 900 s ÷ 5 s = 180 의 3/4 이상, 교정 표본 없음).
출력: data/reach/cache/<파일 이름>.parquet(파일마다, 다시 돌리면 건너뜀), data/reach/reach_15min.parquet(열 v<ID>_<flavor>), _manifest.json
Usage (from other_detectors/): python code/0_data/07_build_reach_15min.py [--workers 6]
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
import re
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
DATA = MULTI / "data" / "reach"
BIN_MS, DT_S = 900_000, 5
NOMINAL = BIN_MS // (DT_S * 1000)
BAD_BITS = 1 | 2 | 4 | 16


def read_cdf(path):
    """L1c 파일 하나 → (t [ms], dose_rate[시각, 센서, 선량계], obQuality[시각, 센서], 센서 ID, flavor 이름표, 원래 간격 [s]). 시각 정렬, 중복 시각 제거."""
    import cdflib
    c = cdflib.CDF(str(path))
    t = cdflib.cdfepoch.to_datetime(c.varget("Epoch")).astype("datetime64[ms]").astype(np.int64)
    # 2026-04-19 ~ 05-09 파일 20개는 변수 이름이 다르다(observations·observation_flavors, sensor_ids 가 'REACH-101' 글자). 단위·배열 모양은 같음.
    zv = c.cdf_info().zVariables
    ids = np.array([int(re.search(r"\d+", str(s)).group()) for s in np.asarray(c.varget("sensor_ids")).ravel()])
    fl = c.varget("dosimeter_flavors" if "dosimeter_flavors" in zv else "observation_flavors")
    d = np.asarray(c.varget("dose_rate" if "dose_rate" in zv else "observations"), np.float64)
    q = np.asarray(c.varget("obQuality"), np.float64)
    del c
    step = float(np.median(np.diff(t))) / 1000.0
    o = np.argsort(t, kind="stable")
    t, d, q = t[o], d[o], q[o]
    keep = np.r_[True, np.diff(t) > 0]
    return t[keep], d[keep], q[keep], ids, fl, step


def column_name(ids, fl, k, f):
    lab = re.search(r"Flavor (\w)", str(fl[k][f]))
    return f"v{ids[k]}_{lab.group(1) if lab else f}"


def valid(v, qk):
    """유효 표본만 남긴 선량률(나머지 NaN): 유한, 0 이상, 채우기 값 아님, obQuality 유한·0 이상·BAD_BITS 없음(모듈 설명)."""
    okq = np.isfinite(qk) & ((np.nan_to_num(qk, nan=-1).astype(np.int64) & BAD_BITS) == 0) & (qk >= 0)
    return np.where(np.isfinite(v) & (v > -1e30) & (v >= 0) & okq, v, np.nan)


def raw(path, name):
    """손라벨 GUI 용: 파일 하나에서 열 name(예 v136_W)의 유효 원표본 (t [ms], 값). tick 과 같은 유효 기준(valid)."""
    t, d, q, ids, fl, _ = read_cdf(path)
    for k in range(d.shape[1]):
        for f in range(d.shape[2]):
            if column_name(ids, fl, k, f) == name:
                v = valid(d[:, k, f], q[:, k])
                ok = np.isfinite(v)
                return t[ok], v[ok]
    return np.empty(0, np.int64), np.empty(0)


def one(path):
    out = DATA / "cache" / (path.stem + ".parquet")
    if out.exists():
        return path.name, "skip", None
    from onboard_detector.resample import resample_batch
    try:
        t, d, q, ids, fl, step = read_cdf(path)
    except Exception as e:
        return path.name, f"bad {e}", None
    lo = (int(t[0]) // BIN_MS + 1) * BIN_MS
    hi = (int(t[-1]) // BIN_MS + 1) * BIN_MS
    res = {}
    for k in range(d.shape[1]):
        for f in range(d.shape[2]):
            v = valid(d[:, k, f], q[:, k])
            r = resample_batch(t, v, np.zeros(len(t), np.int8), BIN_MS, NOMINAL, lo, hi)
            if "t_end_ms" not in res:
                res["t_end_ms"] = r["t_end_ms"]
            res[column_name(ids, fl, k, f)] = r["mean"]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res).to_parquet(out, index=False)
    return path.name, f"ok step {step:.1f}s", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    files = sorted((DATA / "prelim").rglob("*.cdf"))
    with Pool(a.workers) as p:
        res = p.map(one, files, chunksize=4)
    bad = [(n, s) for n, s, _ in res if s.startswith("bad")]
    steps = [s for _, s, _ in res if s.startswith("ok")]
    parts = [pd.read_parquet(DATA / "cache" / (f.stem + ".parquet")) for f in files if (DATA / "cache" / (f.stem + ".parquet")).exists()]
    s = pd.concat(parts, ignore_index=True).sort_values("t_end_ms", kind="stable").drop_duplicates("t_end_ms", keep="first")
    grid = np.arange(int(s.t_end_ms.iloc[0]), int(s.t_end_ms.iloc[-1]) + BIN_MS, BIN_MS, dtype=np.int64)
    s = s.set_index("t_end_ms").reindex(grid)
    s.index.name = "t_end_ms"
    s = s.reset_index()
    cols = sorted(c for c in s.columns if c != "t_end_ms")
    s = s[["t_end_ms"] + cols]
    path = DATA / "reach_15min.parquet"
    s.to_parquet(path, index=False)
    man = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "n_files": len(files), "n_bad_files": len(bad), "bad": bad[:20],
           "first_utc": str(pd.Timestamp(int(grid[0]), unit="ms")), "last_utc": str(pd.Timestamp(int(grid[-1]), unit="ms")),
           "n_ticks": int(len(s)), "nominal_per_bin": NOMINAL, "steps_seen": sorted(set(x.split()[-1] for x in steps))[:10],
           "valid_frac": {c: round(float(s[c].notna().mean()), 4) for c in cols},
           "seconds": round(time.time() - t0, 1), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (DATA / "reach_15min_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k not in ("bad", "valid_frac")}, indent=1))
    print({c: v for c, v in man["valid_frac"].items() if c.endswith("_W")})


if __name__ == "__main__":
    main()
