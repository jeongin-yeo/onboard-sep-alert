"""Build 15-minute tick parquet files for SOHO EPHIN, STEREO-A/B HET and BioSentinel LET from their 1-minute source files.
추가 검출기 15분 tick(다른 궤도 전이 시험). 기존 15분 파일(srem·crater·cirbe·sampex)과 같은 꼴: t_end_ms + 채널 열, 결측 NaN.
  SOHO EPHIN (L1, 1995–2025): data/soho_ephin/sci-YYYY-selected.csv_  1분 SCI 기록(59.953 s 누적, 데드타임 보정됨).
        A = A00–A05 합 ÷ 59.953 [#/s] (앞 검출기 단일 계수율, >~4 MeV 양성자·전자·GCR), B = B00–B05 합 ÷ 59.953.
  STEREO-A / -B HET L1 (heliocentric): data/stereo_het/{ahead,behind}/YYYY/st?_l1_het_*.cdf, 1분 Proton_Flux.
        P14 = 13.6–15.1 MeV 칸, P40 = 40–60 MeV 칸, PSUM = 13.6–40.5 MeV 9칸 합 [#/(cm² sr s MeV)]. 음수(채움값) 결측.
        (P14 한 칸은 조용할 때 0 이 많아 하루 배경이 하한에 붙음 → PSUM 을 쓴다)
  BioSentinel LET (heliocentric, 2022-11–): data/biosentinel/let_lets/YYYY/*.cdf, 1분 Dose_Rate [µGy/min] → DOSE.
  tick: 15분 끝 시각 bin, 유효 표본(유한, > 0; STEREO 플럭스는 0 도 측정값이라 ≥ 0)이 명목(15개)의 3/4(12개) 이상인 bin 의 평균. 그 밖은 NaN.
Usage (from other_detectors/): python code/0_data/13_build_more_15min.py [ephin|ephin_all|sta|stb|bios ...]  (ephin_all = 2014 년 포함)
Output: data/soho_ephin/ephin_15min.parquet(ephin_all 은 ephin_all_15min.parquet), data/stereo_het/sta_15min.parquet, stb_15min.parquet,
        data/biosentinel/bios_15min.parquet (+ _manifest.json)
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

MULTI = (_EW / "other_detectors")
DATA = MULTI / "data"
BIN = 900_000
MIN_OK = 12


def to_ticks(t_ms, cols, allow_zero=False):
    """t_ms(int64) 와 {이름: 값} → 15분 tick DataFrame."""
    tb = (np.asarray(t_ms, np.int64) // BIN) * BIN + BIN
    out = {}
    for name, v in cols.items():
        v = np.asarray(v, float)
        ok = np.isfinite(v) & ((v >= 0) if allow_zero else (v > 0))
        g = pd.DataFrame({"t": tb[ok], "v": v[ok]}).groupby("t")["v"].agg(["mean", "size"])
        out[name] = g["mean"].where(g["size"] >= MIN_OK)
    d = pd.DataFrame(out)
    grid = np.arange(d.index.min(), d.index.max() + BIN, BIN, dtype=np.int64)
    d = d.reindex(grid)
    d.index.name = "t_end_ms"
    return d.reset_index()


def save(d, path, src):
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path, index=False)
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": src, "rows": len(d),
           "valid_frac": {c: float(d[c].notna().mean()) for c in d.columns if c != "t_end_ms"},
           "start": str(pd.to_datetime(d.t_end_ms.iloc[0], unit="ms")), "end": str(pd.to_datetime(d.t_end_ms.iloc[-1], unit="ms"))}
    path.with_name(path.stem + "_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(path.name, man["rows"], man["valid_frac"], man["start"], man["end"], flush=True)


def ephin(full=False):
    """full=False: 논문 숫자의 입력(2014 년 파일이 빠진 내려받기)을 그대로 다시 만든다 → ephin_15min.parquet.
    full=True(전수 점검): 2014 년을 넣은 전체 → ephin_all_15min.parquet."""
    parts = []
    for f in sorted(glob.glob(str(DATA / "soho_ephin" / "sci-*-selected.csv_"))):
        if not full and "sci-2014-" in f:
            continue
        d = pd.read_csv(f, usecols=["Date"] + [f"A0{i}" for i in range(6)] + [f"B0{i}" for i in range(6)])
        t = pd.to_datetime(d.Date, errors="coerce")
        keep = t.notna()
        d, t = d[keep], t[keep]
        a = d[[f"A0{i}" for i in range(6)]].sum(axis=1, min_count=6) / 59.953
        b = d[[f"B0{i}" for i in range(6)]].sum(axis=1, min_count=6) / 59.953
        parts.append(pd.DataFrame({"t": t.astype("int64") // 1_000_000, "A": a, "B": b}))
    x = pd.concat(parts, ignore_index=True).sort_values("t")
    save(to_ticks(x.t.to_numpy(), {"A": x.A.to_numpy(), "B": x.B.to_numpy()}), DATA / "soho_ephin" / ("ephin_all_15min.parquet" if full else "ephin_15min.parquet"),
         "SOHO/EPHIN SCI 1-min, Zenodo 10.5281/zenodo.20526528")


def cdf_series(pattern, var, pick):
    import cdflib
    ts, vs = [], []
    for f in sorted(glob.glob(pattern)):
        try:
            c = cdflib.CDF(f)
            e = cdflib.cdfepoch.to_datetime(c.varget("Epoch"))
            v = np.asarray(c.varget(var), float)
        except Exception as ex:
            print("skip", Path(f).name, repr(ex)[:80], flush=True)
            continue
        ts.append(np.asarray(e, "datetime64[ms]").astype(np.int64))
        vs.append(pick(v))
    return np.concatenate(ts), np.concatenate(vs, axis=0)


def stereo(sc):
    sub = {"sta": "ahead", "stb": "behind"}[sc]
    def pick(v):
        v = np.where(v < 0, np.nan, v)
        return np.column_stack([v[:, 0], v[:, 9], v[:, :9].sum(axis=1)])   # 합: 13.6–40.5 MeV 9칸(하나라도 결측이면 결측)
    t, v = cdf_series(str(DATA / "stereo_het" / sub / "*" / f"{sc}_l1_het_*.cdf"), "Proton_Flux", pick)
    o = np.argsort(t, kind="stable")
    save(to_ticks(t[o], {"P14": v[o, 0], "P40": v[o, 1], "PSUM": v[o, 2]}, allow_zero=True), DATA / "stereo_het" / f"{sc}_15min.parquet", f"STEREO-{sc[-1].upper()} HET L1 Proton_Flux")


def bios():
    t, v = cdf_series(str(DATA / "biosentinel" / "let_lets" / "*" / "biosentinel_let_lets_*.cdf"), "Dose_Rate", lambda v: v)
    o = np.argsort(t, kind="stable")
    save(to_ticks(t[o], {"DOSE": v[o]}), DATA / "biosentinel" / "bios_15min.parquet", "BioSentinel LET Dose_Rate")


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["ephin", "sta", "stb", "bios"]
    for j in jobs:
        {"ephin": ephin, "ephin_all": lambda: ephin(True), "sta": lambda: stereo("sta"), "stb": lambda: stereo("stb"), "bios": bios}[j]()
