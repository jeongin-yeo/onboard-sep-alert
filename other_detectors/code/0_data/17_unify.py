"""Test whether one Rule operating point (threshold D dex above the daily background, N) transfers across nine data sets in different orbits.
운용점 통일 시험: Rule 문턱을 k 대신 '하루 배경 위 D dex'로 정하면(k = D ÷ 그 자료의 하루 흩어짐 s 중앙값) 궤도가 달라도
같은 D, N 하나로 쓸 수 있는가.

근거: Metop-C 를 고위도만 관측하게 가리면 하루 흩어짐 s 가 0.31 → 0.05·0.03 dex 로 줄고 다시 고른 k 가 커져 k × s 가
  0.08–0.10 dex 로 비슷했다. CIRBE PEN(고위도)에도 k = 0.09 ÷ s 를 라벨 없이 적용해 최고값에 가까웠다(gap_cubesat).
  심우주(L2·달·고타원)는 s 가 0.01–0.06 dex 로 원래 작다.
방법(결과를 보기 전에 고정):
  자료 9개: Metop-C omni P6(가림 없음·|λm| ≥ 45°·≥ 60°, 2019–2026), PROBA-1 S14, CIRBE PEN(|λm| ≥ 45°), INTEGRAL S14, Herschel S14,
    Planck S14, LRO CRaTER GOOD. 기간은 지난 시험(apply_tune·gap)과 같음. Rosetta·PSP 는 지구 목록과 맞지 않아 뺌, CSSWE 는 목록 사건에 자료 없음.
  s 중앙값: 자료 전체에서 하루 log10 흩어짐(1.4826·MAD, 하루 유효 tick 8개 이상)의 중앙값. 라벨을 쓰지 않는다.
  격자: D ∈ {0.05, 0.07, 0.09, 0.12, 0.15, 0.2, 0.3, 0.4} dex, N ∈ {3, 5, 8}. 결측 규칙은 bin 1/8(가린 자료만)·하루 배경 1/4·carry 3일.
  채점: 모두 NOAA SWPC 목록 ±24 h(Metop-C 도 같은 목록으로; 손라벨 채점은 code/lib/gap_eval.py).
  통일 선택: 한 자료를 빼고 나머지 8개의 평균 F1 이 가장 큰 (D, N)을 그 자료에 적용(leave-one-out). 자기 자료에서 고른 최고(낙관)와 나란히.
Usage (from other_detectors/): python code/0_data/17_unify.py  → code/lib/results_unify_1023.csv, code/lib/unify_1023.md
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import itertools
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "other_detectors/code/lib")
MULTI = (_EW / "other_detectors")
sys.path.insert(0, str(HERE))
import gap_cubesat as C  # noqa: E402  (AT, G, _tables, median_s)
from operating import Replay, score_arrays, pool, prepare_refs  # noqa: E402

AT, G = C.AT, C.G
D_GRID = [0.05, 0.07, 0.09, 0.12, 0.15, 0.2, 0.3, 0.4]
N_GRID = [3, 5, 8]
SETS = [  # 이름, 궤도, tick 파일, 채널, 시작, 끝
    ("Metop-C", "LEO", MULTI / "data/gap/agg/metop03_omni_p6_none_bf3-4.parquet", "omni_p6", "2019-01-01", "2026-10-01"),
    ("Metop-C |λm|≥45°", "LEO", MULTI / "data/gap/agg/metop03_omni_p6_lat45_bf1-8.parquet", "omni_p6", "2019-01-01", "2026-10-01"),
    ("Metop-C |λm|≥60°", "LEO", MULTI / "data/gap/agg/metop03_omni_p6_lat60_bf1-8.parquet", "omni_p6", "2019-01-01", "2026-10-01"),
    ("PROBA-1", "LEO", MULTI / "data/srem/proba1_15min.parquet", "S14", None, None),
    ("CIRBE |λm|≥45°", "LEO", MULTI / "data/gap/cubesat/cirbe_lat45_bf1-8.parquet", "PEN", None, None),
    ("INTEGRAL", "HEO", MULTI / "data/srem/integral_15min.parquet", "S14", None, None),
    ("Herschel", "L2", MULTI / "data/srem/herschel_15min.parquet", "S14", None, None),
    ("Planck", "L2", MULTI / "data/srem/planck_15min.parquet", "S14", None, None),
    ("CRaTER", "Moon", MULTI / "data/lro_crater/crater_15min.parquet", "GOOD", None, None),
]
_D = {}


def _load(i):
    if i not in _D:
        name, orbit, path, ch, a, b = SETS[i]
        d, te = AT.load_ticks(path, a, b)
        per = (int(te[0]), int(te[-1]))
        refs, exc = prepare_refs(AT.catalogue(per[0], per[1], C.OUT / f"noaa_unify_{i}_{os.getpid()}.csv"), per)
        x = d[ch].to_numpy(np.float64)
        C._G["t"] = te
        s = C.median_s(x, AT.tables("always_on_rule").channels[AT.SLOT].floor)
        _D[i] = dict(te=te, x=x, refs=refs, exc=exc, per=per, s=s)
    return _D[i]


def job(arg):
    i, D, n = arg
    z = _load(i)
    k = D / z["s"]
    G.gapm.RESET_AFTER_TICKS = 3
    G.bgm.MIN_VALID_FRACTION = (1, 4)
    G._CARRY["days"] = 3
    r = AT.run(C._tables(k, n), "always_on_rule", z["te"], z["x"])
    P = pool([score_arrays(Replay(z["te"], z["x"], r["thr"], r["p"]), r["starts"], r["ends"], [], z["refs"], z["exc"], z["per"])], "fsm")
    name, orbit = SETS[i][:2]
    return {"set": name, "orbit": orbit, "s_med_dex": z["s"], "D": D, "n": n, "k": k, "n_cat": int(len(z["refs"])),
            "n_alerts": int(len(r["starts"])), "tp": P["tp"], "fp": P["fp"], "fn": P["fn"],
            "f1": P["strict_f1"] if P["strict_f1"] == P["strict_f1"] else 0.0, "pod": P["strict_pod"], "far": P["strict_far"]}


def main():
    args = list(itertools.product(range(len(SETS)), D_GRID, N_GRID))
    with Pool(4) as p:
        rows = list(p.imap_unordered(job, args, chunksize=6))
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "results_unify_1023.csv", index=False, lineterminator="\n")
    piv = d.pivot_table(index=["D", "n"], columns="set", values="f1")
    L = ["| 자료 | 궤도 | 하루 s 중앙값 | 다른 8개로 고른 (D, N) | 그 k | 통일 F1 | POD | FAR | 자기 최고 F1 (D, N) 낙관 | NOAA |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, orbit, *_ in SETS:
        others = piv.drop(columns=[name]).mean(axis=1)
        D, n = others.idxmax()
        r = d[(d.set == name) & (d.D == D) & (d.n == n)].iloc[0]
        b = d[d.set == name].sort_values(["f1", "pod"], ascending=False).iloc[0]
        L.append(f"| {name} | {orbit} | {r.s_med_dex:.3f} | {D:g}, {n} | {r.k:.1f} | {r.f1:.2f} | {r.pod:.2f} | {r.far:.2f} | {b.f1:.2f} ({b.D:g}, {b.n}) | {r.n_cat} |")
    allmean = piv.mean(axis=1)
    D, n = allmean.idxmax()
    L += ["", f"9개 평균 F1 최대: D {D:g} dex, N {n} (평균 {allmean.max():.2f}). D 별 평균 F1(N 최고): "
          + ", ".join(f"{dv:g}: {allmean.xs(dv, level='D').max():.2f}" for dv in D_GRID)]
    (HERE / "unify_1023.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
