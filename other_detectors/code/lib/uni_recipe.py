"""The label-free other-orbit transfer recipe (LEO and smooth-background variants, both window-fraction k-of-N), scored on each data set against the NOAA list.
다른 궤도 전이 레시피: 두 레시피 모두 k-of-N(창 비율) 지속, SAMPEX 제외.
  배경(공통)  전날 UTC 하루 log10 중앙값 m·MAD s(uni.background 그대로)
  LEO 레시피  임계 10^(m + max(1.0 s, 0.1)), 진입 = 최근 6 h(24 tick) 중 ≥60 %, 해제 = 최근 2 h(8 tick) 중 ≤20 %, 창 관측 ≥75 %
              — 지속 조건은 Metop-C 개발 선택 운용점과 같은 형식
  비LEO 레시피 임계 10^(m + 0.6), 진입 6 h 중 ≥80 %, 해제 4 h 중 ≤20 %
  선택       uni_switch: 첫 7일 log 계수 스펙트럼 13–15.5 회/일 최대 ÷ 2–45 회/일 중앙값 > 60 → LEO
  비교 열    Metop 운용점 그대로(10^(m + 0.5 s), 6 h 중 60 %, 해제 2 h 중 20 %), 그 자료에서 고른 최고(uni.py 의 격자, 낙관)
  SAMPEX 제외: PET 기록의 궤도 공백이 커서(유효 tick 59 %) 6 h 창 관측 조건을 못 채움(창 지속 F1 0.11, 연속형 0.47).
채점 NOAA 목록 ±24 h. 입력: results/uni_1031/grid.parquet(code/lib/uni.py 를 먼저 돌려 만든다).
Usage (from other_detectors/): python code/lib/uni_recipe.py → results/uni_1031/recipe_1109.{md,csv}
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uni as U  # noqa: E402
import uni_switch as SW  # noqa: E402

DROP = {"SAMPEX"}
LEO_P = (24, 0.6, 8, 0.2)
SMOOTH_P = (24, 0.8, 16, 0.2)
METOP_P = (24, 0.6, 8, 0.2)


def thr_of(z, a, D):
    off = np.maximum(a * np.maximum(z["s"], 0), D)
    return np.where(np.isfinite(z["m"]), np.maximum(10 ** (z["m"] + off), z["floor"]), np.nan)


def run(z, a, D, p):
    thr = thr_of(z, a, D)
    st, en = U.run_rule(z["x"], thr, p[0], p[1], p[2], p[3], 0.75)
    return thr, st, en


def recipe(z, leo):
    return run(z, 1.0, 0.1, LEO_P) if leo else run(z, 0.0, 0.6, SMOOTH_P)


def main():
    g = pd.read_parquet(U.OUT / "grid.parquet")
    rows = []
    for i, s in enumerate(U.SETS):
        name, orbit = s[0], s[1]
        if name in DROP or not Path(s[2]).exists():
            continue
        z = U.load(i)
        t, y = z["te"], z["y"]
        t0 = t[np.flatnonzero(np.isfinite(z["s"]))[0]]
        ratio = SW.orbit_ratio(y[(t >= t0) & (t < t0 + 7 * U.DAY)])
        leo = bool(ratio > SW.THRESH)
        thr, a, b = recipe(z, leo)
        full = U.score(z, thr, a, b)
        mt, ma, mb = run(z, 0.5, 0.0, METOP_P)
        metop = U.score(z, mt, ma, mb)
        alt = None
        if name.startswith("CIRBE"):                       # 고른 레시피와 다른 쪽도 참고로
            at, aa, ab = recipe(z, not leo)
            alt = U.score(z, at, aa, ab)["f1"]
        rows.append(dict(set=name, orbit=orbit, ratio=ratio, recipe="LEO" if leo else "smooth", n_cat=full["n_cat"], metop=metop["f1"],
                         f1=full["f1"], pod=full["pod"], far=full["far"], delay_h=full["delay_h"], other_recipe_f1=alt,
                         own_best=g[g.set == name].f1.max()))
    d = pd.DataFrame(rows)
    d.to_csv(U.OUT / "recipe_1109.csv", index=False)
    L = ["| 자료 | 궤도 | 첫 주 피크비 | 레시피 | NOAA | Metop 운용점 그대로 | 레시피 F1 | POD | FAR | 지연 중앙값 | 다른 레시피 | 자기 최고(낙관) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        oth = "" if pd.isna(r.other_recipe_f1) else f"{r.other_recipe_f1:.2f}"
        L.append(f"| {r.set} | {r.orbit} | {r.ratio:.0f} | {r.recipe} | {r.n_cat} | {r.metop:.2f} | **{r.f1:.2f}** | {r.pod:.2f} | {r.far:.2f} | "
                 f"{r.delay_h:.1f} h | {oth} | {r.own_best:.2f} |")
    (U.OUT / "recipe_1109.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
