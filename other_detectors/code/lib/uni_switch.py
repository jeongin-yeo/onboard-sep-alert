"""Choose the LEO or smooth-background recipe automatically from the orbital-period spectral peak of the first 7 days of each tick series.
레시피 자동 선택: 첫 7일(배경이 처음 생긴 날부터) 15분 log 계수율의 궤도 주기 피크로 저궤도 / 매끄러운 배경 레시피를 고른다.
  지표 = max |FFT|² (13.0–15.5 회/일) ÷ median |FFT|² (2–45 회/일, 그 띠 제외). 결측은 선형 보간(유효 30% 미만이면 판단 안 함).
  문턱 60(결과를 보고 정함: 저궤도 125–650, 그 밖 2–30). 연도별 첫 주(1년 간격)도 같은 쪽인지 함께 본다.
  선택된 레시피로 F1 을 낸다(recipe_f1: 저궤도 쪽은 5 tick 연속 진입·해제 — uni_recipe.py 의 창 비율 지속 레시피와는 다르다).
  orbit_ratio()·THRESH 는 다른 스크립트(uni_recipe, uni_more, recipe_core, code/1_eval/*)도 불러 쓴다.
Usage (from other_detectors/): python code/lib/uni_switch.py → results/uni_1031/switch.{md,csv}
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

THRESH = 60.0


def orbit_ratio(y):
    ok = np.isfinite(y)
    if ok.mean() < 0.3:
        return np.nan
    yi = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    yi = yi - yi.mean()
    P = np.abs(np.fft.rfft(yi)) ** 2
    f = np.fft.rfftfreq(len(yi), d=1 / 96)
    band = (f >= 13.0) & (f <= 15.5)
    ref = (f >= 2) & (f <= 45) & ~band
    return float(P[band].max() / np.median(P[ref]))


def recipe_f1(z, leo):
    off = np.maximum(1.0 * np.maximum(z["s"], 0), 0.1) if leo else np.full(len(z["m"]), 0.6)
    thr = np.where(np.isfinite(z["m"]), np.maximum(10 ** (z["m"] + off), z["floor"]), np.nan)
    a, b = U.run_rule(z["x"], thr, 5, 1.0, 5, 0.0, 0.75) if leo else U.run_rule(z["x"], thr, 24, 0.8, 16, 0.2, 0.75)
    return U.score(z, thr, a, b)


def main():
    rows = []
    for i, s in enumerate(U.SETS):
        if not Path(s[2]).exists():
            continue
        z = U.load(i)
        t, y = z["te"], z["y"]
        t0 = t[np.flatnonzero(np.isfinite(z["s"]))[0]]
        r0 = orbit_ratio(y[(t >= t0) & (t < t0 + 7 * U.DAY)])
        yearly = [orbit_ratio(y[(t >= a) & (t < a + 7 * U.DAY)]) for a in np.arange(t0, t[-1] - 7 * U.DAY, 365 * U.DAY)]
        leo = bool(r0 > THRESH)
        sc = recipe_f1(z, leo)
        rows.append(dict(set=s[0], orbit=s[1], ratio_first_week=r0, ratio_yearly_min=np.nanmin(yearly), ratio_yearly_max=np.nanmax(yearly),
                         recipe="저궤도" if leo else "매끄러운", f1=sc["f1"], pod=sc["pod"], far=sc["far"], n_cat=sc["n_cat"]))
    d = pd.DataFrame(rows)
    d.to_csv(U.OUT / "switch.csv", index=False)
    L = ["| 자료 | 궤도 | 첫 주 피크비 | 연도별 첫 주 (최소–최대) | 고른 레시피 | F1 | POD | FAR | NOAA |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        L.append(f"| {r.set} | {r.orbit} | {r.ratio_first_week:.1f} | {r.ratio_yearly_min:.1f}–{r.ratio_yearly_max:.1f} | {r.recipe} | {r.f1:.2f} | "
                 f"{r.pod:.2f} | {r.far:.2f} | {r.n_cat} |")
    (U.OUT / "switch.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
