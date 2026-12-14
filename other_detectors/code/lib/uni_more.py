"""Apply the unchanged other-orbit recipe to two more detectors (REACH dosimeter, GPS CXD) and write recipe_more.{md,csv}.
다른 검출기 추가: REACH 선량계(Iridium NEXT, 저궤도)와 GPS CXD(GNSS 위성, 중궤도)에 다른 궤도 레시피를 그대로 적용.
레시피·선택·채점은 uni_recipe 와 같다(첫 7일 궤도 스펙트럼 피크비 > SW.THRESH 이면 LEO 레시피, 아니면 매끄러운 레시피, NOAA 목록 ±24 h).
11개 표(recipe_1109, 원고 숫자)는 건드리지 않는다: SETS 에 이 파일에서만 붙여 돌린다.
채널·위성 고르기(결과를 보기 전에 고정)
  REACH  선량계 W(전자에 거의 무반응, 양성자 등가 문턱 10.5 MeV, build_reach_15min.py). W 를 실은 14기 가운데 유효 tick 비율이 가장 높은 1기를
         '그 검출기' 로 쓰고, 나머지 W 13기는 같은 레시피를 돌린 분포로만 보인다.
  GPS    ns56(CXD 위성 가운데 기록이 가장 김) P2(공칭 10–50 MeV 양성자, 전자 반응이 알려진 P3 제외), build_gps_15min.py.
덧붙임: 탑재 C 코어(svc_host, recipe_core_1118 과 같은 표)로 같은 경보가 나오는지, 자료가 있는 사건만 센 검출률(사건 begin −2 d ~ +5 d 의
  유효 tick ≥ 90 %).
add_sets() 는 다른 스크립트(code/1_eval/10, 13, 14, 16)도 불러 쓴다.
Usage (from other_detectors/): python code/lib/uni_more.py   → results/uni_1031/recipe_more.{md,csv}, reach_w_pods.csv
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_core as RC  # noqa: E402
import uni as U  # noqa: E402
import uni_recipe as R  # noqa: E402
import uni_switch as SW  # noqa: E402

REACH = U.MULTI / "data" / "reach" / "reach_15min.parquet"
GPS = U.MULTI / "data" / "gps" / "ns56_15min.parquet"
H = 3_600_000
END = "2026-10-01"   # NOAA 목록 스냅숏(sep_page_20260930)까지만 채점, Metop-C 시험 계열과 같은 끝


def covered_pod(z, st):
    """사건 begin −2 d ~ +5 d 에 유효 tick ≥ 90 % 인 NOAA 사건만: 경보 시작이 begin ±24 h 안이면 검출."""
    te, x = z["te"], z["x"]
    ok = np.isfinite(x)
    starts = te[np.asarray(st, int)] if len(st) else np.array([], np.int64)
    n = hit = 0
    for b in z["refs"].onset_ms.to_numpy(np.int64):
        k = (te > b - 2 * U.DAY) & (te <= b + 5 * U.DAY)
        if k.sum() < 600 or ok[k].mean() < 0.9:
            continue
        n += 1
        hit += bool(np.any(np.abs(starts - b) <= 24 * H))
    return n, hit


def one(i, core=True):
    name = U.SETS[i][0]
    z = U.load(i)
    te, y = z["te"], z["y"]
    t0 = te[np.flatnonzero(np.isfinite(z["s"]))[0]]
    ratio = SW.orbit_ratio(y[(te >= t0) & (te < t0 + 7 * U.DAY)])
    leo = bool(ratio > SW.THRESH)
    thr, st, en = R.recipe(z, leo)
    f = U.score(z, thr, st, en)
    mt, ma, mb = R.run(z, 0.5, 0.0, R.METOP_P)
    n_cov, hit_cov = covered_pod(z, st)
    dur = (np.minimum(en, len(te)) - st) / 96 if len(st) else np.array([0.0])
    row = dict(set=name, orbit=U.SETS[i][1], start=str(pd.Timestamp(int(te[0]), unit="ms").date()), end=str(pd.Timestamp(int(te[-1]), unit="ms").date()),
               valid=z["valid"], ratio=ratio, recipe="LEO" if leo else "smooth", n_cat=f["n_cat"], metop=U.score(z, mt, ma, mb)["f1"],
               f1=f["f1"], pod=f["pod"], far=f["far"], tp=f["tp"], fp=f["fp"], fn=f["fn"], delay_h=f["delay_h"], n_alerts=len(st),
               max_alert_d=float(dur.max()), n_covered=n_cov, pod_covered=hit_cov / n_cov if n_cov else np.nan)
    if core:
        a, D, (n, q, ne, qe) = (1.0, 0.1, R.LEO_P) if leo else (0.0, 0.6, R.SMOOTH_P)
        cfg = RC.WORK / f"more{i}.bin"
        RC.table(cfg, 3, floor=float(z["floor"]), k=a, offset_min=D, bg_min_frac=0.25, bg_carry_days=3,
                 entry_n=n, entry_q=q, release_n=ne, release_q=qe, obs=0.75)
        o = RC.core(f"more{i}", cfg, te, z["x"])
        sc, ec = RC.episodes(o["state"])
        row["core_same"] = bool(len(sc) == len(st) and np.array_equal(sc, st) and np.array_equal(np.minimum(ec, len(te)), np.minimum(en, len(te))))
        row["core_f1"] = U.score(z, o["thr"], sc, np.minimum(ec, len(te)))["f1"]
    return row


def add_sets(all_pods=True):
    """SETS 에 새 자료를 붙이고 [(SETS 번호, 표에 쓰는 1기인가)] 를 돌려준다. REACH W 는 유효 tick 비율 순(첫째 = 표의 1기)."""
    out = []
    if REACH.exists():
        cols = [c for c in pd.read_parquet(REACH).columns if c.endswith("_W")]
        valid = pd.read_parquet(REACH, columns=cols).notna().mean().sort_values(ascending=False)
        for k, c in enumerate(valid.index if all_pods else valid.index[:1]):
            U.SETS.append((f"REACH-{c[1:4]} W", "LEO", REACH, c, None, END, "dosimeter W, >10.5 MeV p"))
            out.append((len(U.SETS) - 1, k == 0))
    if GPS.exists():
        U.SETS.append(("GPS ns56 P2", "MEO (GNSS)", GPS, "P2", None, END, "CXD P2 10–50 MeV"))
        out.append((len(U.SETS) - 1, True))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    RC.WORK = Path(tempfile.mkdtemp(prefix="more_"))
    rows, pods = [], []
    for i, pick in add_sets():
        is_reach = U.SETS[i][0].startswith("REACH")
        r = one(i, core=pick)
        r["pick"] = pick
        if is_reach:
            pods.append(r)
        if pick:
            rows.append(r)
        print(r, flush=True)
    out = U.OUT
    pd.DataFrame(rows).to_csv(out / "recipe_more.csv", index=False)
    if pods:
        pd.DataFrame(pods).to_csv(out / "reach_w_pods.csv", index=False)
    L = ["| 자료 | 궤도 | 기간 | 유효 tick | 첫 주 피크비 | 레시피 | NOAA | Metop 운용점 그대로 | 레시피 F1 | POD | FAR | 지연 중앙값 | "
         "자료 있는 사건 검출 | 최장 경보 | C 코어 같음 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['set']} | {r['orbit']} | {r['start']} – {r['end']} | {100 * r['valid']:.0f} % | {r['ratio']:.0f} | {r['recipe']} | {r['n_cat']} | "
                 f"{r['metop']:.2f} | **{r['f1']:.2f}** | {r['pod']:.2f} | {r['far']:.2f} | {r['delay_h']:.1f} h | "
                 f"{r['pod_covered']:.2f} ({r['n_covered']}) | {r['max_alert_d']:.1f} d | {'예' if r.get('core_same') else '아니오'} |")
    if pods:
        f1s = np.array([p["f1"] for p in pods])
        L += ["", f"REACH W 선량계 {len(pods)}기 같은 레시피: F1 중앙값 {np.median(f1s):.2f}, 범위 {f1s.min():.2f}–{f1s.max():.2f} "
              f"(유효 tick {100 * min(p['valid'] for p in pods):.0f}–{100 * max(p['valid'] for p in pods):.0f} %), 표의 1기 = 유효 tick 최대."]
    (out / "recipe_more.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
