"""Re-select the other-orbit Rule recipe (one per orbit class) on the common operating-point grid over all data sets and check it against the onboard C core.
다른 궤도 레시피를 세 방식 공통 격자로 다시 고른다(자료 11개를 모두 쓴다).
  자료   uni.SETS 의 11개(SAMPEX 제외, uni_recipe.DROP), NOAA 목록(±24 h)으로 채점.
  배경   탑재 C 코어 v4 배경(opselect.zseries: 배포 표의 통일 결측 규칙 GAP_V4) — 10_transfer_hand 의 Rule 튜닝과 같음.
  격자   opselect.GRID 의 Rule 부분(k × 진입 창 × q_s × 해제 창 × q_e) + 최소 여유 D ∈ DGRID — Metop-C·센서 3개 전이와 같은 select_rule_grid.
         D 를 격자에 넣는 까닭: D 0 만으로는 smooth 자료(하루 s 가 아주 작음)에서 k 끝값 2 로도 여유가 모자라 Herschel 자기 최고 0.698 < 고정 레시피(uni_recipe) 0.818.
         임계 10^(m + max(k·s, D)) = 탑재 코어 offset_min.
  분류   첫 7일 궤도 주기 피크비(uni_switch.orbit_ratio > THRESH → LEO, 아니면 smooth) — 고정 레시피와 같음.
  선택   분류마다, 그 분류 자료들의 F1 평균(F1 없으면 0)이 가장 큰 조합 하나. 같으면 opselect.ORDER(오경보 합 → 짧은 창 …).
         11개 전부로 고른다(시험 센서 PROBA-1·CRaTER 를 빼지 않음). 그래서 이 표의 레시피 F1 은 자기 자료가 섞인 값.
  비교   고정 레시피(OLD: LEO k 1·D 0.1·360분 중 60 %·해제 120분 중 ≤ 20 %, smooth k 0·D 0.6·360분 중 80 %·해제 240분 중 ≤ 20 %)를
         같은 엔진·같은 채점(score_wins)으로, 자기 자료 최고(낙관)도 나란히.
  확인   고른 레시피를 탑재 C 코어(svc_host, 배포 표 + GAP_V4)로 자료마다 돌려 엔진과 경보 시작이 같은지.
출력: results/uni_1031/recipe_grid_<실행 시작 HEAD>/ {grid_<자료>.csv, grid_all.csv, recipe.json, summary.csv, summary.md}
      (<실행 시작 HEAD> = git rev-parse --short HEAD; git 저장소가 아니면 빈 문자열이 된다)
Usage (from other_detectors/): python code/1_eval/16_recipe_common_grid.py [--workers 20] [--sets Herschel,Planck]
      그 밖의 선택 인자(--with-more, --with-all, --with-far, --class-by, --grid-dir, --select-min-f1, --select-min-events)는 --help 를 본다.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import engine_v4 as V4  # noqa: E402
import kofn_rule as KR  # noqa: E402
import opselect as OS  # noqa: E402
import recipe_core as RC  # noqa: E402
import uni as U  # noqa: E402
import uni_recipe as R  # noqa: E402
import uni_switch as SW  # noqa: E402

OLD = {"LEO": dict(k=1.0, D=0.1, T=15 * R.LEO_P[0], q=R.LEO_P[1], Te=15 * R.LEO_P[2], qe=R.LEO_P[3]),
       "smooth": dict(k=0.0, D=0.6, T=15 * R.SMOOTH_P[0], q=R.SMOOTH_P[1], Te=15 * R.SMOOTH_P[2], qe=R.SMOOTH_P[3])}
DGRID = (0.0, 0.1, 0.3, 0.6)
RGRID = dict(OS.GRID, D=DGRID)
KEY = ["k", "D", "T", "q", "Te", "qe"]


def engine(x, m, s, floor, op, D=0.0):
    """rule_engine_episodes 와 같은 식에 최소 여유 D 만(고정 레시피 비교용): 임계 10^(m + max(k·s, D))."""
    thr = np.where(np.isfinite(m), np.maximum(10 ** (m + np.maximum(op["k"] * np.maximum(s, 0), D)), floor), np.nan)
    n, ne = int(op["T"]) // 15, int(op["Te"]) // 15
    valid = np.isfinite(x) & np.isfinite(thr)
    return V4.run_kofn_v4(x, thr, KR.roll(valid, n), KR.roll(valid & (x >= thr), n), n, op["q"], ne, op["qe"], V4.missing_run(x))


def core_starts(work, tag, floor, te, x, op):
    cfg = Path(work) / f"{tag}_rule.bin"
    RC.table(cfg, 3, floor=float(floor), k=float(op["k"]), offset_min=float(op["D"]), **OS.GAP_V4,
             entry_n=int(op["T"]) // 15, entry_q=float(op["q"]), release_n=int(op["Te"]) // 15, release_q=float(op["qe"]))
    o = RC.core(f"{tag}_rule", cfg, te, x)
    return RC.episodes(o["state"])[0]


def orbit_class(orbit):
    """궤도 종류로 레시피 분류: 방사선대를 궤도 주기마다 지나는 LEO·MEO = 궤도형(키 'LEO'), 그 밖(HEO·L1·L2·달·태양 궤도) = smooth."""
    return "LEO" if orbit == "LEO" or orbit.startswith("MEO") else "smooth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--sets", default="", help="쉼표로 일부 자료만(시험용)")
    ap.add_argument("--with-more", action="store_true",
                    help="11개에 uni_more 자료(GPS ns56 P2, REACH 1기)를 더함(GPS 를 레시피 재료에 넣음) → 결과는 with_more/ 아래")
    ap.add_argument("--with-all", action="store_true",
                    help="--with-more 에 더해 지구 근처 자료 전부: SEM-2 전체 기록 7기(Metop-A/B, NOAA-15–19), SAMPEX PET, CSSWE, AeroCube-6 A·B "
                         "(레시피 전에 자료마다 NOAA 로 튜닝한 운용점을 모두 보기) → with_all/")
    ap.add_argument("--with-far", action="store_true",
                    help="--with-all 에 더해 지구에서 먼 두 자료: Rosetta SREM S14(2004–2016, 행성간, 다른 SREM 자료와 같은 채널), "
                         "Parker Solar Probe EPI-Hi HET H15(≥14.7 MeV 양성자 합, 2018–, 0.05–1 AU; NOAA >10 MeV 에 가장 가까운 채널) — 결과 보기 전에 고정. "
                         "NOAA 목록(지구 근처)과 비교 의미가 약한 것을 알고 넣음(가진 자료 29개 전부. MAVEN 은 하루치, "
                         "ELFIN A·B 는 15분 tick 이 없어 뺌) → with_all_far/")
    ap.add_argument("--class-by", choices=("ratio", "orbit"), default="ratio",
                    help="ratio = 첫 7일 궤도 주기 피크비(기본), orbit = 궤도 종류(LEO·MEO = 궤도형 'LEO', 그 밖 smooth)")
    ap.add_argument("--grid-dir", default="",
                    help="자료별 격자표(grid_<자료>.csv)를 둔 폴더, 상대 경로는 other_detectors 기준(기본 results/uni_1031/recipe_grid_<실행 시작 HEAD>). "
                         "앞 실행의 격자표(자료마다 23,520 조합)를 HEAD 가 바뀐 뒤의 실행에서 다시 쓸 때 — "
                         "격자표는 자료·격자·코어 v4 배경에만 달려 있고 분류·묶음과 무관함. 출력(요약·레시피)은 이 폴더가 아니라 recipe_grid_<실행 시작 HEAD> 에 "
                         "(앞 실행의 요약을 덮어쓰지 않게), 이 폴더에 없는 자료의 격자표도 거기에 새로 씀")
    ap.add_argument("--select-min-f1", type=float, default=None,
                    help="레시피를 고를 때만 뺄 자료: 자기 최고 F1(1단계 own_f1)이 이 값 미만. 뺀 자료도 레시피로 채점은 함. "
                         "약한 자료는 빼고 레시피를 만들 때 — 기준 0.5(1단계 결과를 보고, 묶음 결과 전에 정함)")
    ap.add_argument("--select-min-events", type=int, default=0,
                    help="레시피를 고를 때만 뺄 자료: NOAA 사건 수가 이 값 미만(쓴 값 5 — STEREO-B 는 사건 2개)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")      # 요약 표의 '—' 가 cp949 콘솔에서 UnicodeEncodeError 를 내지 않게
    a.with_all = a.with_all or a.with_far
    head =subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=_EW).stdout.strip()
    base = U.OUT / f"recipe_grid_{head}" / ("part_" + re.sub(r"\W+", "_", a.sets) if a.sets else "")
    gdir = base                                                      # 격자표 읽는 곳(새로 계산한 격자표는 늘 base 에 씀)
    if a.grid_dir:
        # 상대 경로는 other_detectors 기준(kofn_tcn 이 import 때 작업 폴더를 sem2 로 바꾸므로(os.chdir) 현재 폴더 기준으로 두면 엉뚱한 곳을 가리킨다).
        # 격자표를 못 찾으면 조용히 처음부터 다시 계산하지 않고 멈춘다(Metop-C 하나에 약 800 s)
        gdir = Path(a.grid_dir) if Path(a.grid_dir).is_absolute() else U.MULTI / a.grid_dir
        if not any(gdir.glob("grid_*.csv")):
            raise SystemExit(f"--grid-dir 에 격자표(grid_*.csv)가 없음: {gdir}")
    out = base / "orbit_class" if a.class_by == "orbit" else base     # 격자표는 분류와 무관해 base 것을 다시 씀
    if a.with_more or a.with_all:
        import uni_more as UM
        UM.add_sets(all_pods=False)
        out = out / ("with_all_far" if a.with_far else "with_all" if a.with_all else "with_more")
    select = a.select_min_f1 is not None or a.select_min_events > 0
    if select:
        out = out / f"select_f1_{a.select_min_f1 if a.select_min_f1 is not None else 0:g}_ev_{a.select_min_events}"
    if a.with_all:
        M = U.MULTI / "data"
        for f, nm in (("metop02", "Metop-A"), ("metop01", "Metop-B"), ("noaa15", "NOAA-15"), ("noaa16", "NOAA-16"), ("noaa17", "NOAA-17"),
                      ("noaa18", "NOAA-18"), ("noaa19", "NOAA-19")):
            U.SETS.append((nm, "LEO", M / "poes" / "ticks" / f"{f}_omni_p6_15min.parquet", "omni_p6", None, None, "SEM-2 omni P6, full record"))
        U.SETS.append(("CSSWE |λm|≥45°", "LEO", M / "gap" / "cubesat" / "csswe_lat45_bf1-8.parquet", "P1", None, None, "REPTile P1, high latitude"))
        U.SETS.append(("AeroCube-6 A", "LEO", M / "aerocube" / "ac6a_15min.parquet", "dos3", None, None, "dosimeter dos3 >12 MeV p"))
        U.SETS.append(("AeroCube-6 B", "LEO", M / "aerocube" / "ac6b_15min.parquet", "dos3", None, None, "dosimeter dos3 >11 MeV p"))
    if a.with_far:
        U.SETS.append(("Rosetta", "helio (deep space)", M / "srem" / "rosetta_15min.parquet", "S14", None, None, "SREM S14, interplanetary"))
        U.SETS.append(("Parker Solar Probe", "helio (inner)", M / "psp" / "psp_15min.parquet", "H15", None, None, "EPI-Hi HET >=14.7 MeV p"))
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    want = [w.strip() for w in a.sets.split(",") if w.strip()]
    info, grids = [], []
    for i, s in enumerate(U.SETS):
        name = s[0]
        if (name in R.DROP and not a.with_all) or (want and name not in want):
            continue
        t0 = time.time()
        z = U.load(i)
        te, x, floor = z["te"].astype(np.int64), z["x"].astype(float), float(z["floor"])
        ts = te[np.flatnonzero(np.isfinite(z["s"]))[0]]
        ratio = float(SW.orbit_ratio(z["y"][(te >= ts) & (te < ts + 7 * U.DAY)]))
        cls = ("LEO" if ratio > SW.THRESH else "smooth") if a.class_by == "ratio" else orbit_class(s[1])
        _, o = OS.zseries(dict(te=te, x=x, floor=floor), work)
        m, sd = o["m"], o["s"]
        refs, wins = z["refs"], [z["per"]]
        gf = gdir / ("grid_" + re.sub(r"\W+", "_", name) + ".csv")
        n_full = len(RGRID["k"]) * len(RGRID["D"]) * len(RGRID["win"]) ** 2 * len(RGRID["q_s"]) * len(RGRID["q_e"])
        if gf.exists() and len(pd.read_csv(gf)) == n_full:             # 끊긴 실행 이어 하기: 그 자료의 격자표가 다 있으면 다시 계산하지 않음
            g = pd.read_csv(gf).assign(cls=cls)
            print(f"  {name}: 격자표 있음, 다시 쓰지 않음 ({gf})", flush=True)
        else:
            _, g = OS.select_rule_grid(a.workers, te, x, m, sd, floor, refs, wins, grid=RGRID)
            g = g.assign(set=name, cls=cls)
            base.mkdir(parents=True, exist_ok=True)
            g.to_csv(base / gf.name, index=False, lineterminator="\n")
        grids.append(g)
        old = OS.score_wins(te, engine(x, m, sd, floor, OLD[cls], OLD[cls]["D"])[0], refs, wins)
        info.append(dict(set=name, cls=cls, ratio=ratio, n_events=int(len(refs)), te=te, x=x, m=m, s=sd, floor=floor, refs=refs, wins=wins,
                         own={c: float(g.iloc[0][c]) for c in KEY}, own_f1=float(g.f1.iloc[0]), old=old))
        print(f"[{time.strftime('%H:%M:%S')}] {name} ({cls}, 피크비 {ratio:.0f}, 사건 {len(refs)}): 자기 최고 F1 {g.f1.iloc[0]:.3f}, "
              f"고정 레시피 F1 {old['f1']:.3f}, {time.time() - t0:.0f}s", flush=True)
    G = pd.concat(grids, ignore_index=True)
    G.to_csv(out / "grid_all.csv", index=False, lineterminator="\n")
    weak = {d["set"]: dict(own_f1=d["own_f1"], n_events=d["n_events"]) for d in info
            if (a.select_min_f1 is not None and d["own_f1"] < a.select_min_f1) or d["n_events"] < a.select_min_events}
    if select:
        print(f"레시피 고를 때 뺌({len(weak)}개): " + ", ".join(f"{k}(F1 {v['own_f1']:.3f}, 사건 {v['n_events']})" for k, v in weak.items()), flush=True)
    recipes = {}
    for cls, gall in G.groupby("cls"):
        gc = gall[~gall.set.isin(weak)]
        if gc.empty:                                                   # 분류 전부가 약한 자료면 그 분류는 전부로
            gc = gall
        n = gc.set.nunique()
        agg = gc.assign(f1=gc.f1.fillna(0)).groupby(KEY).agg(f1=("f1", "mean"), fp=("fp", "sum"), f1_min=("f1", "min"), n=("set", "nunique")).reset_index()
        assert (agg.n == n).all()
        b = OS._order(agg).iloc[0]
        recipes[cls] = dict({c: (float(b[c]) if c in ("k", "D", "q", "qe") else int(b[c])) for c in KEY}, mean_f1=float(b.f1), min_f1=float(b.f1_min),
                            sets=sorted(gc.set.unique()), excluded=sorted(set(gall.set) - set(gc.set)))
    rows = []
    for d in info:
        op = recipes[d["cls"]]
        st, _ = engine(d["x"], d["m"], d["s"], d["floor"], op, op["D"])
        sc = OS.score_wins(d["te"], st, d["refs"], d["wins"])
        cs = core_starts(work, f"set{len(rows)}", d["floor"], d["te"], d["x"], op)
        same = bool(len(cs) == len(st) and np.array_equal(np.asarray(cs, int), np.asarray(st, int)))
        rows.append(dict(set=d["set"], cls=d["cls"], ratio=d["ratio"], n_events=d["n_events"],
                         new_f1=sc["f1"], new_tp=sc["tp"], new_fp=sc["fp"], new_fn=sc["fn"], new_delay_h=sc["delay_h"],
                         old_f1=d["old"]["f1"], old_tp=d["old"]["tp"], old_fp=d["old"]["fp"], old_fn=d["old"]["fn"], old_delay_h=d["old"]["delay_h"],
                         own_f1=d["own_f1"], own_op=json.dumps(d["own"]), in_select=d["set"] in op["sets"],
                         engine_core_same=same, alerts_engine=len(st), alerts_core=len(cs)))
    S = pd.DataFrame(rows)
    S.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    (out / "recipe.json").write_text(json.dumps(dict(commit=head, class_by=a.class_by, grid={c: RGRID[c] for c in ("k", "D", "win", "q_s", "q_e")},
                                                     select=dict(min_f1=a.select_min_f1, min_events=a.select_min_events, excluded=weak),
                                                     grid_dir=str(gdir), old=OLD, new=recipes), indent=1, ensure_ascii=False), encoding="utf-8")
    fmt = lambda r: f"k {r['k']:g}, D {r['D']:g}, 진입 {r['T']}분 중 {100 * r['q']:.0f} %, 해제 {r['Te']}분 중 ≤ {100 * r['qe']:.0f} %"
    L = [f"# 공통 격자 레시피 ({head})", ""]
    for cls in recipes:
        r = recipes[cls]
        L.append(f"- {cls} 새 레시피: {fmt(r)} — 고른 자료 {len(r['sets'])}개 평균 F1 {r['mean_f1']:.3f}, 최저 {r['min_f1']:.3f}"
                 + (f" (고를 때 뺌: {', '.join(r['excluded'])})" if r["excluded"] else ""))
        if cls in OLD:
            o = OLD[cls]
            L.append(f"  - 옛 레시피: {fmt(o)}")
    L += ["", "| 자료 | 분류 | 사건 | 옛 레시피 F1 (TP/FP/FN) | 새 레시피 F1 (TP/FP/FN) | 새 지연(h) | 자기 최고 F1 | 코어 = 엔진 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        L.append(f"| {r.set} | {r.cls} | {r.n_events} | {r.old_f1:.3f} ({r.old_tp}/{r.old_fp}/{r.old_fn}) | {r.new_f1:.3f} ({r.new_tp}/{r.new_fp}/{r.new_fn}) | "
                 f"{r.new_delay_h:.1f} | {r.own_f1:.3f}{'' if r.in_select else ' (고를 때 뺌)'} | {'예' if r.engine_core_same else '아니오'} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
