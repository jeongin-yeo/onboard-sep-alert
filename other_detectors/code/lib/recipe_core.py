"""Run the other-orbit Rule recipe through the onboard C core (svc_host) on each 15-minute tick series and compare it with the Python evaluation engine.
다른 궤도 레시피를 탑재 C 코어의 표로 돌린다.
코어에 최소 여유 D(offset_min)·배경 최소 비율(bg_min_frac)·배경 이월(bg_carry_days)이 있으므로, 레시피(uni_recipe)를 표 하나로
적어 C 코어(svc_host, 보드와 같은 -DSEP_MAX_BG_DAYS=1)에 각 자료의 15분 tick 을 넣고
  (1) 평가 엔진(uni_recipe.recipe)의 경보 구간·임계와 tick 마다 같은지, 같은 채점(NOAA ±24 h)의 F1 이 같은지
  (2) 같은 코어로 Metop 운용점 그대로(Rule 창 · 상시 TCN 창 · Rule-gated, 재학습 없음)를 돌린 F1 — TCN 다른 검출기 전이(현행 운용점)
를 낸다. 운용점 그대로의 floor 는 Metop 1계수 해상도가 다른 검출기 단위에 맞지 않아 레시피와 같은 자료별 floor 로 바꾼다(다른 값은 그대로).
SAMPEX 는 제외(uni_recipe.DROP).
table()·core()·episodes() 는 다른 스크립트(code/1_eval/04, 05, 10, 11, 13, 14, 16)도 불러 쓴다. svc_host.exe 는
sem2/code/mcu/px4_sep_core_bench/work/ 에 미리 빌드되어 있어야 한다.
Usage (from other_detectors/): python code/lib/recipe_core.py   → results/uni_1031/recipe_core_1118.{json,md}
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uni as U  # noqa: E402
import uni_recipe as R  # noqa: E402
import uni_switch as SW  # noqa: E402

BENCH = (_EW / "sem2/code/mcu/px4_sep_core_bench")
EXE = BENCH / "work" / "svc_host.exe"
WORK = U.OUT / "core_1118"
REC = np.dtype([("t", "<i8"), ("x", "<f8"), ("m", "<f8"), ("s", "<f8"), ("thr", "<f8"), ("p", "<f8"),
                ("state", "i1"), ("gate", "i1"), ("ran", "i1"), ("zf", "i1")])


OLD_GAP = {"bg_carry_days": 0, "expire": 0}   # 배포 표(sep_tables.h)에는 통일 결측 규칙이 켜져 있다 → 여기 기본값은 그 규칙을 끈 표(recipe_core_1118 결과 재현)


def _svc(args):
    """svc_host 한 번 실행. 긴 실행 도중 드물게 stderr 없이 실패하는 일이 있어(바로 다시 돌리면 정상)
    종료 코드·stdout 도 남기고 한 번만 다시 시도한다(표 쓰기·tick 실행은 같은 입력이면 같은 출력이라 다시 해도 결과가 같음)."""
    for k in range(2):
        r = subprocess.run(args, capture_output=True, text=True)
        if not r.returncode:
            return r
        msg = f"svc_host {args[1]} 실패(종료 코드 {r.returncode}) stderr={r.stderr.strip()!r} stdout={r.stdout.strip()[-500:]!r}"
        if k == 0:
            print(f"[경고] {msg} — 2초 뒤 한 번 다시", flush=True)
            time.sleep(2)
    raise RuntimeError(msg)


def table(path, base, **kv):
    """배포 표 base 에서 칸을 바꾼 표. 통일 결측 규칙 칸(bg_carry_days, expire, freeze_max)은 주지 않으면 0(통일 결측 규칙을 끈 표)."""
    kv = {**OLD_GAP, **({"freeze_max": 0} if base == 2 else {}), **kv}
    _svc([str(EXE), "cfgx", str(base), str(path)] + [f"{k}={v!r}" for k, v in kv.items()])


def core(tag, cfg, te, x):
    fi, fo = WORK / f"{tag}_ticks.bin", WORK / f"{tag}_out.bin"
    a = np.empty(len(te), dtype=[("t", "<i8"), ("x", "<f8")])
    a["t"], a["x"] = te, x
    a.tofile(fi)
    _svc([str(EXE), "ticks", str(cfg), str(fi), str(fo)])
    return np.fromfile(fo, dtype=REC)


def episodes(state):
    a = state == 2
    s = np.flatnonzero(a & ~np.r_[False, a[:-1]])
    e = np.flatnonzero(a & ~np.r_[a[1:], False]) + 1
    return s, e


def ndiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(U.SETS):
        name = s[0]
        if name in R.DROP:
            continue
        if not Path(s[2]).exists():                      # 없는 자료가 있으면 멈춘다(일부만 돌릴 때 SEP_ALLOW_MISSING_SETS=1)
            if os.environ.get("SEP_ALLOW_MISSING_SETS") != "1":
                raise FileNotFoundError(f"자료 파일 없음: {name} {s[2]}")
            print("[경고] 자료 없음, 뺌:", name, flush=True)
            continue
        z = U.load(i)
        te, x, y = z["te"], z["x"], z["y"]
        t0 = te[np.flatnonzero(np.isfinite(z["s"]))[0]]
        leo = bool(SW.orbit_ratio(y[(te >= t0) & (te < t0 + 7 * U.DAY)]) > SW.THRESH)
        thr_e, st_e, en_e = R.recipe(z, leo)
        f_e = U.score(z, thr_e, st_e, en_e)
        a, D, (n, q, ne, qe) = (1.0, 0.1, R.LEO_P) if leo else (0.0, 0.6, R.SMOOTH_P)
        tag = f"set{i}"
        cfg = WORK / f"{tag}_recipe.bin"
        table(cfg, 3, floor=float(z["floor"]), k=a, offset_min=D, bg_min_frac=0.25, bg_carry_days=3,
              entry_n=n, entry_q=q, release_n=ne, release_q=qe, obs=0.75)
        o = core(tag + "_recipe", cfg, te, x)
        st_c, en_c = episodes(o["state"])
        en_c = np.minimum(en_c, len(te))
        f_c = U.score(z, o["thr"], st_c, en_c)
        en_e2 = np.minimum(np.asarray(en_e), len(te))
        row = dict(set=name, recipe="LEO" if leo else "smooth", ticks=len(te), n_cat=f_e["n_cat"],
                   m_diff=ndiff(o["m"], z["m"]), s_diff=ndiff(o["s"], z["s"]), thr_diff=ndiff(o["thr"], thr_e),
                   thr_maxrel=float(np.nanmax(np.abs(o["thr"] / thr_e - 1))) if np.isfinite(thr_e).any() else None,
                   alerts_engine=len(st_e), alerts_core=len(st_c),
                   same_episodes=bool(len(st_e) == len(st_c) and np.array_equal(st_e, st_c) and np.array_equal(en_e2, en_c)),
                   f1_engine=f_e["f1"], f1_core=f_c["f1"], pod_core=f_c["pod"], far_core=f_c["far"])
        for mode, short in ((3, "rule"), (4, "tcn"), (2, "gated")):    # Metop 운용점 그대로(floor 만 자료별)
            cfgm = WORK / f"{tag}_asis{mode}.bin"
            table(cfgm, mode, floor=float(z["floor"]))
            om = core(f"{tag}_asis{mode}", cfgm, te, x)
            sm, em = episodes(om["state"])
            fm = U.score(z, om["thr"], sm, np.minimum(em, len(te)))
            row[f"asis_{short}_f1"], row[f"asis_{short}_alerts"] = fm["f1"], len(sm)
            row[f"asis_{short}_alert_frac"] = float(np.mean(om["state"] == 2))
            if mode != 3:
                row[f"asis_{short}_tcn_calls"] = int(np.sum(om["ran"] == 1))
        rows.append(row)
        print(row, flush=True)
    d = pd.DataFrame(rows)
    (U.OUT / "recipe_core_1118.json").write_text(d.to_json(orient="records", indent=1), encoding="utf-8")
    L = ["| 자료 | 레시피 | NOAA | 엔진 경보 | 코어 경보 | 구간 같음 | m·s·임계 다른 tick | 엔진 F1 | 코어 F1 | 그대로 Rule | 그대로 상시 TCN | 그대로 Gated |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        L.append(f"| {r.set} | {r.recipe} | {r.n_cat} | {r.alerts_engine} | {r.alerts_core} | {'예' if r.same_episodes else '아니오'} | "
                 f"{r.m_diff}·{r.s_diff}·{r.thr_diff} | {r.f1_engine:.2f} | {r.f1_core:.2f} | {r.asis_rule_f1:.2f} | {r.asis_tcn_f1:.2f} | {r.asis_gated_f1:.2f} |")
    (U.OUT / "recipe_core_1118.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
