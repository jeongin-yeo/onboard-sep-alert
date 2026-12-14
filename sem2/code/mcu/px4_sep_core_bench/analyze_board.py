"""Compare the Pixhawk SD-card tick records of a board session with the Python core output and summarise per-tick processing time (-> analysis.json).

analyze_board.py -- 보드 세션(board_session.py) 결과의 오프라인 대조·집계.
보드 SD 카드의 sep/svNNN/out.bin(tick 마다 56 바이트)을 QEMU·호스트 대조와 같은 방식(code/mcu/core/check_core.py 의 compare)으로 파이썬 코어 출력과
비교하고, tick 마다 잰 사이클로 운용점별 처리 시간 분포를 낸다. 재부팅 뒤 다시 처리된 tick 은 처음 것과 같은지 확인한 뒤 하나만 남긴다.
Usage (from sem2/): python code/mcu/px4_sep_core_bench/analyze_board.py <SD 카드 복사본 폴더(sep/ 가 들어 있는 곳)> <세션 폴더(steps.json)> [-o 출력 json]
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ACTA = (_EW / "sem2")
sys.path.insert(0, str((_EW / "sem2/code/mcu/core")))
import check_core as cc  # noqa: E402

REC = np.dtype([("t", "<i8"), ("x", "<f8"), ("m", "<f8"), ("s", "<f8"), ("thr", "<f8"), ("p", "<f8"),
                ("state", "i1"), ("gate", "i1"), ("ran", "i1"), ("zf", "i1"), ("cyc", "<u4")])
MHZ = 480.0
# 기준은 check_core.ref_path 와 같다: gated 도 통일 결측 규칙 묶음(core_window_1107)의 파이썬 코어 출력
REF = {3: cc.ref_path("always_on_rule_window"), 4: cc.ref_path("always_on_classifier_window"),
       2: cc.ref_path("gated"), 0: cc.ref_path("always_on_rule")}


def load(sd, sv):
    r = np.fromfile(Path(sd) / "sep" / f"sv{sv:03d}" / "out.bin", dtype=REC)
    t, first = np.unique(r["t"], return_index=True)
    dup = len(r) - len(t)
    same = True
    if dup:                                                     # 겹친 tick(재부팅 뒤 다시 처리)은 처음 것과 같아야 한다
        for tt in r["t"][np.setdiff1d(np.arange(len(r)), first)]:
            k = np.flatnonzero(r["t"] == tt)
            a = r[k[0]][["x", "m", "s", "thr", "p", "state", "gate", "ran"]].tolist()
            same &= all(r[j][["x", "m", "s", "thr", "p", "state", "gate", "ran"]].tolist() == a or
                        all((u == v) or (isinstance(u, float) and np.isnan(u) and np.isnan(v)) for u, v in zip(r[j][["x", "m", "s", "thr", "p", "state", "gate", "ran"]].tolist(), a))
                        for j in k[1:])
    keep = np.sort(first)
    return r[keep], dup, bool(same)


def timing(r):
    """cyc 가 0 인 tick 은 뺀다: 표본 입력에서 결측 구간 뒤 한꺼번에 나온 tick 은 마지막 것에만 사이클이 적힌다(그 수를 'zero' 로)"""
    us = r["cyc"] / MHZ
    has = r["cyc"] > 0
    out = {"zero": int((~has).sum())}
    for name, m in (("all", has), ("no_tcn", has & (r["ran"] == 0)), ("tcn", has & (r["ran"] == 1))):
        v = us[m]
        if len(v):
            out[name] = {"n": int(len(v)), "mean_us": float(v.mean()), "median_us": float(np.median(v)), "p99_us": float(np.percentile(v, 99)),
                         "max_us": float(v.max())}
    # Jetson 과 같은 정의 — 표본 묶음(여기서는 tick 을 닫은 표본까지의 처리)의 사이클을 그 묶음이 닫은 tick 수로 나눠
    # 모든 tick 에 배분한다(앞의 cyc 0 인 tick 들 + cyc 가 적힌 tick 하나). 평균 = 전체 처리 시간 / 전체 tick 수.
    c = np.asarray(r["cyc"], dtype=float)
    per = np.zeros_like(c)
    run = 0
    for i, x in enumerate(c):
        run += 1
        if x > 0:
            per[i - run + 1:i + 1] = x / run / MHZ
            run = 0
    if len(per):
        out["per_tick_shared"] = {"n": int(len(per)), "mean_us": float(per.mean()), "median_us": float(np.median(per)),
                                  "p99_us": float(np.percentile(per, 99)), "max_us": float(per.max()), "trailing_zero": int(run)}
    return out


def ref_e5():
    """e5 기준: 같은 코어 호스트 출력(work/e5_expected.bin, svc_host ticks) — 평가 엔진과 같음(recipe_core_1118)"""
    TK = np.dtype([("t", "<i8"), ("x", "<f8"), ("m", "<f8"), ("s", "<f8"), ("thr", "<f8"), ("p", "<f8"),
                   ("state", "i1"), ("gate", "i1"), ("ran", "i1"), ("zf", "i1")])
    o = np.fromfile(HERE / "work" / "e5_expected.bin", dtype=TK)
    st = np.array(["NOMINAL", "PRE_ALERT", "ALERT"])[o["state"]]
    return pd.DataFrame({"t_end_ms": o["t"], "x": o["x"], "m": o["m"], "s": o["s"], "thr": o["thr"], "state": st,
                         "score": np.where(o["ran"] == 1, o["p"], np.nan), "alert": st == "ALERT", "gate_open": o["gate"] == 1})


def compare(r, mode):
    src = ref_e5() if mode == "e5" else pd.read_parquet(REF[mode])
    ref = src.set_index("t_end_ms").loc[r["t"]].reset_index()
    c = np.zeros(len(r), dtype=cc.TICK)
    for k in ("t", "x", "m", "s", "thr", "p", "state", "gate", "ran", "zf"):
        c[k] = r[k]
    return cc.compare(c, ref)


def main():
    sd, sess = Path(sys.argv[1]), Path(sys.argv[2])
    steps = json.loads((sess / "steps.json").read_text(encoding="utf-8"))
    out = {}
    for key, v in steps.items():
        if not isinstance(v, dict) or "sv" not in v:
            continue
        mode = int(key[-1]) if key.startswith(("e1_mode", "e6_mode")) else 2 if key.startswith(("e1b", "e4")) else "e5" if key == "e5" else None
        r, dup, same = load(sd, v["sv"])
        o = {"sv": v["sv"], "records": int(len(r)), "duplicates": dup, "duplicates_identical": same, "compare": compare(r, mode)}
        o["timing"] = timing(r)          # tick 입력: 판정 사이클, 표본·파일 입력(e1b·e6): 그 tick 의 표본 450 개 처리 + 판정(+ TCN)
        out[key] = o
        cmp_ = o["compare"]
        print(f"{key}: ticks {cmp_['ticks']}, state differs {cmp_['state_ticks_different']}, alerts {cmp_['alerts_c']}/{cmp_['alerts_py']} "
              f"identical {cmp_['alerts_identical']}, score max |dp| {cmp_['score_max_abs_diff']}, dup {dup} identical {same}")
        if "timing" in o:
            print("   timing (us):", {k: (round(t['mean_us'], 1), round(t['p99_us'], 1), round(t['max_us'], 1)) for k, t in o["timing"].items()
                                     if isinstance(t, dict)}, "zero-cycle ticks", o["timing"]["zero"])
    # 9 사례(a 시동, c 자원). 기준 = 같은 코어 호스트 출력(work/cases/<사례>_m<모드>.bin, 사례 시작에서 새로, 끝 tick 닫음)
    for step in ("a", "c"):
        runs = steps.get(step, {}).get("runs", []) if isinstance(steps.get(step), dict) else []
        rows = []
        for v in runs:
            r, dup, same = load(sd, v["sv"])
            ref = np.fromfile(HERE / "work" / "cases" / f"{v['case']}_m{v['mode']}.bin", dtype=cc.TICK)
            n = min(len(r), len(ref))
            row = {"case": v["case"], "mode": v["mode"], "rep": v["rep"], "sv": v["sv"], "ticks": int(len(r)), "ticks_host": int(len(ref)),
                   "state_ticks_different": int((np.asarray(r["state"][:n]) != ref["state"][:n]).sum()) + abs(len(r) - len(ref)),
                   "timing": timing(r), "arm": v["board"].get("arm")}
            rows.append(row)
        if rows:
            out[step] = rows
            per = {}
            for row in rows:
                t = row["timing"].get("per_tick_shared")
                if t:
                    per.setdefault(row["mode"], []).append((t["mean_us"] * t["n"], t["n"], t["p99_us"], t["max_us"]))
            out[f"{step}_summary"] = {str(m): {"ticks": sum(x[1] for x in v), "mean_us": sum(x[0] for x in v) / sum(x[1] for x in v),
                                               "p99_us_max_over_runs": max(x[2] for x in v), "max_us": max(x[3] for x in v)} for m, v in per.items()}
            if step == "a":                                  # 시동 단계(판정 기준 us): 명령 발행, 수락, 무장 상태, 이 작업이 봄
                ev = [e for row in rows for e in (row["arm"] or []) if e.get("code") == 1]
                st = {}
                for k in ("cmd_us", "ack_us", "vs_us", "seen_us"):
                    v = sorted(e[k] for e in ev if e.get(k) is not None and e[k] >= 0)
                    st[k] = {"n": len(v), "median": float(np.median(v)) if v else None, "min": v[0] if v else None, "max": v[-1] if v else None}
                out["a_arm_stages_us"] = st
            print(f"{step}: runs {len(rows)}, state differs {sum(r['state_ticks_different'] for r in rows)}, per tick {out[f'{step}_summary']}")
    dst = Path(sys.argv[sys.argv.index("-o") + 1]) if "-o" in sys.argv else sess / "analysis.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("->", dst)


if __name__ == "__main__":
    main()
