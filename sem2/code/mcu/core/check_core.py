"""Cross-check the C core (sep_core.c) against the Python onboard core over the full Metop-C evaluation period and write a JSON report.

C 코어(sep_core.c)를 파이썬 탑재 코어(onboard_detector)와 Metop-C 평가 기간 전체로 대조한다.
  1) tick 입력: 파이썬 코어 실행 결과(results/core_runs/source_data/core_ticks_<모드>.parquet, 271,680 tick)의 x 를
     C 의 sep_step_tick 에 넣고 tick 마다 m, s, 임계, 상태, TCN 점수를 비교한다.
  2) 표본 입력: 같은 기간의 L1a 2초 표본(replay.iter_l1a, metop03 omni_p6)을 C 의 sep_push_sample 에 넣고, C 가 만든 bin 평균과
     tick 결과를 파이썬 결과와 비교한다(파이썬 쪽 bin 평균은 집계 캐시, 그 캐시도 resample 코어로 만듦).
  3) 상태 저장·복구(host_core save), 호스트 시간(host_core bench, 참고값).
Usage (from sem2/): python code/mcu/core/check_core.py [--skip-samples] [--modes window|consecutive]
    (gcc 는 GCC 환경변수, 없으면 PATH 의 gcc)
Output: results/mcu/check_core.json (--modes window 이면 check_core_window.json), code/mcu/core/work/(입력·출력 bin)
"""
import sys as _sys  # code/lib 를 찾게 한다. 경로는 저장소 뿌리(_EW) 기준
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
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

HERE = Path(__file__).resolve().parent
ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
REF = ((_EW / "sem2/results/core_runs/source_data"))
WORK = HERE / "work"
GCC = os.environ.get("GCC", "gcc")
MODES = [(0, "always_on_rule"), (1, "always_on_classifier"), (2, "gated"),
         (3, "always_on_rule_window"), (4, "always_on_classifier_window")]      # 3, 4: fraction-of-window
REF_W = ACTA / "results" / "core_window_1107"                                  # 파이썬 코어 기준(code/5_deploy/05_verify_window.py)
if "--modes" in sys.argv:                                                      # 예: --modes window | consecutive
    _sel = sys.argv[sys.argv.index("--modes") + 1]
    MODES = [m for m in MODES if (m[1].endswith("_window")) == (_sel == "window")]


def ref_path(mode):
    # gated: SEP_CFG_GATED 는 data/bundles/final/gated(통일 결측 규칙) → 같은 묶음의 파이썬 코어 기준(code/5_deploy/05_verify_window.py)
    return (REF_W if mode.endswith("_window") or mode == "gated" else REF) / f"core_ticks_{mode}.parquet"
STATE = {0: "NOMINAL", 1: "PRE_ALERT", 2: "ALERT"}
TICK = np.dtype([("t", "<i8"), ("x", "<f8"), ("m", "<f8"), ("s", "<f8"), ("thr", "<f8"), ("p", "<f8"),
                 ("state", "i1"), ("gate", "i1"), ("ran", "i1"), ("zf", "i1")])
SAMPLE = np.dtype([("t", "<i8"), ("ifc", "<i4"), ("v", "<f8")])


def build():
    exe = WORK / "host_core.exe"
    cmd = [GCC, "-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-o", str(exe),
           str(HERE / "host_core.c"), str(HERE / "sep_core.c"), str(HERE / "sep_tcn.c"), "-lm"]
    subprocess.run(cmd, check=True)
    return exe, " ".join(Path(c).name if i else c for i, c in enumerate(cmd))


def episodes(t, alert):
    a = np.asarray(alert, bool)
    s = np.flatnonzero(a & ~np.r_[False, a[:-1]])
    e = np.flatnonzero(a & ~np.r_[a[1:], False])
    return [(int(t[i]), int(t[j])) for i, j in zip(s, e)]


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    return {"nan_pattern_same": bool((np.isfinite(a) == np.isfinite(b)).all()),
            "max_abs_diff": float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0}


def compare(c, ref):
    st = np.array([STATE[v] for v in c["state"]])
    out = {"ticks": int(len(c)), "x": maxdiff(c["x"], ref.x), "m": maxdiff(c["m"], ref.m), "s": maxdiff(c["s"], ref.s),
           "thr": maxdiff(c["thr"], ref.thr), "state_ticks_different": int((st != ref.state.to_numpy()).sum())}
    ec, er = episodes(c["t"], st == "ALERT"), episodes(ref.t_end_ms.to_numpy(), ref.state.eq("ALERT").to_numpy())
    out.update(alerts_c=len(ec), alerts_py=len(er), alerts_identical=ec == er)
    pc, pr = np.asarray(c["p"], float), ref.score.to_numpy(float)
    out["score_ticks_c"], out["score_ticks_py"] = int(np.isfinite(pc).sum()), int(np.isfinite(pr).sum())
    out["score_tick_set_same"] = bool((np.isfinite(pc) == np.isfinite(pr)).all())
    both = np.isfinite(pc) & np.isfinite(pr)
    out["score_max_abs_diff"] = float(np.abs(pc[both] - pr[both]).max()) if both.any() else None
    return out


def tick_check(exe, res):
    ref0 = pd.read_parquet(REF / "core_ticks_always_on_rule.parquet")
    rec = np.empty(len(ref0), dtype=[("t", "<i8"), ("x", "<f8")])
    rec["t"], rec["x"] = ref0.t_end_ms.to_numpy(np.int64), ref0.x.to_numpy(float)
    fin = WORK / "ticks_in.bin"
    rec.tofile(fin)
    for code, mode in MODES:
        ref = pd.read_parquet(ref_path(mode))
        assert (ref.t_end_ms.to_numpy() == rec["t"]).all()
        fout = WORK / f"ticks_out_{mode}.bin"
        t0 = time.time()
        subprocess.run([str(exe), "ticks", str(code), str(fin), str(fout)], check=True)
        c = np.fromfile(fout, dtype=TICK)
        res["tick_input"][mode] = {**compare(c, ref), "seconds": round(time.time() - t0, 1)}
        print(mode, "ticks", res["tick_input"][mode], flush=True)


def export_samples(t_first_end, t_last_end):
    import replay
    fout = WORK / "samples_metop03.bin"
    if fout.exists():
        return fout
    n = 0
    with open(fout, "wb") as f:
        for name, tt, vals, ifc in replay.iter_l1a("metop03", ["omni_p6"], t_first_end - 900_000, t_last_end):
            a = np.empty(len(tt), dtype=SAMPLE)
            a["t"], a["ifc"], a["v"] = tt, ifc.astype(np.int32), vals["omni_p6"].astype(np.float64)
            a.tofile(f)
            n += len(tt)
            print(name, len(tt), flush=True)
    print("samples", n, flush=True)
    return fout


def sample_check(exe, res):
    ref0 = pd.read_parquet(REF / "core_ticks_always_on_rule.parquet")
    fin = export_samples(int(ref0.t_end_ms.iloc[0]), int(ref0.t_end_ms.iloc[-1]))
    for code, mode in MODES:
        ref = pd.read_parquet(ref_path(mode)).set_index("t_end_ms")
        fout = WORK / f"samples_out_{mode}.bin"
        t0 = time.time()
        p = subprocess.run([str(exe), "samples", str(code), str(fin), str(fout)], check=True, capture_output=True, text=True)
        c = np.fromfile(fout, dtype=TICK)
        c = c[(c["t"] >= ref.index[0]) & (c["t"] <= ref.index[-1])]
        r = ref.reindex(c["t"]).reset_index()
        r = r.rename(columns={"index": "t_end_ms"}) if "t_end_ms" not in r else r
        miss = int(len(ref) - len(c))
        res["sample_input"][mode] = {**compare(c, r), "ticks_missing_vs_py": miss, "zero_frame_ticks": int(c["zf"].sum()),
                                     "c_log": p.stderr.strip(), "seconds": round(time.time() - t0, 1)}
        print(mode, "samples", res["sample_input"][mode], flush=True)


def main():
    WORK.mkdir(exist_ok=True)
    exe, cmd = build()
    res = {"compiler": subprocess.run([GCC, "--version"], capture_output=True, text=True).stdout.splitlines()[0], "build": cmd,
           "tick_input": {}, "sample_input": {}}
    tick_check(exe, res)
    if "--skip-samples" not in sys.argv:
        sample_check(exe, res)
        fin = WORK / "samples_metop03.bin"
        sv = subprocess.run([str(exe), "save", "2", str(fin), "x", "4000000"], capture_output=True, text=True, check=True).stdout
        res["save_restore_gated"] = json.loads(sv)
        print("save", sv, flush=True)
    out = (_EW / "sem2/results/mcu") / ("check_core_window.json" if all(m[1].endswith("_window") for m in MODES) else "check_core.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
