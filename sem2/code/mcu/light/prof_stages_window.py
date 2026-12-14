"""Add per-stage instruction counts of the two fraction-of-window modes to the existing prof_stages.json.

window 모드(3 rule_window, 4 classifier_window)의 단계별 명령어 수를 prof_stages.py 가 만든 results/mcu/light/prof_stages.json 에 더한다.
Usage (from sem2/): python code/mcu/light/prof_stages_window.py   (prof_stages.py 를 먼저 돌릴 것)
"""
import sys as _sys  # code/lib 를 찾게 한다. 경로는 저장소 뿌리(_EW) 기준
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prof_stages as PS

def main():
    src = PS.make_prof_src()
    work = HERE / "work"
    path = (_EW / "sem2/results/mcu/light/prof_stages.json")
    res = json.loads(path.read_text(encoding="utf-8"))
    for mode, kind in [(3, "ticks"), (4, "ticks")]:
        fin = PS.V.WORK / "ticks_in.bin"
        fout = work / f"prof_{kind}_{PS.NAMES[mode]}.bin"
        fcnt = work / f"prof_{kind}_{PS.NAMES[mode]}_cnt.bin"
        rc, kv, so, dt = PS.V.qemu_run(PS.build(src, mode, kind, fin, fout, fcnt))
        run = PS.analyze_run(mode, kind, rc, kv, so, dt, fout, fcnt)
        res["runs"][f"{kind}_{PS.NAMES[mode]}"] = run
        print(kind, PS.NAMES[mode], {k: run.get(k) for k in ("exit", "seconds", "state_ticks_different", "alerts_identical", "pair_overhead_insn")}, flush=True)
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("W_DONE", flush=True)

if __name__ == "__main__":
    main()
