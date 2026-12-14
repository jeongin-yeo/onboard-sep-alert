"""Run the C core as a Cortex-M7 binary under QEMU (mps2-an500) and compare its per-tick output with the Python core and the x86 host run.

Cortex-M7 바이너리의 판정 일치 확인. C 코어를 Arm GNU 15.2 로 Cortex-M7(fpv5-d16, 하드 float, newlib-nano + rdimon)용으로
빌드해 QEMU mps2-an500(Cortex-M7) 에서 돌리고, 결과를 파이썬 코어 결과(core_ticks_<모드>.parquet)와 check_core.compare 로 비교한다.
입력·기준은 check_core.py 와 같다(work/ticks_in.bin 271,680 tick, work/samples_metop03.bin 118,005,618 표본).
QEMU 는 명령어 수준 에뮬레이터라 실행 결과(산술·libm·FPU 명령)는 확인하지만 시간(사이클)은 재지 않는다.
호스트 출력(work/ticks_out_<모드>.bin, work/samples_out_<모드>.bin)과도 비트 단위로 비교하므로 check_core.py 를 먼저 돌려야 한다.
Usage (from sem2/): python code/mcu/core/target/qemu_check.py [ticks|samples|all]
    (툴체인은 ARM_GNU_BIN, QEMU 는 QEMU_SYSTEM_ARM 환경변수)
Output: results/mcu/target/qemu_check.json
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
CORE = HERE.parent
sys.path.insert(0, str(CORE))
import check_core as cc  # noqa: E402

TC = Path(os.environ.get("ARM_GNU_BIN", ""))   # Arm GNU Toolchain bin folder (15.2.Rel1 was used); empty = tools on PATH
QEMU = Path(os.environ.get("QEMU_SYSTEM_ARM", "qemu-system-arm"))   # xPack QEMU Arm 9.2.4-1 was used
CPU = ["-mcpu=cortex-m7", "-mfpu=fpv5-d16", "-mfloat-abi=hard", "-mthumb"]
WORK = CORE / "work"


def build(mode, kind, fin, fout):
    out = HERE / "build" / f"qemu_m7_{kind}_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    elf = out / "qemu_core.elf"
    defs = [f"-DQC_MODE={mode}", f"-DQC_KIND={0 if kind == 'ticks' else 1}", f'-DQC_IN="{fin.as_posix()}"', f'-DQC_OUT="{fout.as_posix()}"']
    srcs = [HERE / "qemu_core.c", HERE / "startup.c", CORE / "sep_core.c", CORE / "sep_tcn.c"]
    subprocess.run([str(TC / "arm-none-eabi-gcc.exe"), *CPU, "-O2", "-std=c99", "-ffp-contract=off", "-ffunction-sections", "-fdata-sections",
                    *defs, *map(str, srcs), "--specs=nano.specs", "--specs=rdimon.specs", "-nostartfiles", "-Wl,--gc-sections",
                    f"-T{HERE / 'mps2_an500.ld'}", f"-L{HERE}", "-lm", "-o", str(elf)], check=True)
    return elf


def run(elf):
    t0 = time.time()
    p = subprocess.run([str(QEMU), "-M", "mps2-an500", "-nographic", "-monitor", "none", "-serial", "none",
                        "-semihosting-config", "enable=on,target=native", "-kernel", str(elf)], capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()[-500:], round(time.time() - t0, 1)


def main(which):
    res = {"compiler": subprocess.run([str(TC / "arm-none-eabi-gcc.exe"), "--version"], capture_output=True, text=True).stdout.splitlines()[0],
           "qemu": subprocess.run([str(QEMU), "--version"], capture_output=True, text=True).stdout.splitlines()[0],
           "machine": "mps2-an500 (Cortex-M7)", "cpu_flags": " ".join(CPU), "runs": {}}
    kinds = ["ticks", "samples"] if which == "all" else [which]
    for kind in kinds:
        fin = WORK / ("ticks_in.bin" if kind == "ticks" else "samples_metop03.bin")
        for code, mode in cc.MODES:
            fout = WORK / f"qemu_{kind}_out_{mode}.bin"
            elf = build(code, kind, fin, fout)
            rc, so, se, dt = run(elf)
            r = {"exit": rc, "stdout": so, "stderr": se, "seconds": dt}
            if rc == 0:
                ref = pd.read_parquet(cc.ref_path(mode))
                c = np.fromfile(fout, dtype=cc.TICK)
                if kind == "samples":
                    c = c[(c["t"] >= ref.t_end_ms.iloc[0]) & (c["t"] <= ref.t_end_ms.iloc[-1])]
                    ref = ref.set_index("t_end_ms").reindex(c["t"]).rename_axis("t_end_ms").reset_index()
                r.update(cc.compare(c, ref))
                host = np.fromfile(WORK / (f"ticks_out_{mode}.bin" if kind == "ticks" else f"samples_out_{mode}.bin"), dtype=cc.TICK)
                if kind == "samples":
                    host = host[(host["t"] >= c["t"][0]) & (host["t"] <= c["t"][-1])]
                same = len(host) == len(c)
                if same:
                    for f in ("t", "state", "gate", "ran"):
                        same &= bool((host[f] == c[f]).all())
                    for f in ("x", "m", "s", "thr", "p"):
                        a, b = host[f], c[f]
                        same &= bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())
                r["bitwise_same_as_host_x86"] = same
            res["runs"][f"{kind}_{mode}"] = r
            print(kind, mode, {k: r.get(k) for k in ("exit", "seconds", "state_ticks_different", "alerts_c", "alerts_py", "alerts_identical",
                                                     "score_max_abs_diff", "bitwise_same_as_host_x86", "stdout")}, flush=True)
    out = (_EW / "sem2/results/mcu/target") / ("qemu_check_window.json" if all(m[1].endswith("_window") for m in cc.MODES) else "qemu_check.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
