"""Build bench_logic.c for Cortex-M7, run it in QEMU (mps2-an500) and record whether the test vectors pass (-> results/mcu/qemu_restore.json).

bench_logic.c 를 Cortex-M7(QEMU mps2-an500)로 빌드·실행해 시험 벡터 통과를 확인. 툴체인·옵션은 code/mcu/light/variants.py 와 같음.
Usage (from sem2/): python code/mcu/px4_sep_core_bench/run_qemu.py   → work/qemu_bench.elf, 결과는 표준출력과 results/mcu/qemu_restore.json"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "light"))
import variants as V  # noqa: E402

CORE = HERE.parent / "core"
out = HERE / "work"
out.mkdir(exist_ok=True)
elf = out / "qemu_bench.elf"
subprocess.run([str(V.GCC), *V.M7, "-O2", "-std=gnu11", "-ffp-contract=off", "-DSEP_MAX_BG_DAYS=1", "-Wall", f"-I{CORE}", f"-I{HERE}",
                str(HERE / "qemu_main.c"), str(HERE / "bench_logic.c"), str(CORE / "sep_core.c"), str(CORE / "sep_tcn.c"),
                str(V.TGT / "startup.c"), "--specs=nano.specs", "--specs=rdimon.specs", "-nostartfiles", "-Wl,--gc-sections",
                f"-T{V.TGT / 'mps2_an500.ld'}", f"-L{V.TGT}", "-lm", "-o", str(elf)], check=True)
p = subprocess.run([str(V.QEMU), "-M", "mps2-an500", "-nographic", "-monitor", "none", "-serial", "none",
                    "-semihosting-config", "enable=on,target=native", "-kernel", str(elf)], capture_output=True, text=True, timeout=600)
print(p.stdout.strip(), p.stderr.strip()[-300:], "exit", p.returncode)
# 결과를 저장소 결과 폴더에 남긴다(원고 하드웨어 표의 저장 상태 행이 이 파일을 읽는다)
import json  # noqa: E402
import re  # noqa: E402
m = re.search(r"(\d+) of (\d+) ticks differ.*?state (\d+) B", p.stdout)
# 대조 구간 = bench_logic.c 의 SEG(px4_vectors_demo.h 의 시연 구간). 구간 정보는 그 머리에서 읽는다
hd = (HERE / "px4_vectors_demo.h").read_text(encoding="utf-8")
dv = {k: int(v) for k, v in re.findall(r"#define (SD_N|SD_T0|SD_DT) (\d+)", hd)}
ev = re.search(r"사건 #(\d+)", hd)
import datetime as _dt  # noqa: E402
_utc = lambda ms: _dt.datetime.fromtimestamp(ms / 1000, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
res = {"_about": "gen_vectors.py(호스트에서 구간 직전까지 돌린 상태 sep_save + 구간 tick 벡터, px4_vectors_demo.h) → run_qemu.py"
                 "(QEMU Cortex-M7 mps2-an500 에서 sep_restore 뒤 재생, bench_logic 대조)",
       "exit": p.returncode, "stdout": p.stdout.strip(),
       "ticks": int(m.group(2)) if m else None, "ticks_different": int(m.group(1)) if m else None,
       "state_bytes": int(m.group(3)) if m else None, "mode": "gated",
       "event": f"#{ev.group(1)}" if ev else None,
       "first_tick_end_utc": _utc(dv["SD_T0"]), "last_tick_end_utc": _utc(dv["SD_T0"] + (dv["SD_N"] - 1) * dv["SD_DT"]),
       "ok": bool(m) and p.returncode == 0 and int(m.group(1)) == 0 and int(m.group(2)) == dv["SD_N"]}
OUT = HERE.parents[2] / "results" / "mcu" / "qemu_restore.json"
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("->", OUT)
sys.exit(p.returncode)
