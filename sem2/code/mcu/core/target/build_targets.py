"""Cross-compile the C core for two Cortex-M targets and report Flash, static RAM and stack use from the linker output.

C 코어를 MCU 용으로 크로스 컴파일하고 Flash·RAM·스택을 링커 출력 그대로 잰다.
툴체인: Arm GNU Toolchain 15.2.Rel1(arm-none-eabi, ARM_GNU_BIN 환경변수), newlib-nano + nosys(파일·OS 없음).
대상:
  h753  STM32H753(Pixhawk 6X FMU) Cortex-M7, 배정밀 FPU(fpv5-d16)  — Pixhawk 6X 실측과 같은 칩
  f405  STM32F405 Cortex-M4F, 단정밀 FPU(fpv4-sp-d16)              — 큐브위성 OBC 에 흔한 계열(double 은 소프트웨어 연산)
빌드: 모드(gated, rule, rule_window, classifier_window; rule* 은 TCN 없음) × 배경 창 상한(SEP_MAX_BG_DAYS 1 = 배포 W1, 7 = 표에서 W 를 7일까지 바꿀 수 있는 판)
      × 최적화(-O2, -Os). -ffunction-sections·--gc-sections 로 쓰지 않는 함수는 빠진다.
측정: arm-none-eabi-size(Flash = text + data, RAM = data + bss), 큰 기호(nm), 함수별 스택(-fstack-usage)과 가장 깊은 호출 사슬 합.
시간은 재지 않는다(보드 필요). main_target.c 는 DWT 사이클 카운터로 표본당 최대 사이클을 기록하게 되어 있다.
Usage (from sem2/): python code/mcu/core/target/build_targets.py
Output: code/mcu/core/target/build/<이름>/, results/mcu/target/sizes.json, results/mcu/target/sizes.md
"""
import sys as _sys  # code/lib 를 찾게 한다. 경로는 저장소 뿌리(_EW) 기준
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
TC = Path(os.environ.get("ARM_GNU_BIN", ""))   # Arm GNU Toolchain bin folder (15.2.Rel1 was used); empty = tools on PATH
GCC, SIZE, NM = TC / "arm-none-eabi-gcc.exe", TC / "arm-none-eabi-size.exe", TC / "arm-none-eabi-nm.exe"
TARGETS = {"h753": ["-mcpu=cortex-m7", "-mfpu=fpv5-d16", "-mfloat-abi=hard", "-mthumb"],
           "f405": ["-mcpu=cortex-m4", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-mthumb"]}
LD = {"h753": "stm32h753.ld", "f405": "stm32f405.ld"}
MODES = {"gated": "SEP_CFG_GATED", "rule": "SEP_CFG_RULE", "rule_window": "SEP_CFG_RULE_WINDOW", "classifier_window": "SEP_CFG_CLASSIFIER_WINDOW"}
CHAIN = ["main", "sep_push_sample", "emit_ticks", "sep_step_tick", "ap_step", "clf_probability", "sep_tcn_prob", "conv_causal"]


def build(tgt, mode, days, opt):
    name = f"{tgt}_{mode}_W{days}{opt}"
    out = HERE / "build" / name
    out.mkdir(parents=True, exist_ok=True)
    no_tcn = mode.startswith("rule")
    srcs = [CORE / "sep_core.c", HERE / "main_target.c", HERE / "startup.c"] + ([] if no_tcn else [CORE / "sep_tcn.c"])
    defs = [f"-DSEP_MAX_BG_DAYS={days}", f"-DSEP_TARGET_MODE={MODES[mode]}"] + (["-DSEP_NO_TCN"] if no_tcn else [])
    flags = TARGETS[tgt] + [opt, "-std=c99", "-ffunction-sections", "-fdata-sections", "-fstack-usage", "-ffp-contract=off", "-Wall"]
    objs = []
    for s in srcs:
        o = out / (s.stem + ".o")
        subprocess.run([str(GCC), *flags, *defs, "-c", str(s), "-o", str(o)], check=True, cwd=out)
        objs.append(str(o))
    elf = out / f"{name}.elf"
    subprocess.run([str(GCC), *TARGETS[tgt], "--specs=nano.specs", "--specs=nosys.specs", "-nostartfiles", "-Wl,--gc-sections",
                    f"-Wl,-Map={out / (name + '.map')}", f"-T{HERE / LD[tgt]}", f"-L{HERE}", *objs, "-lm", "-o", str(elf)], check=True)
    txt = subprocess.run([str(SIZE), "-A", str(elf)], capture_output=True, text=True, check=True).stdout
    sec = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\.\S+)\s+(\d+)", txt, re.M)}
    flash = sec.get(".isr_vector", 0) + sec.get(".text", 0) + sec.get(".ARM.exidx", 0) + sec.get(".data", 0)
    ram = sec.get(".data", 0) + sec.get(".bss", 0)
    syms = subprocess.run([str(NM), "-S", "--size-sort", "-C", str(elf)], capture_output=True, text=True, check=True).stdout.splitlines()
    big = []
    for l in syms[::-1]:
        p = l.split()
        if len(p) == 4 and int(p[1], 16) >= 512:
            big.append({"symbol": p[3], "type": p[2], "bytes": int(p[1], 16)})
    su = {}
    for f in out.glob("*.su"):
        for l in f.read_text().splitlines():
            m = re.match(r".*:(\w+)\s+(\d+)\s+(\w+)", l)
            if m:
                su[m.group(1)] = (int(m.group(2)), m.group(3))
    chain = [(f, su[f][0]) for f in CHAIN if f in su]
    return {"name": name, "target": tgt, "mode": mode, "max_bg_days": days, "opt": opt, "sections": sec, "flash_bytes": flash,
            "ram_static_bytes": ram, "stack_chain": chain, "stack_chain_bytes": sum(b for _, b in chain),
            "stack_bounded": all(su[f][1] == "static" for f, _ in chain), "sizeof_state_bytes": None, "big_symbols": big[:12]}


def main():
    res = [build(t, m, d, o) for t in TARGETS for m in MODES for d in (1, 7) for o in ("-O2", "-Os")]
    ver = subprocess.run([str(GCC), "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    ((_EW / "sem2/results/mcu/target/sizes.json")).write_text(json.dumps({"compiler": ver, "builds": res}, indent=1), encoding="utf-8")
    md = [f"# MCU 빌드 크기 ({ver})", "", "| build | Flash (B) | RAM static (B) | stack chain (B) | g_det (B) |", "|---|---|---|---|---|"]
    for r in res:
        gdet = next((s["bytes"] for s in r["big_symbols"] if s["symbol"] == "g_det"), "")
        md.append(f"| {r['name']} | {r['flash_bytes']:,} | {r['ram_static_bytes']:,} | {r['stack_chain_bytes']} | {gdet} |")
    ((_EW / "sem2/results/mcu/target/sizes.md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
