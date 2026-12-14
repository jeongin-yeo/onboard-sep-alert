"""Compare lightweight MCU variants of the C core (float, half-precision and int8 weights): alert agreement, Flash/RAM and instruction counts.

MCU 경량화 변형 비교: 판정을 얼마나 유지하면서 Flash·RAM·연산량을 줄일 수 있는가. QEMU 와 링커 출력만 쓴다(보드 없음).

변형(코어 C 파일은 그대로 두고 build/<변형>/src 에 사본을 만들어 바꾼다):
  base     배포 판(code/mcu/core 그대로): 배경·임계 double, TCN 가중치 float32
  float    배경·임계·평균까지 모두 float(sep_real = float, <tgmath.h>, -fsingle-precision-constant) → 단정밀 FPU(Cortex-M4F)용
  f16      TCN 가중치를 IEEE half(__fp16)로 저장(계산은 float32)
  q8       TCN 가중치를 int8 로 저장(출력 채널별 대칭 척도, sep_tcn_q8.c)
  float_q8 float + q8(가장 가벼운 조합)
측정:
  판정  QEMU mps2-an500(Cortex-M7)에서 tick 입력·2초 표본 입력으로 돌려 파이썬 코어 결과(core_ticks_<모드>.parquet)와 비교
        (check_core.compare: 상태가 다른 tick, 경보 수·시각, TCN 점수 차) + Metop-C 손라벨(67)에 대한 ±24 h 일대일 매칭 TP·FP·FN·F1
        (같은 채점을 파이썬 기준 경보에도 해서 나란히 둔다. 논문 표의 채점(경계 사건 제외 등)과 같은 값은 아니다)
  연산량 QEMU -icount shift=0 에서 SysTick 으로 tick 마다 명령어 수(시작 때 고리로 SysTick 한 칸 = 명령어 수 보정).
        TCN 을 돈 tick 과 안 돈 tick 을 나눠 중앙값·최댓값. 사이클이 아니라 명령어 수다.
  메모리 STM32H753(Cortex-M7, 배정밀 FPU)·STM32F405(Cortex-M4F, 단정밀 FPU) 크로스 빌드의 Flash·정적 RAM(-O2, -Os),
        QEMU 실행 중 실제 스택 최대 깊이(무늬 칠하기)
Usage (from sem2/): python code/mcu/light/variants.py [변형 ...]
Output: results/mcu/light/results.json, results/mcu/light/results.md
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
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MCU = HERE.parent
CORE = MCU / "core"
TGT = CORE / "target"
ACTA = (_EW / "sem2")
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(ACTA))
import check_core as cc  # noqa: E402
import match  # noqa: E402

TC = Path(os.environ.get("ARM_GNU_BIN", ""))   # Arm GNU Toolchain bin folder (15.2.Rel1 was used); empty = tools on PATH
GCC, SIZE = TC / "arm-none-eabi-gcc.exe", TC / "arm-none-eabi-size.exe"
QEMU = Path(os.environ.get("QEMU_SYSTEM_ARM", "qemu-system-arm"))   # xPack QEMU Arm 9.2.4-1 was used
M7 = ["-mcpu=cortex-m7", "-mfpu=fpv5-d16", "-mfloat-abi=hard", "-mthumb"]
M4 = ["-mcpu=cortex-m4", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-mthumb"]
WORK = CORE / "work"
VARIANTS = {"base": dict(real="double", tcn="f32"), "float": dict(real="float", tcn="f32"), "f16": dict(real="double", tcn="f16"),
            "q8": dict(real="double", tcn="q8"), "float_q8": dict(real="float", tcn="q8")}
MODES = {0: "always_on_rule", 2: "gated"}                 # 변형 sweep 의 기본 모드
ALL_MODES = {0: "always_on_rule", 1: "always_on_classifier", 2: "gated", 3: "always_on_rule_window", 4: "always_on_classifier_window"}
CFG = {0: "SEP_CFG_RULE", 1: "SEP_CFG_CLASSIFIER", 2: "SEP_CFG_GATED", 3: "SEP_CFG_RULE_WINDOW", 4: "SEP_CFG_CLASSIFIER_WINDOW"}
NO_TCN = {0, 3}                                           # TCN 없이 빌드하는 모드(규칙만)


# ---------------------------------------------------------------- 변형 소스
def parse_weights(text):
    arr = {}
    for m in re.finditer(r"static const float (TCN_\w+)\[(\d+)\] = \{(.*?)\};", text, re.S):
        arr[m.group(1)] = np.array([float(v.strip().rstrip("f")) for v in m.group(3).split(",") if v.strip()], np.float64)
    return arr


def q8_header(text):
    """출력 채널별 대칭 int8. W1/W2: [co][ci][k], WD: [co][ci], FC_W: [class][c]. 편향은 float 그대로."""
    arr = parse_weights(text)
    head = text[:text.index("static const float")]
    tail = text[text.index("static const int TCN_DIL"):]
    out = [head.replace("float32 가중치", "float32 가중치를 int8(출력 채널별 척도)로 바꾼 것(light/variants.py)")]
    out.append("#include <stdint.h>")
    stats = {"max_abs_err": 0.0}
    for name, w in arr.items():
        if re.search(r"_(W1|W2|WD)$", name) or name == "TCN_FC_W":
            rows = 16 if name != "TCN_FC_W" else 2
            wr = w.reshape(rows, -1)
            s = np.abs(wr).max(axis=1) / 127.0
            s[s == 0] = 1.0
            q = np.clip(np.round(wr / s[:, None]), -127, 127).astype(int)
            stats["max_abs_err"] = max(stats["max_abs_err"], float(np.abs(q * s[:, None] - wr).max()))
            out.append(f"static const int8_t {name}[{w.size}] = {{" + ",".join(map(str, q.ravel())) + "};")
            out.append(f"static const float {name}_S[{rows}] = {{" + ",".join(f"{v:.9e}f" for v in s) + "};")
        else:
            out.append(f"static const float {name}[{w.size}] = {{" + ",".join(f"{v:.9e}f" for v in w) + "};")
    out.append(tail)
    return "\n".join(out) + "\n", stats


def make_src(name, src=None):
    v = VARIANTS[name]
    src = src or HERE / "build" / name / "src"
    if src.exists():
        shutil.rmtree(src)
    (src / "core").mkdir(parents=True)
    h = (CORE / "sep_core.h").read_text(encoding="utf-8")
    c = (CORE / "sep_core.c").read_text(encoding="utf-8")
    h = re.sub(r"\bdouble\b", "sep_real", h)
    c = re.sub(r"\bdouble\b", "sep_real", c)
    h = h.replace("#include <stdint.h>", "#include <stdint.h>\n/* light/variants.py: 값의 형(배포 판은 double) */\n"
                  f"typedef {v['real']} sep_real;", 1)
    if v["real"] == "float":
        c = c.replace("#include <math.h>", "#include <tgmath.h>      /* light: float 판(log10·pow 등이 float 함수로) */", 1)
    (src / "core" / "sep_core.h").write_text(h, encoding="utf-8")
    (src / "core" / "sep_core.c").write_text(c, encoding="utf-8")
    for f in ("sep_tcn.h", "sep_tables.h"):
        shutil.copy(CORE / f, src / "core" / f)
    wt = (MCU / "tcn_weights.h").read_text(encoding="utf-8")
    info = {}
    if v["tcn"] == "f32":
        shutil.copy(CORE / "sep_tcn.c", src / "core" / "sep_tcn.c")
        (src / "tcn_weights.h").write_text(wt, encoding="utf-8")
    elif v["tcn"] == "f16":
        t = (CORE / "sep_tcn.c").read_text(encoding="utf-8")
        t = t.replace("const float *w, const float *b", "const TCN_WT *w, const float *b")
        t = t.replace("const float *wr = w", "const TCN_WT *wr = w")
        t = t.replace("typedef struct { const float *w1, *b1, *w2, *b2, *wd, *bd; int cin; } level_t;",
                      "typedef struct { const TCN_WT *w1; const float *b1; const TCN_WT *w2; const float *b2; const TCN_WT *wd; const float *bd; int cin; } level_t;")
        assert t.count("TCN_WT") >= 4, "sep_tcn.c 구조가 바뀜"
        (src / "core" / "sep_tcn.c").write_text(t, encoding="utf-8")
        w16 = re.sub(r"static const float (TCN_\w+_(W1|W2|WD)|TCN_FC_W)\[", r"static const __fp16 \1[", wt)
        (src / "tcn_weights.h").write_text(w16.replace("#define TCN_WEIGHTS_H", "#define TCN_WEIGHTS_H\n#define TCN_WT __fp16", 1), encoding="utf-8")
    else:
        shutil.copy(HERE / "sep_tcn_q8.c", src / "core" / "sep_tcn.c")
        (src / "tcn_weights.h").write_text(wt, encoding="utf-8")
        q, info = q8_header(wt)
        (src / "tcn_weights_q8.h").write_text(q, encoding="utf-8")
    return src, info


def cflags(name):
    v = VARIANTS[name]
    f = ["-DSEP_MAX_BG_DAYS=1", "-std=gnu11", "-ffp-contract=off", "-ffunction-sections", "-fdata-sections", "-fstack-usage", "-Wall", "-Wno-unused-function"]
    if v["real"] == "float":
        f += ["-fsingle-precision-constant"]
    if v["tcn"] == "f16":
        f += ["-mfp16-format=ieee"]
    return f


# ---------------------------------------------------------------- QEMU
def qemu_build(name, src, mode, kind, fin, fout, fcnt):
    out = HERE / "build" / name / f"qemu_{kind}_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    elf = out / "light.elf"
    defs = [f"-DQC_MODE={mode}", f"-DQC_KIND={0 if kind == 'ticks' else 1}", f'-DQC_IN="{fin.as_posix()}"',
            f'-DQC_OUT="{fout.as_posix()}"', f'-DQC_CNT="{fcnt.as_posix()}"'] + (["-DSEP_NO_TCN"] if mode in NO_TCN else [])
    srcs = [HERE / "qemu_light.c", TGT / "startup.c", src / "core" / "sep_core.c"] + ([] if mode in NO_TCN else [src / "core" / "sep_tcn.c"])
    subprocess.run([str(GCC), *M7, "-O2", *cflags(name), *defs, f"-I{src / 'core'}", *map(str, srcs), "--specs=nano.specs", "--specs=rdimon.specs",
                    "-nostartfiles", "-Wl,--gc-sections", f"-T{TGT / 'mps2_an500.ld'}", f"-L{TGT}", "-lm", "-o", str(elf)], check=True, cwd=out)
    return elf


def qemu_run(elf):
    t0 = time.time()
    p = subprocess.run([str(QEMU), "-M", "mps2-an500", "-nographic", "-monitor", "none", "-serial", "none", "-icount", "shift=0",
                        "-semihosting-config", "enable=on,target=native", "-kernel", str(elf)], capture_output=True, text=True)
    kv = dict(re.findall(r"(\w+) (\d+)", p.stdout))
    return p.returncode, {k: int(v) for k, v in kv.items()}, p.stdout.strip(), round(time.time() - t0, 1)


# ---------------------------------------------------------------- 채점
def labels_onsets():
    lab = pd.read_csv(ACTA / "results" / "paper" / "labels_1018.csv")
    lab = lab[lab.sat == "metop03"]
    return (pd.to_datetime(lab.onset_utc).astype("int64") // 10**6).to_numpy(np.int64)


def alert_starts(t, state):
    s = np.asarray(state)
    if s.dtype == object:                                  # 파이썬 결과는 상태 이름 문자열
        s = np.where(s == "ALERT", 2, np.where(s == "PRE_ALERT", 1, 0))
    return np.asarray(t)[(s == 2) & (np.r_[0, s[:-1]] != 2)]


def score(starts, onsets):
    pairs = match.match_onsets(np.asarray(starts, np.int64), onsets, int(match.TOL_H * match.H_MS))
    tp = len(pairs)
    fp, fn = len(starts) - tp, len(onsets) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan}


# ---------------------------------------------------------------- 크기
def size_build(name, src, mode, tgt, opt):
    out = HERE / "build" / name / f"{tgt}_{ALL_MODES[mode]}{opt}"
    out.mkdir(parents=True, exist_ok=True)
    cpu = M7 if tgt == "h753" else M4
    defs = [f"-DSEP_TARGET_MODE={CFG[mode]}"] + (["-DSEP_NO_TCN"] if mode in NO_TCN else [])
    srcs = [HERE / "main_light_target.c", TGT / "startup.c", src / "core" / "sep_core.c"] + ([] if mode in NO_TCN else [src / "core" / "sep_tcn.c"])
    elf = out / "t.elf"
    subprocess.run([str(GCC), *cpu, opt, *cflags(name), *defs, f"-I{src / 'core'}", *map(str, srcs), "--specs=nano.specs", "--specs=nosys.specs",
                    "-nostartfiles", "-Wl,--gc-sections", f"-T{TGT / ('stm32h753.ld' if tgt == 'h753' else 'stm32f405.ld')}", f"-L{TGT}",
                    "-lm", "-o", str(elf)], check=True, cwd=out, capture_output=True)
    txt = subprocess.run([str(SIZE), "-A", str(elf)], capture_output=True, text=True, check=True).stdout
    sec = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\.\S+)\s+(\d+)", txt, re.M)}
    flash = sum(sec.get(k, 0) for k in (".isr_vector", ".text", ".ARM.exidx", ".data"))
    # 판정 코어 오브젝트가 double 연산(소프트 double: __aeabi_d*)을 부르는지. libgcc 의 float→int64 변환(llroundf, 시작 때 창 길이 계산)은 셈하지 않는다
    obj = out / "core_only.o"
    subprocess.run([str(GCC), *cpu, opt, *cflags(name), *defs, f"-I{src / 'core'}", "-c", str(src / "core" / "sep_core.c"), "-o", str(obj)],
                   check=True, capture_output=True)
    und = subprocess.run([str(TC / "arm-none-eabi-nm.exe"), "-u", str(obj)], capture_output=True, text=True).stdout
    core_double = sorted(set(re.findall(r"__aeabi_d\w+", und)))
    return {"flash_bytes": flash, "ram_static_bytes": sec.get(".data", 0) + sec.get(".bss", 0), "core_soft_double_calls": core_double}


def run_variant(name, modes, onsets, src=None):
    """한 변형을 modes(번호→이름)로 측정해 {"variant", ..., "runs", "size"} 를 돌려준다."""
    src, info = make_src(name, src)
    r = {"variant": name, **VARIANTS[name], "quant": info, "runs": {}, "size": {}}
    if True:
        for mode in modes:
            if mode in NO_TCN and VARIANTS[name]["real"] == "double" and name != "base":
                continue                                   # Rule 은 TCN 변형과 무관(base 와 같음)
            for tgt in ("h753", "f405"):
                for opt in ("-O2", "-Os"):
                    r["size"][f"{tgt}_{modes[mode]}{opt}"] = size_build(name, src, mode, tgt, opt)
            ref = pd.read_parquet(cc.ref_path(modes[mode]))
            py = score(alert_starts(ref.t_end_ms.to_numpy(), ref.state.to_numpy()), onsets)
            for kind in ("ticks", "samples"):
                fin = WORK / ("ticks_in.bin" if kind == "ticks" else "samples_metop03.bin")
                fout = HERE / "work" / f"{name}_{kind}_{modes[mode]}.bin"
                fcnt = HERE / "work" / f"{name}_{kind}_{modes[mode]}_cnt.bin"
                rc, kv, so, dt = qemu_run(qemu_build(name, src, mode, kind, fin, fout, fcnt))
                run = {"exit": rc, "seconds": dt, "stdout": so}
                if rc == 0:
                    c = np.fromfile(fout, dtype=cc.TICK)
                    rr = ref
                    if kind == "samples":
                        c = c[(c["t"] >= ref.t_end_ms.iloc[0]) & (c["t"] <= ref.t_end_ms.iloc[-1])]
                        rr = ref.set_index("t_end_ms").reindex(c["t"]).rename_axis("t_end_ms").reset_index()
                    run.update(cc.compare(c, rr))
                    run["score_c"] = score(alert_starts(c["t"], c["state"]), onsets)
                    run["score_py"] = py
                    ratio = 2_000_000 / kv["calib_counts"] if kv.get("calib_counts") else np.nan
                    run["insn_per_count"] = ratio
                    run["stack_bytes"] = kv.get("stack_bytes")
                    run["sizeof_det"] = kv.get("sizeof_det")
                    if kind == "ticks":
                        cnt = np.fromfile(fcnt, dtype="<u4").astype(float) * ratio
                        ran = c["ran"].astype(bool)
                        q = lambda a: {"median": float(np.median(a)), "p99": float(np.percentile(a, 99)), "max": float(a.max()), "n": int(len(a))} if len(a) else None
                        run["insn_per_tick"] = {"all": q(cnt), "tcn_ran": q(cnt[ran]), "no_tcn": q(cnt[~ran])}
                        run["insn_total"] = float(cnt.sum())
                r["runs"][f"{kind}_{modes[mode]}"] = run
                print(name, kind, modes[mode], {k: run.get(k) for k in ("exit", "seconds", "state_ticks_different", "alerts_c", "alerts_py",
                                                                         "alerts_identical", "score_max_abs_diff", "stack_bytes")},
                      run.get("score_c"), (run.get("insn_per_tick") or {}).get("tcn_ran"), flush=True)
    return r


def main(names):
    res_path = (_EW / "sem2/results/mcu/light/results.json")
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    res["_about"] = {"compiler": subprocess.run([str(GCC), "--version"], capture_output=True, text=True).stdout.splitlines()[0],
                     "qemu": "mps2-an500 Cortex-M7, -icount shift=0", "note": __doc__.split("측정:")[1].split("Usage")[0].strip()}
    onsets = labels_onsets()
    (HERE / "work").mkdir(exist_ok=True)
    for name in names:
        r = run_variant(name, MODES, onsets)
        if name in res:                                    # 결과 파일에 이미 있는 다른 모드의 값은 남긴다
            r["runs"] = {**res[name].get("runs", {}), **r["runs"]}
            r["size"] = {**res[name].get("size", {}), **r["size"]}
        res[name] = r
        res_path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    write_md(res)


def write_md(res):
    L = [f"# MCU 경량화 변형 비교 ({res['_about']['compiler']}, {res['_about']['qemu']})", "",
         "| 변형 | 모드 | H753 Flash -O2 (B) | H753 RAM (B) | F405 코어 소프트 double | 상태 다른 tick (ticks / samples) | 경보 C/Py | 점수 최대 차 | F1 C (Py) | 명령어/tick TCN 중앙값 | 명령어/tick TCN 없음 중앙값 | 스택 (B) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in VARIANTS:
        if name not in res:
            continue
        r = res[name]
        for mode in ALL_MODES.values():
            t, s = r["runs"].get(f"ticks_{mode}"), r["runs"].get(f"samples_{mode}")
            if not t:
                continue
            z = r["size"].get(f"h753_{mode}-O2", {})
            f4 = r["size"].get(f"f405_{mode}-O2", {})
            ip = t.get("insn_per_tick", {})
            fmt = lambda d: f"{d['median']:,.0f}" if d else "-"
            L.append(f"| {name} | {mode} | {z.get('flash_bytes', 0):,} | {z.get('ram_static_bytes', 0):,} | {'예' if f4.get('core_soft_double_calls') else '아니오'} | "
                     f"{t.get('state_ticks_different')} / {s.get('state_ticks_different') if s else '-'} | {t.get('alerts_c')}/{t.get('alerts_py')} | "
                     f"{t.get('score_max_abs_diff')} | {t['score_c']['f1']:.3f} ({t['score_py']['f1']:.3f}) | {fmt(ip.get('tcn_ran'))} | {fmt(ip.get('no_tcn'))} | "
                     f"{t.get('stack_bytes')} |")
    ((_EW / "sem2/results/mcu/light/results.md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:] or list(VARIANTS))
