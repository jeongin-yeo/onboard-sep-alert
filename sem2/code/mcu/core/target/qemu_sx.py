"""Run experiment sets S (state save/restore across a power cut) and X (another detector's table) on the bare C core under QEMU (Cortex-M7).

QEMU(Cortex-M7) 맨 코어에서 실험 묶음 S(저장·복구)·X(다른 검출기 표). 보드 e4·e5 와 같은 실험.
  S  Rule-gated 전체 기간을 하루가 끝나는 tick 마다 상태를 저장하며 돌다가 중간에서 저장 없이 끝냄(전원 차단과 같게 QEMU 종료),
     새 QEMU 에서 저장 상태로 복구해 끝까지. 겹친 tick(마지막 저장 ~ 멈춤)은 같은지 보고 하나로 합친 뒤 Python 코어 기준과 tick 마다 비교.
     tick 입력(보드 e4 와 같은 입력)과 2초 표본 입력 둘 다.
  X  CRaTER(LRO, 달 궤도) 레시피 표(board_session.py prep 의 work/e5_table.bin = 보드 e5 가 올리는 표와 같은 바이트)로 CRaTER 15분 tick 전체
     (work/e5_ticks.bin)를 판정하고 같은 코어 호스트 출력(work/e5_expected.bin, 평가 엔진과 같음)과 비교.
Usage (from sem2/): python code/mcu/core/target/qemu_sx.py [x]   (x = X 만 다시)
Output: results/mcu/target/qemu_sx.json
"""
import sys as _sys  # code/lib 를 찾게 한다. 경로는 저장소 뿌리(_EW) 기준
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qemu_check as Q  # noqa: E402

cc = Q.cc
WORK = Q.WORK
BW = HERE.parents[1] / "px4_sep_core_bench" / "work"
STOP = {"ticks": 150_000, "samples": 65_000_000}


def build(tag, mode, kind, fin, fout, extra):
    out = HERE / "build" / f"qemu_sx_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    elf = out / "qemu_core.elf"
    defs = [f"-DQC_MODE={mode}", f"-DQC_KIND={0 if kind == 'ticks' else 1}", f'-DQC_IN="{fin.as_posix()}"', f'-DQC_OUT="{fout.as_posix()}"'] + extra
    srcs = [HERE / "qemu_core.c", HERE / "startup.c", Q.CORE / "sep_core.c", Q.CORE / "sep_tcn.c"]
    subprocess.run([str(Q.TC / "arm-none-eabi-gcc.exe"), *Q.CPU, "-O2", "-std=c99", "-ffp-contract=off", "-ffunction-sections", "-fdata-sections",
                    *defs, *map(str, srcs), "--specs=nano.specs", "--specs=rdimon.specs", "-nostartfiles", "-Wl,--gc-sections",
                    f"-T{HERE / 'mps2_an500.ld'}", f"-L{HERE}", "-lm", "-o", str(elf)], check=True)
    return elf


def merge_last(c):
    """겹친 tick: 같은 시각이 두 번 나오면 둘이 같은지 세고, 뒤의 것을 남긴다"""
    t = c["t"]
    _, first = np.unique(t, return_index=True)
    _, last = np.unique(t[::-1], return_index=True)
    last = len(t) - 1 - last
    dup = np.flatnonzero(first != last)
    same = int(sum((c["state"][first[i]] == c["state"][last[i]]) and (c["ran"][first[i]] == c["ran"][last[i]]) for i in dup))
    return c[np.sort(last)], int(len(dup)), same


def step_s(kind):
    fin = WORK / ("ticks_in.bin" if kind == "ticks" else "samples_metop03.bin")
    fout, fst = WORK / f"qemu_s_{kind}_out.bin", WORK / f"qemu_s_{kind}_state.bin"
    for f in (fout, fst):
        f.unlink(missing_ok=True)
    st = f'-DQC_STATE="{fst.as_posix()}"'
    rc1, so1, se1, dt1 = Q.run(build(f"s_{kind}_a", 2, kind, fin, fout, [st, f"-DQC_STOP_AT={STOP[kind]}"]))
    pos = int(np.fromfile(fst, dtype="<i8", count=1)[0]) if fst.exists() else None
    rc2, so2, se2, dt2 = Q.run(build(f"s_{kind}_b", 2, kind, fin, fout, [st, "-DQC_RESTORE=1"]))
    r = {"kind": kind, "stop_at_input": STOP[kind], "resumed_from_input": pos, "run1": [rc1, so1, se1, dt1], "run2": [rc2, so2, se2, dt2]}
    if rc1 == 0 and rc2 == 0:
        c, ndup, same = merge_last(np.fromfile(fout, dtype=cc.TICK))
        ref = pd.read_parquet(cc.ref_path("gated"))
        if kind == "samples":
            c = c[(c["t"] >= ref.t_end_ms.iloc[0]) & (c["t"] <= ref.t_end_ms.iloc[-1])]
            ref = ref.set_index("t_end_ms").reindex(c["t"]).rename_axis("t_end_ms").reset_index()
        cmp_ = cc.compare(c, ref)
        r.update(ticks=int(len(c)), overlap_ticks=ndup, overlap_identical=same, compare={k: cmp_.get(k) for k in
                 ("state_ticks_different", "alerts_identical", "alerts_c", "alerts_py", "score_max_abs_diff")})
        r["pass"] = cmp_.get("state_ticks_different") == 0 and bool(cmp_.get("alerts_identical")) and ndup == same
    print("S", kind, {k: r.get(k) for k in ("resumed_from_input", "ticks", "overlap_ticks", "overlap_identical", "compare", "pass")}, flush=True)
    return r


def step_x():
    import shutil
    fout = WORK / "qemu_x_crater_out.bin"
    for f in ("e5_ticks.bin", "e5_table.bin"):                     # 다른 QEMU 시험과 같은 work 폴더에서 읽음
        shutil.copyfile(BW / f, WORK / f)
    info = json.loads((BW / "e5_info.json").read_text(encoding="utf-8"))
    extra = [f'-DQC_CFG="{(WORK / "e5_table.bin").as_posix()}"']
    if info.get("weights"):                                         # e5 = CRaTER 파인튜닝 가중치 표(prep_e5 가 호스트 기준을 만든 것과 같은 파일)
        shutil.copyfile(_EW / info["weights"]["file"], WORK / "e5_weights.bin")
        extra.append(f'-DQC_WEIGHTS="{(WORK / "e5_weights.bin").as_posix()}"')
    rc, so, se, dt = Q.run(build("x_crater", 3, "ticks", WORK / "e5_ticks.bin", fout, extra))
    r = {"run": [rc, so, se, dt]}
    if rc == 0:
        o, e = np.fromfile(fout, dtype=cc.TICK), np.fromfile(BW / "e5_expected.bin", dtype=cc.TICK)
        st = o["state"]
        r.update(ticks=int(len(o)), ticks_host=int(len(e)), state_ticks_different=int((o["state"] != e["state"]).sum()) if len(o) == len(e) else None,
                 alerts=int(np.sum((st == 2) & np.r_[True, st[:-1] != 2])), info=info)
        r["pass"] = r["state_ticks_different"] == 0 and r["alerts"] == r["info"]["episodes"]
        if info.get("weights"):                                     # 올린 가중치 표의 CRC 가 호스트 기준(prep_e5)과 같아야
            r["weights_crc_qemu"] = (re.search(r"weights rc 0 crc ([0-9a-f]{8})", so) or [None, None])[1]
            r["pass"] = r["pass"] and r["weights_crc_qemu"] == info["weights"]["crc"]
    print("X", {k: r.get(k) for k in ("ticks", "ticks_host", "state_ticks_different", "alerts", "pass")}, flush=True)
    return r


def main(which="all"):
    out = _EW / "sem2/results/mcu/target/qemu_sx.json"
    if which == "x":                                                # X 만 다시(S 는 저장된 결과 그대로)
        res = json.loads(out.read_text(encoding="utf-8"))
        res["X"] = step_x()
    else:
        res = {"_about": __doc__.strip(), "S": [step_s("ticks"), step_s("samples")], "X": step_x()}
    out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
