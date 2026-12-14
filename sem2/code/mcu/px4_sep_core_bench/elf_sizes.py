"""Record section sizes and detector-module symbol sizes of the flashed PX4 firmware ELF (-> results/px4_firmware_core4/sizes_elf_detail.json).

보드에 굽는 PX4 펌웨어 ELF 의 크기와 검출기 모듈 기호를 기록한다.
  flash = .text + .init_section + .ARM.exidx + .data, 정적 RAM = .data + .bss (arm-none-eabi-size -A)
  모듈이 더한 크기 = mc-sep 빌드 - 같은 PX4 v1.16.1 의 기본 multicopter 빌드. 기본 빌드는 검출기 모듈이 없어 코어 판과 무관하므로
  results/px4_1119b/sizes_final_elf.txt 에 적힌 multicopter 값을 그대로 쓴다(그 줄을 읽어 옴).
출력: results/px4_firmware_core4/sizes_elf_detail.json — 원고 생성기(code/7_paper/08_main_tables_figs.py hw_macros)가 읽는다.
Usage (from sem2/): python code/mcu/px4_sep_core_bench/elf_sizes.py
"""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

_EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
R = _EW / "sem2" / "results"
TC = Path(os.environ.get("ARM_GNU_BIN", ""))   # Arm GNU Toolchain bin folder (15.2.Rel1 was used); empty = tools on PATH
FW = R / "px4_firmware_core4"
ELF = FW / "px4_fmu-v6x_mc-sep.elf"
V3 = R / "px4_1119b" / "sizes_final_elf.txt"
VECTORS = ("SD_P_EXP", "SD_RAN", "SD_STATE", "SD_STATE_EXP", "SD_X", "SV_ZWIN")   # 재생 시험 벡터(읽기 전용, flash)
SECS = (".text", ".init_section", ".ARM.exidx", ".data", ".bss")


def sections(elf):
    out = subprocess.run([str(TC / "arm-none-eabi-size.exe"), "-A", str(elf)], capture_output=True, text=True, check=True).stdout
    s = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\.\S+)\s+(\d+)\s+\d+", out, re.M)}
    return {k: s.get(k, 0) for k in SECS}


def symbols(elf):
    out = subprocess.run([str(TC / "arm-none-eabi-nm.exe"), "-S", "-C", str(elf)], capture_output=True, text=True, check=True).stdout
    sym = {}
    for line in out.splitlines():
        p = line.split(maxsplit=3)
        if len(p) == 4 and re.fullmatch(r"[0-9a-f]{8}", p[1]):
            sym[p[3]] = (int(p[1], 16), p[2])
    return sym


def baseline_v3():
    """기록 파일(V3)의 기본 multicopter 빌드 줄(flash·정적 RAM)."""
    t = V3.read_text(encoding="utf-8-sig")
    blk = t.split("== px4_fmu-v6x_multicopter.elf", 1)[1].split("==", 1)[0]
    g = lambda k: int(re.search(rf"{re.escape(k)}\S*\s+(\d+)", blk).group(1))
    return {"flash": g("flash"), "static_ram": g("static_ram")}


def main():
    s = sections(ELF)
    sym = symbols(ELF)
    flash = s[".text"] + s[".init_section"] + s[".ARM.exidx"] + s[".data"]
    ram = s[".data"] + s[".bss"]
    base = baseline_v3()
    vec = {k: sym[k][0] for k in VECTORS}
    det = {k: sym[k][0] for k in ("g_det", "g_sh", "g_svc")}
    assert len(set(det.values())) == 1, det                         # 검출기 상태 구조체 사본 셋(같은 형)
    res = dict(
        elf=str(ELF.relative_to(_EW.parent)).replace("\\", "/"),
        px4_sha256=(FW / "px4_sha256.txt").read_text(encoding="utf-8").split()[0],
        elf_sha256=hashlib.sha256(ELF.read_bytes()).hexdigest(),
        sections=s, flash=flash, static_ram=ram,
        baseline_multicopter=base, baseline_source=str(V3.relative_to(_EW.parent)).replace("\\", "/"),
        added_flash=flash - base["flash"], added_static_ram=ram - base["static_ram"],
        vectors=vec, vectors_total=sum(vec.values()),
        detector_state_bytes=det["g_det"],
        module_symbols={k: v[0] for k, v in sorted(sym.items(), key=lambda kv: -kv[1][0])
                        if (k.startswith("svc::") or k in ("g_det", "g_sh", "g_svc", "g_a", "g_b", "g_h", "g_sort")) and v[1] in "bBdD"},
    )
    ms = res["module_symbols"]
    # Supplement 의 RAM 내역(바이트): 상태 사본 다섯(점검·그림자 작업·서비스 검출기·표 올리기·저장), 서비스 입력·기록 버퍼, 신경망·배경 중앙값 작업 버퍼
    res["ram_breakdown"] = dict(detector_state_copies=sum(ms[k] for k in ("svc::g_up", "svc::g_sb", "g_svc", "g_sh", "g_det")),
                                service_buffers=sum(ms[k] for k in ("svc::g_rb", "svc::g_wb")),
                                work_buffers=sum(ms[k] for k in ("g_a", "g_b", "g_h", "g_sort")))
    out = FW / "sizes_elf_detail.json"
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(out, {k: res[k] for k in ("flash", "static_ram", "added_flash", "added_static_ram", "vectors_total", "detector_state_bytes")})


if __name__ == "__main__":
    main()
