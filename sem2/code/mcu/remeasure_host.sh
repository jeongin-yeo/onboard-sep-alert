#!/usr/bin/env bash
# Re-run every hardware-free measurement of the C core (host checks, size builds, QEMU, PX4 firmware and SITL) and log each step.
# remeasure_host.sh -- 판정 코어(C)가 바뀐 뒤 하드웨어 없이 다시 재는 것 전부.
# Windows Git Bash 에서, sem2 폴더 기준:  bash code/mcu/remeasure_host.sh [단계 ...]   (단계를 안 주면 windows 단계 전부)
#   windows 단계: check vectors prep variants prof targets qemu     wsl 단계: px4 sitl sitl_session(prep 뒤에)
#   check    C 대 Python tick·2초 표본 대조(5 모드)            → results/mcu/check_core.json
#   vectors  보드 시험 벡터(px4_vectors.h·_demo.h) + host_test   → code/mcu/px4_sep_core_bench/px4_vectors*.h(펌웨어에 들어감)
#   prep     보드 실험 입력(SD 카드 sep/in 조각, 사례, 창 시작 상태, CRaTER 표)  → code/mcu/px4_sep_core_bench/work/
#   variants int8·정적 버퍼 등 변형 크기·스택·명령어(QEMU)        → results/mcu/light/results.json, results.md
#   prof     단계별 명령어 수(연속·창 지속), 사례별                → results/mcu/light/prof_stages.json
#   targets  H753·F405·QEMU 빌드 크기·스택                        → results/mcu/target/sizes.json, sizes.md
#   qemu     베어메탈 QEMU 판정 대조(10 실행) + 사례 실행           → results/mcu/target/qemu_check.json, qemu_sx.json, results/mcu/qemu_restore.json
#   px4      WSL Ubuntu-22.04 의 PX4 v1.16.1 로 mc-sep 펌웨어       → results/px4_firmware_core4/(.px4·.elf 는 git 제외, sha256·크기)
#   sitl     WSL SITL 빌드와 비행 시나리오 10개                     → results/px4_sitl_core4/<시나리오>/scenario.log, summary.log
#   sitl_session  굽기 전 검사: SITL 에 board_session.py 보드 단계 전부(판정 비교는 전체 규모) → results/px4_sitl_core4/session/
# 로그: results/mcu/remeasure_logs/<단계>.log
set -u
export MSYS_NO_PATHCONV=1      # Git Bash 가 wsl.exe 에 넘기는 /mnt/... 인자를 Windows 경로로 바꾸지 않게
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ACTA_WIN="$(pwd -W 2>/dev/null || pwd)"
PY=${PY:-python}      # on PATH or an absolute path (some steps change folder)
LOG="$(pwd)/results/mcu/remeasure_logs"; mkdir -p "$LOG" results/mcu/light results/mcu/target   # the steps write their results here
say() { echo "[$(date '+%H:%M:%S')] $*"; }
FAIL=0     # 하나라도 실패하면 끝에서 종료 코드 1(code/00_reproduce_all.sh 가 실패를 알 수 있게)
run() { local tag=$1; shift; say "$tag: $*"; "$@" > "$LOG/$tag.log" 2>&1; local rc=$?; say "$tag exit $rc"; [ $rc -eq 0 ] || FAIL=1; return $rc; }
WSL_ACTA="/mnt/$(echo "${ACTA_WIN:0:1}" | tr 'A-Z' 'a-z')${ACTA_WIN:2}"
FW=results/px4_firmware_core4; SITL=results/px4_sitl_core4

step() {
  case "$1" in
    check)    run check $PY code/mcu/core/check_core.py ;;
    vectors)  run vectors $PY code/mcu/px4_sep_core_bench/gen_vectors.py ;;
    prep)     run prep $PY code/mcu/px4_sep_core_bench/board_session.py prep ;;
    variants) run variants $PY code/mcu/light/variants.py ;;
    prof)     run prof_stages $PY code/mcu/light/prof_stages.py
              run prof_window $PY code/mcu/light/prof_stages_window.py ;;
    targets)  (cd code/mcu/core/target && run targets $PY build_targets.py) ;;
    qemu)     run qemu_check $PY code/mcu/core/target/qemu_check.py all
              run qemu_restore $PY code/mcu/px4_sep_core_bench/run_qemu.py       # 호스트 저장 상태 → QEMU 복구 → results/mcu/qemu_restore.json
              run qemu_sx $PY code/mcu/core/target/qemu_sx.py ;;
    px4)      mkdir -p "$FW"
              run px4 wsl.exe -d Ubuntu-22.04 -- bash "$WSL_ACTA/code/mcu/px4_sep_core_bench/px4_build_wsl.sh" build mc-sep
              wsl.exe -d Ubuntu-22.04 -- bash -c "cp ~/px4_out/mc-sep/px4_fmu-v6x_mc-sep.px4 ~/px4_out/mc-sep/px4_fmu-v6x_mc-sep.elf ~/px4_out/mc-sep/build.log '$WSL_ACTA/$FW/' \
                && cd '$WSL_ACTA/$FW' && sha256sum px4_fmu-v6x_mc-sep.px4 > px4_sha256.txt && arm-none-eabi-size px4_fmu-v6x_mc-sep.elf > sizes_elf.txt; \
                cp ~/PX4-Autopilot/src/modules/sep_core_bench/CORE_SHA256.txt '$WSL_ACTA/$FW/'"
              grep -A7 "Memory region" "$FW/build.log" | grep -E "FLASH|AXI_SRAM" > "$FW/memory_regions.txt" ;;
    sitl)     mkdir -p "$SITL"
              run sitl_build wsl.exe -d Ubuntu-22.04 -- bash "$WSL_ACTA/code/mcu/px4_sep_core_bench/px4_build_wsl.sh" sitl
              run sitl_run wsl.exe -d Ubuntu-22.04 -- bash "$WSL_ACTA/code/mcu/px4_sep_core_bench/sitl/run_sitl.sh" all
              wsl.exe -d Ubuntu-22.04 -- bash "$WSL_ACTA/code/mcu/px4_sep_core_bench/sitl/copy_sitl_logs.sh" "$WSL_ACTA/$SITL"
              sed "s#/home/[^/]*/#~/#g" "$LOG/sitl_run.log" > "$SITL/summary.log" ;;
    sitl_session) run sitl_session wsl.exe -d Ubuntu-22.04 -- bash "$WSL_ACTA/code/mcu/px4_sep_core_bench/sitl/run_sitl_session.sh" ;;
    *) echo "모르는 단계 $1"; return 2 ;;
  esac
}

if [ $# -eq 0 ]; then set -- check vectors prep variants prof targets qemu; fi
for s in "$@"; do step "$s" || FAIL=1; done
say "끝: $* (실패 $FAIL)"
exit $FAIL
