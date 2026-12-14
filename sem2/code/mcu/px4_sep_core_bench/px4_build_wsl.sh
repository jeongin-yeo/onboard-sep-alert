#!/usr/bin/env bash
# Build the mc-sep PX4 v1.16.1 firmware (and the SITL variant) in WSL Ubuntu 22.04: clone, fetch the NuttX tag, build.
# px4_build_wsl.sh -- WSL(Ubuntu 22.04)에서 드론과 같은 PX4 v1.16.1 로 mc-sep 펌웨어 빌드(실제로 빌드한 순서).
#   드론 펌웨어: QGC tlog 의 AUTOPILOT_VERSION = v1.16.1, git 94cb2012, 보드 53(fmu-v6x)
# 처음 한 번(root, 비밀번호 없이 Windows 에서): PX4 Tools/setup/ubuntu.sh 의 apt 목록 두 개(일반 + NuttX)를 설치
#   wsl -d Ubuntu-22.04 -u root -- apt-get install ... gcc-arm-none-eabi genromfs kconfig-frontends ninja-build ...
#   pip: python3 -m pip install --user -r ~/PX4-Autopilot/Tools/setup/requirements.txt
# Usage (from sem2/, WSL): bash code/mcu/px4_sep_core_bench/px4_build_wsl.sh [clone|tag|build <label>|sitl]   label = default | multicopter | mc-sep
#   결과: ~/px4_out/<label>/{build.log, *.elf, *.px4}
#   sitl: 모듈을 넣은 모의 비행 빌드 px4_sitl_sep → ~/PX4-Autopilot/build/px4_sitl_sep (실행은 sitl/run_sitl.sh)
set -uo pipefail
PX4="$HOME/PX4-Autopilot"
HERE="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

case "${1:-build}" in
clone)   # 약 1.7 GB(얕은 복제)
  git clone --recursive --depth 1 --shallow-submodules -b v1.16.1 https://github.com/PX4/PX4-Autopilot.git "$PX4" ;;
tag)     # 얕은 복제엔 NuttX 태그가 없어 px_update_git_header.py 가 실패 → 가장 높은 nuttx-X.Y.Z 태그 하나만 받음(OS 버전 문자열에만 쓰임)
  cd "$PX4/platforms/nuttx/NuttX/nuttx"
  T=$(git ls-remote --tags origin 'nuttx-*' | grep -v '\^{}' | sed 's#.*refs/tags/##' | grep -E '^nuttx-[0-9]+\.[0-9]+\.[0-9]+' | sort -V | tail -1)
  git fetch -q --depth 1 origin "refs/tags/$T:refs/tags/$T" && echo "tag $T" ;;
build)
  L="${2:-mc-sep}"
  [ "$L" = mc-sep ] && bash "$HERE/install_px4.sh" "$PX4"
  OUT="$HOME/px4_out/$L"; mkdir -p "$OUT"; cd "$PX4"
  T=px4_fmu-v6x_$L
  make $T > "$OUT/build.log" 2>&1; rc=$?
  if [ $rc -ne 0 ] && grep -q "still dirty" "$OUT/build.log"; then
    # WSL: Micro-XRCE-DDS 하위 프로젝트의 build.ninja 가 입력보다 수십 µs 먼저 써져 CMake 를 끝없이 다시 돎 → 시각만 갱신하고 이어서
    touch build/$T/src/modules/uxrce_dds_client/src/libmicroxrceddsclient_project-build/build.ninja
    make $T >> "$OUT/build.log" 2>&1; rc=$?
  fi
  echo "BUILD_EXIT $rc ($T)"
  grep -A7 "Memory region" "$OUT/build.log" | grep -E "FLASH|AXI_SRAM"
  [ $rc -eq 0 ] && cp build/$T/$T.elf build/$T/$T.px4 "$OUT/"
  exit $rc ;;
sitl)
  bash "$HERE/install_px4.sh" "$PX4"
  OUT="$HOME/px4_out/sitl"; mkdir -p "$OUT"; cd "$PX4"
  make px4_sitl_sep > "$OUT/build.log" 2>&1; rc=$?
  if [ $rc -ne 0 ] && grep -q "still dirty" "$OUT/build.log"; then
    find build/px4_sitl_sep -name build.ninja -exec touch {} +
    make px4_sitl_sep >> "$OUT/build.log" 2>&1; rc=$?
  fi
  echo "BUILD_EXIT $rc (px4_sitl_sep)"; [ $rc -ne 0 ] && tail -30 "$OUT/build.log"
  exit $rc ;;     # 빌드 결과를 그대로 돌려준다(바로 위 [ ] && tail 줄의 종료값이 스크립트 종료값이 되지 않게)
esac
