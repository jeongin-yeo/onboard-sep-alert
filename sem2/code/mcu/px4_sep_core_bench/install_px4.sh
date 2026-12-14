#!/usr/bin/env bash
# Copy the sep_core_bench module and the detector core into a PX4-Autopilot tree and create the fmu-v6x board variant mc-sep.
# install_px4.sh -- sep_core_bench 모듈을 PX4-Autopilot 트리에 넣고 fmu-v6x 보드 변형 mc-sep 을 만든다.
# 코어(code/mcu/core)는 복사만 하고 원본은 바꾸지 않는다. sep_tcn.c 의 "../tcn_weights.h" 는 복사본에서만 "tcn_weights.h" 로 바꾼다.
# v1.16.1 default 는 flash 98.9 %(남는 곳 약 20 kB)라 모듈이 안 들어간다. default.px4board 는 건드리지 않고
# 공식 multicopter 변형(고정익·VTOL·대기속도 모듈 뺌)에 모듈 한 줄을 더한 mc-sep.px4board 를 만든다.
# Usage (from sem2/, WSL):  bash code/mcu/px4_sep_core_bench/install_px4.sh [PX4 트리, 기본 ~/PX4-Autopilot]
#        cd ~/PX4-Autopilot && make px4_fmu-v6x_mc-sep             # 빌드(비교 기준: make px4_fmu-v6x_multicopter)
#        → build/px4_fmu-v6x_mc-sep/px4_fmu-v6x_mc-sep.px4 를 QGC 'Advanced → Custom firmware file' 로 굽기(전에 파라미터 백업)
set -euo pipefail
PX4="${1:-$HOME/PX4-Autopilot}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CORE="$HERE/../core"
M="$PX4/src/modules/sep_core_bench"
MC="$PX4/boards/px4/fmu-v6x/multicopter.px4board"
BOARD="$PX4/boards/px4/fmu-v6x/mc-sep.px4board"
[ -f "$MC" ] || { echo "multicopter.px4board 없음: $MC"; exit 1; }

[ -d "$PX4/src/modules" ] || { echo "PX4 트리가 아님: $PX4"; exit 1; }
[ -f "$HERE/px4_vectors.h" ] && [ -f "$HERE/px4_vectors_demo.h" ] || { echo "px4_vectors.h / px4_vectors_demo.h 없음: 먼저 gen_vectors.py"; exit 1; }
mkdir -p "$M"
cp "$HERE"/sep_core_bench.cpp "$HERE"/bench_logic.c "$HERE"/bench_logic.h "$HERE"/px4_vectors.h "$HERE"/px4_vectors_demo.h "$HERE"/CMakeLists.txt "$HERE"/Kconfig "$M"/
cp "$CORE"/sep_core.c "$CORE"/sep_core.h "$CORE"/sep_tables.h "$CORE"/sep_tcn.h "$M"/
cp "$CORE"/../tcn_weights.h "$M"/
sed 's#"\.\./tcn_weights\.h"#"tcn_weights.h"#' "$CORE"/sep_tcn.c > "$M"/sep_tcn.c
{ cat "$MC"; echo 'CONFIG_MODULES_SEP_CORE_BENCH=y'; } > "$BOARD"
# SITL(모의 비행) 변형 sep = default + 모듈. 비행 절차(flight)를 보드 없이 시험한다(sitl/run_sitl.sh)
{ cat "$PX4/boards/px4/sitl/default.px4board"; echo 'CONFIG_MODULES_SEP_CORE_BENCH=y'; } > "$PX4/boards/px4/sitl/sep.px4board"
( cd "$CORE" && sha256sum sep_core.c sep_core.h sep_tables.h sep_tcn.c sep_tcn.h ../tcn_weights.h ) > "$M"/CORE_SHA256.txt
echo "installed -> $M"
echo "board config -> $BOARD ($(grep -c SEP_CORE_BENCH "$BOARD") line)"
