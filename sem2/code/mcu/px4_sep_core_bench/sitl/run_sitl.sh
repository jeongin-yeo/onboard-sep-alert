#!/usr/bin/env bash
# Run the sep_core_bench flight-procedure scenarios in PX4 SITL (SIH quadrotor, no Gazebo) and print a PASS/FAIL summary.
# run_sitl.sh -- 비행 절차(sep_core_bench flight)를 PX4 SITL(SIH 쿼드, Gazebo 없음)에서 시나리오별로 시험한다(WSL).
# 먼저: bash code/mcu/px4_sep_core_bench/px4_build_wsl.sh sitl   (모듈을 넣은 px4_sitl_sep 빌드),  pip install --user pymavlink pyulog
# Usage (from sem2/, WSL): bash code/mcu/px4_sep_core_bench/sitl/run_sitl.sh [시나리오 ... | all]
#   → ~/px4_out/sitl/<시나리오>/{px4.out, scenario.log, log/.../*.ulg}, 끝에 PASS/FAIL 요약
#   시나리오 목록과 기대 동작은 sitl_scenario.py 머리말. B 단계 주기는 PERIOD(ms, 기본 250 = 실제 15 분 tick 을 0.25 s 에 하나)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
B="$HOME/PX4-Autopilot/build/px4_sitl_sep"
PERIOD="${PERIOD:-250}"
ALL="disarmed notify mission_hold mission_hold_resume mission_land pilot_override jitter ground_arm auto_arm feed_arm"
[ $# -eq 0 ] || [ "$1" = all ] && set -- $ALL
[ -x "$B/bin/px4" ] || { echo "px4_sitl_sep 없음: bash ../px4_build_wsl.sh sitl"; exit 1; }
SUMMARY=""
for S in "$@"; do
  W="$HOME/px4_out/sitl/$S"; rm -rf "$W"; mkdir -p "$W"; cd "$W"
  pkill -x px4 2>/dev/null; sleep 1
  # 조종기·지상국 없이 뜨게: 스틱 입력 안 씀, 지상국 끊김 무시. 로그: 기본 + 재현(2) + 고속(16) + 디버그 주제(32) + 시각(128) = 179. +4 는 PX4 v1.16 에서 열 보정 비트라 쓰지 않는다
  # 작업 폴더를 시나리오마다 따로(-w): 파라미터·임무·로그가 섞이지 않는다. 안 주면 빌드 폴더의 rootfs 를 같이 쓴다
  # SDLOG_MODE(환경 변수, 기본 1 = 부팅부터 무장 해제까지). auto·feed 는 2(꺼질 때까지)를 요구한다: SDLOG_MODE=2 bash run_sitl.sh auto_arm feed_arm
  PX4_SIM_MODEL=sihsim_quadx PX4_SIMULATOR=sihsim PX4_PARAM_COM_RC_IN_MODE=4 PX4_PARAM_NAV_DLL_ACT=0 PX4_PARAM_SDLOG_PROFILE=179 \
    PX4_PARAM_SDLOG_MODE="${SDLOG_MODE:-1}" \
    nohup "$B/bin/px4" -d "$B/etc" -w "$W" > px4.out 2>&1 &
  for _ in $(seq 60); do grep -q "Ready for takeoff" px4.out 2>/dev/null && break; sleep 1; done
  echo "=== $S"
  python3 "$HERE/sitl_scenario.py" "$S" "$B/bin" "$PERIOD" 2>&1 | tee scenario.log | grep -E "^RESULT|^  \[|event [0-9]|^INFO.*(A1|B |C |A2)"
  SUMMARY="$SUMMARY$(grep '^RESULT' scenario.log || echo "RESULT $S: FAIL (no result)")"$'\n'
  "$B/bin/px4-shutdown" > /dev/null 2>&1; sleep 2; pkill -x px4 2>/dev/null
done
echo "--- summary"; printf "%s" "$SUMMARY"
printf "%s" "$SUMMARY" | grep -q FAIL && exit 1 || exit 0
