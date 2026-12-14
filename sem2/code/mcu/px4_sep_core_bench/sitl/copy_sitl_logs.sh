#!/usr/bin/env bash
# Copy the per-scenario scenario.log files left by run_sitl.sh into a results folder (home path replaced by ~).
# copy_sitl_logs.sh -- run_sitl.sh 가 남긴 시나리오별 scenario.log 를 저장소 결과 폴더로 복사(홈 경로는 ~ 로 바꿈).
# Usage (from sem2/, WSL): bash code/mcu/px4_sep_core_bench/sitl/copy_sitl_logs.sh <결과 폴더>      예: ... copy_sitl_logs.sh results/px4_sitl_core4
# (wsl.exe -- bash -c "..." 는 바깥 셸이 $ 를 먼저 풀어서 파일로 둠)
set -uo pipefail
D="$1"; n=0
for s in disarmed notify mission_hold mission_hold_resume mission_land pilot_override jitter ground_arm auto_arm feed_arm; do
  f="$HOME/px4_out/sitl/$s/scenario.log"
  [ -f "$f" ] || { echo "없음: $s"; continue; }
  mkdir -p "$D/$s" && sed "s#$HOME#~#g" "$f" > "$D/$s/scenario.log" && n=$((n + 1))
done
echo "복사 $n 개 -> $D"
