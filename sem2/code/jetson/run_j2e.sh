#!/usr/bin/env bash
# Run the full-period end-to-end replay on the Jetson node chain for one or more operating points (fsm | ai | gated).
# ============================================================================
# run_j2e.sh -- J2 의 전체 기간 E2E 를 운용점 하나씩(하나에 약 5.7 h)
# 묶음 final, 배속 12000, 결과 폴더 results/e2e_${TAG}.
# Table 4 의 Jetson tick 당 시간(code/6_hardware/01_jetson_runtime.py)과 Jetson 전체 기간 판정 대조가 여기서 나온다.
# Usage (Jetson 혼자, 다른 Jetson 실험이 돌지 않을 때, from sem2/code/jetson/):
#   TAG=core4 nohup bash run_j2e.sh gated > <로그 파일> 2>&1 &      # 운용점: fsm(Rule 창) | ai(상시 TCN 창) | gated
#   여러 개를 이어서: TAG=core4 nohup bash run_j2e.sh gated fsm ai > <로그 파일> 2>&1 &
# ============================================================================
set -uo pipefail
set +u
for f in /opt/ros/humble/setup.bash "$HOME/work/ROS2/ws_sensor_combined/install/setup.bash" "$HOME/work/ROS2/px4_ros_uxrce_dds_ws/install/setup.bash"; do
  [[ -f "$f" ]] && source "$f"
done
set -u
export PYTHONPATH="/usr/lib/python3/dist-packages:/opt/ros/humble/lib/python3.10/site-packages:${PYTHONPATH:-}"
"${PY:-python3}" -c "import rclpy, numpy, yaml, pandas, pyarrow, torch; print('env ok: rclpy, torch', torch.__version__)" \
  || { echo "!! 파이썬 패키지를 불러오지 못함(위 오류 줄을 보내 주세요)"; exit 1; }
TAG="${TAG:-core4}"; export TAG
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
B7="$REPO/sem2/data/bundles/final"
R="$REPO/sem2/results"
PY="${PY:-python3}"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
[[ $# -ge 1 ]] || { echo "usage: $0 {fsm|ai|gated} [...]"; exit 2; }
for m in "$@"; do case "$m" in fsm|ai|gated) ;; *) echo "!! 모르는 운용점: $m (fsm ai gated 만)"; exit 2 ;; esac; done
busy() {  # 자기와 자기를 부른 셸(조상)은 빼고, 다른 Jetson 실험의 프로세스 번호(한 줄로 이어 건 'bash -c …' 가 걸리지 않게)
  local anc=" " p=$$
  while [[ -n "$p" && "$p" != "0" && "$p" != "1" ]]; do anc+="$p "; p="$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')"; done
  pgrep -f "$1" | while read -r q; do [[ "$anc" == *" $q "* ]] || echo "$q"; done
}
o="$(busy "MicroXRCEAgent|run_jetson_px4|run_resource_acta.sh|run_paper.sh|run_j2w.sh|run_jetson_sx")"
if [[ "${SKIP_GUARD:-0}" != "1" && -n "$o" ]]; then   # SKIP_GUARD=1: 검사를 건너뜀
  say "!! 다른 Jetson 실험이 돌고 있음(아래) -- 멈춤"
  ps -o pid=,args= -p $o
  exit 1
fi
cd "$HERE"
say "시작 E2E $* (git $(git -C "$REPO" rev-parse --short HEAD), TAG=$TAG)"
for m in "$@"; do
  say "E2E $m 시작"
  BUNDLE_ROOT="$B7" RESULTS_ROOT="$R/e2e_${TAG}" SPEED=12000 bash run_resource_acta.sh "e2e_$m"
  say "E2E $m 끝 rc=$?"
done
"$PY" aggregate_resource_acta.py "$R/e2e_${TAG}" || say "!! 집계 실패: $R/e2e_${TAG}"
grep -h -E "\"(same_alerts|n_jetson|n_windows|ticks_logged)\"" "$R"/e2e_${TAG}/*/e2e_compare.json 2>/dev/null | sort | uniq -c
say "끝 E2E $*"
