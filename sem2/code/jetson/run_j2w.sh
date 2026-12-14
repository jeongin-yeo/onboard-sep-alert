#!/usr/bin/env bash
# Run the first part of the Jetson paper measurements: node/replay identity check, resource session W (9 cases x 3) and its aggregation.
# ============================================================================
# run_j2w.sh -- J2 의 앞부분만: 0 노드 동일성 + 1 세션 W(자원) + 그 폴더 집계(약 7 h)
# 묶음 final(동일성 확인은 consecutive 도), 결과 폴더 results/resource_acta_${TAG}.
# 나머지(층별, 전체 기간 E2E)와 J3 은 따로 돌린다(run_layers.sh, run_j2e.sh, run_jetson_sx.sh).
# Usage (Jetson, 껐다 켠 직후의 깨끗한 대기 상태에서, from sem2/code/jetson/):
#   TAG=core4 nohup bash run_j2w.sh > <로그 파일> 2>&1 &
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
B17="$REPO/sem2/data/bundles/consecutive"
R="$REPO/sem2/results"
PY="${PY:-python3}"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

busy() {  # 자기와 자기를 부른 셸(조상)은 빼고, 다른 Jetson 실험의 프로세스 번호(한 줄로 이어 건 'bash -c …' 가 걸리지 않게)
  local anc=" " p=$$
  while [[ -n "$p" && "$p" != "0" && "$p" != "1" ]]; do anc+="$p "; p="$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')"; done
  pgrep -f "$1" | while read -r q; do [[ "$anc" == *" $q "* ]] || echo "$q"; done
}
o="$(busy "MicroXRCEAgent|run_jetson_px4|run_resource_acta.sh|run_paper.sh|run_j2e.sh|run_jetson_sx")"
if [[ -n "$o" ]]; then
  say "!! 다른 실험이 돌고 있음(아래) -- 멈춤. 드론 실험이 끝났으면 Jetson 을 껐다 켠 뒤 다시"
  ps -o pid=,args= -p $o
  exit 1
fi
say "시작 J2-W (git $(git -C "$REPO" rev-parse --short HEAD), TAG=$TAG)"

cd "$HERE"
say "0 노드 동일성"
ok=1
for spec in "$B17/always_on_rule always_on_rule --model random" "$B17/always_on_classifier always_on_classifier" "$B17/gated gated" \
            "$B7/always_on_rule always_on_rule --model random" "$B7/always_on_classifier always_on_classifier"; do
  set -- $spec
  out="$("$PY" node_replay_check.py --bundle "$1" --mode "$2" "${@:3}" --start 2021-10-24 --end 2021-11-08 2>/dev/null | grep -c '"same_[a-z]*": true')"
  say "  $(basename "$(dirname "$1")")/$2: same_* true 개수 $out (2 이어야 함)"
  [[ "$out" == "2" ]] || ok=0
done
[[ "$ok" == "1" ]] || { say "노드 동일성 실패 -- 멈춤"; exit 1; }

idle_pair() { for s in idle idle_ros_rule idle_ros; do BUNDLE_ROOT="$1" RESULTS_ROOT="$2" REPS=1 bash run_resource_acta.sh "$s"; done; }
cases() { BUNDLE_ROOT="$1" RESULTS_ROOT="$2" CASE_MODES="$3" IDLE_REPS=0 REPS=3 bash run_resource_acta.sh cases; }

say "1 세션 W: 창 지속 Rule·TCN + Gated"
W="$R/resource_acta_${TAG}"
idle_pair "$B7" "$W"; cases "$B7" "$W" fsm; idle_pair "$B7" "$W"; cases "$B7" "$W" ai; idle_pair "$B7" "$W"; cases "$B7" "$W" gated; idle_pair "$B7" "$W"

say "5 집계(W)"
"$PY" aggregate_resource_acta.py "$W" || say "!! 집계 실패: $W"
say "끝 J2-W. 결과: results/resource_acta_${TAG}"
