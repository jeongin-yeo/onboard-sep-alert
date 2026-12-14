#!/usr/bin/env bash
# Jetson → ROS 2 → uXRCE-DDS → Pixhawk experiments: (a) alert → arm latency over 9 cases, (i) interference with the flight software.
# ============================================================================
# run_jetson_px4.sh -- Jetson → ROS 2 → uXRCE-DDS → Pixhawk 실험. 보드 단독 실험(board_session.py)과 같은 묶음·같은 정의:
#   a   경보 → 시동, 9 사례 × REPS(기본 3): Rule-gated(data/bundles/final/gated), 배속 9000, 경보마다 ARM 하나·풀리면 DISARM 하나
#       (PX4 가 이미 껐으면 명령 없음) — 보드 단계 a 와 같은 사례·배속·규칙·단계 경계. 사례마다 노드를 새로 띄움(보드도 사례마다 새로 시작)
#   i   비행 소프트웨어 간섭(보드 e2 와 같은 구간): A1 Jetson 노드 없음 600 s → B 사건 #11 재생 1 tick/s(2022-07-09 00:15~07-11, 하루 앞부터 데움)
#       경보에 시동 → C 고부하(상시 TCN 창, 50 tick/s = 배속 45000, 600 s) → A2 노드 없음 600 s. PX4 로그에 구간 표시(px4_mark.py)
# 두 묶음 모두 Jetson 쪽은 tegrastats·노드별 CPU/RSS 를, PX4 쪽은 비행 로그(배터리 전력·cpuload·제어 지연)를 남긴다.
# 프로펠러 없음, 배터리 꽂음(PX4 전력도 잼), 조종기 켬(E 스위치 위 Stabilized, 스로틀 아래). MicroXRCEAgent·PX4 연결을 먼저 띄운다.
# Usage (from sem2/code/jetson/):  bash run_jetson_px4.sh a      # 약 1 h 10 m (REPS=1 이면 약 25 m)
#                                  bash run_jetson_px4.sh i      # 약 37 m
# 결과: sem2/results/jetson_px4_${TAG}/{a,i}/<시각>_<사례>_rep<k>/ — 분석: python3 arm_bench_summary.py <결과>/a
# ============================================================================
set -uo pipefail
# ROS 2 환경을 스크립트가 직접 잡는다(아래 setup.bash 가운데 있는 것만 source). 워크스페이스 위치가 다르면 경로를 고치거나 셸에서 먼저 source 한다
set +u
for f in /opt/ros/humble/setup.bash "$HOME/work/ROS2/ws_sensor_combined/install/setup.bash" "$HOME/work/ROS2/px4_ros_uxrce_dds_ws/install/setup.bash"; do
  [[ -f "$f" ]] && source "$f"
done
set -u
export PYTHONPATH="/usr/lib/python3/dist-packages:/opt/ros/humble/lib/python3.10/site-packages:${PYTHONPATH:-}"
"${PY:-python3}" -c "import rclpy, numpy, yaml, pandas, pyarrow, torch; print('env ok: rclpy, torch', torch.__version__)" \
  || { echo "!! 파이썬 패키지를 불러오지 못함(위 오류 줄을 보내 주세요)"; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
B7="$REPO/sem2/data/bundles/final"
TAG="${TAG:-1119}"   # 결과 폴더 이름의 끝. 예: TAG=core4 → results/jetson_px4_core4
OUT="$REPO/sem2/results/jetson_px4_${TAG}"
PY="${PY:-python3}"
REPS="${REPS:-3}"
STATUS_TOPIC="${STATUS_TOPIC:-/fmu/out/vehicle_status_v1}"
CASES_JSON="$REPO/sem2/results/jetson_cases_1018.json"
say() { echo "[$(date '+%H:%M:%S')] $*"; }
mark() { "$PY" "$HERE/px4_mark.py" "$1" > /dev/null 2>&1 || say "!! px4_mark $1 실패"; }

ros2 topic list 2>/dev/null | grep -q "^$STATUS_TOPIC$" || { echo "!! $STATUS_TOPIC 없음: Agent·PX4 연결 확인(STATUS_TOPIC=/fmu/out/vehicle_status)"; exit 1; }
say "git $(git -C "$REPO" rev-parse --short HEAD)"

PIDS=(); TEGRA=""
start_tegra() { command -v tegrastats > /dev/null && { tegrastats --interval 1000 --logfile "$1/tegrastats.log" & TEGRA=$!; }; date +%s.%N > "$1/tegrastats_start_ts.txt"; }
stop_tegra() { [[ -n "$TEGRA" ]] && { kill -INT "$TEGRA" 2>/dev/null; sleep 1; kill -KILL "$TEGRA" 2>/dev/null; wait "$TEGRA" 2>/dev/null; TEGRA=""; }; date +%s.%N > "$1/tegrastats_end_ts.txt"; }
nodes() {  # nodes <rdir> <bundle dir> <mode> <arm 0|1>   (묶음의 표 이름 = actionpoint_table_<mode>.yaml)
  local R="$1" b="$2" m="$3" P args=() i
  P="-p watchpoint_table:=$b/watchpoint_table.yaml -p actionpoint_table:=$b/actionpoint_table_$m.yaml -p mode:=$m -p result_dir:=$R"
  NAMES=()
  "$PY" "$HERE/sc_offboard_node.py" --ros-args -p result_dir:="$R" -p passive:=false -p no_px4:=false -p bench_arm:=$([[ "$4" == 1 ]] && echo true || echo false)     -p status_topic:="$STATUS_TOPIC" > "$R/sc.stdout" 2>&1 & PIDS+=($!); NAMES+=(sc)
  if [[ "$m" != "always_on_rule" ]]; then
    # shellcheck disable=SC2086
    "$PY" "$HERE/ai_tcn_node.py" --ros-args $P -p checkpoint:="$b/deploy.pt" -p torch_threads:=1 > "$R/ai.stdout" 2>&1 & PIDS+=($!); NAMES+=(ai)
  fi
  # shellcheck disable=SC2086
  "$PY" "$HERE/ap_fsm_node.py" --ros-args $P > "$R/ap.stdout" 2>&1 & PIDS+=($!); NAMES+=(ap)
  # shellcheck disable=SC2086
  "$PY" "$HERE/wp_poes_node.py" --ros-args $P > "$R/wp.stdout" 2>&1 & PIDS+=($!); NAMES+=(wp)
  for i in "${!NAMES[@]}"; do args+=("${NAMES[$i]}=${PIDS[$i]}"); done
  "$PY" "$HERE/proc_sampler.py" "$R" 1 "${args[@]}" > /dev/null 2>&1 & PIDS+=($!)      # 노드별 CPU %·RSS(Jetson 사례 측정과 같은 표본기)
  sleep 8                                     # 모델 불러오기, timesync 수렴
}
stop_nodes() { kill -INT "${PIDS[@]}" 2>/dev/null; sleep 3; kill -KILL "${PIDS[@]}" 2>/dev/null; for p in "${PIDS[@]}"; do wait "$p" 2>/dev/null; done; PIDS=(); }
feeder() {  # feeder <rdir> <start> <end> <speed>  — 반드시 '&' 로만 부름: exec 로 바뀌어 $! 가 공급기 PID 가 됨
  exec "$PY" "$HERE/replay_feeder_node.py" --ros-args -p sat:=metop03 -p channels:=omni_p6 -p start:="$2" -p end:="$3" -p speed:="$4" -p batch:=450 \
    -p result_dir:="$1" > "$1/feeder.stdout" 2>&1
}
feed() {  # feed <rdir> <start> <end> <speed>
  # 공급기는 재생을 마쳐도 스스로 꺼지지 않고 FEEDER_DONE 만 남긴다 → 그 파일을 보고 끈다(run_jetson_sx.sh·run_resource_acta.sh 와 같음).
  # 공급기가 꺼지기를 기다리면 첫 사례에서 멈춘다.
  feeder "$@" & local fp=$!
  while [[ ! -f "$1/FEEDER_DONE" ]] && kill -0 "$fp" 2>/dev/null; do sleep 1; done
  kill -INT "$fp" 2>/dev/null; sleep 1; kill -KILL "$fp" 2>/dev/null; wait "$fp" 2>/dev/null
  [[ -f "$1/FEEDER_DONE" ]] || say "!! 공급기가 FEEDER_DONE 없이 끝남: $1/feeder.stdout 를 보내 주세요"
}
cfield() { "$PY" -c "import json,sys; c=[c for c in json.load(open('$CASES_JSON',encoding='utf-8'))['cases'] if c['case']==sys.argv[1]][0]; print(c[sys.argv[2]])" "$1" "$2"; }
cnames() { "$PY" -c "import json; print(' '.join(c['case'] for c in json.load(open('$CASES_JSON',encoding='utf-8'))['cases']))"; }

case "${1:-}" in
a)
  mkdir -p "$OUT/a"
  for ((k = 1; k <= REPS; k++)); do
    for c in ${CASES:-$(cnames)}; do
      R="$OUT/a/$(date +%Y%m%d_%H%M%S)_${c}_rep$k"; mkdir -p "$R"
      start_tegra "$R"; nodes "$R" "$B7/gated" gated 1
      mark 42
      say "a $c rep $k: replay $(cfield "$c" start)..$(cfield "$c" end) x9000"
      feed "$R" "$(cfield "$c" start)" "$(cfield "$c" end)" 9000.0
      sleep 6; mark 19                          # 마지막 판정·DISARM 기록, 다음 사례 전까지 대기 표시
      stop_nodes; stop_tegra "$R"
      say "a $c rep $k: $(grep -c '^ARM_CMD' "$R/bench_log.csv" 2>/dev/null) ARM / $(grep -c '^DISARM_CMD' "$R/bench_log.csv" 2>/dev/null) DISARM"   # '^' 없이 ARM_CMD 만 세면 DISARM_CMD 줄도 센다
      sleep 3
    done
  done
  "$PY" "$HERE/arm_bench_summary.py" "$OUT/a" || true ;;
i)
  R="$OUT/i/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$R"; start_tegra "$R"
  say "i A1: Jetson 노드 없음 600 s"; mark 1; sleep 600
  say "i B: 사건 #11 1 tick/s(2022-07-08 부터 데움 96 tick, 07-09 00:15 부터 192 tick), 경보에 시동"
  mkdir -p "$R/B"; nodes "$R/B" "$B7/gated" gated 1; mark 9
  ( sleep 96; mark 2 ) & MK=$!
  feed "$R/B" 2022-07-08 2022-07-11 900.0; wait $MK 2>/dev/null; sleep 6; stop_nodes
  say "i C: 상시 TCN 창 50 tick/s(배속 45000) 600 s"
  mkdir -p "$R/C"; nodes "$R/C" "$B7/always_on_classifier" always_on_classifier 0; mark 3
  feeder "$R/C" 2020-01-01 2021-01-01 45000.0 & FD=$!          # 600 s 뒤 끔(1년치는 701 s 라 다 보내기 전에 끊김 — 의도)
  sleep 600; kill -INT $FD 2>/dev/null; pkill -INT -f replay_feeder_node.py 2>/dev/null; sleep 3; stop_nodes
  say "i A2: Jetson 노드 없음 600 s"; mark 4; sleep 600; mark 5
  stop_tegra "$R"; say "i done -> $R (PX4 로그는 보드 SD 의 log/ 에서, flight_ulog.py 가 구간 표시 31010 으로 나눔)" ;;
*) echo "usage: bash run_jetson_px4.sh a|i"; exit 1 ;;
esac
