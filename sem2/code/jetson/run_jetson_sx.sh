#!/usr/bin/env bash
# Jetson-only experiments (no drone): full-period tick-input replay (e1), save/restore after a kill (s), CRaTER bundle (x), C core size (sz).
# ============================================================================
# run_jetson_sx.sh -- Jetson 단독(드론 없음) 실험 묶음 E′·S·X. 보드(e1·e4·e5)·QEMU 와 같은 실험:
#   e1  E′ tick 입력: Metop 평가 기간 271,680 tick(보드 e1·QEMU tick 입력과 같은 ticks_in.bin)을 운용점 3개로.
#       기대 경보(묶음의 expected_alerts.csv)와 e2e_compare_acta.py 로 대조. 배속 12000(운용점 셋 모두, 약 5.7 h 씩)
#   s   S 저장·복구: Rule-gated 전체 기간 2초 표본(배속 12000, 약 5.7 h)을 노드 상태 저장(state_path, 매일 00:00 tick)하며 돌리다가
#       중간(KILL_AT_S, 기본 10200 s)에 모든 노드를 SIGKILL(전원 차단과 같게 정리 없이), 같은 state_path 로 다시 띄우고 저장 시점 다음 표본부터 끝까지.
#       두 로그를 합쳐(겹친 tick 은 같은지 보고 뒤의 것) 기대 경보와 대조. 사람이 있으면 SIGKILL 대신 Jetson 전원을 실제로 끊어도 됨(POWER_CUT=1:
#       안내가 나오면 전원을 뽑았다 꽂고, 부팅 뒤 같은 명령을 RESUME=<결과 폴더> 로)
#   x   X 다른 검출기: CRaTER 묶음(data/bundles/crater/gated — Table 6 의 2024 파인튜닝 가중치·Rule-gated 운용점, 보드 e5 와 같은 값)으로
#       CRaTER 15분 tick 전체(596,257)를 tick 입력으로, 배속 12000(75 ms/tick, 약 12.4 h). 호스트 C 기준 경보 목록(같은 가중치 표)과 대조
#   sz  같은 C 코어를 Jetson CPU(aarch64)에서 빌드한 크기와 함수별 정적 스택
# Jetson 의 전체 기간 실험(E·E′·S·X)은 모두 배속 12000 하나로(상시 TCN 이 메시지를 잃지 않는 배속, J2 E2E 와 같음)
#   all sz → e1 → x → s
# Usage (from sem2/code/jetson/): nohup bash run_jetson_sx.sh all > <로그 파일> 2>&1 &   (약 35 h: sz 몇 분, e1 약 17 h, x 약 12.4 h, s 약 5.8 h)
#   나눠 돌리려면 단계마다: bash run_jetson_sx.sh sz | x | s | e1
# 결과: sem2/results/jetson_sx_${TAG}/{e1,s,x,size}/...   (TAG 기본 1119, 예: TAG=core4)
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
ACTA="$REPO/sem2"
TAG="${TAG:-1119}"   # 결과 폴더 이름의 끝. 코어 판이 바뀌면 새 TAG(예: core4 → results/jetson_sx_core4)로 결과가 섞이지 않게 한다
OUT="$ACTA/results/jetson_sx_${TAG}"
PY="${PY:-python3}"
KILL_AT_S="${KILL_AT_S:-10200}"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
PIDS=(); NAMES=(); TEGRA=""

start_tegra() { command -v tegrastats > /dev/null && { tegrastats --interval 1000 --logfile "$1/tegrastats.log" & TEGRA=$!; }; date +%s.%N > "$1/tegrastats_start_ts.txt"; }
stop_tegra() { [[ -n "$TEGRA" ]] && { kill -INT "$TEGRA" 2>/dev/null; sleep 1; kill -KILL "$TEGRA" 2>/dev/null; wait "$TEGRA" 2>/dev/null; TEGRA=""; }; date +%s.%N > "$1/tegrastats_end_ts.txt"; }
nodes() {  # nodes <rdir> <bundle mode dir> <mode> [state dir]
  local R="$1" b="$2" m="$3" S="${4:-}" P args=() i sp=""
  P="-p watchpoint_table:=$b/watchpoint_table.yaml -p actionpoint_table:=$b/actionpoint_table_$m.yaml -p mode:=$m -p result_dir:=$R"
  NAMES=()
  if [[ "$m" != "always_on_rule" ]]; then
    [[ -n "$S" ]] && sp="-p state_path:=$S/ai.pkl"
    # shellcheck disable=SC2086
    "$PY" "$HERE/ai_tcn_node.py" --ros-args $P $sp -p checkpoint:="$b/deploy.pt" -p torch_threads:=1 > "$R/ai.stdout" 2>&1 & PIDS+=($!); NAMES+=(ai)
  fi
  [[ -n "$S" ]] && sp="-p state_path:=$S/ap.pkl"
  # shellcheck disable=SC2086
  "$PY" "$HERE/ap_fsm_node.py" --ros-args $P $sp > "$R/ap.stdout" 2>&1 & PIDS+=($!); NAMES+=(ap)
  [[ -n "$S" ]] && sp="-p state_path:=$S/wp.pkl"
  # shellcheck disable=SC2086
  "$PY" "$HERE/wp_poes_node.py" --ros-args $P $sp > "$R/wp.stdout" 2>&1 & PIDS+=($!); NAMES+=(wp)
  for i in "${!NAMES[@]}"; do args+=("${NAMES[$i]}=${PIDS[$i]}"); done
  "$PY" "$HERE/proc_sampler.py" "$R" 1 "${args[@]}" > /dev/null 2>&1 & PIDS+=($!)
  sleep 8
}
stop_nodes() { kill -INT "${PIDS[@]}" 2>/dev/null; sleep 3; kill -KILL "${PIDS[@]}" 2>/dev/null; for p in "${PIDS[@]}"; do wait "$p" 2>/dev/null; done; PIDS=(); }
kill_nodes() { kill -KILL "${PIDS[@]}" 2>/dev/null; for p in "${PIDS[@]}"; do wait "$p" 2>/dev/null; done; PIDS=(); }
wait_done() {  # wait_done <rdir> <feeder pid>
  while [[ ! -f "$1/FEEDER_DONE" ]] && kill -0 "$2" 2>/dev/null; do sleep 2; done
  local last="" now stable=0
  while (( stable < 8 )); do now="$(stat -c %s "$1/log_ap.csv" 2>/dev/null)"; [[ "$now" == "$last" ]] && stable=$((stable + 1)) || { stable=0; last="$now"; }; sleep 1; done
}

do_e1() {
  local T="$ACTA/data/bundles/jetson_inputs/ticks_metop03.bin"
  for spec in "always_on_rule:$ACTA/data/bundles/final:12000.0" "gated:$ACTA/data/bundles/final:12000.0" "always_on_classifier:$ACTA/data/bundles/final:12000.0"; do
    IFS=: read -r m broot sp <<< "$spec"
    local R="$OUT/e1/$(date +%Y%m%d_%H%M%S)_${m}_ticks_x${sp%.*}"; mkdir -p "$R"
    say "e1 tick 입력 $m x$sp"; start_tegra "$R"; nodes "$R" "$broot/$m" "$m"
    "$PY" "$HERE/replay_feeder_node.py" --ros-args -p ticks_file:="$T" -p channels:=omni_p6 -p speed:="$sp" -p batch:=1 \
      -p result_dir:="$R" > "$R/feeder.stdout" 2>&1 & local F=$!
    wait_done "$R" $F; stop_nodes; stop_tegra "$R"
    "$PY" "$HERE/e2e_compare_acta.py" "$R" "$broot/$m" || say "!! e1 $m 경보 목록이 기대와 다름 -- $R/e2e_compare.json"
  done
}

do_x() {
  # Table 6 의 CRaTER 2024 파인튜닝 가중치(deploy.pt)·Rule-gated 운용점 묶음(code/5_deploy/03_bundle_crater.py, 보드 e5 와 같은 값)
  local B="$ACTA/data/bundles/crater/gated" R="$OUT/x/$(date +%Y%m%d_%H%M%S)_crater"; mkdir -p "$R"
  say "x CRaTER 파인튜닝 Rule-gated tick 입력 x12000"; start_tegra "$R"; nodes "$R" "$B" gated
  "$PY" "$HERE/replay_feeder_node.py" --ros-args -p ticks_file:="$B/crater_ticks.bin" -p channels:=omni_p6 -p speed:=12000.0 \
    -p batch:=1 -p result_dir:="$R" > "$R/feeder.stdout" 2>&1 & local F=$!
  wait_done "$R" $F; stop_nodes; stop_tegra "$R"
  "$PY" "$HERE/e2e_compare_acta.py" "$R" "$B" || say "!! x 경보 목록이 기대와 다름 -- $R/e2e_compare.json"
}

do_s() {
  local B="$ACTA/data/bundles/final/gated" R S
  if [[ -n "${RESUME:-}" ]]; then R="$RESUME"; else R="$OUT/s/$(date +%Y%m%d_%H%M%S)_gated"; mkdir -p "$R/run1" "$R/state"; fi
  S="$R/state"
  if [[ -z "${RESUME:-}" ]]; then
    say "s 1차: Rule-gated 전체 기간 x12000, 상태 저장, ${KILL_AT_S} s 뒤 끊음"
    nodes "$R/run1" "$B" gated "$S"
    "$PY" "$HERE/replay_feeder_node.py" --ros-args -p sat:=metop03 -p channels:=omni_p6 -p start:=2019-01-01 -p end:=2026-10-01 -p speed:=12000.0 \
      -p batch:=450 -p result_dir:="$R/run1" > "$R/run1/feeder.stdout" 2>&1 & local F=$!
    sleep "$KILL_AT_S"
    if [[ "${POWER_CUT:-0}" == "1" ]]; then
      say "*** 지금 Jetson 전원을 뽑고 10 초 뒤 다시 꽂으세요. 부팅 뒤: RESUME=$R bash run_jetson_sx.sh s ***"; sleep 3600; exit 0
    fi
    kill -KILL $F 2>/dev/null; kill_nodes; date +%s.%N > "$R/run1/killed_ts.txt"
    say "s 끊음: 마지막 저장 $(cat "$S/wp.pkl.resume.json" 2>/dev/null)"
  fi
  mkdir -p "$R/run2"
  local START_MS; START_MS="$("$PY" -c "import json; print(json.load(open('$S/wp.pkl.resume.json'))['last_input_t_ms'] + 1)")"
  local START; START="$("$PY" -c "import datetime; print(datetime.datetime.utcfromtimestamp($START_MS/1000).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3])")"
  say "s 2차: 저장 상태로 다시 띄우고 $START 부터 끝까지"
  nodes "$R/run2" "$B" gated "$S"
  "$PY" "$HERE/replay_feeder_node.py" --ros-args -p sat:=metop03 -p channels:=omni_p6 -p start:="$START" -p end:=2026-10-01 -p speed:=12000.0 \
    -p batch:=450 -p result_dir:="$R/run2" > "$R/run2/feeder.stdout" 2>&1 & local F2=$!
  wait_done "$R/run2" $F2; stop_nodes
  "$PY" - "$R" <<'PY'
import json, sys
from pathlib import Path
import pandas as pd
R = Path(sys.argv[1])
a, b = pd.read_csv(R / "run1/log_ap.csv"), pd.read_csv(R / "run2/log_ap.csv")
ov = a[a.t_end_ms.isin(b.t_end_ms)]
bb = b.set_index("t_end_ms").loc[ov.t_end_ms]
same = int((ov.ap_state.to_numpy() == bb.ap_state.to_numpy()).sum())
m = pd.concat([a[~a.t_end_ms.isin(b.t_end_ms)], b]).sort_values("t_end_ms")
(R / "merged").mkdir(exist_ok=True)
m.to_csv(R / "merged/log_ap.csv", index=False)
json.dump({"run1_ticks": len(a), "run2_ticks": len(b), "overlap_ticks": len(ov), "overlap_identical": same, "merged_ticks": len(m),
           "run2_restored": json.load(open(R / "run2/wp_startup.json"))["restored"]}, open(R / "merged/merge.json", "w"), indent=1)
print(open(R / "merged/merge.json").read())
PY
  "$PY" "$HERE/e2e_compare_acta.py" "$R/merged" "$B" || say "!! s 합친 경보 목록이 기대와 다름 -- $R/merged/e2e_compare.json"
}

do_sz() {  # 같은 C 코어를 Jetson CPU(aarch64) 에서 빌드한 크기와 함수별 정적 스택(QEMU·보드 빌드와 같은 -O2, 같은 파일)
  local R="$OUT/size"; mkdir -p "$R"; cd "$R" || return
  local C="$ACTA/code/mcu/core"
  for m in rule gated; do
    gcc -O2 -std=c99 -ffp-contract=off -fstack-usage -ffunction-sections -fdata-sections -I"$C" $([[ $m == rule ]] && echo -DSEP_NO_TCN) \
      -c "$C/sep_core.c" -o "sep_core_$m.o" && { [[ $m == rule ]] || gcc -O2 -std=c99 -fstack-usage -I"$C" -c "$C/sep_tcn.c" -o sep_tcn.o; }
  done
  { gcc --version | head -1; size sep_core_rule.o sep_core_gated.o sep_tcn.o; echo "-- 정적 스택(함수별, 큰 순)"; cat ./*.su | sort -t$'\t' -k2 -nr | head -15; } > size.txt 2>&1
  cat size.txt; cd - > /dev/null || true
}

case "${1:-}" in
  e1) do_e1 ;; x) do_x ;; s) do_s ;; sz) do_sz ;;
  all) do_sz; do_e1; do_x; do_s ;;
  *) echo "usage: bash run_jetson_sx.sh sz|e1|x|s|all"; exit 1 ;;
esac
say "끝 -> $OUT"
