#!/usr/bin/env bash
# Resource measurement runner for the Jetson node chain: starts tegrastats, the nodes and the replay feeder for one scenario and logs timing, CPU, memory and power.
# ============================================================================
# run_resource_acta.sh -- 최종 운용점 자원 측정 실행기(Jetson).
# 방식: tegrastats, 하류 노드 먼저 기동, 마커(FEEDER_DONE) 폴링, SIGINT -> 3초 -> SIGKILL, 시나리오 차분.
# 노드 구성: 공급기 + WP·AP·AI.
#
# 시나리오(첫 인자):
#   idle      노드 없음, tegrastats 만 DURATION 초                     (a)
#   idle_ros  WP·AP·AI 기동, 공급기 없음, DURATION 초                   (a')  (b)-(a') = 알고리즘 증분
#   noros_fsm|noros_ai|noros_gated  ROS 2 없이 같은 코어를 한 프로세스로(core_noros_run.py), 같은 공급 시각 -- 층별 L3
#   idle_ros_rule  WP·AP 만 기동(Rule 구성, PyTorch 없음), 공급기 없음, DURATION 초 -- 미들웨어 기준선을 구성별로
#   fsm       WP·AP, 묶음 always_on_rule                                (b)
#   ai        WP·AP·AI, 묶음 always_on_classifier                       (c)
#   gated     WP·AP·AI, 묶음 gated(게이트 시점 배경 고정)               (d)
#   all       위 다섯을 차례로(재생 구간은 START·END 하나)
#   cases     사례별(results/jetson_cases_1018.json: 조용한 구간·작은·큰·이중·삼중 peak·이벤트 묶음·
#             놓친 이벤트·오경보·결측) × fsm·ai·gated × REPS, 그리고 idle·idle_ros × REPS. 사례마다 하루 앞부터 재생(배경 채우기)
#   speed     배속 대조: 사례 small 을 gated 로 18000·9000·4500배(15분 tick = 50·100·200 ms) 1회씩, 큰 값부터(지연 중앙값이 같으면 그 배속까지 왜곡 없음)
#   e2e_fsm | e2e_ai | e2e_gated   전체 기간 E2E: Metop03 2019-01-01 ~ 2026-10-01 을 한 모드로 끝까지(1회).
#             끝나면 e2e_compare_acta.py 로 파이썬 코어의 기대 경보(묶음의 expected_alerts.csv)와 tick 단위 대조
# 묶음(BUNDLE_ROOT): 기본 sem2/data/bundles/consecutive/<모드>/(code/5_deploy/01_bundle_consecutive.py, 40 tick, madlog).
#   논문 측정은 BUNDLE_ROOT=sem2/data/bundles/final 로 부른다(run_j2w.sh, run_j2e.sh, run_layers.sh).
#
# 측정 값(aggregate_resource_acta.py 가 모음):
#   tegrastats.log  보드 전력(VDD_IN)·RAM·코어별 CPU          proc_log.csv  노드별 CPU %·RSS·최대 RSS(proc_sampler.py)
#   log_ap.csv      wp_eval_ms·dds_transport_ms·fsm_eval_ms·node_latency_ms
#   ai_log.csv · zbuf_log.csv · ai_startup.json   infer_ms·activation_total_ms·zbuf_update_ms·model_load_ms
#   feeder_log.csv  공급기 비용(측정 대상 아님, 참고)          run_meta.json  조건 전부
#
# 조건(환경변수와 기본값):
#   START/END      재생 구간(기본 2021-10-24 ~ 2021-11-08: 2021-10-28 이벤트, 첫날은 W1 배경 채우기)
#   MEASURE_FROM   집계 시작 tick(기본 2021-10-25, 그 전은 배경 준비 구간이라 집계 제외)
#   SPEED · BATCH  가속 재생(기본 9000배 = 15분 tick 이 0.1 s, bin 하나 = 450 표본). 실시간은 SPEED=1 BATCH=1
#   REPS           시나리오당 반복(기본 3)       DURATION  idle·idle_ros 시간(초, 기본 600)
#   TORCH_THREADS  AI 노드 torch 스레드(기본 1)  WITH_SC   1 이면 SC 노드(passive, no_px4)도 기동(종단 지연 e2e_ms)
#   TEGRA_INTERVAL_MS(1000) · TEGRA_PRESTART_SEC(30) · PROC_INTERVAL_S(1)
#   CASE_MODES     cases 에서 돌릴 모드(기본 "fsm ai gated")   IDLE_REPS  cases 의 idle·idle_ros 반복(기본 REPS, 0 이면 생략)
#
# Usage (ROS 2 환경을 source 한 셸, from sem2/code/jetson/):
#   bash run_resource_acta.sh all
#   bash run_resource_acta.sh gated --smoke        # 1회, 짧은 구간
#   bash run_resource_acta.sh all --dry-run        # 명령만 출력
# ============================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$HERE/../../.." && pwd)}"
BUNDLE_ROOT="${BUNDLE_ROOT:-$REPO/sem2/data/bundles/consecutive}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO/sem2/results/resource_acta}"
PY="${PY:-python3}"

SAT="${SAT:-metop03}"
START="${START:-2021-10-24}"
END="${END:-2021-11-08}"
MEASURE_FROM="${MEASURE_FROM:-2021-10-25}"
SPEED="${SPEED:-9000.0}"                 # 15분 tick = 0.1 s(10 Hz). speed 대조(18000·9000·4500 = tick 50·100·200 ms)로 정한 값
[[ "$SPEED" == *.* ]] || SPEED="$SPEED.0" # 공급기 speed 매개변수는 DOUBLE: 정수(18000)를 넘기면 공급기가 바로 죽는다
BATCH="${BATCH:-450}"
REPS="${REPS:-3}"
DURATION="${DURATION:-600}"
CASE_MODES="${CASE_MODES:-fsm ai gated}"
IDLE_REPS="${IDLE_REPS:-$REPS}"
TORCH_THREADS="${TORCH_THREADS:-1}"
WITH_SC="${WITH_SC:-0}"
TEGRA_INTERVAL_MS="${TEGRA_INTERVAL_MS:-1000}"
TEGRA_PRESTART_SEC="${TEGRA_PRESTART_SEC:-30}"
PROC_INTERVAL_S="${PROC_INTERVAL_S:-1}"
STABLE_SEC="${STABLE_SEC:-10}"        # 공급기 종료 뒤 노드 로그가 이만큼 안 늘면 끝난 것으로 본다
DRY_RUN=0

SCN="${1:-}"; shift || true
for arg in "$@"; do
  case "$arg" in
    --smoke)   REPS=1; END="${SMOKE_END:-2021-10-26}"; DURATION="${SMOKE_DURATION:-30}"; TEGRA_PRESTART_SEC=5 ;;
    --dry-run) DRY_RUN=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 1 ;;
  esac
done
case "$SCN" in idle|idle_ros|idle_ros_rule|fsm|ai|gated|noros_fsm|noros_ai|noros_gated|all|cases|speed|e2e_fsm|e2e_ai|e2e_gated) ;;
  *) echo "usage: $0 {idle|idle_ros|fsm|ai|gated|all|cases|speed|e2e_fsm|e2e_ai|e2e_gated} [--smoke] [--dry-run]" >&2; exit 1 ;; esac
CASES_JSON="${CASES_JSON:-$REPO/sem2/results/jetson_cases_1018.json}"
CASE=""                                   # 지금 도는 사례 이름(run_meta 에 기록)

declare -A MODE=([fsm]=always_on_rule [ai]=always_on_classifier [gated]=gated [idle_ros]=gated [idle_ros_rule]=always_on_rule [noros_fsm]=always_on_rule [noros_ai]=always_on_classifier [noros_gated]=gated
                 [e2e_fsm]=always_on_rule [e2e_ai]=always_on_classifier [e2e_gated]=gated)
PIDS=(); NAMES=(); TEGRA_PID=""; SAMPLER_PID=""

say() { echo "  $*"; }
launch() {  # launch <이름> <명령...>
  local name="$1"; shift
  if [[ "$DRY_RUN" == "1" ]]; then say "[dry-run] ($name) $*"; return 0; fi
  say "($name) $*"
  "$@" > "$RDIR/${name}.stdout" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name")
}
start_tegrastats() {
  if [[ "$DRY_RUN" == "1" ]]; then say "[dry-run] tegrastats --interval $TEGRA_INTERVAL_MS --logfile $RDIR/tegrastats.log"; return 0; fi
  if command -v tegrastats > /dev/null; then
    tegrastats --interval "$TEGRA_INTERVAL_MS" --logfile "$RDIR/tegrastats.log" &
    TEGRA_PID=$!
  else
    say "!! tegrastats 없음(Jetson 이 아님) -- 보드 전력·RAM 은 빠진다"
  fi
  date +%s.%N > "$RDIR/tegrastats_start_ts.txt"
  sleep "$TEGRA_PRESTART_SEC"           # 노드 기동 전 기준 구간(집계 제외)
}
start_sampler() {
  [[ "$DRY_RUN" == "1" || ${#PIDS[@]} -eq 0 ]] && return 0
  local args=() i
  for i in "${!PIDS[@]}"; do args+=("${NAMES[$i]}=${PIDS[$i]}"); done
  "$PY" "$HERE/proc_sampler.py" "$RDIR" "$PROC_INTERVAL_S" "${args[@]}" &
  SAMPLER_PID=$!
}
stop_all() {
  [[ "$DRY_RUN" == "1" ]] && { say "[dry-run] 종료(SIGINT -> 3초 -> SIGKILL)"; return 0; }
  [[ -n "$SAMPLER_PID" ]] && kill -INT "$SAMPLER_PID" 2>/dev/null
  if [[ ${#PIDS[@]} -gt 0 ]]; then
    kill -INT "${PIDS[@]}" 2>/dev/null; sleep 3; kill -KILL "${PIDS[@]}" 2>/dev/null
    local p; for p in "${PIDS[@]}"; do wait "$p" 2>/dev/null; done      # 인자 없는 wait 금지(tegrastats 까지 기다리게 됨)
  fi
  if [[ -n "$SAMPLER_PID" ]]; then   # 공급기가 바로 죽으면 표본기가 SIGINT 처리기를 걸기 전에 신호를 받아 무시하고 계속 돎 → 기다렸다가 강제 종료
    local k; for k in 1 2 3 4 5; do kill -0 "$SAMPLER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$SAMPLER_PID" 2>/dev/null; wait "$SAMPLER_PID" 2>/dev/null
  fi
  if [[ -n "$TEGRA_PID" ]]; then kill -INT "$TEGRA_PID" 2>/dev/null; sleep 1; kill -KILL "$TEGRA_PID" 2>/dev/null; wait "$TEGRA_PID" 2>/dev/null; fi
  date +%s.%N > "$RDIR/tegrastats_end_ts.txt"
  PIDS=(); NAMES=(); TEGRA_PID=""; SAMPLER_PID=""
}
wait_replay_done() {  # 공급기 FEEDER_DONE 뒤 AP(·AI) 로그가 STABLE_SEC 동안 안 늘면 끝
  [[ "$DRY_RUN" == "1" ]] && { say "[dry-run] FEEDER_DONE 폴링 생략"; return 0; }
  local fpid="" i
  for i in "${!NAMES[@]}"; do [[ "${NAMES[$i]}" == "feeder" ]] && fpid="${PIDS[$i]}"; done
  while [[ ! -f "$RDIR/FEEDER_DONE" ]]; do
    local alive=0 p; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [[ "$alive" == "0" ]] && { echo "  !! 노드가 모두 끝났는데 FEEDER_DONE 없음 -- $RDIR 확인" >&2; return 1; }
    # 공급기만 죽어도 끝낸다(다른 노드는 입력을 기다리며 계속 살아 있어, 안 그러면 끝없이 기다린다)
    if [[ -n "$fpid" ]] && ! kill -0 "$fpid" 2>/dev/null && [[ ! -f "$RDIR/FEEDER_DONE" ]]; then
      echo "  !! 공급기가 FEEDER_DONE 없이 끝남 -- $RDIR/feeder.stdout 확인" >&2; return 1
    fi
    sleep 2
  done
  local last="" now stable=0
  while (( stable < STABLE_SEC )); do
    now="$(stat -c %s "$RDIR/log_ap.csv" "$RDIR/ai_log.csv" 2>/dev/null | tr '\n' ' ')"
    if [[ "$now" == "$last" ]]; then stable=$((stable + 1)); else stable=0; last="$now"; fi
    sleep 1
  done
}
write_meta() {  # write_meta <scenario> <rep> <mode|->
  [[ "$DRY_RUN" == "1" ]] && return 0
  "$PY" - "$RDIR" "$1" "$2" "$3" <<PYEOF
import json, os, subprocess, sys, time
rdir, scn, rep, mode = sys.argv[1:5]
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception: return None
meta = dict(scenario=scn, rep=rep, case="$CASE", mode=None if mode == "-" else mode, bundle=None if mode == "-" else os.path.join("$BUNDLE_ROOT", mode),
            sat="$SAT", start="$START", end="$END", measure_from="$MEASURE_FROM", speed=float("$SPEED"), batch=int("$BATCH"),
            duration_s=float("$DURATION"), torch_threads=int("$TORCH_THREADS"), with_sc=int("$WITH_SC"),
            tegra_interval_ms=float("$TEGRA_INTERVAL_MS"), tegra_prestart_sec_excluded=float("$TEGRA_PRESTART_SEC"),
            proc_interval_s=float("$PROC_INTERVAL_S"), git=sh("git -C $REPO rev-parse HEAD"), git_dirty=bool(sh("git -C $REPO status --porcelain")),
            nvpmodel=sh("nvpmodel -q"), jetson_clocks=sh("jetson_clocks --show | head -5"), hostname=sh("hostname"),
            uname=sh("uname -a"), created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            power_note="가속 재생의 전력·CPU 는 비행 조건이 아니다(IAA 와 같은 경고). 지연(ms)은 배속과 무관")
json.dump(meta, open(os.path.join(rdir, "run_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PYEOF
}
node_params() {  # node_params <mode>
  local b="$BUNDLE_ROOT/$1"
  echo "-p watchpoint_table:=$b/watchpoint_table.yaml -p actionpoint_table:=$b/actionpoint_table_$1.yaml -p mode:=$1 -p result_dir:=$RDIR"
}

run_one() {  # run_one <scenario> <rep>
  local scn="$1" rep="$2" mode="${MODE[$1]:--}"
  RDIR="$RESULTS_ROOT/$(date +%Y%m%d_%H%M%S)_${scn}${CASE:+_$CASE}_x${SPEED%.*}_rep${rep}"
  [[ "$DRY_RUN" == "1" ]] || mkdir -p "$RDIR"
  echo "──────── RUN $scn rep$rep  mode=$mode  -> $RDIR"
  start_tegrastats
  if [[ "$scn" == noros_* ]]; then          # 층별 L3: ROS 2 없이 같은 코어 한 프로세스(core_noros_run.py), 이름은 feeder
    launch feeder "$PY" "$HERE/core_noros_run.py" --bundle "$BUNDLE_ROOT/$mode" --mode "$mode" --sat "$SAT" --start "$START" --end "$END" \
      --speed "$SPEED" --batch "$BATCH" --result-dir "$RDIR" --torch-threads "$TORCH_THREADS"
    [[ "$DRY_RUN" == "1" ]] || sleep 5
    start_sampler
  elif [[ "$scn" != "idle" ]]; then
    local P; P="$(node_params "$mode")"
    [[ "$WITH_SC" == "1" && "$scn" != idle_ros* ]] && launch sc "$PY" "$HERE/sc_offboard_node.py" --ros-args -p result_dir:="$RDIR" -p passive:=true -p no_px4:=true
    if [[ "$scn" != "fsm" && "$scn" != "e2e_fsm" && "$scn" != "idle_ros_rule" ]]; then
      # shellcheck disable=SC2086
      launch ai "$PY" "$HERE/ai_tcn_node.py" --ros-args $P -p checkpoint:="$BUNDLE_ROOT/$mode/deploy.pt" -p torch_threads:="$TORCH_THREADS"
    fi
    # shellcheck disable=SC2086
    launch ap "$PY" "$HERE/ap_fsm_node.py" --ros-args $P
    # shellcheck disable=SC2086
    launch wp "$PY" "$HERE/wp_poes_node.py" --ros-args $P
    [[ "$DRY_RUN" == "1" ]] || sleep 5   # 노드 준비(모델 불러오기) 시간
    start_sampler
  fi
  case "$scn" in
    idle|idle_ros|idle_ros_rule) [[ "$DRY_RUN" == "1" ]] && say "[dry-run] sleep $DURATION" || sleep "$DURATION" ;;
    noros_*) wait_replay_done ;;
    *)
      launch feeder "$PY" "$HERE/replay_feeder_node.py" --ros-args -p sat:="$SAT" -p channels:=omni_p6 -p start:="$START" \
        -p end:="$END" -p speed:="$SPEED" -p batch:="$BATCH" -p result_dir:="$RDIR"
      wait_replay_done ;;
  esac
  stop_all
  write_meta "$scn" "$rep" "$mode"
  if [[ "$scn" == e2e_* && "$DRY_RUN" != "1" ]]; then
    "$PY" "$HERE/e2e_compare_acta.py" "$RDIR" "$BUNDLE_ROOT/$mode" || echo "  !! E2E 경보 목록이 Windows 와 다름 -- $RDIR/e2e_compare.json"
  fi
  echo "──────── done $scn rep$rep"
}
case_field() { "$PY" -c "import json,sys; c=[c for c in json.load(open('$CASES_JSON',encoding='utf-8'))['cases'] if c['case']==sys.argv[1]][0]; print(c[sys.argv[2]])" "$1" "$2"; }
case_names() { "$PY" -c "import json; print(' '.join(c['case'] for c in json.load(open('$CASES_JSON',encoding='utf-8'))['cases']))"; }

echo "############################################################################"
echo "# 가속 재생(SPEED=$SPEED)의 전력·CPU 는 비행 조건이 아니다. 지연(ms)·메모리는 배속과 무관하게 유효. #"
echo "############################################################################"
if [[ "$SCN" == "cases" ]]; then
  for ((r = 1; r <= IDLE_REPS; r++)); do run_one idle "$r"; run_one idle_ros "$r"; done
  for c in $(case_names); do
    CASE="$c"; START="$(case_field "$c" start)"; MEASURE_FROM="$(case_field "$c" measure_from)"; END="$(case_field "$c" end)"
    for s in $CASE_MODES; do for ((r = 1; r <= REPS; r++)); do run_one "$s" "$r"; done; done
  done
elif [[ "$SCN" == "speed" ]]; then
  CASE=small; START="$(case_field small start)"; MEASURE_FROM="$(case_field small measure_from)"; END="$(case_field small end)"
  for SPEED in 18000.0 9000.0 4500.0; do run_one gated 1; done
elif [[ "$SCN" == e2e_* ]]; then
  CASE=full; START=2019-01-01; MEASURE_FROM=2019-01-01; END=2026-10-01
  TEGRA_INTERVAL_MS="${E2E_TEGRA_INTERVAL_MS:-10000}"; PROC_INTERVAL_S="${E2E_PROC_INTERVAL_S:-10}"   # 긴 실행: 표본 간격을 늘림
  run_one "$SCN" 1
else
  SCNS=("$SCN"); [[ "$SCN" == "all" ]] && SCNS=(idle idle_ros fsm ai gated)
  for s in "${SCNS[@]}"; do
    for ((r = 1; r <= REPS; r++)); do run_one "$s" "$r"; done
  done
fi
echo "끝. 집계: $PY $HERE/aggregate_resource_acta.py $RESULTS_ROOT"
