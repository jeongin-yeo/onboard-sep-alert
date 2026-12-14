#!/usr/bin/env bash
# Layer-by-layer cost measurement on the Jetson: Python core without ROS 2 (paced and unpaced) and the C99 core built with gcc.
# ============================================================================
# run_layers.sh -- 층별 측정. 자원 세션(run_j2w.sh) 다음에 따로 돌린다.
# TAG(기본 1110)가 결과 폴더 이름의 끝: TAG=1119 → results/resource_acta_1119_noros, results/layers_1119
# 같은 계산을 한 층씩 벗겨 가며 재서, 원고의 Jetson ROS 2 측정값(L2)에서 미들웨어·전달 비용과 알고리즘 비용을 나눌 수 있게 한다.
#   L0 idle            노드 없음                                  (자원 세션 W 에도 있음, run_j2w.sh)
#   L1 idle_ros(_rule) ROS 2 노드만, 자료 없음, 구성별             (자원 세션 W)
#   L2 fsm|ai|gated    ROS 2 노드 전체 + 자료(9 사례 x 3)          (자원 세션 W)
#   L3 noros_*         같은 Python 코어를 ROS 2 없이 한 프로세스, 같은 공급 시각(9 사례 x 3)   <- 여기 1
#   L3' 같은 코어, 기다림 없이(speed 0), 고정 구간 2024-05-01~08-01: tick 당 순수 처리 시간      <- 여기 2
#   L4 C99 코어를 Jetson CPU 에서 직접(gcc -O2), 같은 고정 구간: host_core bench 5 설정 x 3 회     <- 여기 3
# 비교: L2−L1 = 알고리즘 + ROS 2 전달, L3−L0 = 알고리즘만(Python), L2−L3 = ROS 2 비용, L3'−L4 = Python 대비 C, L4 와 QEMU 명령어 수.
# 묶음: 세 운용점 모두 data/bundles/final(always_on_rule, always_on_classifier, gated).
# 결과: results/resource_acta_${TAG}_noros(L3), results/layers_${TAG}/{core_unpaced_<mode>, c_bench.jsonl, build.txt}(L3'·L4)
# 예상: L3 약 4.5 h(사례마다 TCN 모드 포함, idle 4회), L3' 약 0.5 h, L4 약 0.2 h.
# Usage (단독 실행, ROS 2 를 source 한 셸, from sem2/code/jetson/): nohup bash run_layers.sh > <로그 파일> 2>&1 &
# ============================================================================
set -uo pipefail
TAG="${TAG:-1110}"; export TAG
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
ACTA="$REPO/sem2"
B7="$ACTA/data/bundles/final"
R="$REPO/sem2/results"
PY="${PY:-python3}"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
cd "$HERE"
say "층별 측정 시작 (git $(git -C "$REPO" rev-parse --short HEAD))"

# ---- L3: ROS 2 없는 코어, 사례 재생(9000x), idle 를 모드 사이마다
N="$R/resource_acta_${TAG}_noros"
idle1() { BUNDLE_ROOT="$B7" RESULTS_ROOT="$N" REPS=1 bash run_resource_acta.sh idle; }
cases() { BUNDLE_ROOT="$B7" RESULTS_ROOT="$N" CASE_MODES="$1" IDLE_REPS=0 REPS=3 bash run_resource_acta.sh cases; }
say "L3 ROS 2 없는 코어(사례 x 3)"
idle1; cases noros_fsm; idle1; cases noros_ai; idle1; cases noros_gated; idle1
"$PY" aggregate_resource_acta.py "$N" || say "  집계 실패: $N"

# ---- L3': 같은 코어, 기다림 없이, 고정 구간
L="$R/layers_${TAG}"
mkdir -p "$L"
say "L3' Python 코어 처리 시간(기다림 없음, 2024-05-01~08-01)"
for m in always_on_rule always_on_classifier gated; do
  "$PY" core_noros_run.py --bundle "$B7/$m" --mode "$m" --start 2024-05-01 --end 2024-08-01 --speed 0 --settle 0 --result-dir "$L/core_unpaced_$m" \
    > "$L/core_unpaced_$m.stdout" 2>&1 || say "  실패: $m"
  say "  $m: $(tr -d '\n ' < "$L/core_unpaced_$m/core_startup.json" 2>/dev/null | head -c 200)"
done

# ---- L4: C99 코어를 Jetson CPU 에서 직접
say "L4 C99 코어(Jetson gcc -O2, 같은 구간)"
C="$ACTA/code/mcu/core"
W="$L/c_work"; mkdir -p "$W"
gcc --version | head -1 > "$L/build.txt"
CMD=(gcc -std=c99 -O2 -ffp-contract=off -Wall -Wextra -o "$W/host_core" "$C/host_core.c" "$C/sep_core.c" "$C/sep_tcn.c" -lm)
echo "${CMD[*]}" >> "$L/build.txt"
if "${CMD[@]}" >> "$L/build.txt" 2>&1; then
  "$PY" "$C/export_bench_samples.py" "$W/samples_2024q2.bin" 2024-05-01 2024-08-01 | tee -a "$L/build.txt"
  : > "$L/c_bench.jsonl"
  for mode in 0 1 2 3 4; do                     # 0 rule, 1 상시 TCN, 2 gated, 3 rule 창, 4 TCN 창(host_core.c cfg_of)
    for r in 1 2 3; do "$W/host_core" bench "$mode" "$W/samples_2024q2.bin" 1 4000000 >> "$L/c_bench.jsonl"; done
  done
  cat "$L/c_bench.jsonl"
  rm -f "$W/samples_2024q2.bin"
else
  say "  gcc 빌드 실패 -- $L/build.txt"
fi
say "층별 측정 끝. 가져올 폴더: results/resource_acta_${TAG}_noros, results/layers_${TAG}"
