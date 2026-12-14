#!/usr/bin/env bash
# Time the C99 detector core alone on the Jetson CPU over the full test period (three operating points, three runs each).
# ============================================================================
# run_c_core_full_period.sh -- C99 코어만 Jetson CPU 에서, 전체 시험 기간(Section 4.2 의 C99 단독 값)
# run_layers.sh 의 L4 와 같은 빌드·같은 프로그램(host_core bench)·같은 값(us_per_tick_incl_samples), 자료만
#   2024-05-01~08-01(8,832 tick) → 전체 시험 기간 2019-01-01~2026-10-01(271,680 tick, 2초 표본 118,005,618개 = 보드 e6·Jetson E2E 와 같은 입력).
# Rule 창(3) · 상시 TCN 창(4) · Rule-gated TCN(2) 을 3번씩. 표본을 모두 메모리에 올린 뒤 시간을 잼(약 2.9 GB, 임시 파일 2.4 GB 는 끝나면 지움).
# 확인: tick 수 271,680, 표본 수, TCN 호출 수(상시 243,029 · gated 18,669)가 PC 실행과 같아야 함 — 다르면 '!!'.
# Usage (Jetson 혼자, 다른 실험이 없을 때, from sem2/code/jetson/):
#   TAG=op1208 nohup bash run_c_core_full_period.sh > <로그 파일> 2>&1 &
# 결과: sem2/results/layers_${TAG}/c_bench_full.jsonl, build_full.txt
# ============================================================================
set -uo pipefail
TAG="${TAG:-op1208}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTA="$(cd "$HERE/../.." && pwd)"
C="$ACTA/code/mcu/core"
L="$ACTA/results/layers_${TAG}"
W="$L/c_work"
PY="${PY:-python3}"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
o="$(pgrep -af "MicroXRCEAgent|run_jetson_px4|run_resource_acta.sh|run_j2|run_layers|run_jetson_sx|_node.py|core_noros_run")"
[[ -z "$o" ]] || { say "!! 다른 Jetson 실험이 돌고 있음(아래) -- 멈춤"; echo "$o"; exit 1; }
"$PY" -c "import numpy, pandas, pyarrow" || { say "!! 파이썬 패키지를 불러오지 못함(가상환경을 켰는지 확인)"; exit 1; }
mkdir -p "$W"
need=$((3500 * 1024))                                                  # kB
m="$(awk '/MemAvailable/ {print $2}' /proc/meminfo)"; d="$(df -Pk "$W" | awk 'NR==2 {print $4}')"
(( m > need && d > need )) || { say "!! 남은 메모리 $((m / 1024)) MB, 디스크 $((d / 1024)) MB -- 각각 3,500 MB 넘게 필요"; exit 1; }
say "C99 코어 전체 기간 시작 (git $(git -C "$HERE" rev-parse --short HEAD), TAG=$TAG)"
gcc --version | head -1 > "$L/build_full.txt"
CMD=(gcc -std=c99 -O2 -ffp-contract=off -Wall -Wextra -o "$W/host_core" "$C/host_core.c" "$C/sep_core.c" "$C/sep_tcn.c" -lm)
echo "${CMD[*]}" >> "$L/build_full.txt"
"${CMD[@]}" >> "$L/build_full.txt" 2>&1 || { say "!! gcc 빌드 실패 -- $L/build_full.txt"; exit 1; }
B="$W/samples_full.bin"
trap 'rm -f "$B"' EXIT
say "2초 표본 파일 만들기(2019-01-01 ~ 2026-10-01)"
"$PY" "$C/export_bench_samples.py" "$B" 2019-01-01 2026-10-01 | tee -a "$L/build_full.txt"
[[ "$(stat -c %s "$B")" == "2360112360" ]] || { say "!! 표본 파일 크기가 다름: $(stat -c %s "$B") (2360112360 이어야 함)"; exit 1; }
: > "$L/c_bench_full.jsonl"
for mode in 3 4 2; do                                                  # run_layers 와 같은 번호(host_core.c cfg_of)
  for r in 1 2 3; do "$W/host_core" bench "$mode" "$B" 1 130000000 | tee -a "$L/c_bench_full.jsonl"; done
done
"$PY" - "$L/c_bench_full.jsonl" <<'EOF'
import json, statistics, sys
R = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ok = len(R) == 9
for mode, name, infer in ((3, "Rule", 0), (4, "TCN", 243029), (2, "Rule-gated TCN", 18669)):
    r = [x for x in R if x["mode"] == mode]
    ok &= len(r) == 3 and all((x["samples"], x["ticks"], x["infer"]) == (118005618, 271680, infer) for x in r)
    if r:
        print(f"{name}: tick 당 {statistics.median(x['us_per_tick_incl_samples'] for x in r) / 1000:.4f} ms (3번 중앙값)")
print("확인: tick·표본·TCN 호출 수 모두 같음" if ok else "!! tick·표본·TCN 호출 수가 PC 실행과 다름")
EOF
say "끝. 가져올 폴더: results/layers_${TAG}"
