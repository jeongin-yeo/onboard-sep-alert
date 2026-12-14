#!/usr/bin/env bash
# Pre-flash check: run every board step of board_session.py against PX4 SITL (same module, px4_sitl_sep) and copy a summary to results/.
# run_sitl_session.sh -- 보드에 굽기 전 검사: PX4 SITL(같은 모듈, px4_sitl_sep)에 board_session.py 의 보드 단계를 그대로 돌린다.
# WSL(Ubuntu-22.04)에서, 먼저 bash code/mcu/px4_sep_core_bench/px4_build_wsl.sh sitl 과 Windows 쪽 board_session.py prep(work/ 를 만듦).
# Usage (from sem2/, WSL):
#   bash code/mcu/px4_sep_core_bench/sitl/run_sitl_session.sh            # 보드 단계 전부(board_session.py 의 'all' 순서)
#   bash code/mcu/px4_sep_core_bench/sitl/run_sitl_session.sh e1,e5      # 이 단계만
#   bash code/mcu/px4_sep_core_bench/sitl/run_sitl_session.sh check,e5,c "--cases quiet"   # 이 단계만, 인자를 더 줘서
# 보드와 다른 점(SITL 이라서만): 저장 폴더 = SITL 작업 폴더(--storage .), e4 는 전원 차단 대신 작업만 다시(--no-reboot),
#   e2 기준선 20 s, e3 2회, a·c 는 9 사례 1회·대기 30 s(벽시계로만 길어지는 단계). 판정 비교(tick·CRC·경보)는 모두 보드와 같은 전체 규모.
#   e6 의 SD 조각 파일은 work/sd/sep/in 을 작업 폴더 sep/in 으로 링크(복사하지 않음).
# 결과: ~/px4_out/sitl/session/{pc/, sep/, log/}, 요약 사본은 sem2/results/px4_sitl_core4/session/(홈 경로는 ~ 로 바꿈)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
M="$(cd "$HERE/.." && pwd)"
ACTA="$(cd "$M/../../.." && pwd)"
B="$HOME/PX4-Autopilot/build/px4_sitl_sep"
OUTR="${OUTR:-$ACTA/results/px4_sitl_core4/session}"
[ -x "$B/bin/px4" ] || { echo "px4_sitl_sep 없음: bash $M/px4_build_wsl.sh sitl"; exit 1; }
[ -f "$M/work/sizes.json" ] && [ -d "$M/work/sd/sep/in" ] || { echo "work/ 없음: Windows 에서 python board_session.py prep"; exit 1; }
W="$HOME/px4_out/sitl/session"; rm -rf "$W"; mkdir -p "$W/sep"; ln -s "$M/work/sd/sep/in" "$W/sep/in"; cd "$W"
# e5 의 'sep_core_bench weights load ./sep/w_crater.bin'(board_session E5_SD_WEIGHTS) — prep_e5 가 work/sd/sep 에 둔 가중치 표를 링크
[ -f "$M/work/sd/sep/w_crater.bin" ] && ln -s "$M/work/sd/sep/w_crater.bin" "$W/sep/w_crater.bin"
pkill -x px4 2>/dev/null; sleep 1
PX4_SIM_MODEL=sihsim_quadx PX4_SIMULATOR=sihsim PX4_PARAM_COM_RC_IN_MODE=4 PX4_PARAM_NAV_DLL_ACT=0 PX4_PARAM_SDLOG_PROFILE=179 PX4_PARAM_SDLOG_MODE=2 \
  nohup "$B/bin/px4" -d "$B/etc" -w "$W" > px4.out 2>&1 &
for _ in $(seq 60); do grep -q "Ready for takeoff" px4.out 2>/dev/null && break; sleep 1; done
cd "$M"
STEPS=(); [ $# -gt 0 ] && STEPS=(--steps "$1")
EXTRA=(); [ $# -gt 1 ] && read -ra EXTRA <<< "$2"     # 둘째 인자 = board_session.py 에 더 줄 인자(예: "--cases quiet" — 뒤에 오니 앞 값을 덮음)
python3 board_session.py all "${STEPS[@]}" --port udpin:0.0.0.0:14540 --storage . --no-reboot --e2-baseline 20 --arm-cycles 2 \
  --reps 1 --idle-s 30 "${EXTRA[@]}" --out "$W/pc" > "$W/session_stdout.txt" 2>&1
rc=$?
echo "exit $rc" >> "$W/session_stdout.txt"
grep -n "ERROR\|panic\|Segmentation" "$W/px4.out" | head > "$W/px4_errors.txt"
"$B/bin/px4-shutdown" > /dev/null 2>&1; sleep 2; pkill -x px4 2>/dev/null
python3 analyze_board.py "$W" "$W/pc" > "$W/pc/analyze.txt" 2>&1
mkdir -p "$OUTR"
cp "$W/pc/session.log" "$W/pc/steps.json" "$W/pc/analyze.txt" "$W/session_stdout.txt" "$W/px4_errors.txt" "$OUTR/" 2>/dev/null
cp "$W/pc/analysis.json" "$OUTR/" 2>/dev/null
for d in "$W"/sep/sv* "$W"/sep/run*; do [ -f "$d/summary.txt" ] && cp "$d/summary.txt" "$OUTR/$(basename "$d")_summary.txt"; done
sed -i "s#$HOME#~#g" "$OUTR"/*.txt "$OUTR"/*.log "$OUTR"/*.json 2>/dev/null
grep -E "PASS|FAIL|STOPPED|FAILED" "$W/session_stdout.txt" | cut -c1-220 | tail -40
exit $rc
