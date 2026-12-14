#!/usr/bin/env bash
# Runs the whole chain of manuscript table/figure generators in order and stops at the first step that fails.
# 00_run_all.sh -- 원고 생성기 사슬 전부를 순서대로, 하나라도 실패하면 거기서 멈춘다.
# Windows Git Bash 에서, sem2 폴더 기준:  bash code/7_paper/00_run_all.sh [첫 단계 번호]
#   예: bash code/7_paper/00_run_all.sh        # 01 부터 끝까지
#       bash code/7_paper/00_run_all.sh 06     # 06 부터
# 환경 변수: PY(파이썬 실행 파일, 기본 python), SOURCE_DATE_EPOCH(아래). 하드웨어 결과의 코어 판은 code/lib/hw_results.py 의 CORE 에 적는다.
# 로그: results/paper_run_logs/<단계>.log, 요약 results/paper_run_logs/_run_all.log
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY=${PY:-python}
LOG=results/paper_run_logs
mkdir -p "$LOG"
export PYTHONIOENCODING=utf-8
# PDF 안 만든 날짜를 고정(matplotlib·tectonic 둘 다 이 변수를 따름) — 없으면 다시 돌릴 때마다 그림·원고 PDF 가 달라짐
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1795996800}"   # 2026-11-30 00:00 UTC
FROM="${1:-01}"
[[ "$FROM" =~ ^[0-9]+$ ]] && FROM=$(printf "%02d" "$((10#$FROM))")   # '2' 를 '02' 로(아래 비교가 문자열 비교라 두 자리로 맞춰야 한다)
STEPS=(01_core_runs 02_tables_metopc 06_fp_breakdown "07_figures folds" "07_figures pipelines" 08_main_tables_figs
       11_fsw_figure "13_deck_figures paper" 17_supp_tables 21_overview_figure
       25_board_values "26_hw_distribution --jetson-tag op1208"
       30_transfer_figure 31_channel_figure)
# 25_board_values.py and 26_hw_distribution.py summarise the stored board and Jetson records (results/px4_board_1209, results/e2e_op1208,
# results/resource_acta_op1208, results/jetson_px4_op1208). The flight log is stored as an extract of the two topics they read
# (results/px4_board_1209/sd/BC/log/2026-12-09/14_56_01_topics.npz). They rewrite results/px4_board_1209/paper_values.json and
# results/hw_distribution.json (same values; the note text and results/hw_distribution.md are new).
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG/_run_all.log"; }
for s in "${STEPS[@]}"; do
    name="${s%% *}"; args="${s#"$name"}"
    [[ "$name" < "$FROM" ]] && continue
    say "$name$args"
    # shellcheck disable=SC2086
    $PY "code/7_paper/$name.py" $args > "$LOG/$name.log" 2>&1
    rc=$?
    say "$name exit $rc"
    [ $rc -eq 0 ] || { tail -20 "$LOG/$name.log"; say "멈춤: $name"; exit $rc; }
done
# Supplement text and tables (a few seconds). Reads the grids named in results/operating_points.json (stage 6 of 00_reproduce_all.sh)
# and the stored Supplement figures in outputs/paper/manuscript/figs (drawn by build/make_supplement_figures.py from records that are
# not in the repository). Skipped with a note when the grids are not there.
if [[ ! "40" < "$FROM" ]]; then
    if $PY -c "import json,sys,pathlib; s=json.load(open('results/operating_points.json',encoding='utf-8'))['source']; sys.exit(0 if isinstance(s,dict) and all((pathlib.Path(v)/f'grid_{k}.csv').is_file() for k,v in s.items()) else 1)"; then
        say "40_make_supplement"
        $PY outputs/paper/manuscript/build/make_supplement.py > "$LOG/40_make_supplement.log" 2>&1
        rc=$?
        say "40_make_supplement exit $rc"
        [ $rc -eq 0 ] || { tail -20 "$LOG/40_make_supplement.log"; say "stopped: 40_make_supplement"; exit $rc; }
    else
        say "40_make_supplement skipped: the grid files named in results/operating_points.json are missing (run stage 6)"
    fi
fi
say "끝: 원고 생성기 사슬 전부"
