#!/bin/bash
# Rerun the whole pipeline from the raw data in numbered stages (data, selection, tests, bundles, MCU checks, paper tables) and compare with the stored results.
# 처음부터 다시 돌리는 입구. sem2 에서:  bash code/00_reproduce_all.sh [처음 단계] [끝 단계]
#
# 입력: 원자료 data/l1a_nc(NOAA NCEI, code/0_data/01_download_poes.py 로 받음), LRO CRaTER 15분 자료
#       ../other_detectors/data/lro_crater/crater_15min.parquet(PDS 원자료에서 other_detectors/code/0_data/03_build_crater_15min.py, 13단계 prep·CRaTER 표),
#       다른 궤도 15분 자료 ../other_detectors/data/{poes,gap,srem,soho_ephin,biosentinel}(other_detectors/code/0_data 의 받기·만들기 스크립트, code/7_paper/07_figures.py orbits 의 그림 fig4_orbits),
#       other_detectors 결과 표(타 검출기 전이: 본문 표 6 과 Supplement 의 검출기 기록 표·문단),
#       저장소에 넣은 것(손라벨·NOAA 목록 HTML·
#       표·TCN 체크포인트 results/training_full_1015). 그 밖의 중간 결과는 모두 여기서 다시 만든다.
# 단계마다 로그 results/reproduce_logs/<이름>.log, 실패하면 그 단계에서 멈춘다(다음에 그 단계부터 다시).
# 비교 단계(15·17)는 code/lib/compare_regen.py 로 저장소에 넣은 결과와 달라진 파일을 나눈다(줄 순서만 / 만든 시각 같은 출처 기록만 /
# 내용 / 이진). 다시 만든 결과가 같으면 모두 0. git status 는 Windows 에서 줄 끝(CRLF)만 다른 파일도 바뀐 것으로 적어서 쓰지 않는다.
#
# TCN 은 저장소의 체크포인트를 쓴다(학습은 시간이 걸리고 시드가 같아도 스레드 수 등에 따라 비트가 다를 수 있어서).
# 학습 코드 확인은 단계 train(TRAIN=1 일 때만): 같은 학습 명령을 이름만 바꿔(<이름>_repro) 다시 학습하고 저장소 체크포인트와 비교.
#
# 환경 변수: PY(기본 python), WORKERS(기본 18), TRAIN(1 이면 train 단계도)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-18}
export PYTHONIOENCODING=utf-8
LOG=results/reproduce_logs
mkdir -p "$LOG"
FROM=${1:-1}
TO=${2:-99}
SATS="noaa15 noaa18 noaa19 metop01 metop02 metop03"
WIN40=results/training_full_1015/all5/madlog_W1_win40

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG/_all.log"; }
run() {   # run <로그 이름> <명령...>
    local name=$1; shift
    say "start $name: $*"
    "$@" > "$LOG/$name.log" 2>&1
    local rc=$?
    say "exit $rc $name"
    if [ $rc -ne 0 ]; then say "STOP at $name (log $LOG/$name.log)"; exit $rc; fi
}
par() {   # par <로그 이름 앞> <명령 틀(@ 자리에 위성)> — 위성 6기를 동시에
    local name=$1 cmd=$2 pids=() s rc=0
    say "start $name (6 sats): $cmd"
    for s in $SATS; do ${cmd//@/$s} > "$LOG/${name}_$s.log" 2>&1 & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    say "exit $rc $name"
    if [ $rc -ne 0 ]; then say "STOP at $name (logs $LOG/${name}_*.log)"; exit 1; fi
}
stage() { [ "$1" -ge "$FROM" ] && [ "$1" -le "$TO" ]; }
say "=== begin stages $FROM-$TO (PY=$PY, WORKERS=$W, commit $(git rev-parse --short HEAD))"

# 1. L1a parquet, 15분 집계, NOAA 목록(저장소의 HTML 에서 — 내려받지 않음)
if stage 1; then
    # The five training satellites also get lat, lon, alt, as in the stored runs (read only by code/lib/saa_map.py and saa_cache.py,
    # which the other_detectors data stage uses; no table or figure stage here reads them).
    VG=$($PY -c "import sys; sys.path.insert(0, 'code/lib'); import poes_io as P; print(','.join(P.DEFAULT_L1A_VARS + P.GEO_VARS))")
    say "start 01_parquet (6 sats)"; pids=(); rc=0
    for s in $SATS; do
        v=(); [ "$s" = metop03 ] || v=(--vars "$VG")
        $PY code/0_data/03_build_l1a_parquet.py --sat $s ${v[@]+"${v[@]}"} > "$LOG/01_parquet_$s.log" 2>&1 & pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    say "exit $rc 01_parquet"
    [ $rc -eq 0 ] || { say "STOP at 01_parquet (logs $LOG/01_parquet_*.log)"; exit 1; }
    par 01_agg "$PY code/0_data/08_build_agg.py --sat @"
    run 01_catalogue $PY code/0_data/04_build_catalogue.py --from-file data/catalogue/sep_page_20260930.html
fi
# 2. 배경 추정기 8종 비교
if stage 2; then
    run 02_bg_compute $PY code/1_background/01_bg_methods.py compute $W
    run 02_bg_fsm $PY code/1_background/01_bg_methods.py fsm $W
    run 02_bg_eval $PY -c "import sys; sys.path.insert(0, 'code/lib'); import pandas as pd, bg_methods as B; B.evaluate_selected(pd.read_csv(B.OUT / 'fsm_selected.csv')).to_csv(B.OUT / 'fsm_selected_eval.csv', index=False)"
fi
# 3. (empty)
if stage 3; then
    :
fi
# 4. TCN 시험 확률·개발 OOF 격자 — 원고 모델과 입력 길이 14·27·96 tick 모델.
#    평가 하나가 CPU 24 스레드로 약 2 h 이고 격자 파일을 이어 쓴다(멈췄다 다시 돌려도 됨). Supplement 만 쓰는 변형 10개는 17단계로
if stage 4; then
    run 04_eval_win40 $PY code/3_tcn/02_eval_model.py v_madlog_W1_win40 madlog 1 $WIN40
    for v in madlog_W1 madlog_W1_win27 madlog_W1_win96; do
        run 04_eval_$v $PY code/3_tcn/02_eval_model.py v_$v madlog 1 results/training_full_1015/all5/$v
    done
fi
# 5. (비어 있음 — 운용점 선택은 6단계에서 한다)
if stage 5; then
    :
fi
# 6. 운용점 선택
if stage 6; then
    # 세 운용점(Rule · 상시 TCN · Rule-gated)을 공통 격자(code/lib/opselect.py GRID)·같은 함수로 고르고 results/operating_points.json 을 쓴다
    # (배포 표 12단계 02_bundle_final 이 이것만 읽음)
    # the selection runs the Rule through the host build of the C core (svc_host): build it first (gcc on PATH, or GCC=<path>)
    run 06_build_svc_host $PY -c "import sys; sys.path.insert(0, 'code/mcu/px4_sep_core_bench'); import board_session as B; B.build_svc_host()"
    # Rule and Rule-gated are chosen on the common grid with the minimum margin D added (--rule-D, --gated-D), the always-on TCN on the
    # common grid; the three choices are then published together. Run folders are named after the commit (empty name without git).
    H=$(git rev-parse --short=8 HEAD 2>/dev/null)
    run 06_select_ai $PY code/3_tcn/09_select_operating_points.py --grid common --modes ai --workers $W
    run 06_select_rule $PY code/3_tcn/09_select_operating_points.py --grid common --modes rule --rule-D --workers $W
    run 06_select_gated $PY code/3_tcn/09_select_operating_points.py --grid common --modes gated --gated-D --workers $W
    run 06_publish $PY code/3_tcn/09_select_operating_points.py --publish-from "rule=results/select_common_grid_D/$H,ai=results/select_common_grid/$H,gated=results/select_common_grid_D/$H"
fi
# 7. 지연, 라벨·목록 표
if stage 7; then
    run 07_delay $PY code/4_test/03_delay.py
    run 07_review $PY code/0_data/06_review_labels.py v_madlog_W1_win40
    run 07_labels_table $PY code/0_data/07_labels_table.py
fi
# 8. 그림용 코어 실행, 평가 엔진 대 탑재 코어 대조, 통일 결측 규칙을 넣은 탑재 코어의 시험 성능
if stage 8; then
    run 08_core_runs $PY code/7_paper/01_core_runs.py
    for s in 0 1 2; do
        run 08_verify_core_fsm_s$s $PY code/5_deploy/04_verify_core.py fsm madlog $s
        run 08_verify_core_ai_s$s $PY code/5_deploy/04_verify_core.py ai v_madlog_W1_win40 $s
        run 08_verify_core_gated_s$s $PY code/5_deploy/04_verify_core.py gated v_madlog_W1_win40 $s
    done
    run 08_gaprule $PY code/4_test/06_gaprule_test.py
fi
# 9. 본 표 행, 세기별 POD
if stage 9; then
    run 09_final_rows $PY code/4_test/08_final_rows.py
    run 09_event_pod $PY code/4_test/11_event_pod.py
fi
# 10. (empty)
if stage 10; then
    :
fi
# 11. (empty)
if stage 11; then
    :
fi
# 12. 배포 묶음·파이썬 코어 대조
if stage 12; then
    run 12_bundle_consecutive $PY code/5_deploy/01_bundle_consecutive.py
    run 12_bundle_final $PY code/5_deploy/02_bundle_final.py
    # 창 확인(기대 경보 expected_alerts.csv 를 묶음 폴더에 씀)은 반드시 최종 묶음 다음에 — 02_bundle_final 이 폴더를 지우고 새로 만든다
    run 12_verify_window $PY code/5_deploy/05_verify_window.py all
    run 12_noaa_timing $PY code/4_test/12_noaa_alert_timing.py      # NOAA 실시간 경보·목록 시작 대 온보드 경보(기대 경보를 씀)
    run 12_regress_core $PY code/5_deploy/06_regress_core.py
fi
# 13. C 코어 호스트 대조·보드 시험 벡터·보드 세션 입력(prep)·변형·명령어 수·타깃 크기·QEMU(remeasure_host.sh 의 Windows 단계 전부, 약 5 h;
#     PX4 빌드·SITL 은 WSL 의 PX4 트리가 필요해 따로), 그다음 CRaTER 묶음(prep 이 만든 work/e5_info.json·호스트 C 출력을 씀)
#     prep·vectors·variants·prof 도 불러야 원고 4.2절의 명령어 수 등이 다시 나온다
if stage 13; then
    run 13_mcu bash code/mcu/remeasure_host.sh check vectors prep variants prof targets qemu
    run 13_bundle_crater $PY code/5_deploy/03_bundle_crater.py
fi
# 14. 원고 표·그림
if stage 14; then
    run 14_paper bash code/7_paper/00_run_all.sh
fi
# 15. 저장소 결과와 비교
if stage 15; then
    run 15_compare $PY code/lib/compare_regen.py "$LOG/compare_regen.csv"
    say "compare: $(grep -E '^(missing|content|binary|provenance|order):' "$LOG/15_compare.log" | tr '\n' ' ')(list $LOG/compare_regen.csv)"
fi
# 16. (TRAIN=1) 학습 코드 확인: 원고 모델을 같은 명령으로 다시 학습(이름 끝 _repro), 체크포인트·OOF 비교
if stage 16 && [ "${TRAIN:-0}" = 1 ]; then
    pids=()
    say "start 16_train (3 seeds, 7 threads each)"
    for s in 0 1 2; do
        $PY code/3_tcn/01_train.py --source all5 --base hand --seed $s --threads 7 --name madlog_W1_win40_repro --bg madlog --bg-w 1 --window 40 > "$LOG/16_train_s$s.log" 2>&1 & pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    say "exit $rc 16_train"
    [ $rc -eq 0 ] || { say "STOP at 16_train"; exit 1; }
    run 16_train_compare $PY code/3_tcn/08_compare_retrain.py $WIN40 ${WIN40}_repro
fi
# 17. Supplement 만 쓰는 TCN 변형의 평가(입력 길이 54 tick, 학습 창 변형 둘, 학습 위성 구성 일곱) — 원고 표는 저장소의 rows.csv 로 14단계에서
#     이미 나오므로 맨 끝에서 다시 만들어 비교한다(약 20 h)
if stage 17; then
    for v in madlog_W1_win54 madlog_W1_win40_smallex madlog_W1_win40_gatewin; do
        run 17_eval_$v $PY code/3_tcn/02_eval_model.py v_$v madlog 1 results/training_full_1015/all5/$v
    done
    for s in metop_all noaa_all metop01 metop02 noaa15 noaa18 noaa19; do
        run 17_eval_$s $PY code/3_tcn/02_eval_model.py v_${s}_madlog_W1_win40 madlog 1 results/training_full_1015/$s/madlog_W1_win40 $s
    done
    run 17_compare $PY code/lib/compare_regen.py "$LOG/compare_regen_17.csv"
    say "compare after 17: $(grep -E '^(missing|content|binary|provenance|order):' "$LOG/17_compare.log" | tr '\n' ' ')(list $LOG/compare_regen_17.csv)"
fi
say "=== end stages $FROM-$TO"
