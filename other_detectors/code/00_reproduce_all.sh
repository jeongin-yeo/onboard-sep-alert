#!/bin/bash
# Rerun the transfer to other particle detectors (paper Section 3.4, Table 6, Fig. 8) in numbered stages.
# From other_detectors/:  bash code/00_reproduce_all.sh [first stage] [last stage]
#
# Needs first, from ../sem2 (bash code/00_reproduce_all.sh):
#   - stage 1 of sem2 (L1a parquet of Metop-C, NOAA list) for the SEM-2 tick files of stage 1 here;
#   - the files that are in the repository: results/operating_points.json, data/bundles/final, the Metop TCN weights
#     results/training_full_1015/all5/madlog_W1_win40/seed{0,1,2}/deploy.pt (rewritten by sem2 stages 6 and 12);
#   - gcc on PATH (or GCC=<path>): stage 0 here builds the host program of the C core (svc_host), as sem2 stage 6 does.
#
# Stages (times are from the original runs on a 24-thread PC with 16-22 workers):
#   0  build svc_host (seconds).
#   1  download the raw files and build the 15-min tick files, code/0_data in numeric order (days; several hundred GB under data/,
#      not in the repository). DOWNLOAD=0 skips the downloads and only builds the tick files from raw files already in data/.
#      Two data sets have no download script and must be put in place by hand (see the stage).
#   2  Rule recipe from the NOAA list (Table 6, last column): common grid + D on 26 data sets, one recipe per orbit class
#      (about 4 h).  writes results/uni_1031/recipe_grid_<commit>/orbit_class/with_all_far/select_f1_0.5_ev_5/{summary.csv, recipe.json}
#   3  Rule on the hand labels of PROBA-1, CRaTER, GPS: Metop-C operating point as is, and selected on the 2024 events (about 50 min).
#      reads recipe.json of stage 2.  writes results/transfer_hand_1202/<commit>_dev/ramp_metrics_<detector>_rule.csv
#   4  TCN on the same detectors: Metop-C weights as is, and fine-tuned on the 2024 events (about 1 h).  writes ..._ai.csv
#   5  Rule-gated TCN on the same detectors, as is and fine-tuned (about 9.5 h).  writes ..._gated.csv
#   6  Table 6 numbers, table and figure: ../sem2/outputs/paper/manuscript/build/transfer_results.json,
#      $LOG/table6.tex, ../sem2/outputs/paper/manuscript/figs/fig_transfer.*
#   7  compare the new transfer_results.json with the one in the repository (git HEAD), number by number.
#
# Run folders are named after the commit (git rev-parse HEAD), so run inside the git repository and do not commit between stages.
# Stages 3-5 also note their run folder in results/transfer_hand_1202/sources.json (stage 6 reads the folders named there);
# "git checkout results/transfer_hand_1202/sources.json" points it back at the stored runs.
# Fine-tuned weights: stages 4-5 load the stored ones where they are in the repository (CRaTER: results/transfer_hand_1202/2639264e_dev/
# ft_CRaTER_y2024k24_s<seed>.pt) and train the others (PROBA-1, GPS) into the run folder; TRAIN=1 trains all of them again.
# With THREADS=2 the retrained CRaTER and GPS weights were bit-identical to the ones of the paper runs on the authors' PC.
# Each stage writes a log to results/reproduce_logs/<name>.log and the script stops at the first stage that fails.
#
# Environment: PY (default python), WORKERS (default 18), THREADS (torch threads, default 2), DOWNLOAD (0 = no downloads),
#   TRAIN (1 = fine-tune again), RECIPE_DIR (recipe folder for stages 3 and 6; default: the folder stage 2 writes;
#   the stored one is results/uni_1031/recipe_grid_daa5d1f2/orbit_class/with_all_far/select_f1_0.5_ev_5)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-18}
TH=${THREADS:-2}
export PYTHONIOENCODING=utf-8
ROOT=$(pwd -W 2>/dev/null || pwd)                # absolute path (D:/... in Git Bash): the scripts change the working folder
LOG=$ROOT/results/reproduce_logs
mkdir -p "$LOG"
FROM=${1:-0}
TO=${2:-99}
SENSORS="PROBA-1,CRaTER,GPS ns56 P2"
RUNS=$ROOT/results/transfer_hand_1202
REC=${RECIPE_DIR:-results/uni_1031/recipe_grid_$(git rev-parse --short HEAD)/orbit_class/with_all_far/select_f1_0.5_ev_5}
case "$REC" in /*|?:*) ;; *) REC=$ROOT/$REC ;; esac
# stored fine-tuned weights the Table 6 runs loaded (a folder or file that is not there is skipped and those weights are trained again,
# about 1 min per detector). The copies of the PROBA-1 and GPS weights in ca527b92_dev and 99fabecb_dev are from another training
# and differ in the last digits, so they are not listed here.
CK="$RUNS/2639264e_dev,$RUNS/3e06c104_dev"
CKPT=(--ckpt "$CK"); [ "${TRAIN:-0}" = 1 ] && CKPT=()
CDAWEB=https://cdaweb.gsfc.nasa.gov/pub/data

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG/_all.log"; }
run() {   # run <log name> <command...>
    local name=$1; shift
    say "start $name: $*"
    "$@" > "$LOG/$name.log" 2>&1 < /dev/null
    local rc=$?
    say "exit $rc $name"
    if [ $rc -ne 0 ]; then say "STOP at $name (log $LOG/$name.log)"; exit $rc; fi
}
stage() { [ "$1" -ge "$FROM" ] && [ "$1" -le "$TO" ]; }
dl() { [ "${DOWNLOAD:-1}" = 1 ]; }
say "=== begin stages $FROM-$TO (PY=$PY, WORKERS=$W, commit $(git rev-parse --short=8 HEAD))"

# 0. host program of the C core (the Rule and the TCN input background run through it)
if stage 0; then
    (cd ../sem2 && run 00_build_svc_host $PY -c "import sys; sys.path.insert(0, 'code/mcu/px4_sep_core_bench'); import board_session as B; B.build_svc_host()") || exit 1
fi
# 1. raw files and 15-min tick files (code/0_data in numeric order). 17_unify.py is an earlier analysis, not an input of Table 6.
#    Files listed in data/inventory/*.csv are fetched with 00_http_mirror.py.
if stage 1; then
    # ESA SREM: PROBA-1 (Table 6), INTEGRAL, Rosetta, Herschel, Planck
    dl && run 01_download_srem $PY code/0_data/01_download_srem.py
    for m in PROBA1 Integral Rosetta Herschel Planck; do
        run 01_srem_$m $PY code/0_data/02_build_srem_15min.py --mission $m --workers $W
    done
    # LRO CRaTER (Table 6)
    dl && run 01_download_crater $PY code/0_data/00_http_mirror.py mirror data/inventory/lro_crater_sec.csv data/lro_crater \
        --strip https://pds-ppi.igpp.ucla.edu/data/lro-crater/ --workers 4
    run 01_crater $PY code/0_data/03_build_crater_15min.py --workers $W
    # SAMPEX PET (tick file results/sampex/sampex_1019/ticks_PLO.parquet)
    dl && run 01_download_sampex $PY code/0_data/04_download_sampex.py
    run 01_sampex_parquet $PY code/0_data/05_build_sampex_parquet.py
    run 01_sampex_ticks $PY code/lib/sampex_apply.py
    # REACH dosimeters
    dl && run 01_download_reach $PY code/0_data/06_download_reach.py --workers 4
    run 01_reach $PY code/0_data/07_build_reach_15min.py --workers $W
    # GPS CXD ns56 (Table 6)
    dl && run 01_download_gps $PY code/0_data/08_download_gps.py ns56 --workers 4
    run 01_gps $PY code/0_data/09_build_gps_15min.py ns56 --workers $W
    # SEM-2 full records of the other POES/Metop satellites
    dl && run 01_download_poes_l1a $PY code/0_data/10_download_poes.py l1a --workers 8
    dl && run 01_download_poes_l2 $PY code/0_data/10_download_poes.py l2 --workers 8
    run 01_poes $PY code/0_data/11_build_poes_15min.py --workers $W
    # AeroCube-6 A and B
    dl && run 01_download_aerocube $PY code/0_data/00_http_mirror.py mirror data/inventory/aerocube.csv data/aerocube \
        --strip $CDAWEB/aaa_smallsats_cubesats/aerocube/ --workers 4
    run 01_aerocube $PY code/0_data/12_build_ac6_15min.py A B --workers $W
    # SOHO EPHIN: no download script. Put the yearly files sci-<year>-selected.csv_ of the Zenodo record 10.5281/zenodo.20526528
    # into data/soho_ephin/ by hand. STEREO-A/B HET and BioSentinel come from CDAWeb.
    dl && run 01_download_sta $PY code/0_data/00_http_mirror.py mirror data/inventory/sta_het.csv data/stereo_het/ahead \
        --strip $CDAWEB/stereo/ahead/l1/impact/het/ --workers 4
    dl && run 01_download_stb $PY code/0_data/00_http_mirror.py mirror data/inventory/stb_het.csv data/stereo_het/behind \
        --strip $CDAWEB/stereo/behind/l1/impact/het/ --workers 4
    dl && run 01_download_bios $PY code/0_data/00_http_mirror.py mirror data/inventory/biosentinel.csv data/biosentinel \
        --strip $CDAWEB/aaa_smallsats_cubesats/biosentinel/ --workers 4
    run 01_more $PY code/0_data/13_build_more_15min.py ephin sta stb bios
    # CSSWE and Parker Solar Probe from CDAWeb. CIRBE: no download script; unpack the REPTile-2 L1 v3 archive
    # (CIRBE_REPTile-2_L1_v3.zip) into data/cirbe/l1_v3/ by hand (the files are then data/cirbe/l1_v3/data/*.nc).
    dl && run 01_download_csswe $PY code/0_data/00_http_mirror.py mirror data/inventory/csswe_l1.csv data/csswe \
        --strip $CDAWEB/csswe/l1/ --workers 4
    dl && run 01_download_psp $PY code/0_data/00_http_mirror.py mirror data/inventory/psp_het_1min.csv data/psp_isois \
        --strip $CDAWEB/psp/isois/epihi/l2/ --workers 4
    for d in csswe cirbe psp; do
        run 01_ticks_$d $PY code/0_data/14_build_cubesat_ticks.py $d
    done
    # Metop-C tick file of the transfer scripts (data/gap/agg/metop03_omni_p6_none_bf3-4.parquet): needs the SAA map of sem2
    [ -f ../sem2/results/saa_map_1016/saa_map.csv ] || (cd ../sem2 && run 01_saa_map $PY code/lib/saa_map.py) || exit 1
    run 01_gap_geo $PY code/0_data/15_gap_build.py geo
    run 01_gap_agg $PY code/0_data/15_gap_build.py agg
    # CSSWE and CIRBE high-latitude tick files (data/gap/cubesat/<detector>_lat45_bf1-8.parquet)
    run 01_gap_cubesat $PY code/0_data/16_gap_cubesat.py build
fi
# 2. Rule recipe from the NOAA list: common grid + D on the 26 data sets, one recipe per orbit class (inside / outside the magnetosphere).
#    The nine weak data sets (own best F1 below 0.5 or fewer than 5 events) are scored but not used to choose the recipe.
#    The original run made the per-data-set grid tables first and chose the recipe in a second call (--grid-dir); this call does both.
if stage 2; then
    run 02_recipe $PY code/1_eval/16_recipe_common_grid.py --with-all --with-far --class-by orbit \
        --select-min-f1 0.5 --select-min-events 5 --workers $W
fi
# 3. Rule on the hand labels: the recipe and the Metop-C operating point as is, and the common grid + D selected on the 2024 events;
#    scored on the label period without 2024
if stage 3; then
    run 03_ramp_rule $PY code/1_eval/10_transfer_hand.py --ramp-year --ramp-years 2024 --ramp-k all --modes rule \
        --sensors "$SENSORS" --recipe-json "$REC/recipe.json" --workers $W --threads $TH
fi
# 4. TCN: Metop-C weights and operating point as is, and fine-tuned on the 2024 events with the operating point selected on them
if stage 4; then
    run 04_ramp_ai $PY code/1_eval/10_transfer_hand.py --ramp-year --ramp-years 2024 --ramp-k all --modes ai \
        --sensors "$SENSORS" ${CKPT[@]+"${CKPT[@]}"} --workers $W --threads $TH
fi
# 5. Rule-gated TCN: as is, and fine-tuned weights with the gate and TCN operating point selected on the 2024 events (gate grid with D).
#    With TRAIN=1 it uses the weights stage 4 wrote into the same run folder.
if stage 5; then
    run 05_ramp_gated $PY code/1_eval/10_transfer_hand.py --ramp-year --ramp-years 2024 --ramp-k all --modes gated \
        --sensors "$SENSORS" ${CKPT[@]+"${CKPT[@]}"} --workers $W --threads $TH
fi
# 6. Table 6 numbers (from the run folders named in sources.json and the recipe folder), the table and Fig. 8
if stage 6; then
    [ -f "$REC/summary.csv" ] || { say "no recipe folder $REC: using the stored one"; REC=$ROOT/results/uni_1031/recipe_grid_daa5d1f2/orbit_class/with_all_far/select_f1_0.5_ev_5; }
    (cd ../sem2 && run 06_transfer_results $PY outputs/paper/manuscript/build/make_transfer_results.py "$REC") || exit 1
    (cd ../sem2 && run 06_table6 $PY -c "import sys; sys.path.insert(0, 'outputs/paper/manuscript/build'); import make_tables as M; open(sys.argv[1], 'w', encoding='utf-8', newline='\n').write(M.table(6, 'Table 6') + '\n')" "$LOG/table6.tex") || exit 1
    (cd ../sem2 && run 06_transfer_figure $PY code/7_paper/30_transfer_figure.py) || exit 1
fi
# 7. compare with the repository (recorded file names differ by the run folder and are left out)
if stage 7; then
    run 07_compare $PY -c "
import json, subprocess
f = 'sem2/outputs/paper/manuscript/build/transfer_results.json'
top = subprocess.run(['git', 'rev-parse', '--show-toplevel'], capture_output=True, text=True).stdout.strip()
old = json.loads(subprocess.run(['git', '-C', top, 'show', 'HEAD:' + f], capture_output=True).stdout.decode('utf-8'))
new = json.load(open(top + '/' + f, encoding='utf-8'))
def walk(a, b, p, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in ('file', 'recipe_dir'):
                walk(a.get(k), b.get(k), p + '/' + str(k), out)
    elif a != b:
        out.append((p, a, b))
d = []
walk(old, new, '', d)
for p, a, b in d:
    print(p, 'repository', a, 'new', b)
print('different values:', len(d))
"
    say "compare: $(tail -n 1 "$LOG/07_compare.log")"
fi
say "=== end stages $FROM-$TO"
