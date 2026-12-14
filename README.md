# onboard-sep-alert

Code, hand labels, model weights and measurement records for

> **Onboard solar energetic particle alerts: detection performance and computing cost on a flight computer and an AI co-processor**
> Jeongin Yeo, Woncheol Joo, Seonho Lee, Yong-Jae Moon (Kyung Hee University)
> Submitted to *Acta Astronautica*.

[![DOI](https://zenodo.org/badge/github/1493692042.svg)](https://doi.org/10.5281/zenodo.25196792)

Archived on Zenodo: https://doi.org/10.5281/zenodo.25196792 (this DOI always points to the latest version).

Three onboard alert algorithms for solar energetic particle (SEP) events (Rule, TCN, Rule-gated TCN) run on one count-rate
channel of the POES/Metop SEM-2 detector (omnidirectional P6). They are developed on five spacecraft (2013-2018), tested on
Metop-C (2019-01 to 2026-09) and measured on a Pixhawk 6X and a Jetson Orin Nano.

## Layout

```
sem2/                   main study (SEM-2)
  code/0_data … 7_paper   numbered scripts, run in this order
  code/lib/               shared modules; code/lib/onboard_detector is the Python decision core
  code/mcu/               C99 core, host check, bare-metal builds, QEMU runs, PX4 module
  code/jetson/            ROS 2 nodes and run scripts
  data/                   hand labels, copy of the NOAA SPE list, rule tables, deployment bundles
  results/                TCN weights, operating points, hardware records
  outputs/paper/manuscript/   table and figure generators (build/), Data_S1–S5
other_detectors/        transfer to other detectors (Section 3.4, Fig. 8)
```

Names in the code: Rule = `rule` / `fsm`, TCN = `ai` / `tcn`, Rule-gated TCN = `gated`.
Satellite names: `metop01` = Metop-B, `metop02` = Metop-A, `metop03` = Metop-C.

## Setup

Python 3.10.

```
pip install -r sem2/requirements.lock
pip install -e sem2
```

`git` must be installed and the scripts must run inside the git repository (the label reader and the run-folder names use it).
Stage 6 and later need a C compiler (`gcc`, or set `GCC`). Stage 13 also needs the Arm GNU Toolchain (`arm-none-eabi-gcc`) and
`qemu-system-arm`. On Windows we used Git Bash with w64devkit; put the tool folders at the end of `PATH`.

## Reproducing the paper

All commands are run from `sem2/`.

1. Download the SEM-2 L1a files from NOAA NCEI (about 16 GB):
   `python code/0_data/01_download_poes.py --sat <sat>` for `noaa15 noaa18 noaa19 metop01 metop02 metop03`.
2. Run the stages: `bash code/00_reproduce_all.sh [first stage] [last stage]`

| Stage | What it does | Time on our PC (24 threads) |
|---|---|---|
| 1 | netCDF → parquet → 15-min ticks; NOAA SPE list from the stored page | 15 min |
| 2 | daily background | 25 min |
| 4 | TCN scores from the stored weights | 9.5 h |
| 6 | operating points of the three algorithms → `results/operating_points.json` | 14 h |
| 7–9, 12 | alert delay, label tables, test scores, deployment bundles, checks of the Python core | 30 min |
| 13 | C99 core against Python, bare-metal builds, QEMU | 2 h |
| 14 | tables and figures of the paper and the Supplement text (`code/7_paper/00_run_all.sh`) | 5 min |
| 15 | compares the regenerated files with the stored ones | 1 min |
| 16 | (`TRAIN=1`) retrains the TCN and compares with the stored weights | 3 h |
| 17 | evaluations of the model variants in the Supplement | 20 h |

Stages 3, 5, 10 and 11 are empty. Environment variables: `PY` (python, default `python`), `WORKERS` (default 18).

The trained weights are in `results/training_full_1015/all5/madlog_W1_win40/seed{0,1,2}/` (`deploy.pt` is the deployed model),
so stages 4–15 do not need training. After stage 15, `results/operating_points.json` and the files under `data/bundles/` differ
from the stored ones only in recorded paths, run-folder names and times, not in any selected value.

### Where the numbers come from

| Paper | Script | Result |
|---|---|---|
| Table 2 | `code/3_tcn/09_select_operating_points.py` | `results/operating_points.json` |
| Table 3 | `code/4_test/06_gaprule_test.py` | `results/gaprule/rows_v4.csv` |
| SWPC alert delays (Section 3.1, Data S5) | `code/4_test/12_noaa_alert_timing.py` | `results/noaa_alert_timing_1202/` |
| Tables 4 and 5 | `code/7_paper/25_board_values.py`, `26_hw_distribution.py` | `results/hw_distribution.json` |
| Fig. 8, Section 3.4 | `other_detectors/code/1_eval/10_transfer_hand.py`, `16_recipe_common_grid.py` | `outputs/paper/manuscript/build/transfer_results.json` |
| Tables 1–6 (LaTeX) | `outputs/paper/manuscript/build/make_tables.py` | |
| Supplement | `outputs/paper/manuscript/build/make_supplement.py`, `make_supplement_figures.py` | |

### Other detectors

From `other_detectors/`: `bash code/00_reproduce_all.sh [first stage] [last stage]`. It needs stage 1 of the main study first.
Stage 1 downloads the records (about 330 GB for all 26; `DOWNLOAD=0` skips this), stages 2–5 select and score (about 15 h),
stage 6 writes the numbers of Fig. 8. The header of the script lists the stages. The fine-tuned weights used in the paper are
stored under `results/transfer_hand_1202/`. Records downloaded today are longer than the ones we used, so results from a fresh
download can differ slightly.

## Hardware

| Item | Version |
|---|---|
| Flight computer | Pixhawk 6X, PX4-Autopilot v1.16.1, build target `px4_fmu-v6x_mc-sep` (built in WSL, Ubuntu 22.04) |
| AI co-processor | Jetson Orin Nano (15 W mode), JetPack 6.0 (L4T 36.3.0), Ubuntu 22.04, ROS 2 Humble, Python 3.10, PyTorch 2.3.0 (CPU, one thread) |
| Link | Micro XRCE-DDS Agent v2.4.2 (`MicroXRCEAgent udp4 -p 8888`), `px4_msgs` and `px4_ros_com` (PX4 GitHub, main branch) built with colcon |
| Ground station | QGroundControl v5.0.8 (Windows) |
| Bare-metal builds | Arm GNU Toolchain 15.2.Rel1, xPack QEMU Arm 9.2.4 (`mps2-an500`) |

- PX4 module and build: `sem2/code/mcu/px4_sep_core_bench/` (`README_px4.md`, `px4_build_wsl.sh build mc-sep`).
- Board tests: `board_session.py`, analysis with `analyze_board.py`.
- Jetson tests: `sem2/code/jetson/run_*.sh`.
- The firmware was first debugged in PX4 SITL (`px4_build_wsl.sh sitl`, `sitl/`).

The records of the measurements in the paper are in `sem2/results/` (`resource_acta_op1208`, `e2e_op1208`,
`jetson_px4_op1208`, `px4_board_1209`). Tables 4 and 5 are built from them in stage 14. The PX4 flight log itself is not
included because it contains positions; the two topics we use (`cpuload`, `battery_status`) are stored as
`px4_board_1209/sd/BC/log/2026-12-09/14_56_01_topics.npz`. The board serial number in the session records is replaced by zeros.

## Notes

- The decision-core files (`sem2/code/lib/onboard_detector/*.py`, `sem2/code/mcu/core/sep_core.*`, `sep_tcn.*`, `host_core.c`,
  `px4_sep_core_bench/sep_core_bench.cpp`) are the ones used for the measurements and are left untouched.
- Most comments are in Korean. Each file starts with a one-line English summary.
- Folder names under `results/` are our run names (some end in dates). They are kept because the stored manifests refer to them.
- The host scripts were written on Windows (tool names end in `.exe`, PX4 builds go through `wsl.exe`).

## Data sources

Raw data are not redistributed here. Please download them from the providers and follow their terms.

| Data | Provider |
|---|---|
| POES / Metop SEM-2 L1a | NOAA NCEI, `https://www.ncei.noaa.gov/data/poes-metop-space-environment-monitor/access/l1a/v01r00/` |
| NOAA Solar Proton Event list (page saved 2026-09-30), SWPC alert archive | NOAA SWPC |
| SREM (PROBA-1, INTEGRAL, Herschel, Planck, Rosetta) | ESA / PSI, `https://srem.psi.ch` |
| LRO CRaTER | NASA PDS PPI |
| GPS CXD (ns56) | NOAA NCEI / LANL |
| REACH, BioSentinel, STEREO HET, CSSWE, AeroCube-6, Parker Solar Probe | NASA SPDF / CDAWeb |
| SOHO EPHIN | Zenodo, `10.5281/zenodo.20526528` |
| SAMPEX PET | Caltech SAMPEX Data Center |
| CIRBE | LASP |

## Licences

| Part | Licence |
|---|---|
| Code | BSD 3-Clause (`LICENSE`) |
| Hand labels, TCN weights, measurement records and other result files | CC BY 4.0 (`LICENSE-DATA`) |
| Copies of NOAA material (`sem2/data/catalogue`, `sem2/data/goes`, Data_S4, SWPC alert times in Data_S5) | belongs to the providers |
| Third-party material | `THIRD_PARTY_NOTICES.md` |

## Funding

This work was supported by the Korea AeroSpace Administration (KASA) grant funded by the Korean government (RS-2023-00234488),
the R&D program of the Korea Astronomy and Space Science Institute (KASI) supervised by the Ministry of Science and ICT
(Project No. 2026183005), the BK21 FOUR program through the National Research Foundation of Korea (NRF) funded by the Ministry
of Education, and the G-LAMP Program of the NRF grant funded by the Ministry of Education (RS-2025-25442355).

## Citation

See `CITATION.cff`.
