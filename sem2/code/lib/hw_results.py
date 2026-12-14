"""Single place for the paths of the hardware measurement results (Pixhawk 6X board, Jetson Orin Nano, QEMU) and their core versions.

보드·Jetson 을 다시 재면 이 파일만 바꾼다. 표·그림 생성기(code/6_hardware/01_jetson_runtime.py, code/7_paper/08_main_tables_figs.py, code/lib/deck_tables.py)가 읽는다.
들어 있는 값: 코어 v4 측정(보드 U·B 단계, J-a·J-i, Jetson 세션 W·E2E Rule·Rule-gated, 폴더 이름 끝 1203·core4)과, 코어 v3 측정
(보드 C 단계, Jetson 상시 TCN E2E·층별·J3, 폴더 이름 끝 1119)·v2 측정(연속형 E2E, 1110) — 묶음별 판은 아래 CORE.
"""
from pathlib import Path

_EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
R = _EW / "sem2" / "results"

# ---------------------------------------------------------------- Pixhawk 6X 보드(code/mcu/px4_sep_core_bench/board_session.py → analyze_board.py 등)
# U(e5·e6·e1b·e1)·B(e4·a·e2·e3)·J-a·J-i 는 코어 v4 측정. C 단계(c: CPU·전력·힙·스택)는 코어 v3 측정(CORE board_c).
PX4_FULL = R / "px4_board_1203" / "session_152628" / "analysis.json"   # U: e1·e6(전체 기간 tick·2초 표본 입력) 판정 대조·tick 시간, e5(CRaTER) — analyze_board.py
PX4_SESSION = R / "px4_board_1203" / "session_213956"                   # B: steps.json(e4 보드 대조·a·e3 시동)
PX4_SESSION_C = R / "px4_board_1119" / "session_215145"                 # c 81회(steps.json)·top STACK(session.log) — 코어 v3
PX4_C = R / "px4_board_1119" / "analysis" / "c_resources.json"          # c 단계 CPU·전력(c_resources.py) — 코어 v3
PX4_C_PHASES = R / "px4_board_1119" / "analysis" / "c_13_58_34.json"    # c 단계 구간별 값 — 코어 v3
PX4_E2 = R / "px4_board_1203" / "analysis" / "e2_14_02_40.json"         # B e2 간섭(flight_ulog.py)
PX4_JI = R / "px4_board_1203" / "analysis" / "jetson_px4.json"          # J-a 시동·J-i 간섭(jetson_px4_ulog.py, 비행 기록 04_09_10.ulg)
PX4_EARLY = R / "px4_board_1117"                                       # 첫 보드 세션(콘솔 run000·001 벤치·대조, 비행 기록 log38·39)
PX4_SITL = R / "px4_sitl_core4" / "session" / "analysis.json"            # PX4 SITL(코어 v4, remeasure_host.sh): e1·e6·e4·e5, 사례 c·a
QEMU_BARE_CHECK = R / "mcu" / "target" / "qemu_check.json"                 # 맨 C99 코어, QEMU 10 run(5 모드 × tick·표본)
QEMU_BARE_SX = R / "mcu" / "target" / "qemu_sx.json"                  # 맨 C99 코어 정지·복구(S), CRaTER 표(X)
QEMU_BARE_CASES = R / "mcu" / "light" / "prof_cases.json"             # 맨 C99 코어 시험 사례 9 × 3 모드 × 3
RTOS_CHECK = R / "rtos" / "qemu_check.json"                                # 실시간 OS 작업 구성, QEMU 10 run
RTOS_SX_PROF = R / "rtos" / "qemu_sx_prof.json"                       # 실시간 OS 작업 구성 정지·복구(S), CRaTER(X), 명령어(prof_E), 사례(prof_C)
PX4_FIRMWARE_DIR = R / "px4_board_1119"                                # 보드에 구운 펌웨어(.px4, px4_sha256.txt)

# ---------------------------------------------------------------- Jetson Orin Nano(code/jetson, 집계 code/6_hardware)
JETSON_RUNTIME = R / "runtime_core4.json"     # 전체 기간 노드 시간(01_jetson_runtime.py --fill 1119): rule_w·gated 는 e2e_core4, tcn_w 는 1119(from, 코어 v3)
JETSON_COST = R / "cost_core4.json"           # 세션 W 사례 9개 × 3회 자원(JETSON_TAG=core4)
JETSON_LAYERS = R / "layers_1119.json"        # 같은 CPU 의 층별(C99 코어 L4 등) — 코어 v3
JETSON_ARM = R / "jetson_px4_core4" / "a" / "summary.json"  # J-a: 경보 → 시동 단계별 시간
JETSON_SX = R / "jetson_sx_1119"              # J3: tick 입력·저장 복구·CRaTER 경보 대조(*/e2e_compare.json) — 코어 v3

# ---------------------------------------------------------------- 코어 판: 결과 묶음마다 어느 코어 판으로 잰 값인가
# 원고 생성기(08_main_tables_figs.hw_macros·restable)는 판이 CORE_NOW 보다 낮은 묶음의 숫자에 위첨자(\oldhw)를 붙인다.
# 재측정 결과가 오면 위 경로와 이 판 숫자를 함께 바꾼다. 판 4 로 적은 묶음은 경보가 호스트 v4 실행과
# 같아야 하고, 판 3 으로 적은 묶음은 달라야 한다(선언이 실제 측정과 맞는지 보는 기준).
CORE_NOW = 4
CORE = {   # 묶음은 함께 잰 것끼리 나눈다 — 같은 묶음 안에 v3·v4 가 섞이지 않게
    "board": 4,          # PX4_FULL(U)·PX4_SESSION(B e4·e3)·PX4_E2(B e2)
    "board_c": 3,        # PX4_SESSION_C·PX4_C·PX4_C_PHASES: Pixhawk CPU 부하·보드 전력·힙·스택 최대(C 단계)
    "link": 4,           # JETSON_ARM(J-a 시동)·PX4_JI(J-a·J-i 비행 기록)
    "jetson": 4,         # JETSON_COST(세션 W)·JETSON_RUNTIME 의 rule_w·gated(E2E Rule·Rule-gated)
    "jetson_tcn": 3,     # JETSON_RUNTIME 의 tcn_w 와 E2E 상시 TCN(창) 경보(1119)
    "jetson_consec": 2,  # E2E 연속형 Rule·상시 TCN(e2e_1110_consec, 코어 v2)
    "jetson_layers": 3,  # JETSON_LAYERS(층별) — 1119
    "jetson_sx": 3,      # JETSON_SX(J3 tick 입력·저장 복구·다른 검출기 표) — 1119
    "firmware": 4,       # 펌웨어 크기 results/px4_firmware_core4/sizes_elf_detail.json(code/mcu/px4_sep_core_bench/elf_sizes.py) = 보드에 굽는 파일
    "host": 4,           # 호스트 C·QEMU 크기·명령어(results/mcu, results/rtos)
}
E2E_GROUP = {"rule": "jetson_consec", "tcn": "jetson_consec", "gated": "jetson", "rule_w": "jetson", "tcn_w": "jetson_tcn"}   # JETSON_E2E 키의 묶음
FW_SIZES = R / "px4_firmware_core4" / "sizes_elf_detail.json"


def stale(group: str) -> bool:
    return CORE[group] < CORE_NOW


# ---------------------------------------------------------------- 코어 v2 측정을 그대로 쓰는 칸(연속형 Rule·상시 TCN)
JETSON_RUNTIME_CONSEC = R / "runtime_1110.json"
JETSON_COST_CONSEC = R / "cost_1110.json"
# 전체 기간 E2E: 운용점 → (결과 폴더, 시나리오). 폴더 안 2026*_e2e_<시나리오>_full_*/e2e_compare.json
JETSON_E2E = {"rule": ("e2e_1110_consec", "fsm"), "tcn": ("e2e_1110_consec", "ai"), "gated": ("e2e_core4", "gated"),
              "rule_w": ("e2e_core4", "fsm"), "tcn_w": ("e2e_1119", "ai")}
