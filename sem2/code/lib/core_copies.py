"""Copy the onboard-core tick outputs that the paper figures and the false-alarm breakdown read into results/paper_figs/_core.

원고 그림·오경보 분류가 읽는 탑재 코어 실행 사본(results/paper_figs/_core, git 제외)을 만든다.
Rule·상시 TCN = 원고 창 운용점(code/5_deploy/05_verify_window.py → results/core_window_1107/core_ticks_<모드>_window.parquet),
Rule-gated = code/7_paper/01_core_runs.py → results/core_runs/source_data/core_ticks_gated.parquet.
06_fp_breakdown 과 07_figures 는 둘 다 prepare() 를 먼저 부른다(어느 쪽이 먼저 돌아도 사본이 있게).
"""
import shutil
from pathlib import Path

_EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
ACTA = _EW / "sem2"
CORE = ACTA / "results" / "paper_figs" / "_core"


def prepare() -> Path:
    CORE.mkdir(parents=True, exist_ok=True)
    w, c = ACTA / "results" / "core_window_1107", ACTA / "results" / "core_runs" / "source_data"
    pairs = {"core_ticks_always_on_rule.parquet": w / "core_ticks_always_on_rule_window.parquet",
             "core_ticks_always_on_classifier.parquet": w / "core_ticks_always_on_classifier_window.parquet",
             "core_ticks_gated.parquet": c / "core_ticks_gated.parquet",
             "core_ticks_gated_nofreeze.parquet": c / "core_ticks_gated_nofreeze.parquet"}   # Supplement fig4_freeze(07_figures supp)
    for dst, src in pairs.items():         # 늘 복사(크기만 비교하면 같은 크기의 오래된 사본이 남을 수 있음)
        shutil.copy2(src, CORE / dst)
    return CORE
