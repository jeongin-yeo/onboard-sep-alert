"""Write per-event detection counts (out of three seeds) and the POD of small and other events on the Metop-C test period.

사건별 검출(시드 3 개 중 몇 번)과 작은 사건·나머지 사건의 검출률(시드 평균 POD) — Supplement 견고성 표의 세기별 POD 행.
계산: 사건을 세기 순으로 놓고, 작은 사건(세기 < 1.2) / 나머지마다 tp_seeds_* 평균 / 3.
입력: results/paper/labels_1018.csv(code/0_data/07_labels_table.py, Metop-C 시험 사건별 tp_seeds_fsm·ai·gated),
      results/gaprule/event_hits_v4.csv(Rule-gated 는 배포 표 v4 의 사건별 검출, code/4_test/06_gaprule_test.py)
출력: results/core_runs/source_data/F07_event_matrix.csv, F07_group_pod.csv(code/7_paper/02_tables_metopc.py 가 읽음)
Usage (from sem2/): python code/4_test/11_event_pod.py
"""
from pathlib import Path

import pandas as pd

_EW = next(_q for _q in Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
RES = _EW / "sem2" / "results"
SRC = RES / "core_runs" / "source_data"
COLS = [("rule", "tp_seeds_fsm"), ("tcn", "tp_seeds_ai"), ("gated", "tp_seeds_gated"), ("gated_engine", "tp_seeds_gated_engine")]
# gated = 배포 표(v4, results/gaprule/event_hits_v4.csv), gated_engine = 평가 엔진(labels_1018.csv 의 값, 3채널 비교표 S_c3 가 같은 조건으로 씀)


def main():
    lab = pd.read_csv(RES / "paper" / "labels_1018.csv", parse_dates=["onset_utc", "end_utc"])
    lab = lab[lab.sat == "metop03"].reset_index(drop=True).sort_values("intensity").reset_index(drop=True)
    lab["tp_seeds_gated_engine"] = lab.tp_seeds_gated
    hv = pd.read_csv(RES / "gaprule" / "event_hits_v4.csv")   # 배포 표(v4) 사건별 검출(code/4_test/06_gaprule_test.py)
    lab["tp_seeds_gated"] = lab.event_id.map(hv[(hv.variant == "gaprule") & (hv.op == "gated")].groupby("ref_id").hit.sum())
    assert lab.tp_seeds_gated.notna().all()
    lab[["event_id", "onset_utc", "intensity", "duration_h", "small"] + [c for _, c in COLS]].to_csv(SRC / "F07_event_matrix.csv", index=False)
    rows = []
    for key, c in COLS:
        for gname, mask in (("small (< 1.2)", lab.small), ("other", ~lab.small)):
            rows.append((key, gname, int(mask.sum()), lab.loc[mask, c].mean() / 3))
    pd.DataFrame(rows, columns=["method", "group", "n", "pod"]).to_csv(SRC / "F07_group_pod.csv", index=False)
    print(pd.DataFrame(rows, columns=["method", "group", "n", "pod"]).to_string(index=False))


if __name__ == "__main__":
    main()
