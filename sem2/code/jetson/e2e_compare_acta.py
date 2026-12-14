"""Compare the alert episodes of a full-period Jetson node run (log_ap.csv) with the expected list of the bundle (expected_alerts.csv).

e2e_compare_acta.py -- 전체 기간 E2E 대조. Jetson 노드 실행(run_resource_acta.sh e2e_<모드>)의 log_ap.csv 에서
경보 진입·해제 tick 을 뽑아, 개발 PC 의 파이썬 탑재 코어가 만든 기대 목록(data/bundles/<묶음>/<모드>/expected_alerts.csv,
code/5_deploy/05_verify_window.py 가 씀)과 tick 단위로 비교한다. 다르면 처음 갈라진 경보 몇 개를 보여 준다.
Usage (from sem2/): python3 code/jetson/e2e_compare_acta.py <결과 폴더> <모드 묶음 폴더>
출력: <결과 폴더>/e2e_compare.json
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import json
import sys
from pathlib import Path

import pandas as pd


def episodes(log_ap: Path):
    d = pd.read_csv(log_ap)
    starts, ends = [], []
    for t, ev in zip(d.t_end_ms, d.events.fillna("")):
        if "->ALERT" in ev:
            starts.append(int(t))
        if "ALERT_CLEARED" in ev:
            ends.append(int(t))
    ends += [None] * (len(starts) - len(ends))
    return list(zip(starts, ends))


def main(argv=None):
    argv = argv or sys.argv
    rdir, bdir = Path(argv[1]), Path(argv[2])
    got = episodes(rdir / "log_ap.csv")
    e = pd.read_csv(bdir / "expected_alerts.csv")
    want = [(int(a), None if pd.isna(b) else int(b)) for a, b in zip(e.start_t_end_ms, e.end_t_end_ms)]
    same = got == want
    diff = [{"i": i, "jetson": got[i] if i < len(got) else None, "windows": want[i] if i < len(want) else None}
            for i in range(max(len(got), len(want))) if (got[i] if i < len(got) else None) != (want[i] if i < len(want) else None)][:10]
    res = {"same_alerts": same, "n_jetson": len(got), "n_windows": len(want), "first_differences": diff,
           "ticks_logged": int(pd.read_csv(rdir / "log_ap.csv").shape[0])}
    (rdir / "e2e_compare.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
