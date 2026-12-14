"""Score the alert list of one replay run (code/lib/replay.py output folder) against the NOAA catalogue and hand labels; writes match.xlsx.

code/lib/match_cli.py -- 운용 수준 채점기. 리플레이(code/lib/replay.py) 출력의 경보 목록을 정답 집합과 매칭한다.

정답 집합: NOAA 카탈로그(항상), 손라벨(--hand-labels 를 줄 때). 따로 채점한다. 매칭 규칙은 match.py.
카탈로그 begin 이 같은 행은 onset 하나로 센다(match.py).
리플레이 기간 [start, end) 안에 onset 이 있는 이벤트만 넣는다.
손라벨의 unsure 이벤트는 채점에 넣고 표시하며, 뺀 결과(hand_labels_no_unsure)를 민감도 분석으로 함께 낸다.

출력: <리플레이 폴더>/match.xlsx (시트 alert_log, events_<set>, summary, n_peaks_<set>)와 _match_manifest.json

사용법(sem2/ 에서):
  python code/lib/match_cli.py --replay results/replay/noaa19_always_on_rule_samples_2014-04-01_2014-05-10
  python code/lib/match_cli.py --replay <폴더> --hand-labels data/labels/hand_labels_<sat>_omni_p6.csv [--label-commit HEAD]
손라벨은 그 경로의 커밋된 내용(--label-commit, 기본 HEAD)을 읽는다(dataset.read_committed).
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import dataset as dsm
import match
import poes_io

CATALOGUE_CSV = (_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")


def score_replay(rdir: Path, catalogue_csv: Path, hand_labels: Path | None, label_commit: str = dsm.LABEL_COMMIT):
    """반환: (경보 로그, {set: 이벤트별}, 요약 DataFrame, {set: peak 수별}, 리플레이 manifest)."""
    rm = json.loads((rdir / "_replay_manifest.json").read_text(encoding="utf-8"))
    al = pd.read_csv(rdir / "alerts.csv")
    bin_ms = rm["bin_ms"]
    period = [(pd.Timestamp(rm["period"]["start_utc"]).value // 10**6, pd.Timestamp(rm["period"]["end_utc"]).value // 10**6)]
    cat = pd.read_csv(catalogue_csv)
    refs = {"catalogue": match.catalogue_refs(cat, bin_ms)}
    if hand_labels is not None:
        raw = Path(hand_labels).read_bytes() if label_commit is None else dsm.read_committed(Path(hand_labels), label_commit)   # None = 시험 자료
        if raw is None:
            raise FileNotFoundError(f"{hand_labels} 가 커밋 {label_commit} 에 없다(커밋된 라벨만 읽는다)")
        hl = match.hand_label_refs(pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False), bin_ms)
        refs["hand_labels"] = hl
        refs["hand_labels_no_unsure"] = hl[~hl["unsure"]].reset_index(drop=True)
    per, events, rows, peaks = {}, {}, [], {}
    for name, r in refs.items():
        r = r[match.in_periods(r["onset_ms"], period)].reset_index(drop=True)
        a_log, ev, s = match.score(al, r, name, rm["summary"])
        events[name] = ev
        if name != "hand_labels_no_unsure":                   # 민감도 결과는 요약·이벤트 시트에만
            per[name] = (a_log, ev)
        s.update({"n_unsure": int(r["unsure"].sum()) if "unsure" in r else None,
                  "status": "예비 결과" if rm["preliminary"] else "", "undecided": ";".join(rm["tables"]["undecided"])})
        rows.append(s)
        if name.startswith("hand_labels"):
            peaks[name] = match.by_n_peaks(ev)
    return match.alert_log_sheet(al, per), events, pd.DataFrame(rows), peaks, rm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", required=True, help="code/lib/replay.py 출력 폴더")
    ap.add_argument("--catalogue", default=str(CATALOGUE_CSV))
    ap.add_argument("--hand-labels", default=None, help="손라벨 CSV(code/0_data/05_label_gui.py 출력, 저장소 안 경로)")
    ap.add_argument("--label-commit", default=dsm.LABEL_COMMIT, help="손라벨을 읽을 git 커밋(기본 HEAD)")
    args = ap.parse_args()

    rdir = Path(args.replay)
    hl = Path(args.hand_labels) if args.hand_labels else None
    log, events, summary, peaks, rm = score_replay(rdir, Path(args.catalogue), hl, args.label_commit)
    match.write_excel(rdir / "match.xlsx", log, events, summary, peaks)
    (rdir / "_match_manifest.json").write_text(json.dumps({
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(),
        "replay_manifest_sha256": poes_io.sha256_text(rdir / "_replay_manifest.json"),
        "alerts_csv_sha256": poes_io.sha256_text(rdir / "alerts.csv"),
        "catalogue_csv_sha256": poes_io.sha256_text(args.catalogue),
        "hand_labels": {"path": str(hl), "commit": args.label_commit,
                        "sha256": poes_io.sha256_text(dsm.read_committed(hl, args.label_commit))} if hl else None,
        "tol_h": match.TOL_H,
        "rules": {"TOL_INCLUSIVE": match.TOL_INCLUSIVE, "CATALOGUE_BEGIN_TO_BIN": match.CATALOGUE_BEGIN_TO_BIN,
                  "obs_days": "판정 가능한 tick 수 ÷ 하루 tick 수", "unsure": "넣고 표시, 뺀 결과는 hand_labels_no_unsure",
                  "catalogue_same_begin": "onset 하나(merged_ids)"},
        "undecided": {"tables": rm["tables"]["undecided"]},
    }, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    cols = ["reference_set", "n_events", "tp", "fp", "fn", "pod", "precision", "f1", "fp_per_obs_day", "status"]
    with pd.option_context("display.width", 200):
        print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}" if np.isfinite(x) else "nan"))
    print(f"-> {rdir / 'match.xlsx'}")


if __name__ == "__main__":
    main()
