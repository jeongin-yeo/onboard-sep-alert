"""Freeze the list of one satellite's L1a netCDF files (with sha256) up to the test end date and write it to data/splits/<sat>_files.json.

code/0_data/02_freeze_files.py -- 위성 1기의 L1a nc 파일 목록(sha256)을 기간 끝까지(metop03 은 시험 종료일) 동결한다.

조건(하나라도 어기면 동결하지 않고 멈춤):
  - 기간의 모든 날짜가 로컬 파일 또는 서버 404(MISS)다.
  - 로컬 파일의 sha256 이 다운로드 manifest(data/l1a_nc/<sat>/_download_manifest.json)와 같다.
  - 로컬 크기 = 서버 Content-Length(동결 직전 code/0_data/01_download_poes.py --check-only 대조표 results/audit/l1a_server_check/<sat>.csv).
  - 자료일이 끝나기 전(다음 날 00:00 UTC 전)에 받은 파일이 아니다(may_be_updating).
Last-Modified 가 자료일 끝보다 이른 파일(자정 전에 자료가 끝난 날)은 서버 크기가 같으면 최종본으로 보고 동결하며,
note 에 "자정 전 자료 종료, 서버 크기 일치"로 표시한다.
읽기 실패(서버 원본 손상) 날짜는 L1a parquet manifest 의 failed 에서 읽어 server_damaged 로 표시한다(결측일로 처리).

출력: data/splits/<sat>_files.json, data/splits/_splits_manifest.json 의 frozen 항목
사용법(sem2/ 에서): python code/0_data/02_freeze_files.py --sat metop03 --start 20190101 --end 20260930
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import csv
import importlib
import json
import sys
from datetime import datetime, timezone

import poes_io

dl = importlib.import_module("poes_download")
SPLITS = (_EW / "sem2/data/splits")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sat", required=True, choices=list(poes_io.SAT_CODE_MAP))
    ap.add_argument("--start", required=True, help="YYYYMMDD")
    ap.add_argument("--end", required=True, help="YYYYMMDD(포함)")
    args = ap.parse_args()
    root = poes_io.l1a_nc_dir(args.sat)
    man = json.loads((root / "_download_manifest.json").read_text(encoding="utf-8"))
    files = {r["date"]: r for r in man["files"]}
    with open(dl.CHECK_DIR / f"{args.sat}.csv", encoding="utf-8") as f:
        check = {r["date"]: r for r in csv.DictReader(f)}
    pq_man = json.loads((poes_io.l1a_parquet_dir(args.sat) / "_l1a_parquet_manifest.json").read_text(encoding="utf-8"))
    damaged = sorted({x["date"] for p in pq_man["partitions"].values() for x in p["failed"]})

    out, missing, problems = [], [], []
    for d in dl.date_range(args.start, args.end):
        ds = d.strftime("%Y%m%d")
        rec, chk = files.get(ds), check.get(ds)
        if chk is None:
            problems.append((ds, "서버 대조 기록 없음"))
            continue
        if chk["status"] == "MISS":
            missing.append(ds)
            continue
        p = root / rec["file"] if rec else None
        if p is None or not p.exists():
            problems.append((ds, "로컬 파일 없음(서버에는 있음)"))
            continue
        sha = dl.sha256_file(p)
        if sha != rec.get("sha256"):
            problems.append((ds, "sha256 이 다운로드 manifest 와 다름"))
        if chk["size_match"] != "True" or int(chk["local_size"]) != p.stat().st_size:
            problems.append((ds, f"로컬 {p.stat().st_size} B != 서버 {chk['server_size']} B"))
        if chk["may_be_updating"] != "False":
            problems.append((ds, "자료일이 끝나기 전에 받은 파일(또는 받은 시각을 모름)"))
        early = dl.lm_before_day_end(chk["server_last_modified"], d)
        out.append({"date": ds, "file": rec["file"], "size": p.stat().st_size, "sha256": sha,
                    "server_last_modified": chk["server_last_modified"], "server_damaged": ds in damaged,
                    "note": "자정 전 자료 종료, 서버 크기 일치" if early else ""})
    if problems:
        print("[freeze] 동결하지 않음(문제가 있으면 멈추고 보고):")
        for ds, why in problems:
            print(f"  {ds} {why}")
        sys.exit(1)

    name = f"{args.sat}_files.json"
    body = {"name": f"{args.sat}_files", "sat": args.sat, "start": args.start, "end": args.end,
            "status": "frozen", "decided_by": "정인", "decided_date": "2026-10-04",
            "rule": "시험 종료일(포함)까지의 L1a nc 목록. 로컬 크기 = 서버 Content-Length, 자료일 끝 뒤에 받은 파일만(지시서 3장, 정인 결정 C)",
            "n_note_lm_before_day_end": sum(1 for x in out if x["note"]),
            "n_files": len(out), "missing_days_server_404": missing,
            "server_damaged_days": [x["date"] for x in out if x["server_damaged"]], "files": out}
    path = SPLITS / name
    path.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    m = json.loads((SPLITS / "_splits_manifest.json").read_text(encoding="utf-8"))
    m["frozen"][name] = {"sha256": poes_io.sha256_text(path), "frozen_utc": datetime.now(timezone.utc).isoformat(),
                         "decided_by": "정인", "decided_date": "2026-10-04",
                         "catalogue_csv_sha256": poes_io.sha256_text((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")),
                         "git": poes_io.git_info(), "command": dl.command_line(),
                         "download_manifest_sha256": poes_io.sha256_text(root / "_download_manifest.json"),
                         "server_check_sha256": poes_io.sha256_text(dl.CHECK_DIR / f"{args.sat}.csv"),
                         "rule": "이 파일은 정인 결정 없이 바꾸지 않는다. 바꾸면 history 에 이전 해시와 이유를 남긴다."}
    (SPLITS / "_splits_manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                                  newline="\n")
    print(f"[freeze] {args.sat} {args.start}~{args.end}: 파일 {len(out)}개, 서버 404 {len(missing)}일, "
          f"손상 {body['server_damaged_days']} -> {path}")


if __name__ == "__main__":
    main()
