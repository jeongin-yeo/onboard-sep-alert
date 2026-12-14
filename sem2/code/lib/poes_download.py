"""Download the daily NCEI POES/MetOp SEM-2 L1a netCDF files of one satellite and record sizes and hashes in a manifest.
NCEI POES/MetOp SEM-2 l1a 일별 nc 를 위성 1기 단위로 받는다(L1a nc). code/0_data/01_download_poes.py 가 이 모듈을 실행한다.

출처: {BASE_URL}/{YYYY}/{sat}/poes_{code}_{YYYYMMDD}_raw.nc
저장: data/l1a_nc/<sat>/<YYYY>/. 기간 기본값은 poes_io.SAT_PERIODS(metop03 의 끝은 오늘 UTC).
파일마다 먼저 서버 HEAD 의 Content-Length·Last-Modified 를 받는다.
  로컬 크기 = 서버 크기 → 건너뜀(SKIP), 다르거나 없으면 → 다시 받음.
  임시 이름(.nc.part)으로 받고, 받은 크기가 Content-Length 와 같을 때만 원래 이름으로 바꾼다(아니면 임시 파일을 지우고 FAIL).
  받은 시각이 자료일의 끝(다음 날 00:00 UTC)보다 이르면 서버 파일이 아직 갱신 중이었을 수 있다: may_be_updating = true,
  경고를 내고 동결 대상에서 뺀다(시간 여유값 없음). Last-Modified 는 기록만 한다(자정 전에 자료가
  끝난 날은 최종본도 Last-Modified 가 자료일 끝보다 이르다). 예전 실행에서 받은 파일은 받았을 수 있는 가장 이른 시각
  (그 실행의 시작, 건너뛴 파일은 manifest 의 가장 이른 실행 시작)으로 판단한다.
manifest(data/l1a_nc/<sat>/_download_manifest.json):
  runs  실행마다 명령(argv, cwd, 환경 변수), 요청 기간, 시각(UTC), git
  files 날짜별 상태(OK/SKIP/MISS/EMPTY/FAIL), 크기, sha256, server_size, server_last_modified, received_utc, may_be_updating.
        부분 재실행은 그 날짜만 갱신한다.
--check-only: 받지 않고 로컬 파일을 서버 HEAD 와 대조만 해서 results/audit/l1a_server_check/<sat>.csv 로 낸다.
서버 원본이 빈 파일이면 EMPTY 로 센다.

사용법(sem2/ 에서):
  python code/0_data/01_download_poes.py --sat metop03
  python code/0_data/01_download_poes.py --sat metop03 --start 20260930 --end 20260930
  python code/0_data/01_download_poes.py --sat metop01 --start 20130101 --end 20181231 --check-only
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import poes_io

USER_AGENT = "Mozilla/5.0 (research data download script)"

# 다운로드 동작값. 결과 데이터에는 영향이 없다. UNDECIDED = 근거를 따로 정하지 않은 잠정값.
WORKERS = 4               # UNDECIDED: 동시에 받는 파일 수
DELAY_SEC = 0.5           # UNDECIDED: 요청 사이 대기 [s]
RETRY_TOTAL = 5           # UNDECIDED: 재시도 횟수
RETRY_BACKOFF = 1.5       # UNDECIDED: 재시도 간격 배율
TIMEOUT_SEC = 60          # UNDECIDED: 요청 제한 시간 [s]
MIN_VALID_BYTES = 1000    # UNDECIDED: 서버 파일이 이 크기 이하면 EMPTY

ENV_KEYS = ("PYTHONUNBUFFERED", "PYTHONIOENCODING")   # manifest 에 남기는 실행 환경 변수
CHECK_DIR = poes_io.HERE / "results" / "audit" / "l1a_server_check"
CHECK_FIELDS = ["date", "file", "status", "local_size", "server_size", "size_match", "server_last_modified",
                "received_utc", "may_be_updating", "msg"]


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=RETRY_TOTAL, backoff_factor=RETRY_BACKOFF,
                  status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["HEAD", "GET"])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def date_range(start: str, end: str):
    s = datetime.strptime(start, "%Y%m%d").date()
    e = datetime.strptime(end, "%Y%m%d").date()
    d = s
    while d <= e:
        yield d
        d += timedelta(days=1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_length(headers) -> int | None:
    v = headers.get("Content-Length")
    return int(v) if v is not None else None


def may_be_updating(received: datetime | None, date) -> bool | None:
    """받은 시각(또는 받았을 수 있는 가장 이른 시각)이 자료일의 끝(다음 날 00:00 UTC)보다 이르면 True. 모르면 None."""
    if received is None:
        return None
    day_end = datetime(date.year, date.month, date.day, tzinfo=timezone.utc) + timedelta(days=1)
    return received < day_end


def lm_before_day_end(last_modified: str | None, date) -> bool | None:
    """기록용: Last-Modified 가 자료일 끝보다 이른지(자정 전에 자료가 끝난 날). 갱신 중 판정에는 쓰지 않는다."""
    if not last_modified:
        return None
    day_end = datetime(date.year, date.month, date.day, tzinfo=timezone.utc) + timedelta(days=1)
    return parsedate_to_datetime(last_modified) < day_end


def earliest_receive(old: dict | None, runs: list) -> datetime | None:
    """예전 manifest 기록의 파일을 받았을 수 있는 가장 이른 시각. received_utc 가 있으면 그 값, OK 면 그 실행의 시작,
    SKIP(더 이전 실행에서 받음)이나 시각이 없는 실행이면 manifest 에서 가장 이른 실행 시작."""
    if not old:
        return None
    if old.get("received_utc"):
        return datetime.fromisoformat(old["received_utc"])
    starts = [r.get("started_utc") for r in runs]
    i = old.get("run_index")
    if old.get("status") == "OK" and i is not None and i < len(starts) and starts[i]:
        return datetime.fromisoformat(starts[i])
    known = [datetime.fromisoformat(s) for s in starts if s]
    return min(known) if known else None


def download_one(session, sat, date, out_root: Path, force: bool, delay: float, check_only: bool = False,
                 now=lambda: datetime.now(timezone.utc)) -> dict:
    date_str = date.strftime("%Y%m%d")
    year = date.strftime("%Y")
    out_dir = out_root / year
    fname = poes_io.raw_fname(sat, date_str)
    out_file = out_dir / fname
    url = f"{poes_io.BASE_URL}/{year}/{sat}/{fname}"
    rec = {"date": date_str, "file": f"{year}/{fname}", "url": url}
    local = out_file.stat().st_size if out_file.exists() else None
    try:
        time.sleep(delay)
        head = session.head(url, timeout=TIMEOUT_SEC, allow_redirects=True)
        if head.status_code == 404:
            return {**rec, "status": "MISS", "msg": "404", "local_size": local}
        if head.status_code != 200:
            return {**rec, "status": "FAIL", "msg": f"HEAD HTTP {head.status_code}", "local_size": local}
        size, lm = content_length(head.headers), head.headers.get("Last-Modified")
        rec.update({"server_size": size, "server_last_modified": lm})
        if check_only:
            return {**rec, "status": "CHECK", "local_size": local, "size_match": local is not None and local == size}
        if not force and local is not None and size is not None and local == size:
            return {**rec, "status": "SKIP"}

        out_dir.mkdir(parents=True, exist_ok=True)
        time.sleep(delay)
        resp = session.get(url, timeout=TIMEOUT_SEC, stream=True)
        if resp.status_code == 404:
            return {**rec, "status": "MISS", "msg": "404"}
        if resp.status_code != 200:
            return {**rec, "status": "FAIL", "msg": f"HTTP {resp.status_code}"}
        if "text/html" in resp.headers.get("Content-Type", ""):
            return {**rec, "status": "FAIL", "msg": "응답이 HTML (파일 아님)"}
        expected = content_length(resp.headers)
        lm = resp.headers.get("Last-Modified", lm)
        received = now()
        rec.update({"server_size": expected, "server_last_modified": lm, "received_utc": received.isoformat(),
                    "may_be_updating": may_be_updating(received, date)})
        if expected is None:
            return {**rec, "status": "FAIL", "msg": "Content-Length 없음(완전한지 확인할 수 없음)"}
        tmp_file = out_file.with_suffix(".nc.part")
        try:
            with open(tmp_file, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
        except Exception as e:
            tmp_file.unlink(missing_ok=True)
            return {**rec, "status": "FAIL", "msg": f"전송 중단: {e}"}
        got = tmp_file.stat().st_size
        if got != expected:
            tmp_file.unlink(missing_ok=True)
            return {**rec, "status": "FAIL", "msg": f"받은 크기 {got} != Content-Length {expected}"}
        tmp_file.replace(out_file)
        if got <= MIN_VALID_BYTES:                         # 서버 원본이 빈 파일
            return {**rec, "status": "EMPTY", "msg": f"{got} bytes"}
        return {**rec, "status": "OK"}
    except Exception as e:
        return {**rec, "status": "FAIL", "msg": str(e)}


def main():
    ap = argparse.ArgumentParser(description="POES/MetOp SEM-2 L1a nc 다운로드 (위성 1기)")
    ap.add_argument("--sat", required=True, choices=list(poes_io.SAT_CODE_MAP))
    ap.add_argument("--start", default=None, help="YYYYMMDD. 기본: poes_io.SAT_PERIODS")
    ap.add_argument("--end", default=None, help="YYYYMMDD. 기본: poes_io.SAT_PERIODS (metop03 은 오늘 UTC)")
    ap.add_argument("--no-skip", action="store_true", help="서버와 크기가 같은 파일도 다시 다운로드")
    ap.add_argument("--check-only", action="store_true", help="받지 않고 로컬 파일을 서버 HEAD 와 대조만 한다")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--delay", type=float, default=DELAY_SEC)
    args = ap.parse_args()

    start, end = poes_io.resolve_period(args.sat, args.start, args.end)
    out_root = poes_io.l1a_nc_dir(args.sat)
    out_root.mkdir(parents=True, exist_ok=True)
    dates = list(date_range(start, end))
    started = datetime.now(timezone.utc)

    print("다운로드 계획" if not args.check_only else "서버 HEAD 대조(받지 않음)")
    print(f"  위성    : {args.sat}  (파일명 코드: {poes_io.SAT_CODE_MAP[args.sat]})")
    print(f"  기간    : {start} ~ {end}  ({len(dates)}일)")
    print(f"  저장위치: {out_root}")
    print(f"  병렬수  : {args.workers}", flush=True)

    mpath = out_root / "_download_manifest.json"
    old_man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    old_files = {r["date"]: r for r in old_man.get("files", [])}
    session = make_session()
    records = []
    counts = {k: 0 for k in ("OK", "SKIP", "MISS", "EMPTY", "FAIL", "CHECK")}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, session, args.sat, d, out_root,
                          args.no_skip, args.delay, args.check_only): d for d in dates}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            counts[rec["status"]] += 1
            if i % 100 == 0 or i == len(dates):
                print(f"[{i:5d}/{len(dates)}] " + " ".join(f"{k}={v}" for k, v in counts.items() if v),
                      flush=True)
            elif rec["status"] in ("MISS", "EMPTY", "FAIL"):
                print(f"  {rec['status']} {rec['date']} {rec.get('msg', '')}", flush=True)
    records.sort(key=lambda r: r["date"])
    for r in records:                                   # 이번에 받지 않은 파일: 예전에 받은 시각으로 판단
        if r["status"] in ("SKIP", "CHECK") and "may_be_updating" not in r:
            t = earliest_receive(old_files.get(r["date"]), old_man.get("runs", []))
            d = datetime.strptime(r["date"], "%Y%m%d").date()
            r["received_utc"] = (old_files.get(r["date"]) or {}).get("received_utc")
            r["may_be_updating"] = may_be_updating(t, d) if r.get("local_size", 1) is not None else None
    updating = [r["date"] for r in records if r.get("may_be_updating")]
    if updating:
        print(f"  경고: 자료일이 끝나기 전에 받은 파일(갱신 중이었을 수 있음, 동결 제외): {updating}", flush=True)

    if args.check_only:
        CHECK_DIR.mkdir(parents=True, exist_ok=True)
        path = CHECK_DIR / f"{args.sat}.csv"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=CHECK_FIELDS, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        bad = [r["date"] for r in records if r["status"] == "CHECK" and not r["size_match"]]
        print(f"\n=== 대조 완료 === 크기 다름 {len(bad)}개, 갱신 중일 수 있음 {len(updating)}개 -> {path}")
        return

    # 받은 파일 목록과 해시 (manifest: 데이터 파일 목록)
    for rec in records:
        fp = out_root / rec["file"]
        if rec["status"] in ("OK", "SKIP") and fp.exists():
            rec["size"] = fp.stat().st_size
            rec["sha256"] = sha256_file(fp)

    run = {
        "command": command_line(),
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start": start,
        "requested_end": end,
        "n_days_requested": len(dates),
        "counts": counts,
        "may_be_updating": updating,
        "git": poes_io.git_info(),
        "settings": {"workers": args.workers, "delay_sec": args.delay, "retry_total": RETRY_TOTAL,
                     "retry_backoff": RETRY_BACKOFF, "timeout_sec": TIMEOUT_SEC,
                     "min_valid_bytes": MIN_VALID_BYTES, "skip_rule": "로컬 크기 = 서버 Content-Length",
                     "force": args.no_skip},
    }
    manifest = merge_manifest(mpath, args.sat, run, records)
    mpath.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")

    print("\n=== 완료 ===")
    print("  " + "  ".join(f"{k}={v}" for k, v in counts.items() if v))
    print(f"  받은 파일 범위(전체 manifest): {manifest['first_file_date']} ~ {manifest['last_file_date']}")
    print(f"  manifest: {mpath}")


def command_line() -> dict:
    """manifest 에 남길 실제 실행 명령. 출력 재지정(>)은 프로세스 안에서 알 수 없어 남지 않는다."""
    return {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd(),
            "env": {k: os.environ[k] for k in ENV_KEYS if k in os.environ}}


def merge_manifest(mpath: Path, sat: str, run: dict, records: list) -> dict:
    """기존 manifest 에 이번 실행을 더한다. 실행 이력은 runs 에 쌓고, 파일 기록은 날짜별로
    이번 실행 결과가 이전 것을 대신한다(부분 재실행이 전체 목록을 지우지 않게)."""
    old = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    files = {r["date"]: r for r in old.get("files", [])}
    for r in records:
        files[r["date"]] = {**r, "run_index": len(old.get("runs", []))}
    merged = sorted(files.values(), key=lambda r: r["date"])
    have = [r["date"] for r in merged if "sha256" in r]
    counts = {}
    for r in merged:
        st = "OK" if r["status"] == "SKIP" else r["status"]    # SKIP 은 이전 실행에서 받은 파일
        counts[st] = counts.get(st, 0) + 1
    return {
        "sat": sat,
        "product": poes_io.PRODUCT,
        "base_url": poes_io.BASE_URL,
        "script": "code/0_data/01_download_poes.py",
        "first_file_date": have[0] if have else None,
        "last_file_date": have[-1] if have else None,
        "n_files_with_hash": len(have),
        "counts_by_date": counts,
        "may_be_updating_dates": [r["date"] for r in merged if r.get("may_be_updating")],
        "runs": [*old.get("runs", []), run],
        "files": merged,
    }


if __name__ == "__main__":
    main()
