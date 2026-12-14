"""Download the SAMPEX 6-second count files (RSSet Text, 27-day bundles) from the Caltech SAMPEX Data Center into data/sampex/raw/ with a manifest.

SAMPEX 6초 계수(RSSet Text, 27일 묶음)를 받는다(다른 검출기 적용 시험용).

목적: 개발·시험 자료(SEM-2 MEPED omni P6, 2013–2026)와 기간이 겹치지 않고 검출기 설계도 다른 저궤도 검출기
      (SAMPEX PET, 1992–2004)에 최종 운용점을 재학습·재조정 없이 그대로 적용해 본다.
출처: {BASE_URL}/RSSet_6sec_<YYYYDDD>_<YYYYDDD>.txt (Caltech SAMPEX Data Center, 목록은 디렉터리 색인에서 읽는다)
기간: 공식 과학 자료 기간(1992-07-05 ~ 2004-06-30). 시작일이 --last(기본 2004180) 이하인 묶음을 받는다.
      2004-180 이후는 과학팀 검증을 거치지 않은 자료라 기본값에서 뺀다.
저장: other_detectors/data/sampex/raw/ (원본 그대로 남긴다, data/ 는 저장소에 넣지 않는다)
sem2/code/0_data/01_download_poes.py 와 같은 규칙: 서버 HEAD 의 Content-Length 와 로컬 크기가 같으면 건너뜀(SKIP), 임시 이름(.txt.part)으로
받아 크기가 맞을 때만 원래 이름으로 바꾼다(아니면 FAIL). 자료가 이미 닫힌 과거 자료라 갱신 중 판정은 하지 않는다.
manifest(data/sampex/raw/_download_manifest.json): 실행마다 명령·시각·git, 파일별 상태·크기·sha256·server_last_modified.

Usage (from other_detectors/):
  python code/0_data/04_download_sampex.py
  python code/0_data/04_download_sampex.py --last 1992216        # 첫 묶음만(시험)
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sampex_paths import DATA
import poes_io  # noqa: E402

BASE_URL = "https://izw1.caltech.edu/sampex/DataCenter/DATA/RSSet/Text"
OUT = DATA / "raw"
USER_AGENT = "Mozilla/5.0 (research data download script)"
NAME = re.compile(r"RSSet_6sec_(\d{7})_(\d{7})\.txt")

# 다운로드 동작값(결과 데이터에는 영향 없음). 대학 서버라 sem2/code/0_data/01_download_poes.py(4)보다 병렬을 줄인다.
WORKERS = 2
DELAY_SEC = 0.5
RETRY_TOTAL = 5
RETRY_BACKOFF = 1.5
TIMEOUT_SEC = 120
ENV_KEYS = ("PYTHONUNBUFFERED", "PYTHONIOENCODING")


def make_session():
    s = requests.Session()
    retry = Retry(total=RETRY_TOTAL, backoff_factor=RETRY_BACKOFF,
                  status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["HEAD", "GET"])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def listing(session) -> list:
    """디렉터리 색인에서 파일 이름을 읽는다(중복 제거, 시작일 순)."""
    r = session.get(BASE_URL + "/", timeout=TIMEOUT_SEC)
    r.raise_for_status()
    return sorted(set(NAME.findall(r.text)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(session, fname, delay):
    url = f"{BASE_URL}/{fname}"
    out = OUT / fname
    rec = {"file": fname, "url": url}
    local = out.stat().st_size if out.exists() else None
    try:
        time.sleep(delay)
        head = session.head(url, timeout=TIMEOUT_SEC, allow_redirects=True)
        if head.status_code != 200:
            return {**rec, "status": "FAIL", "msg": f"HEAD HTTP {head.status_code}", "local_size": local}
        size = head.headers.get("Content-Length")
        size = int(size) if size is not None else None
        rec.update({"server_size": size, "server_last_modified": head.headers.get("Last-Modified")})
        if local is not None and size is not None and local == size:
            return {**rec, "status": "SKIP"}
        time.sleep(delay)
        resp = session.get(url, timeout=TIMEOUT_SEC, stream=True)
        if resp.status_code != 200:
            return {**rec, "status": "FAIL", "msg": f"HTTP {resp.status_code}"}
        if "text/html" in resp.headers.get("Content-Type", ""):
            return {**rec, "status": "FAIL", "msg": "응답이 HTML (파일 아님)"}
        expected = resp.headers.get("Content-Length")
        if expected is None:
            return {**rec, "status": "FAIL", "msg": "Content-Length 없음(완전한지 확인할 수 없음)"}
        expected = int(expected)
        tmp = out.with_suffix(".txt.part")
        try:
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    f.write(chunk)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            return {**rec, "status": "FAIL", "msg": f"전송 중단: {e}"}
        got = tmp.stat().st_size
        if got != expected:
            tmp.unlink(missing_ok=True)
            return {**rec, "status": "FAIL", "msg": f"받은 크기 {got} != Content-Length {expected}"}
        tmp.replace(out)
        return {**rec, "status": "OK", "received_utc": datetime.now(timezone.utc).isoformat()}
    except Exception as e:
        return {**rec, "status": "FAIL", "msg": str(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", default="1992001", help="YYYYDDD, 시작일이 이 값 이상인 묶음")
    ap.add_argument("--last", default="2004180", help="YYYYDDD, 시작일이 이 값 이하인 묶음(기본: 공식 과학 자료 끝)")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--delay", type=float, default=DELAY_SEC)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    session = make_session()
    started = datetime.now(timezone.utc)
    names = [f"RSSet_6sec_{a}_{b}.txt" for a, b in listing(session) if args.first <= a <= args.last]
    print(f"SAMPEX RSSet: {len(names)}개 묶음 ({names[0]} ~ {names[-1]}) -> {OUT}", flush=True)
    records, counts = [], {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_one, session, n, args.delay) for n in names]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            if rec["status"] == "FAIL":
                print(f"  FAIL {rec['file']} {rec.get('msg', '')}", flush=True)
            if i % 10 == 0 or i == len(names):
                print(f"[{i:3d}/{len(names)}] " + " ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
    for rec in records:
        fp = OUT / rec["file"]
        if rec["status"] in ("OK", "SKIP") and fp.exists():
            rec["size"] = fp.stat().st_size
            rec["sha256"] = sha256_file(fp)
    mpath = OUT / "_download_manifest.json"
    old = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    files = {r["file"]: r for r in old.get("files", [])}
    for r in records:
        files[r["file"]] = {**r, "run_index": len(old.get("runs", []))}
    run = {"command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd(),
                       "env": {k: os.environ[k] for k in ENV_KEYS if k in os.environ}},
           "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
           "first": args.first, "last": args.last, "n_files": len(names), "counts": counts, "git": poes_io.git_info(),
           "settings": {"workers": args.workers, "delay_sec": args.delay, "retry_total": RETRY_TOTAL,
                        "retry_backoff": RETRY_BACKOFF, "timeout_sec": TIMEOUT_SEC,
                        "skip_rule": "로컬 크기 = 서버 Content-Length"}}
    man = {"source": BASE_URL, "runs": old.get("runs", []) + [run], "files": sorted(files.values(), key=lambda r: r["file"])}
    mpath.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print("완료 " + " ".join(f"{k}={v}" for k, v in counts.items()) + f"  manifest {mpath}", flush=True)
    if counts.get("FAIL"):
        sys.exit(1)


if __name__ == "__main__":
    main()
