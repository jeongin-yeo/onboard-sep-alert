"""Download the full NOAA POES/Metop SEM-2 MEPED record (L1a netCDF or L2 CDF) from NCEI into data/poes/ with a manifest CSV.
NOAA POES·Metop SEM-2 MEPED 전체 기록 내려받기(저궤도 입자검출기 원자료는 있는 대로 모두).
출처(NCEI, 로그인 없음)
  l1a  .../access/l1a/v01r00/<연>/<위성>/poes_<코드>_<YYYYMMDD>_raw.nc   2012–현재, 2 s 계수율(sem2 개발·시험과 같은 제품)
  l2   .../access/l2/v01r00/cdf/<연>/<위성>/poes_<nXX>_<YYYYMMDD>.cdf     1998–2014, 16 s 평균 계수율(mepOmni[:,0] = 전방위 >16 MeV = omni P6)
저장: other_detectors/data/poes/{l1a_nc,l2_cdf}/<위성>/<연>/ (저장소에 넣지 않는다). sem2/data/l1a_nc 에 이미 있는 l1a 파일은 받지 않는다(sem2 자료는 건드리지 않음).
이미 있고 크기가 0 보다 큰 파일은 건너뛰고, .part 로 받은 뒤 이름을 바꾼다. 결과 목록: data/poes/manifest_<제품>.csv(url, 바이트, 상태).
Usage (from other_detectors/): python code/0_data/10_download_poes.py l1a|l2 [--workers N] [위성 ...]   (파일 하나에 약 2 s 라 동시 연결 수가 속도를 정함)
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import csv
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MULTI = (_EW / "other_detectors")
ACTA_L1A = MULTI.parent / "sem2" / "data" / "l1a_nc"
OUT = MULTI / "data" / "poes"
BASE = "https://www.ncei.noaa.gov/data/poes-metop-space-environment-monitor/access"
ROOT = {"l1a": f"{BASE}/l1a/v01r00", "l2": f"{BASE}/l2/v01r00/cdf"}
SUB = {"l1a": "l1a_nc", "l2": "l2_cdf"}
UA = {"User-Agent": "Mozilla/5.0 (research data download script)"}


def get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def links(url, pat):
    return sorted(set(re.findall(pat, get(url).decode("utf-8", "replace"))))


def fetch(job):
    url, dst = job
    if dst.exists() and dst.stat().st_size > 0:
        return url, dst.stat().st_size, "skip"
    acta = ACTA_L1A / dst.parent.parent.name / dst.parent.name / dst.name
    if "l1a_nc" in dst.parts and acta.exists() and acta.stat().st_size > 0:
        return url, acta.stat().st_size, "in_acta"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        b = get(url)
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(b)
        tmp.replace(dst)
        return url, len(b), "ok"
    except Exception as e:
        return url, 0, f"fail {str(e)[:60]}"


def main(prod, sats, workers=4):
    root = ROOT[prod]
    jobs = []
    for y in links(root + "/", r'href="(\d{4})/"'):
        for s in links(f"{root}/{y}/", r'href="([a-z]+\d\d)/"'):
            if sats and s not in sats:
                continue
            for f in links(f"{root}/{y}/{s}/", r'href="(poes_[^"]+\.(?:nc|cdf))"'):
                jobs.append((f"{root}/{y}/{s}/{f}", OUT / SUB[prod] / s / y / f))
        print(prod, y, len(jobs), "files so far", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    n = {"ok": 0, "skip": 0, "in_acta": 0, "fail": 0}
    with open(OUT / f"manifest_{prod}.csv", "w", newline="", encoding="utf-8") as fm, ThreadPoolExecutor(workers) as ex:
        w = csv.writer(fm)
        w.writerow(["url", "bytes", "status"])
        for k, (url, nb, st) in enumerate(ex.map(fetch, jobs)):
            w.writerow([url, nb, st])
            n[st.split()[0]] += 1
            if k % 500 == 0:
                fm.flush()
                print(k, len(jobs), n, flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    w = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    a = [v for k, v in enumerate(a) if v != "--workers" and (k == 0 or a[k - 1] != "--workers")]
    main(a[0], set(a[1:]), w)
