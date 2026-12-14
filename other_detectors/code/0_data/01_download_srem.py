"""Download ESA SREM V0 CDF files (position + dead-time-corrected count rates) from the PSI server into data/srem/ with a manifest CSV.
SREM(ESA Standard Radiation Environment Monitor) V0 자료(위치 + dead-time 보정 계수율) 내려받기.
출처: PSI SREM 자료 서버 https://srem.psi.ch (검색 양식 cgibin/srem_data_sec.pl 이 돌려주는 data/<임무>/V0/<연>/*.cdf.gz 경로).
임무: PROBA1(저궤도), Integral(IREM, 고타원궤도), Rosetta(심우주), Herschel·Planck(L2). V0 만(L1·L2 flux 는 받지 않음).
출력: other_detectors/data/srem/<임무>/<연>/*.cdf.gz, data/srem/manifest.csv(url, 크기, 상태). 이미 있는 파일은 건너뛴다(재실행 가능).
Usage (from other_detectors/): python code/0_data/01_download_srem.py [임무 ...]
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
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://srem.psi.ch"
OUT = (_EW / "other_detectors/data/srem")
MISSIONS = ["PROBA1", "Integral", "Rosetta", "Herschel", "Planck"]


def search(mission, y):
    q = urllib.parse.urlencode({"missions": mission, "versions": "V0", "startdate": f"{y}0101", "stopdate": f"{y}1231", "Action": "Search"}).encode()
    html = urllib.request.urlopen(urllib.request.Request(f"{BASE}/cgibin/srem_data_sec.pl", data=q), timeout=120).read().decode("latin-1")
    return sorted(set(re.findall(r"data/[A-Za-z0-9]+/V0/\d{4}/[A-Za-z0-9_]+\.cdf\.gz", html)))


def main(missions):
    OUT.mkdir(parents=True, exist_ok=True)
    man = OUT / "manifest.csv"
    new = not man.exists()
    with open(man, "a", newline="", encoding="utf-8") as fm:
        w = csv.writer(fm)
        if new:
            w.writerow(["mission", "year", "url", "bytes", "status"])
        for m in missions:
            for y in range(2000, 2027):
                try:
                    paths = search(m, y)
                except Exception as e:
                    print(m, y, "search failed", e, flush=True)
                    continue
                print(m, y, len(paths), "files", flush=True)
                for p in paths:
                    dst = OUT / m / str(y) / Path(p).name
                    if dst.exists() and dst.stat().st_size > 0:
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    url = f"{BASE}/{p}"
                    for k in range(3):
                        try:
                            b = urllib.request.urlopen(url, timeout=120).read()
                            dst.write_bytes(b)
                            w.writerow([m, y, url, len(b), "ok"])
                            break
                        except Exception as e:
                            if k == 2:
                                w.writerow([m, y, url, 0, f"fail {e}"])
                            time.sleep(5)
                    time.sleep(0.2)
                fm.flush()


if __name__ == "__main__":
    main(sys.argv[1:] or MISSIONS)
