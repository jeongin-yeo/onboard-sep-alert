"""Download LANL GPS CXD energetic-particle ASCII files (one per satellite and GPS week) from NOAA NCEI into data/gps/ with a manifest CSV.
GPS(GNSS 위성) 고에너지 입자 자료(LANL CXD) 내려받기.
출처: NOAA NCEI https://www.ngdc.noaa.gov/stp/space-weather/satellite-data/satellite-systems/lanl_gps/version_v1.10r2/<nsNN>/
  nsNN_<yymmdd>_v1.10.ascii — 위성 하나·GPS 주 하나, JSON 머리말 + 공백 구분 값, 4 분 간격.
  쓰는 열: rate_proton_measured(P1–P5 계수율, Hz), dropped_data, decimal_day, year. 설명서 gps_readme_v1.10rev2.pdf.
위성(결과를 보기 전에 고정): CXD 탑재 위성(ns53 이상, 양성자 채널 있음) 가운데 기록이 가장 긴 ns56(2003-02 ~ 2026-04).
출력: other_detectors/data/gps/<nsNN>/*.ascii, data/gps/manifest.csv. 이미 받은 파일은 건너뛴다.
Usage (from other_detectors/): python code/0_data/08_download_gps.py [ns56 ...] [--workers 4]
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import csv
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://www.ngdc.noaa.gov/stp/space-weather/satellite-data/satellite-systems/lanl_gps/version_v1.10r2"
OUT = (_EW / "other_detectors/data/gps")
LOCK = threading.Lock()


def listing(sv):
    html = urllib.request.urlopen(f"{BASE}/{sv}/", timeout=120).read().decode("latin-1")
    return sorted(set(re.findall(rf'href="({sv}_\d{{6}}_v[\d.r]+\.ascii)"', html)))


def fetch(job):
    sv, name, w = job
    dst = OUT / sv / name
    if dst.exists() and dst.stat().st_size > 0:
        return name, "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{sv}/{name}"
    part = dst.with_suffix(".part")
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                n = int(r.headers.get("Content-Length", -1))
                b = r.read()
            if n >= 0 and len(b) != n:
                raise IOError(f"short read {len(b)} of {n}")
            part.write_bytes(b)
            part.replace(dst)
            with LOCK:
                w.writerow([sv, url, len(b), "ok"])
            return name, "ok"
        except Exception as e:
            if k == 3:
                with LOCK:
                    w.writerow([sv, url, 0, f"fail {e}"])
                return name, f"fail {e}"
            time.sleep(10 * (k + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sats", nargs="*", default=["ns56"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = OUT / "manifest.csv"
    new = not man.exists()
    with open(man, "a", newline="", encoding="utf-8") as fm:
        w = csv.writer(fm)
        if new:
            w.writerow(["sat", "url", "bytes", "status"])
        jobs = []
        for sv in a.sats:
            names = listing(sv)
            print(sv, len(names), "files", flush=True)
            jobs += [(sv, n, w) for n in names]
        done = 0
        with ThreadPoolExecutor(a.workers) as ex:
            for name, st in ex.map(fetch, jobs):
                done += 1
                if st != "skip" and (done % 50 == 0 or not st.startswith("ok")):
                    print(f"{done}/{len(jobs)} {name} {st}", flush=True)
                    fm.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
