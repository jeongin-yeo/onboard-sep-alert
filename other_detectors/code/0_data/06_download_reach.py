"""Download the REACH preliminary L1c dosimeter CDF files (one per day) from NASA SPDF into data/reach/ with a manifest CSV.
REACH(Iridium NEXT 32기에 실린 선량계, 약 780 km 극궤도) 예비 L1c 자료 내려받기.
출처: NASA SPDF https://spdf.gsfc.nasa.gov/pub/data/reach/dosimeter/l1c/all_satellites/prelim/<연>/
  reach_all_l1c_prelim_<날짜>t<시각>_v1.0.0.cdf — 하루 하나, 32 센서 × 선량계 2종(dose_rate, rad/s), 5 초 간격, obQuality.
  2017–2019 자료(v3)는 Zenodo 10.5281/zenodo.5988170 에 따로 있다(여기서는 받지 않음).
출력: other_detectors/data/reach/prelim/<연>/*.cdf, data/reach/manifest.csv(url, 크기, 상태). 이미 받은 파일은 건너뛴다(재실행 가능).
  받는 중인 파일은 .part 로 쓰고 Content-Length 와 크기가 같을 때만 이름을 바꾼다.
Usage (from other_detectors/): python code/0_data/06_download_reach.py [--years 2022 2023 ...] [--workers 4]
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

BASE = "https://spdf.gsfc.nasa.gov/pub/data/reach/dosimeter/l1c/all_satellites/prelim"
OUT = (_EW / "other_detectors/data/reach")
LOCK = threading.Lock()


def listing(y):
    html = urllib.request.urlopen(f"{BASE}/{y}/", timeout=120).read().decode("latin-1")
    return sorted(set(re.findall(r'href="(reach_all_l1c_prelim_\d{8}t\d{6}_v[\d.]+\.cdf)"', html)))


def fetch(job):
    y, name, w = job
    dst = OUT / "prelim" / str(y) / name
    if dst.exists() and dst.stat().st_size > 0:
        return name, "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{y}/{name}"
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
                w.writerow([y, url, len(b), "ok"])
            return name, "ok"
        except Exception as e:
            if k == 3:
                with LOCK:
                    w.writerow([y, url, 0, f"fail {e}"])
                return name, f"fail {e}"
            time.sleep(10 * (k + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=[2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = OUT / "manifest.csv"
    new = not man.exists()
    with open(man, "a", newline="", encoding="utf-8") as fm:
        w = csv.writer(fm)
        if new:
            w.writerow(["year", "url", "bytes", "status"])
        jobs = []
        for y in a.years:
            names = listing(y)
            print(y, len(names), "files", flush=True)
            jobs += [(y, n, w) for n in names]
        done = 0
        with ThreadPoolExecutor(a.workers) as ex:
            for name, st in ex.map(fetch, jobs):
                done += 1
                if st != "skip" and (done % 25 == 0 or not st.startswith("ok")):
                    print(f"{done}/{len(jobs)} {name} {st}", flush=True)
                    fm.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
