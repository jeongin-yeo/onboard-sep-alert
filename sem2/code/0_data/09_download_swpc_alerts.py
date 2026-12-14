"""Download the monthly NOAA SWPC alert archives (alerts_YYYYMM.html) into data/catalogue/swpc_alerts with a size/sha256 manifest.

NOAA SWPC 실시간 경보·경고 월별 기록(alerts_YYYYMM.html)을 받는다.
NOAA 양성자 사건 목록(begin·max·end)에는 실시간 경보(ALTPX1, ≥10 MeV 10 pfu)가 언제 나갔는지가 없어, 그 발령 시각을 이 기록에서 읽는다
(code/lib/swpc_alerts.py). 원본: ftp://ftp.swpc.noaa.gov/pub/alerts/ (SWPC Alerts, Watches and Warnings 페이지의 '이전 파일').
이미 받은 달은 건너뛴다. 받은 파일의 크기·sha256 은 data/catalogue/swpc_alerts/manifest.json 에.
Usage (from sem2/): python code/0_data/09_download_swpc_alerts.py [첫 달 YYYY-MM] [끝 달 YYYY-MM]   (기본 2019-01 ~ 2026-09, 시험 기간)
"""
import sys as _sys  # _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
import hashlib
import json
import sys
import time
import urllib.request

import pandas as pd

OUT = _EW / "sem2/data/catalogue/swpc_alerts"
BASE = "ftp://ftp.swpc.noaa.gov/pub/alerts/"
UA = "Mozilla/5.0 (research data download script)"


def main(first="2019-01", last="2026-09"):
    OUT.mkdir(parents=True, exist_ok=True)
    man_p = OUT / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
    for m in pd.period_range(first, last, freq="M"):
        name = f"alerts_{m.strftime('%Y%m')}.html"
        dst = OUT / name
        if not dst.exists():
            req = urllib.request.Request(BASE + name, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                dst.write_bytes(r.read())
            time.sleep(0.5)
        b = dst.read_bytes()
        man[name] = {"url": BASE + name, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        print(name, len(b), flush=True)
    man_p.write_text(json.dumps(dict(sorted(man.items())), indent=1), encoding="utf-8", newline="\n")
    print("saved", man_p)


if __name__ == "__main__":
    main(*sys.argv[1:3])
