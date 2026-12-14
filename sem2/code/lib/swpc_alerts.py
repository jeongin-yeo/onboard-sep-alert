"""Parse the NOAA SWPC monthly alert archives (alerts_YYYYMM.html) and return the 10 MeV proton-event alerts with issue and begin times.
NOAA SWPC 월별 경보 기록(data/catalogue/swpc_alerts/alerts_YYYYMM.html)에서 양성자 경보를 읽는다.
ALTPX1 = 'ALERT: Proton Event 10MeV Integral Flux exceeded 10pfu' — GOES ≥10 MeV 적분 양성자속이 10 pfu 를 넘으면 실시간으로 나가는 경보.
메시지마다 Issue Time(발령)과 Begin Time(임계를 넘은 시각)이 있다. 이어지는 사건의 갱신(Continuation of Serial Number)은 뺀다.
받기: code/0_data/09_download_swpc_alerts.py
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd

_EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
DIR = _EW / "sem2/data/catalogue/swpc_alerts"
_TIME = "%Y %b %d %H%M UTC"


def _t(s: str) -> pd.Timestamp:
    return pd.to_datetime(s.strip(), format=_TIME, utc=True)


def messages(path: Path) -> list[str]:
    text = html.unescape(re.sub(r"<[^>]+>", "\n", path.read_text(encoding="utf-8", errors="replace")))
    parts = re.split(r"Space Weather Message Code:", text)
    return ["Space Weather Message Code:" + p for p in parts[1:]]


def proton_alerts(code: str = "ALTPX1", directory: Path = DIR) -> pd.DataFrame:
    """→ DataFrame(code, serial, issue, begin, file), 새 경보만(갱신 제외), 같은 serial 은 한 번."""
    rows = []
    for f in sorted(directory.glob("alerts_*.html")):
        for m in messages(f):
            c = re.search(r"Message Code:\s*(\w+)", m).group(1)
            if c != code or "Continuation of Serial Number" in m:
                continue
            iss, beg, ser = re.search(r"Issue Time:\s*([^\n]+)", m), re.search(r"Begin Time:\s*([^\n]+)", m), re.search(r"Serial Number:\s*(\d+)", m)
            if not (iss and beg):
                continue
            rows.append({"code": c, "serial": int(ser.group(1)) if ser else None, "issue": _t(iss.group(1)), "begin": _t(beg.group(1)), "file": f.name})
    d = pd.DataFrame(rows, columns=["code", "serial", "issue", "begin", "file"])
    return d.drop_duplicates(["serial", "issue"]).sort_values("issue").reset_index(drop=True)
