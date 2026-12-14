"""Download and parse the NOAA SWPC solar proton event page into the SEP catalogue CSV and its manifest.

code/0_data/04_build_catalogue.py 의 본체 -- NOAA SEP catalogue 를 새로 만든다.

출처: NOAA SWPC "Solar Proton Events Affecting the Earth Environment"(SOURCE_URL).
기간: 2013-01-01 ~ metop03 L1a nc 마지막 자료일(--end 로 바꿀 수 있음).
출력:
  data/catalogue/sep_page_<YYYYMMDD>.html     받은 HTML 그대로
  data/catalogue/noaa_sep_catalogue.csv       기간 안 이벤트(시각 UTC ISO). 페이지에 종료 시각 열은 없다
  data/catalogue/_catalogue_manifest.json     URL, 받은 시각, HTTP 헤더, HTML·CSV sha256, 명령, git,
                                              따로 만든 spe_events.parquet(ORIGINAL)가 있으면 그것과의 교차 확인(읽기만)

사용법(sem2/ 에서):
  python code/0_data/04_build_catalogue.py
  python code/0_data/04_build_catalogue.py --from-file data/catalogue/sep_page_20261001.html
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

import poes_io

SOURCE_URL = ("https://www.ngdc.noaa.gov/stp/space-weather/interplanetary-data/"
              "solar-proton-events/SEP%20page%20code.html")
PERIOD_START = "20130101"                         # catalogue 기간의 시작
FETCH_TIMEOUT_SEC = 30                             # 페이지 받기 제한 시간(초)
OUT_DIR = (_EW / "sem2/data/catalogue")
RAW_DIR = poes_io.DATA_ROOT / "catalogue"
ORIGINAL = poes_io.REPO / "C_PD" / "NOAA_GOES" / "noaa_goes_spe_cache_parquet" / "spe_events.parquet"
COLUMNS = ["begin_time", "max_time", "max_pfu", "region", "location", "flare_class",
           "flare_importance", "flare_time", "type2", "type4", "cme_speed_kms"]
_NA = {"n/a", "na", "", "-", "–", "—", "none", "nan"}


def _is_na(s: str) -> bool:
    return s.strip().lower() in _NA


def _bool(s: str) -> Optional[bool]:
    v = s.strip().lower()
    return True if v == "yes" else False if v == "no" else None


def _dt(year: str, body: str) -> Optional[datetime]:
    """'04/30 2120' 또는 '07/07/1010' -> UTC datetime."""
    parts = re.split(r"[/\s]+", body.strip())
    try:
        if len(parts) == 3:
            month, day, hhmm = parts
        elif len(parts) == 2:
            md, hhmm = parts
            month, day = (md[:2], md[2:]) if "/" not in md else md.split("/")
        else:
            return None
        return datetime(int(year), int(month), int(day), int(hhmm[:2]), int(hhmm[2:]), tzinfo=timezone.utc)
    except Exception:
        return None


def _flare(year: str, field: str) -> Tuple[str, str, Optional[datetime]]:
    s = re.sub(r"<[^>]+>", "", field).strip()
    if _is_na(s) or re.match(r"^N/A", s, re.IGNORECASE):
        return "", "", None
    m = re.match(r"([A-Z]\d*(?:\.\d+)?)(?:/([^\s]+))?(?:\s+(\S+)\s+(\d{4}))?", s)
    if not m:
        return "", "", None
    dt = _dt(year, f"{m.group(3)} {m.group(4)}") if m.group(3) and m.group(4) else None
    return m.group(1) or "", m.group(2) or "", dt


def _speed(field: str) -> Optional[float]:
    m = re.search(r"([\d,]+)\s*km/s", re.sub(r"<[^>]+>", "", field), re.IGNORECASE)
    return float(m.group(1).replace(",", "")) if m else None


def _pfu(s: str) -> Optional[float]:
    try:
        return float(s.strip().replace(",", ""))
    except ValueError:
        return None


FLARE_YEAR_GAP_DAYS = 180     # 원인 플레어는 SEP begin 보다 며칠 앞이므로 반년 넘게 뒤면 해가 하나 앞(페이지 행에는 begin 의 해만 있음)
year_fixes: list = []         # parse_html 이 채움(manifest 의 flare_year_fixes)


def parse_html(html: str) -> tuple[pd.DataFrame, int]:
    """HTML -> (이벤트 표, 해석 못 한 행 수). 열 위치:
    0=Begin, 1=Max, 2=pfu, 3=Region, 4=Location, 5=Flare, 6=TypeII, 7=TypeIV, 8=Speed."""
    tables = pd.read_html(StringIO(html), header=0)
    raw = next((t for t in tables if t.shape[1] >= 9), None)
    if raw is None:
        raise ValueError("SEP 표를 찾지 못함 (열 9개 이상인 표 없음)")
    recs, skipped = [], 0
    year_fixes.clear()
    for _, row in raw.iterrows():
        v = [str(x).strip() for x in row.values]
        ym = re.match(r"(\d{4})\s+(.+)", v[0])
        if not ym:
            skipped += 1
            continue
        year = ym.group(1)
        begin = _dt(year, ym.group(2))
        if begin is None:
            skipped += 1
            continue
        mm = re.match(r"(\d{4})\s+(.+)", v[1])
        fc, fi, fdt = _flare(year, v[5])
        if fdt is not None and fdt - begin > pd.Timedelta(days=FLARE_YEAR_GAP_DAYS):     # 플레어가 앞 해 12월(행에는 begin 의 해만 있음)
            year_fixes.append({"begin_time": begin.isoformat(), "flare_time_parsed": fdt.isoformat(),
                               "flare_time_fixed": fdt.replace(year=fdt.year - 1).isoformat(), "raw": v[5]})
            fdt = fdt.replace(year=fdt.year - 1)
        recs.append({"begin_time": begin,
                     "max_time": _dt(mm.group(1), mm.group(2)) if mm else _dt(year, v[1]),
                     "max_pfu": _pfu(v[2]),
                     "region": "" if _is_na(v[3]) else v[3],
                     "location": "" if _is_na(v[4]) else v[4],
                     "flare_class": fc, "flare_importance": fi, "flare_time": fdt,
                     "type2": _bool(v[6]), "type4": _bool(v[7]), "cme_speed_kms": _speed(v[8])})
    df = pd.DataFrame(recs, columns=COLUMNS).sort_values("begin_time").reset_index(drop=True)
    return df, skipped


def metop03_last_date() -> str:
    m = json.loads((poes_io.l1a_nc_dir("metop03") / "_download_manifest.json").read_text(encoding="utf-8"))
    return m["last_file_date"]


def crosscheck(new: pd.DataFrame) -> dict:
    """따로 만든 spe_events.parquet(ORIGINAL, 없으면 건너뜀)와 겹치는 기간에서 begin_time 집합을 비교(읽기만)."""
    if not ORIGINAL.exists():
        return {"original": "없음"}
    old = pd.read_parquet(ORIGINAL).reset_index()
    lo = max(new["begin_time"].min(), old["begin_time"].min())
    hi = min(new["begin_time"].max(), old["begin_time"].max())
    a = set(new.loc[new["begin_time"].between(lo, hi), "begin_time"])
    b = set(old.loc[old["begin_time"].between(lo, hi), "begin_time"])
    return {"original_file": str(ORIGINAL.relative_to(poes_io.REPO)),
            "original_n_events": int(len(old)),
            "original_begin_range": [old["begin_time"].min().isoformat(), old["begin_time"].max().isoformat()],
            "overlap": [lo.isoformat(), hi.isoformat()],
            "n_new_in_overlap": len(a), "n_original_in_overlap": len(b),
            "only_in_new": sorted(t.isoformat() for t in a - b),
            "only_in_original": sorted(t.isoformat() for t in b - a)}


def main():
    ap = argparse.ArgumentParser(description="NOAA SEP catalogue 새로 만들기")
    ap.add_argument("--from-file", default=None, help="이미 받은 HTML 파일(data/catalogue/...)로 다시 해석")
    ap.add_argument("--end", default=None, help="YYYYMMDD. 기본: metop03 L1a nc 마지막 자료일")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fetched = datetime.now(timezone.utc)
    if args.from_file:
        raw_path = Path(args.from_file)
        body = raw_path.read_bytes()
        headers = {}
    else:
        req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT_SEC) as resp:
            body = resp.read()
            headers = {k: resp.headers.get(k) for k in ("Last-Modified", "Content-Length", "Content-Type")}
        raw_path = RAW_DIR / f"sep_page_{fetched:%Y%m%d}.html"
        raw_path.write_bytes(body)
    html = body.decode("windows-1252", errors="replace")      # 페이지 meta charset
    full, skipped = parse_html(html)

    end = args.end or metop03_last_date()
    lo = pd.Timestamp(PERIOD_START, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    cat = full[(full["begin_time"] >= lo) & (full["begin_time"] < hi)].reset_index(drop=True)
    cat.insert(0, "catalogue_id", range(1, len(cat) + 1))
    out = cat.copy()
    for c in ("begin_time", "max_time", "flare_time"):
        out[c] = out[c].map(lambda t: t.isoformat() if pd.notna(t) else "")
    csv_path = OUT_DIR / "noaa_sep_catalogue.csv"
    out.to_csv(csv_path, index=False, encoding="utf-8", lineterminator="\n")

    manifest = {
        "source_url": SOURCE_URL,
        "source_title": "NOAA SWPC, Solar Proton Events Affecting the Earth Environment, 1976 - Present",
        "fetched_utc": fetched.isoformat() if not args.from_file else None,
        "http_headers": headers,
        "raw_file": str(raw_path.relative_to(poes_io.HERE)) if raw_path.is_relative_to(poes_io.HERE) else str(raw_path),
        "raw_sha256": hashlib.sha256(body).hexdigest(),
        "n_events_on_page": int(len(full)),
        "n_rows_skipped": skipped,
        "page_begin_range": [full["begin_time"].min().isoformat(), full["begin_time"].max().isoformat()],
        "period": [PERIOD_START, end],
        "period_end_rule": "metop03 L1a nc 마지막 자료일(_download_manifest.json last_file_date)",
        "n_events_in_period": int(len(cat)),
        "has_end_time_column": False,
        "csv": csv_path.name,
        "csv_sha256": poes_io.sha256_text(csv_path),
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "git": poes_io.git_info(),
        "crosscheck_original": crosscheck(full),
        "flare_year_fixes": {"rule": f"flare_time − begin_time > {FLARE_YEAR_GAP_DAYS} 일이면 flare 의 해를 하나 줄임(페이지의 flare 열은 월/일만 있고"
                                     " 해는 begin 행의 해를 씀). 예: C42(2024-01-03 begin, 원문 'X5/3B 12/31 2203')",
                             "fixes": year_fixes},
    }
    (OUT_DIR / "_catalogue_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                                                      encoding="utf-8", newline="\n")
    print(f"페이지 이벤트 {len(full)}개 ({manifest['page_begin_range'][0][:10]} ~ "
          f"{manifest['page_begin_range'][1][:10]}), 해석 못 한 행 {skipped}")
    print(f"기간 {PERIOD_START}~{end}: {len(cat)}개 -> {csv_path}")
    cc = manifest["crosscheck_original"]
    print(f"원본 대조: 겹치는 기간 {cc.get('overlap')}, 새 {cc.get('n_new_in_overlap')} / 원본 "
          f"{cc.get('n_original_in_overlap')}, 새것에만 {cc.get('only_in_new')}, 원본에만 {cc.get('only_in_original')}")


if __name__ == "__main__":
    main()
