"""Copy the time and PET columns of the SAMPEX 6-second RSSet text files into one parquet per file, with a manifest.

SAMPEX 6초 계수 원본(RSSet Text)에서 시각과 PET 열만 parquet 로 옮긴다(다른 검출기 적용 시험).

입력: data/sampex/raw/RSSet_6sec_*.txt (code/0_data/04_download_sampex.py, 원본은 그대로 둔다)
출력: data/sampex/pet_parquet/<원본 이름>.parquet, data/sampex/pet_parquet/_pet_parquet_manifest.json
열(원본 그대로, 값을 바꾸지 않음): begin_ms(6초 누적 시작 시각, 1970 이후 UTC ms), subcom,
  PHI(양성자 28–60 MeV), EHI(전자 ~4–15 MeV), PLO(양성자 19–28 MeV), ELO(전자 2–6 MeV), EWG(전자 4–30 MeV, 넓은 시야),
  Live(라이브타임, 732/6 s = 99.7 %), PEN(양성자 >85 MeV·전자 >30 MeV), RNG(양성자 >60 MeV·전자 >15 MeV), Mux1_pl, Mux2_pl.
  단위는 counts/6 s, 결측은 원본의 -9999 그대로. 열 정의는 파일 머리말(Column 43–52)과 대조해 다르면 멈춘다.
원본 시각은 6초 누적의 시작이다(파일 머리말). 묶음 사이에 같은 시각이 있으면 그대로 두고 적용 단계에서 정리한다.
다시 실행하면 원본 sha256 이 manifest 와 같은 파일은 건너뛴다.

Usage (from other_detectors/): python code/0_data/05_build_sampex_parquet.py
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sampex_paths import DATA
import poes_io  # noqa: E402

RAW = DATA / "raw"
OUT = DATA / "pet_parquet"
PET = ["PHI", "EHI", "PLO", "ELO", "EWG", "Live", "PEN_pl", "RNG", "Mux1_pl", "Mux2_pl"]   # 원본 Column 43–52
RENAME = {"PEN_pl": "PEN"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def header(path):
    """머리말 줄 수와 Column 번호 -> 이름."""
    cols = {}
    with open(path, encoding="ascii", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("BEGIN DATA"):
                return i + 1, cols
            if line.startswith("Column"):
                num, rest = line[len("Column"):].split(":", 1)
                cols[int(num)] = rest.strip().split(" ")[0]
    raise ValueError(f"{path.name}: BEGIN DATA 줄이 없음")


def convert(path):
    skip, cols = header(path)
    got = [cols.get(43 + i) for i in range(len(PET))]
    if got != PET or cols.get(1) != "Year" or cols.get(4) != "Subcom":
        raise ValueError(f"{path.name}: 열 정의가 다르다 {got}")
    use = [0, 1, 2, 3] + list(range(42, 52))
    d = pd.read_csv(path, sep=r"\s+", header=None, skiprows=skip, usecols=use, dtype=np.int64, engine="c")
    d.columns = ["year", "doy", "sec", "subcom"] + [RENAME.get(c, c) for c in PET]
    t0 = pd.to_datetime(d.year.astype(str), format="%Y").astype("int64") // 10**6
    begin = t0.to_numpy() + (d.doy.to_numpy() - 1) * 86_400_000 + d.sec.to_numpy() * 1000
    out = pd.DataFrame({"begin_ms": begin.astype(np.int64), "subcom": d.subcom.astype(np.int16)})
    for c in d.columns[4:]:
        out[c] = d[c].astype(np.int32)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mpath = OUT / "_pet_parquet_manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {"files": {}}
    raws = sorted(RAW.glob("RSSet_6sec_*.txt"))
    if not raws:
        sys.exit(f"원본 없음: {RAW}")
    for i, p in enumerate(raws, 1):
        h = sha256_file(p)
        q = OUT / (p.stem + ".parquet")
        rec = man["files"].get(p.name)
        if rec and rec.get("raw_sha256") == h and q.exists():
            continue
        d = convert(p)
        d.to_parquet(q, index=False)
        man["files"][p.name] = {"raw_sha256": h, "raw_size": p.stat().st_size, "parquet": q.name,
                                "parquet_sha256": sha256_file(q), "rows": int(len(d)),
                                "first_begin_utc": pd.Timestamp(int(d.begin_ms.iloc[0]), unit="ms").isoformat(),
                                "last_begin_utc": pd.Timestamp(int(d.begin_ms.iloc[-1]), unit="ms").isoformat(),
                                "pet_missing_frac": float((d.PLO < 0).mean())}
        print(f"[{i:3d}/{len(raws)}] {p.name}: {len(d)} 행, PET 결측 {man['files'][p.name]['pet_missing_frac']:.3f}", flush=True)
    man.update({"source_dir": "data/sampex_rsset/raw", "columns": ["begin_ms", "subcom"] + [RENAME.get(c, c) for c in PET],
                "units": "counts/6 s (Live: counts/6 s, 732 = 99.7 %), -9999 = 결측", "time": "begin_ms = 6초 누적 시작(원본 머리말)",
                "built_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(),
                "command": {"argv": [sys.executable, *sys.argv]}})
    mpath.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
