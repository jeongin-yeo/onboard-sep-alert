"""Convert one satellite's daily L1a netCDF files into monthly zstd Parquet files at the native sample interval, verifying each month.

code/0_data/03_build_l1a_parquet.py -- L1a nc 를 원래 표본 간격 그대로 L1a parquet(월별, zstd)로 바꾼다. 위성 1기 단위.

L1a parquet 은 평균·채움·마스킹 없이 nc 의 값과 자료형을 그대로 옮긴다(mep_IFC_on 의 -1 도 그대로). 행 순서는
L1a nc 파일 날짜 순, 파일 안 기록 순서. 변수는 --vars(기본 poes_io.DEFAULT_L1A_VARS).
월마다 쓴 직후 L1a parquet 을 다시 읽어 L1a nc 배열과 자료형·값·순서가 같은지 검증하고, L1a nc 의 minor_frame 으로
IFC 플래그 위치(minor_frame 240)를 점검해 manifest 에 남긴다.

출력: data/l1a_parquet/<sat>/<sat>_<YYYYMM>.parquet, data/l1a_parquet/<sat>/_l1a_parquet_manifest.json
(실행 이력, 월별 행 수·크기·sha256, 원본 L1a nc 와 sha256, 읽기 실패, 경고, 변수 속성, 검증 결과)

사용법(sem2/ 에서):
  python code/0_data/03_build_l1a_parquet.py --sat metop03
  python code/0_data/03_build_l1a_parquet.py --sat metop03 --start 20190101 --end 20190131 --vars time,mep_omni_cps_p6,mep_IFC_on
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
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
import time
from datetime import datetime, timezone
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import poes_io

COMPRESSION = "zstd"


def _attr_to_py(v):
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return [_attr_to_py(x) for x in v.tolist()]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_nc(fp: Path, variables: list[str]) -> tuple[dict, dict, dict, np.ndarray | None]:
    """nc 1개 -> ({변수: 원래 값 배열}, {변수: 속성}, 전역 속성, minor_frame 배열(점검용)).
    자동 마스킹을 끈다(time 의 valid_range 가 [0, 0] 이라 켜 두면 시각이 전부 가려진다)."""
    ds = nc.Dataset(str(fp))
    try:
        ds.set_auto_mask(False)
        missing = [v for v in variables if v not in ds.variables]
        if missing:
            raise KeyError(f"변수 없음: {missing}")
        data = {v: np.asarray(ds.variables[v][:]) for v in variables}
        attrs = {v: {a: _attr_to_py(ds.variables[v].getncattr(a)) for a in ds.variables[v].ncattrs()}
                 for v in variables}
        gattrs = {a: _attr_to_py(ds.getncattr(a)) for a in ds.ncattrs()}
        minor = np.asarray(ds.variables["minor_frame"][:]) if "minor_frame" in ds.variables else None
    finally:
        ds.close()
    lengths = {len(a) for a in data.values()}
    if len(lengths) != 1:
        raise ValueError(f"변수 길이가 다름: { {v: len(a) for v, a in data.items()} }")
    return data, attrs, gattrs, minor


def frame_check(ifc: np.ndarray, minor: np.ndarray | None) -> dict:
    """IFC 플래그가 32초 frame(minor_frame 0,20,...,300 의 16개 표본)의 minor_frame 240 표본에만
    기록되는지 센다. 판정 코어가 플래그를 frame 전체로 넓힐 때 이 구조를 쓴다."""
    if minor is None:
        return {"minor_frame": "없음"}
    valid = ifc >= 0
    return {"n_flag_samples": int(valid.sum()),
            "n_flag_not_at_minor240": int((valid & (minor != 240)).sum()),
            "n_minor240_without_flag": int((~valid & (minor == 240)).sum())}


def verify(path: Path, nc_arrays: list[dict], variables: list[str]) -> dict:
    """쓴 L1a parquet 을 다시 읽어 L1a nc 배열(파일 순서대로 이어 붙인 것)과 자료형·값·순서를 비교한다."""
    t = pq.read_table(path)
    out = {"n_rows_parquet": t.num_rows, "n_rows_nc": int(sum(len(d[variables[0]]) for d in nc_arrays)),
           "columns_match": t.column_names == variables, "mismatch": []}
    for v in variables:
        a = np.concatenate([d[v] for d in nc_arrays])
        b = t.column(v).to_numpy()
        if a.dtype != b.dtype:
            out["mismatch"].append(f"{v}: dtype {a.dtype} != {b.dtype}")
        elif not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            out["mismatch"].append(f"{v}: 값 다름")
    if all(v in variables for v in ("time", "year", "day", "msec")) and t.num_rows:
        # time(1970 이후 ms)과 year/day/msec 로 만든 시각의 차이. long_name 이 'seconds since 1970' 으로
        # 적힌 파일도 있어 값의 단위를 행마다 확인한다.
        y = t.column("year").to_numpy().astype("int64")
        doy = t.column("day").to_numpy().astype("int64")
        ms = t.column("msec").to_numpy().astype("int64")
        y0 = (np.array([f"{v}-01-01" for v in y], dtype="datetime64[D]").astype("int64")) * 86_400_000
        ydm = y0 + (doy - 1) * 86_400_000 + ms
        out["max_abs_time_minus_ydm_ms"] = int(np.abs(t.column("time").to_numpy().astype("int64") - ydm).max())
    out["ok"] = (out["n_rows_parquet"] == out["n_rows_nc"] and out["columns_match"] and not out["mismatch"])
    return out


def find_files(sat: str, start: str, end: str) -> list[tuple[str, Path]]:
    code = poes_io.SAT_CODE_MAP[sat]
    pat = re.compile(rf"poes_{code}_(\d{{8}})_raw\.nc$")
    out = []
    for fp in sorted(poes_io.l1a_nc_dir(sat).glob(f"*/poes_{code}_*_raw.nc")):
        m = pat.search(fp.name)
        if m and start <= m.group(1) <= end:
            out.append((m.group(1), fp))
    return out


def nc_hashes(sat: str) -> dict:
    """download manifest 의 날짜별 L1a nc sha256 (다시 계산하지 않는다)."""
    mp = poes_io.l1a_nc_dir(sat) / "_download_manifest.json"
    if not mp.exists():
        return {}
    m = json.loads(mp.read_text(encoding="utf-8"))
    return {f["date"]: f.get("sha256") for f in m.get("files", [])}


def convert_month(sat: str, ym: str, files: list[tuple[str, Path]], variables: list[str],
                  hashes: dict) -> dict:
    t0 = time.perf_counter()
    parts, sources, failed, warnings, nc_arrays, frames = [], [], [], [], [], []
    var_attrs, gattr_sig = None, set()
    for date, fp in files:
        try:
            data, attrs, gattrs, minor = read_nc(fp, variables)
        except Exception as e:
            failed.append({"date": date, "file": f"{fp.parent.name}/{fp.name}", "error": str(e)})
            continue
        if var_attrs is None:
            var_attrs = attrs
        elif attrs != var_attrs:
            diff = sorted(f"{v}.{k}" for v in attrs for k in set(attrs[v]) | set(var_attrs.get(v, {}))
                          if attrs[v].get(k) != var_attrs.get(v, {}).get(k))
            warnings.append({"date": date, "file": fp.name, "attrs_differ_from_first_file_of_month": diff})
        gattr_sig.add(hashlib.md5(json.dumps(gattrs, sort_keys=True, default=str).encode()).hexdigest()[:12])
        parts.append(pa.table({v: data[v] for v in variables}))
        nc_arrays.append(data)
        if "mep_IFC_on" in data:
            frames.append(frame_check(data["mep_IFC_on"], minor))
        n = len(data[variables[0]])
        mono = bool(np.all(np.diff(data["time"].astype("int64")) > 0)) if "time" in data and n > 1 else None
        sources.append({"date": date, "file": f"{fp.parent.name}/{fp.name}", "l1a_nc_sha256": hashes.get(date),
                        "n_records": n, "time_strictly_increasing": mono})
    out = poes_io.l1a_parquet_path(sat, ym)
    rec = {"month": ym, "file": out.name, "sources": sources, "failed": failed, "warnings": warnings,
           "n_global_attr_variants": len(gattr_sig), "var_attrs": var_attrs}
    if not parts:
        rec["n_rows"] = 0
        return rec
    table = pa.concat_tables(parts)
    meta = {"sat": sat, "month": ym, "variables": variables, "product": poes_io.PRODUCT}
    table = table.replace_schema_metadata({"poes_l1a_parquet": json.dumps(meta)})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.part")
    pq.write_table(table, tmp, compression=COMPRESSION)
    tmp.replace(out)
    rec.update({"n_rows": table.num_rows, "size": out.stat().st_size, "sha256": sha256_file(out),
                "convert_sec": round(time.perf_counter() - t0, 2)})
    rec["verify"] = verify(out, nc_arrays, variables)
    if frames and all("n_flag_samples" in f for f in frames):
        rec["ifc_frame_check"] = {k: sum(f[k] for f in frames) for k in frames[0]}
    return rec


def main():
    ap = argparse.ArgumentParser(description="L1a nc nc -> L1a parquet 원래 해상도 월별 Parquet (위성 1기)")
    ap.add_argument("--sat", required=True, choices=list(poes_io.SAT_CODE_MAP))
    ap.add_argument("--start", default=None, help="YYYYMMDD. 기본: poes_io.SAT_PERIODS")
    ap.add_argument("--end", default=None, help="YYYYMMDD. 기본: poes_io.SAT_PERIODS (metop03 은 오늘 UTC)")
    ap.add_argument("--vars", default=",".join(poes_io.DEFAULT_L1A_VARS),
                    help="콤마로 구분한 nc 변수 이름. 기본: 시간, MEPED 22채널, mep_IFC_on")
    args = ap.parse_args()

    variables = [v.strip() for v in args.vars.split(",") if v.strip()]
    if "time" not in variables:
        sys.exit("[ERROR] --vars 에 time 이 있어야 한다 (L1a parquet 읽기의 인덱스)")
    start, end = poes_io.resolve_period(args.sat, args.start, args.end)
    files = find_files(args.sat, start, end)
    if not files:
        sys.exit(f"[ERROR] {poes_io.l1a_nc_dir(args.sat)} 에 {start}~{end} 파일 없음")
    by_month: dict[str, list] = {}
    for date, fp in files:
        by_month.setdefault(date[:6], []).append((date, fp))
    print(f"위성 {args.sat}  {start}~{end}  L1a nc {len(files)}개, {len(by_month)}개월, 변수 {len(variables)}개",
          flush=True)

    started = datetime.now(timezone.utc)
    hashes = nc_hashes(args.sat)
    months = {}
    for ym, fl in by_month.items():
        rec = convert_month(args.sat, ym, fl, variables, hashes)
        months[ym] = rec
        print(f"  {ym}: {rec.get('n_rows', 0):,} rows, {rec.get('size', 0) / 2**20:.1f} MB, "
              f"{rec.get('convert_sec', 0)} s, 실패 {len(rec['failed'])}, 경고 {len(rec['warnings'])}, "
              f"검증 {'OK' if rec.get('verify', {}).get('ok') else rec.get('verify')}", flush=True)

    mpath = poes_io.l1a_parquet_dir(args.sat) / "_l1a_parquet_manifest.json"
    old = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    run = {"command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
           "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
           "requested_start": start, "requested_end": end, "variables": variables,
           "compression": COMPRESSION, "git": poes_io.git_info(), "months": sorted(months)}
    manifest = {"sat": args.sat, "product": poes_io.PRODUCT, "script": "code/0_data/03_build_l1a_parquet.py",
                "layer": "L1a parquet (원래 표본 간격, 값·자료형 무변경)",
                "runs": [*old.get("runs", []), run],
                "partitions": {**old.get("partitions", {}), **months}}
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"manifest: {mpath}")


if __name__ == "__main__":
    main()
