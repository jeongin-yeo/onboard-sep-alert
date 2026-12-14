"""Paths, L1a readers, parameter-table loaders and the binned (aggregation) cache for the POES/MetOp SEM-2 data.
poes_io.py -- POES/MetOp SEM-2 자료의 경로, L1a 읽기, 파라미터 표 읽기, 집계 캐시.

  L1a        data/l1a_nc/<sat>/<YYYY>/poes_<code>_<YYYYMMDD>_raw.nc   NCEI 에서 받은 nc 그대로
  L1a        data/l1a_parquet/<sat>/<sat>_<YYYYMM>.parquet           nc 와 값·간격이 같은 형식 변환본
  집계 캐시  data/cache_agg/<sat>/<sat>_<channel>_<bin>.parquet      onboard_detector.resample 출력(자료 단계 아님)
채널 이름 변환: 짧은 이름 'omni_p6' ↔ nc 변수 'mep_omni_cps_p6' (nc_var, nc_var_to_channel).
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

BASE_URL = "https://www.ncei.noaa.gov/data/poes-metop-space-environment-monitor/access/l1a/v01r00"
PRODUCT = "POES/MetOp SEM-2 L1a v01r00"

# NCEI 디렉터리 이름 -> 파일명 코드
SAT_CODE_MAP = {
    "metop01": "m01",
    "metop02": "m02",
    "metop03": "m03",
    "noaa15":  "n15",
    "noaa18":  "n18",
    "noaa19":  "n19",
}

# 받을 범위. metop03 의 끝 None = 다운로드 시점(시험 종료일 cutoff 는 따로 정함)
SAT_PERIODS = {
    "noaa15":  ("20130101", "20181231"),
    "noaa18":  ("20130101", "20181231"),
    "noaa19":  ("20130101", "20181231"),
    "metop01": ("20130101", "20181231"),
    "metop02": ("20130101", "20181231"),
    "metop03": ("20190101", None),
}

HERE = (_EW / "sem2")
REPO = HERE.parent
DATA_ROOT = HERE / "data"                            # git 제외
METOP03_TEST_END = "2026-09-30"                      # metop03 시험 종료일(포함, UTC)

# L1a parquet 변수: 코드에서 쓰는 것만
TIME_VARS = ["time", "year", "day", "msec"]
MEPED_VARS = (
    [f"mep_pro_tel{d}_cps_p{i}" for d in (0, 90) for i in range(1, 7)]
    + [f"mep_omni_cps_p{i}" for i in (6, 7, 8, 9)]
    + [f"mep_ele_tel{d}_cps_e{i}" for d in (0, 90) for i in (1, 2, 3)]
)
FLAG_VARS = ["mep_IFC_on"]                         # 기내 교정 플래그: 코어 입력(교정 표본은 평균에서 뺌)
DEFAULT_L1A_VARS = TIME_VARS + MEPED_VARS + FLAG_VARS
GEO_VARS = ["lat", "lon", "alt"]                    # SAA 판정 진단용(degrees, degrees East, km). 기본 변환에는 넣지 않음

# 채널 누적 간격 [s]. 없는 채널은 L1a 표본 간격(watchpoint table sample_interval_s). 근거: OMNI ATBD
CHANNEL_SAMPLE_INTERVAL_S = {"omni_p8": 4.0, "omni_p9": 4.0}

TABLE_DIR = (_EW / "sem2/data/params")
WATCHPOINT_TABLE = TABLE_DIR / "watchpoint_table.yaml"
ACTIONPOINT_TABLE = TABLE_DIR / "actionpoint_table.yaml"
CONTEXT_MS = 64_000        # 집계 캐시 계산 때 달 경계 앞뒤로 함께 읽는 표본 폭(IFC frame 창 25 s + 7 s 보다 넓게)


def l1a_nc_dir(sat: str) -> Path:
    return DATA_ROOT / "l1a_nc" / sat


def l1a_parquet_dir(sat: str) -> Path:
    return DATA_ROOT / "l1a_parquet" / sat


def l1a_parquet_path(sat: str, ym: str) -> Path:
    return l1a_parquet_dir(sat) / f"{sat}_{ym}.parquet"


def raw_fname(sat: str, date_str: str) -> str:
    return f"poes_{SAT_CODE_MAP[sat]}_{date_str}_raw.nc"


def resolve_period(sat: str, start: Optional[str], end: Optional[str]) -> tuple[str, str]:
    """인자가 없으면 SAT_PERIODS. 끝이 None(metop03)이면 오늘(UTC)."""
    p_start, p_end = SAT_PERIODS[sat]
    s = start or p_start
    e = end or p_end or datetime.now(timezone.utc).strftime("%Y%m%d")
    return s, e


def git_info() -> dict:
    def g(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], check=True,
                              capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": g("rev-parse", "HEAD"),
                "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(g("status", "--porcelain"))}
    except Exception as e:
        return {"error": str(e)}


def nc_var(channel: str) -> str:
    """'omni_p6' -> 'mep_omni_cps_p6', 'pro_tel0_p5' -> 'mep_pro_tel0_cps_p5'."""
    parts = channel.split("_")
    if len(parts) == 2:
        return f"mep_{parts[0]}_cps_{parts[1]}"
    if len(parts) == 3:
        return f"mep_{parts[0]}_{parts[1]}_cps_{parts[2]}"
    raise ValueError(f"채널 이름 형식이 아님: {channel}")


def nc_var_to_channel(var: str) -> str:
    """nc_var 의 역: 'mep_omni_cps_p6' -> 'omni_p6', 'mep_pro_tel0_cps_p5' -> 'pro_tel0_p5'."""
    if not var.startswith("mep_") or "_cps_" not in var:
        raise ValueError(f"MEPED 변수 이름이 아님: {var}")
    return var[4:].replace("_cps_", "_")


def _months(start: str, end: str) -> list[str]:
    s = pd.Timestamp(start[:6] + "01")
    e = pd.Timestamp(end[:6] + "01")
    return [d.strftime("%Y%m") for d in pd.date_range(s, e, freq="MS")]


def load_l1a(sat: str, columns: Optional[Iterable[str]] = None,
            start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """L1a parquet 표본. columns 는 nc 변수 이름 또는 짧은 채널 이름. 인덱스는 `time`(UTC ms) 기준.
    start/end 는 YYYYMMDD(끝 날짜 포함)."""
    cols = None
    if columns is not None:
        cols = ["time"] + [c if c.startswith("mep_") or c in TIME_VARS else nc_var(c) for c in columns]
        cols = list(dict.fromkeys(cols))
    s, e = resolve_period(sat, start, end)
    frames = []
    for ym in _months(s, e):
        p = l1a_parquet_path(sat, ym)
        if p.exists():
            frames.append(pd.read_parquet(p, columns=cols))
    if not frames:
        return pd.DataFrame(columns=cols or [])
    df = pd.concat(frames, ignore_index=True)
    idx = pd.to_datetime(df["time"].astype("int64"), unit="ms", utc=True)
    df.index = pd.DatetimeIndex(idx, name="t")
    lo = pd.Timestamp(s, tz="UTC")
    hi = pd.Timestamp(e, tz="UTC") + pd.Timedelta(days=1)
    return df[(df.index >= lo) & (df.index < hi)]


def sha256_text(path_or_bytes) -> str:
    """줄바꿈을 LF 로 맞춘 뒤의 sha256. Windows(CRLF)와 Jetson(LF)에서 같은 파일이면 같은 값."""
    import hashlib
    raw = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def load_tables(watchpoint_path: Path = WATCHPOINT_TABLE, actionpoint_path: Path = ACTIONPOINT_TABLE) -> dict:
    """{'watchpoint', 'actionpoint', 'sha256', 'paths'}. sha256 은 manifest 의 파라미터 표 해시(sha256_text)."""
    import yaml
    out = {"sha256": {}, "paths": {}}
    for name, path in (("watchpoint", Path(watchpoint_path)), ("actionpoint", Path(actionpoint_path))):
        raw = path.read_bytes()
        out[name] = yaml.safe_load(raw.decode("utf-8"))
        out["sha256"][name] = sha256_text(raw)
        out["paths"][name] = str(path)
    return out


def aggregation_params(tables: dict | None = None) -> tuple[int, int]:
    """표에서 (집계 길이 [ms], bin 당 명목 표본 수)."""
    from onboard_detector.resample import nominal_samples
    t = tables or load_tables()
    bin_ms = int(round(t["actionpoint"]["bin_minutes"]["value"] * 60_000))
    dt_ms = int(round(t["watchpoint"]["sample_interval_s"]["value"] * 1000))
    return bin_ms, nominal_samples(bin_ms, dt_ms)


def agg_path(sat: str, channel: str, bin_ms: int) -> Path:
    minutes = bin_ms / 60_000
    tag = f"{int(minutes)}min" if minutes == int(minutes) else f"{bin_ms}ms"
    return DATA_ROOT / "cache_agg" / sat / f"{sat}_{channel}_{tag}.parquet"


def agg_file(sat: str, channel: str, tables: dict | None = None) -> Path:
    """집계 캐시 파일 경로. 없거나 서명(코어·입력)이 다르면 load_agg 가 L1a parquet 에서 만든 뒤 돌려준다
    (캐시 파일을 바로 읽는 sweep_full·operating_diag·kofn_rule·eval_channel 이 캐시 없는 새 복제본에서도 돌게)."""
    load_agg(sat, channel, tables)
    return agg_path(sat, channel, aggregation_params(tables)[0])


def core_sha256() -> dict:
    """판정 코어 소스 파일별 sha256(LF 기준). manifest 에 남겨 Windows 와 Jetson 의 코어가 같은지 본다."""
    import onboard_detector
    root = Path(onboard_detector.__file__).parent
    return {p.name: sha256_text(p) for p in sorted(root.glob("*.py"))}


def quantum_spec(channel: str) -> float:
    """양자화 간격 [#/s] = 1계수 ÷ 누적 시간. omni p6·p7 2초, p8·p9 4초(OMNI ATBD),
    망원경 1초(추정, Telescope ATBD 에 누적 시간 없음). floor 는 이 값으로 계산하고 자료 추정값은 확인에만 쓴다."""
    if channel.startswith("omni_"):
        return 1.0 / CHANNEL_SAMPLE_INTERVAL_S.get(channel, 2.0)
    return 1.0


def lowest_values(sat: str, channels: list, n: int = 4, periods=None) -> dict:
    """L1a parquet 원래 표본에서 채널별 0 보다 큰 가장 작은 값 n 개 [#/s]. 첫 값이 양자화 간격 추정값.
    periods = [(start_ms, end_ms)] 를 주면 그 구간 표본만 본다(개발 구간 확인용)."""
    import numpy as np
    import pyarrow.parquet as pq
    vars_ = {ch: nc_var(ch) for ch in channels}
    low = {ch: set() for ch in channels}
    for f in sorted(l1a_parquet_dir(sat).glob(f"{sat}_*.parquet")):
        tb = pq.read_table(f, columns=["time", *vars_.values()])
        keep = None
        if periods is not None:
            t = tb.column("time").to_numpy().astype(np.int64)
            keep = np.zeros(len(t), bool)
            for a, b in periods:
                keep |= (t >= a) & (t < b)
            if not keep.any():
                continue
        for ch, v in vars_.items():
            x = tb.column(v).to_numpy()
            x = x[keep] if keep is not None else x
            x = x[np.isfinite(x) & (x > 0) & (x < 10)]          # 10 #/s 미만만 보면 충분(양자화 간격 0.25~1)
            low[ch].update(np.unique(x)[:n].tolist())
    return {ch: sorted(s)[:n] for ch, s in low.items()}


SAA_BMAG_NT = 25000.0       # SAA = IGRF |B| < 이 값 [nT]. 기록·진단용, 판정에는 쓰지 않음


def saa_at(sat: str, times_ms) -> pd.DataFrame:
    """각 시각에 가장 가까운 L1a 표본의 lat·lon·alt 와 IGRF |B| [nT], in_saa. IGRF epoch 은 그 달 15일.
    L1a parquet 에 GEO_VARS 가 있어야 한다(code/0_data/03_build_l1a_parquet.py --vars)."""
    import datetime as dt
    import numpy as np
    import ppigrf
    import pyarrow.parquet as pq
    times_ms = np.asarray(times_ms, dtype=np.int64)
    cols = ["lat", "lon", "alt", "Bmag_nT", "in_saa"]
    if len(times_ms) == 0:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(np.nan, index=range(len(times_ms)), columns=cols[:4])
    ym = pd.to_datetime(times_ms, unit="ms").to_period("M")
    for p in ym.unique():                                   # 달마다 읽어 메모리를 줄인다(그 달 파일 안에서 최근접)
        f = l1a_parquet_path(sat, p.strftime("%Y%m"))
        if not f.exists():
            continue
        sel = np.flatnonzero(np.asarray(ym == p))
        g = pq.read_table(f, columns=["time", *GEO_VARS]).to_pandas().sort_values("time")
        tt = g["time"].to_numpy(dtype=np.int64)
        tq = times_ms[sel]
        j = np.clip(np.searchsorted(tt, tq), 1, len(tt) - 1)
        j = np.where(np.abs(tt[j - 1] - tq) <= np.abs(tt[j] - tq), j - 1, j)
        geo = g.iloc[j][GEO_VARS].to_numpy(dtype=float)
        be, bn, bu = ppigrf.igrf(geo[:, 1], geo[:, 0], geo[:, 2], dt.datetime(p.year, p.month, 15))
        out.loc[sel, GEO_VARS] = geo
        out.loc[sel, "Bmag_nT"] = np.sqrt(np.asarray(be) ** 2 + np.asarray(bn) ** 2 + np.asarray(bu) ** 2).reshape(-1)
    out["in_saa"] = out["Bmag_nT"] < SAA_BMAG_NT
    return out[cols]


def sample_ratio(channel: str, tables: dict | None = None) -> int:
    """채널 누적 간격 ÷ L1a 표본 간격. watchpoint table 채널 항목의 sample_interval_s 가 있으면 그 값을 쓴다."""
    t = tables or load_tables()
    dt = float(t["watchpoint"]["sample_interval_s"]["value"])
    entry = t["watchpoint"].get("watchpoints", {}).get(channel, {})
    dt_ch = float(entry["sample_interval_s"]["value"]) if "sample_interval_s" in entry         else CHANNEL_SAMPLE_INTERVAL_S.get(channel, dt)
    r = dt_ch / dt
    if r < 1 or not r.is_integer():
        raise ValueError(f"{channel}: 누적 간격 {dt_ch} s 가 L1a 표본 간격 {dt} s 의 정수배가 아님")
    return int(r)


def zero_frame_channel(tables: dict | None = None) -> str | None:
    """계수 0 frame 기준 채널(watchpoint table zero_frame_channel)."""
    t = tables or load_tables()
    e = t["watchpoint"].get("zero_frame_channel")
    return e["value"] if e else None


def _core_signature(bin_ms: int, nominal: int, ratio: int = 1, zero_ch: str | None = None) -> dict:
    from onboard_detector import resample as rs
    return {"resample_py_sha256": sha256_text(rs.__file__), "zero_frame_channel": zero_ch,
            "grid": "continuous_months",
            "params": {"bin_ms": int(bin_ms), "nominal": int(nominal), "ratio": int(ratio),
                       "MIN_VALID_FRACTION": list(rs.MIN_VALID_FRACTION),
                       "IFC_BEFORE_MS": rs.IFC_BEFORE_MS, "IFC_AFTER_MS": rs.IFC_AFTER_MS,
                       "VALID_RANGE": list(rs.VALID_RANGE), "INCLUDE_IFC_UNKNOWN": rs.INCLUDE_IFC_UNKNOWN}}


def input_signature(sat: str) -> str:
    """L1a parquet 입력의 서명: 월별 parquet sha256(_l1a_parquet_manifest.json)을 합친 sha256. 입력이 바뀌면 캐시를 다시 만든다."""
    import hashlib
    import json
    m = json.loads((l1a_parquet_dir(sat) / "_l1a_parquet_manifest.json").read_text(encoding="utf-8"))
    parts = {ym: rec["sha256"] for ym, rec in sorted(m["partitions"].items())}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def load_agg(sat: str, channel: str, tables: dict | None = None, refresh: bool = False) -> pd.DataFrame:
    """bin 값 [#/s]. 인덱스 t_end(UTC), 열 mean·n_used·n_total·n_ifc·n_invalid·n_unflagged. 집계 길이와 유효 기준은
    파라미터 표에서 읽는다. L1a parquet 첫 달 ~ 마지막 달의 연속 격자(파일 없는 달도 결측 bin). 달마다 앞뒤
    CONTEXT_MS 의 이웃 표본을 넣어 IFC frame 이 달 경계를 넘어도 한 번에 계산한 결과와 같다.
    계수 0 frame(기준 채널 bin 의 유효 표본이 모두 0, resample.zero_frame)인 bin 은 mean = NaN 으로 두고 zero_frame 열에 표시한다
    (모든 채널). 기준 채널이 아닌 채널은 기준 채널 캐시의 zero_frame 열을 쓴다."""
    import json
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from onboard_detector import resample as rs

    bin_ms, nominal = aggregation_params(tables)
    if 86_400_000 % bin_ms:
        raise ValueError(f"집계 길이 {bin_ms} ms 가 하루를 나누지 않음")
    out = agg_path(sat, channel, bin_ms)
    ratio = sample_ratio(channel, tables)
    zch = zero_frame_channel(tables)
    sig, inp = _core_signature(bin_ms, nominal, ratio, zch), input_signature(sat)
    if out.exists() and not refresh:
        raw = (pq.read_schema(out).metadata or {}).get(b"poes_agg")
        if raw is not None and json.loads(raw).get("core") == sig and json.loads(raw).get("input") == inp:
            df = pd.read_parquet(out)
            df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t_end_ms"), unit="ms", utc=True), name="t_end")
            return df

    var = nc_var(channel)
    have = sorted(p.stem.split("_")[-1] for p in l1a_parquet_dir(sat).glob(f"{sat}_*.parquet"))
    if not have:
        raise FileNotFoundError(f"L1a parquet 없음: {l1a_parquet_dir(sat)}")
    months = _months(have[0] + "01", have[-1] + "01")

    def read(ym):
        p = l1a_parquet_path(sat, ym)
        if not p.exists():
            return None
        t = pq.read_table(p, columns=["time", var, "mep_IFC_on"])
        return (t.column("time").to_numpy().astype(np.int64), t.column(var).to_numpy(),
                t.column("mep_IFC_on").to_numpy())

    parts = []
    prev = None
    cur = read(months[0])
    for i, ym in enumerate(months):
        nxt = read(months[i + 1]) if i + 1 < len(months) else None
        m0 = int(pd.Timestamp(ym + "01", tz="UTC").value // 10**6)
        m1 = int((pd.Timestamp(ym + "01", tz="UTC") + pd.offsets.MonthBegin(1)).value // 10**6)
        segs = []
        if prev is not None:
            k = prev[0] >= m0 - CONTEXT_MS
            segs.append(tuple(a[k] for a in prev))
        if cur is not None:
            segs.append(cur)
        if nxt is not None:
            k = nxt[0] < m1 + CONTEXT_MS
            segs.append(tuple(a[k] for a in nxt))
        if segs:
            t, v, f = (np.concatenate([s[j] for s in segs]) for j in range(3))
        else:
            t, v, f = np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int8)
        parts.append(rs.resample_batch(t, v, f, bin_ms, nominal, t_first_end_ms=m0 + bin_ms, t_last_end_ms=m1,
                                       ratio=ratio))
        prev, cur = cur, nxt

    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if zch is None:
        zf = np.zeros(len(cols["mean"]), dtype=bool)
    elif channel == zch:
        zf = rs.zero_frame(cols["mean"])
    else:
        ref = load_agg(sat, zch, tables)
        if not np.array_equal(ref.index.asi8 // 10**6, cols["t_end_ms"]):
            raise ValueError(f"{sat} {channel}: 기준 채널 {zch} 캐시와 격자가 다름")
        zf = ref["zero_frame"].to_numpy(dtype=bool)
    cols["mean"] = np.where(zf, np.nan, cols["mean"])
    cols["zero_frame"] = zf
    meta = {"sat": sat, "channel": channel, "unit_mean": "#/s", "months": [months[0], months[-1]],
            "core": sig, "input": inp, "git": git_info(), "created_utc": datetime.now(timezone.utc).isoformat()}
    table = pa.table(cols).replace_schema_metadata({"poes_agg": json.dumps(meta)})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")                 # 병렬 실행이 같은 캐시를 동시에 쓰지 않게
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out)
    df = pd.DataFrame(cols)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t_end_ms"), unit="ms", utc=True), name="t_end")
    return df
