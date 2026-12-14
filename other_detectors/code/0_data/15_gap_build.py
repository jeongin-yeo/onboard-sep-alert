"""Re-aggregate Metop-C omni P6 into 15-minute ticks after hiding samples with observation-gap masks (SAA, low latitude, duty cycle).
결측 처리 시험 1단계: Metop-C omni P6 를 '관측하지 않는 구간'을 흉내 낸 마스크로 가린 뒤 15분 tick 으로 다시 집계한다.

왜: 저궤도 탑재체는 SAA·저위도를 아예 빼고 관측하거나(전력·자료량·검출기 보호), 큐브위성처럼 자료가 띄엄띄엄 온다.
  CIRBE·CSSWE 는 유효 tick 이 14–18 % 라 지금 결측 규칙(bin 3/4, 하루 배경 3/4, 결측 3 tick 이면 카운터 초기화)에서 거의 못 썼다.
  Metop-C 는 손라벨(67건)이 있으므로, 같은 자료를 일부러 가려 결측 규칙별로 얼마나 잃는지 손라벨로 잴 수 있다.
마스크(표본 단위, 가린 표본은 무효 값으로 바꿔 코어 집계 resample_batch 가 버리게 함):
  none        가리지 않음(기준)
  saa         SAA 영역(saa_map_1016: 소스 5기 2013–2018 조용한 기간 지도, 배경 + 3σ 의 이어진 가장 큰 영역, 2° 칸)
  lat30·lat45·lat60   쌍극자 자기위도 |λm| < 30°·45°·60° 를 뺌(고위도만 관측). 위치는 L1a 원본 nc 의 lat·lon(32 s 간격)에서
              가장 가까운 시각 값(±64 s), 위치가 없는 표본은 가리지 않는다(세어 둠)
  duty20      큐브위성처럼 띄엄띄엄: 90분 덩어리마다 고정 난수(seed 0)로 20 % 만 남김
bin 유효 비율(코어 resample.MIN_VALID_FRACTION, 설계 3/4)을 1/8 로 낮춘 집계도 같이 만든다(가린 표본 때문에 반쯤 찬 bin 을 살릴지).
Usage (from other_detectors/):
       python code/0_data/15_gap_build.py geo      → data/gap/metop03_geo32s.parquet
       python code/0_data/15_gap_build.py agg      → data/gap/agg/metop03_omni_p6_<마스크>_bf<a>-<b>.parquet, data/gap/agg/coverage.csv
                                                     (같은 표를 code/lib/coverage_1023.csv 로도 쓴다)
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "other_detectors/code/lib")
MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
if str(ACTA) not in sys.path:
    sys.path.insert(0, str(ACTA))
import poes_io  # noqa: E402
import saa_cache as SC  # noqa: E402
from saa_map import maglat, DLAT, DLON  # noqa: E402
from onboard_detector import resample as rs  # noqa: E402

SAT, CH = "metop03", "omni_p6"
OUT = MULTI / "data" / "gap"
GEO = OUT / "metop03_geo32s.parquet"
MASKS = ["none", "saa", "lat30", "lat45", "lat60", "duty20"]
BIN_FRACS = [(3, 4), (1, 8)]
NEAR_MS = 64_000
BLOCK_MS, DUTY = 90 * 60_000, 0.2


def build_geo():
    saa = pd.read_csv(ACTA / "results" / "saa_map_1016" / "saa_map.csv")
    grid = np.zeros((int(180 / DLAT), int(360 / DLON)), bool)
    s = saa[saa.saa_3sigma]
    grid[s.ilat, s.ilon] = True
    parts = []
    for ym, g in SC.month_frames_nc(SAT):
        g = g[g.lat.between(-90, 90) & g.lon.between(-180, 360) & (g.time > 0)]
        lon = ((g.lon.to_numpy() + 180) % 360) - 180
        il = np.clip(np.floor((g.lat.to_numpy() + 90) / DLAT).astype(int), 0, grid.shape[0] - 1)
        io = np.clip(np.floor((lon + 180) / DLON).astype(int), 0, grid.shape[1] - 1)
        parts.append(pd.DataFrame({"time": g.time.to_numpy().astype(np.int64), "maglat": maglat(g.lat.to_numpy(), lon).astype(np.float32),
                                   "saa": grid[il, io]}))
        print("geo", ym, len(g), flush=True)
    d = pd.concat(parts, ignore_index=True).sort_values("time").drop_duplicates("time")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(GEO, index=False)


def mask_of(name, t, geo_t, geo_lat, geo_saa):
    """True = 가림. 위치가 없는(±64 s 안 위치 없음) 표본은 가리지 않는다."""
    if name == "none":
        return np.zeros(len(t), bool), 0
    if name == "duty20":
        return ~_block_keep(t // BLOCK_MS), 0
    j = np.clip(np.searchsorted(geo_t, t), 1, len(geo_t) - 1)
    j = np.where(np.abs(geo_t[j - 1] - t) <= np.abs(geo_t[j] - t), j - 1, j)
    ok = np.abs(geo_t[j] - t) <= NEAR_MS
    if name == "saa":
        m = geo_saa[j]
    else:
        m = np.abs(geo_lat[j]) < float(name[3:])
    return m & ok, int((~ok).sum())


def _block_keep(blk):
    """90분 덩어리 번호 → 남길지. 덩어리 번호의 곱셈 해시(Knuth)로 정해 달 경계·실행 순서와 무관하게 같다."""
    h = (blk.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
    return h.astype(np.float64) / 2**32 < DUTY


def build_agg():
    geo = pd.read_parquet(GEO)
    geo_t, geo_lat, geo_saa = geo.time.to_numpy(np.int64), geo.maglat.to_numpy(), geo.saa.to_numpy()
    bin_ms, nominal = poes_io.aggregation_params()
    ratio = poes_io.sample_ratio(CH)
    var = poes_io.nc_var(CH)
    have = sorted(p.stem.split("_")[-1] for p in poes_io.l1a_parquet_dir(SAT).glob(f"{SAT}_*.parquet"))
    months = poes_io._months(have[0] + "01", have[-1] + "01")
    import pyarrow.parquet as pq

    def read(ym):
        p = poes_io.l1a_parquet_path(SAT, ym)
        if not p.exists():
            return None
        t = pq.read_table(p, columns=["time", var, "mep_IFC_on"])
        return (t.column("time").to_numpy().astype(np.int64), t.column(var).to_numpy().astype(float),
                t.column("mep_IFC_on").to_numpy())

    (OUT / "agg").mkdir(parents=True, exist_ok=True)
    cov = []
    for name in MASKS:
        for bf in BIN_FRACS:
            t0 = time.time()
            rs.MIN_VALID_FRACTION = bf
            parts, prev, cur = [], None, read(months[0])
            n_tot = n_mask = n_nogeo = 0
            for i, ym in enumerate(months):
                nxt = read(months[i + 1]) if i + 1 < len(months) else None
                m0 = int(pd.Timestamp(ym + "01", tz="UTC").value // 10**6)
                m1 = int((pd.Timestamp(ym + "01", tz="UTC") + pd.offsets.MonthBegin(1)).value // 10**6)
                segs = []
                if prev is not None:
                    k = prev[0] >= m0 - poes_io.CONTEXT_MS
                    segs.append(tuple(a[k] for a in prev))
                if cur is not None:
                    segs.append(cur)
                if nxt is not None:
                    k = nxt[0] < m1 + poes_io.CONTEXT_MS
                    segs.append(tuple(a[k] for a in nxt))
                if segs:
                    t, v, f = (np.concatenate([s[j] for s in segs]) for j in range(3))
                    hide, nog = mask_of(name, t, geo_t, geo_lat, geo_saa)
                    v = np.where(hide, np.nan, v)
                    own = (t >= m0) & (t < m1)
                    n_tot += int(own.sum()); n_mask += int((hide & own).sum()); n_nogeo += int(nog)
                else:
                    t, v, f = np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int8)
                parts.append(rs.resample_batch(t, v, f, bin_ms, nominal, t_first_end_ms=m0 + bin_ms, t_last_end_ms=m1, ratio=ratio))
                prev, cur = cur, nxt
            cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            zf = rs.zero_frame(cols["mean"])
            mean = np.where(zf, np.nan, cols["mean"])
            d = pd.DataFrame({"t_end_ms": cols["t_end_ms"], CH: mean, "n_used": cols["n_used"]})
            tag = f"{name}_bf{bf[0]}-{bf[1]}"
            d.to_parquet(OUT / "agg" / f"{SAT}_{CH}_{tag}.parquet", index=False)
            cov.append({"mask": name, "bin_frac": f"{bf[0]}/{bf[1]}", "samples": n_tot, "masked_frac": n_mask / max(n_tot, 1),
                        "no_geo_samples": n_nogeo, "ticks": len(d), "valid_tick_frac": float(np.isfinite(mean).mean()),
                        "seconds": round(time.time() - t0, 1)})
            print(cov[-1], flush=True)
    rs.MIN_VALID_FRACTION = (3, 4)
    pd.DataFrame(cov).to_csv(OUT / "agg" / "coverage.csv", index=False)
    pd.DataFrame(cov).to_csv(HERE / "coverage_1023.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    {"geo": build_geo, "agg": build_agg}[sys.argv[1]]()
