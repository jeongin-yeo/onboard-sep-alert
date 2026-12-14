"""Define the SAA region from a quiet-time count-rate map of the five source satellites and tag each 15-min bin with its SAA share (scoring only).
SAA 영역(채점·검증 전용, 탐지 입력에는 쓰지 않음) — 위치(지리 위경도 칸)로 정의한다.
방법: Ginet, Madden, Dichter, Brautigam (2007, AFRL-RV-HA-TR-2008-1060)이 LEO 양성자 지도에서 SAA 경계를
"배경 + 3σ" 등고선으로 정의한 방식을 따른다.
  1) 소스 위성 5기(noaa15·18·19, metop01·02)의 2013–2018 조용한 기간(손라벨 이벤트 onset−2일 ~ end+2일 밖) omni_p6 L1a 표본
     (32 s 간격)으로 2° × 2° 지리 위경도 격자의 평균 계수율 지도를 만든다(시험 위성 Metop03 과 시험 기간은 쓰지 않는다).
     중앙값이 아니라 평균인 이유: 저위도 표본은 대부분 0 이라 칸 중앙값이 0 이 되어 배경·σ 가 0 으로 퇴화한다.
  2) 외곽 방사선대·극관을 빼려고 쌍극자 자기위도 |λm| < 45° 칸만 본다. 그 칸 평균들의 중앙값을 배경, 1.4826 × MAD 를 σ 로 두고
     배경 + 3σ 를 넘는 칸 중 서로 이어진 가장 큰 영역 하나를 SAA 로 한다(적도 근처에 임계를 살짝 넘는
     궤도 자국 띠가 흩어져 나오므로 이어진 영역 하나만 쓴다). 같은 보고서의 1/10 최대 등고선도 민감도로 기록.
  3) 각 위성의 15분 bin 마다 그 bin 안 표본 중 SAA 칸에 있는 비율(SAA 비중)을 기록한다. 위치는 L1a(소스 parquet, metop03 nc).
민감도: IGRF |B| < 22,000 nT 영역(같은 표본)도 함께 기록.
Usage (from sem2/): python code/lib/saa_map.py   (results/saa_map_1016/saa_map.csv 가 있으면 칸 평균은 다시 읽지 않고 영역만 다시 정한다)
Output: results/saa_map_1016/{saa_map.csv, saa_map.png, manifest.json}, data/saa_cache_v2/<sat>_15min.parquet
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import datetime as dt, json, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import poes_io
import sweep_full as S
import saa_cache as SC

OUT = S.ACTA / "results/saa_map_1016"
CACHE = poes_io.DATA_ROOT / "saa_cache_v2"
SRC = ["noaa15", "noaa18", "noaa19", "metop01", "metop02"]
STEP = 16
DLAT = DLON = 2.0
POLE_LAT, POLE_LON = np.deg2rad(80.65), np.deg2rad(-72.68)      # 쌍극자 자기극(북위 80.65°, 경도 −72.68°)


def maglat(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    s = np.sin(la) * np.sin(POLE_LAT) + np.cos(la) * np.cos(POLE_LAT) * np.cos(lo - POLE_LON)
    return np.rad2deg(np.arcsin(np.clip(s, -1, 1)))


def quiet_mask(sat, tms):
    _, _, hand, _ = S.src_raw(sat)
    q = np.ones(len(tms), bool)
    for on, off in zip(hand.onset_ms.to_numpy(), hand.end_ms.to_numpy()):
        q &= ~((tms >= on - 2 * 86_400_000) & (tms <= off + 2 * 86_400_000))
    return q


def build_map():
    (_, da, db), = S.sw.dev_segments()
    acc = []
    for sat in SRC:
        for f in sorted(poes_io.l1a_parquet_dir(sat).glob(f"{sat}_*.parquet")):
            g = pq.read_table(f, columns=["time", "lat", "lon", "mep_omni_cps_p6", "mep_IFC_on"]).to_pandas()
            # IFC(기내 교정) 표본은 표본을 추리기 전에, 코어 집계와 같은 창(플래그 −25 s ~ +7 s)으로 넓혀 뺀다
            tt = g.time.to_numpy(dtype=np.int64); tf = tt[g.mep_IFC_on.to_numpy() >= 1]
            if len(tf):
                j = np.searchsorted(tf, tt + 25_000, side="right") - 1
                near = (j >= 0) & (tt >= tf[np.maximum(j, 0)] - 25_000) & (tt < tf[np.maximum(j, 0)] + 7_000)
                g = g[~near]
            g = g.iloc[::STEP]
            g = g[(g.time > da) & (g.time <= db)]
            if g.empty:
                continue
            g = g[g.lat.between(-90, 90) & g.lon.between(-180, 360) & (g.mep_omni_cps_p6 >= 0) & (g.mep_IFC_on < 1)]
            g = g[quiet_mask(sat, g.time.to_numpy(dtype=np.int64))]
            lon = ((g.lon.to_numpy() + 180) % 360) - 180
            acc.append(pd.DataFrame({"ilat": np.floor((g.lat.to_numpy() + 90) / DLAT).astype(int),
                                     "ilon": np.floor((lon + 180) / DLON).astype(int), "x": g.mep_omni_cps_p6.to_numpy()}))
        print("map", sat, flush=True)
    a = pd.concat(acc, ignore_index=True)
    m = a.groupby(["ilat", "ilon"]).x.agg(["mean", "size"]).reset_index().rename(columns={"mean": "median"})   # 값은 칸 평균이다. 열 이름 'median' 은 저장 파일·그림 코드와 맞추려고 둔 이름
    m["lat"] = -90 + (m.ilat + 0.5) * DLAT; m["lon"] = -180 + (m.ilon + 0.5) * DLON
    m["maglat"] = maglat(m.lat.to_numpy(), m.lon.to_numpy())
    low = m[(m.maglat.abs() < 45) & (m["size"] >= 20)]
    bg = float(np.median(low["median"])); sig = float(1.4826 * np.median(np.abs(low["median"] - bg)))
    mx = float(low["median"].max())
    raw = (m.maglat.abs() < 45) & (m["size"] >= 20) & (m["median"] > bg + 3 * sig)
    from scipy import ndimage
    grid = np.zeros((int(180 / DLAT), int(360 / DLON)), bool)
    grid[m.ilat[raw], m.ilon[raw]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1 if n else 0
    m["saa_raw_3sigma"] = raw
    m["saa_3sigma"] = raw & (lab[m.ilat, m.ilon] == big)
    m["saa_tenth_max"] = (m.maglat.abs() < 45) & (m["size"] >= 20) & (m["median"] > mx / 10)
    return m, {"background": bg, "sigma": sig, "max": mx, "threshold_3sigma": bg + 3 * sig, "threshold_tenth_max": mx / 10}


def tag(sat, m):
    import ppigrf
    path = CACHE / f"{sat}_15min.parquet"
    if path.exists():
        return
    saa = set(map(tuple, m.loc[m.saa_3sigma, ["ilat", "ilon"]].to_numpy()))
    src = SC.month_frames_nc(sat) if sat == "metop03" else SC.month_frames_parquet(sat)
    rows = []
    for ym, g in src:
        g = g.astype(float)
        g = g[g.lat.between(-90, 90) & g.lon.between(-180, 360) & (g.alt.between(100, 2000)) & (g.time > 0)]
        if g.empty:
            continue
        lon = ((g.lon.to_numpy() + 180) % 360) - 180
        il = np.floor((g.lat.to_numpy() + 90) / DLAT).astype(int); io = np.floor((lon + 180) / DLON).astype(int)
        ins = np.fromiter(((a, b) in saa for a, b in zip(il, io)), bool, len(il))
        be, bn, bu = ppigrf.igrf(g.lon.to_numpy(), g.lat.to_numpy(), g.alt.to_numpy(), dt.datetime(int(ym[:4]), int(ym[4:]), 15))
        bmag = np.sqrt(np.asarray(be) ** 2 + np.asarray(bn) ** 2 + np.asarray(bu) ** 2).reshape(-1)
        t_end = (g.time.to_numpy().astype(np.int64) // SC.BIN_MS + 1) * SC.BIN_MS
        d = pd.DataFrame({"t_end_ms": t_end, "n_geo": 1, "n_saa": ins.astype(int), "n_b22k": (bmag < 22000).astype(int)})
        rows.append(d.groupby("t_end_ms", as_index=False).sum())
    out = pd.concat(rows).groupby("t_end_ms", as_index=False).sum()
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print("tag", sat, flush=True)


def figure(m, info):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    grid = np.full((int(180 / DLAT), int(360 / DLON)), np.nan)
    grid[m.ilat, m.ilon] = np.log10(np.maximum(m["median"], 1e-3))
    im = ax.imshow(grid, origin="lower", extent=[-180, 180, -90, 90], cmap="viridis", aspect="auto")
    s = m[m.saa_3sigma]
    ax.scatter(s.lon, s.lat, s=4, c="red", marker="s", label="SAA (배경 + 3σ, |λm| < 45°)")
    ax.set_xlabel("경도 (°)"); ax.set_ylabel("위도 (°)")
    ax.text(0.99, 0.02, f"배경 {info['background']:.2f}/s, 임계 {info['threshold_3sigma']:.2f}/s(3σ), 이어진 가장 큰 영역", transform=ax.transAxes, ha="right", fontsize=8, color="white"); ax.legend(loc="lower left", fontsize=8)
    fig.colorbar(im, ax=ax, label="log10 omni_p6 평균 계수율 (s⁻¹)")
    ax.set_title("소스 5기 2013–2018 조용한 기간 omni_p6 지도와 SAA 영역")
    fig.tight_layout(); fig.savefig(OUT / "saa_map.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cached = OUT / "saa_map.csv"
    if cached.exists():                                  # 칸 평균은 다시 읽지 않고 영역만 다시 정한다
        a = pd.read_csv(cached)[["ilat", "ilon", "median", "size", "lat", "lon", "maglat"]]
        low = a[(a.maglat.abs() < 45) & (a["size"] >= 20)]
        bg = float(np.median(low["median"])); sig = float(1.4826 * np.median(np.abs(low["median"] - bg))); mx = float(low["median"].max())
        from scipy import ndimage
        raw = (a.maglat.abs() < 45) & (a["size"] >= 20) & (a["median"] > bg + 3 * sig)
        grid = np.zeros((int(180 / DLAT), int(360 / DLON)), bool); grid[a.ilat[raw], a.ilon[raw]] = True
        lab, n = ndimage.label(grid, structure=np.ones((3, 3))); big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
        a["saa_raw_3sigma"] = raw; a["saa_3sigma"] = raw & (lab[a.ilat, a.ilon] == big)
        a["saa_tenth_max"] = (a.maglat.abs() < 45) & (a["size"] >= 20) & (a["median"] > mx / 10)
        m, info = a, {"background": bg, "sigma": sig, "max": mx, "threshold_3sigma": bg + 3 * sig, "threshold_tenth_max": mx / 10}
    else:
        m, info = build_map()
    m.to_csv(OUT / "saa_map.csv", index=False)
    try:
        import matplotlib.font_manager as fm, matplotlib
        matplotlib.rcParams["font.family"] = "Malgun Gothic"; matplotlib.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass
    figure(m, info)
    info.update(n_cells=int(len(m)), n_saa_cells=int(m.saa_3sigma.sum()), n_tenth_max_cells=int(m.saa_tenth_max.sum()),
                sources=SRC, step=STEP, grid_deg=DLAT, maglat_limit=45, quiet="hand-label events ±2 d excluded",
                reference="Ginet et al. 2007, AFRL-RV-HA-TR-2008-1060 (3σ above background contour)")
    (OUT / "manifest.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(info, flush=True)
    for sat in SRC + ["metop03"]:
        tag(sat, m)
    print("done", f"{time.time()-t0:.0f}s")
