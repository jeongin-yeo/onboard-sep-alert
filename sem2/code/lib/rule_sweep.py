"""Sweep the always-on rule over all 22 MEPED channels and the full W x k x N grid on the development period and rank the channels.
code/lib/rule_sweep.py -- 규칙(always_on_rule) 채널 탐색과 W·k·N 전수 격자. 카탈로그 기준, 개발 구간만.

격자: W_GRID(배경 창 [day]) × K_GRID(임계 배수) × N = 1~6. 해제도 같은 N 을 쓴다. floor 는 1계수 해상도로 정한다(아래).
채널: MEPED 22채널(ele e1–e3, pro p1–p6 은 망원경 0°·90°, omni p6–p9).
개발 구간: 소스 위성별 2013-01-01 ~ 2018-12-31 연속 한 덩어리(data/splits/pretrain_test_period.json
  의 development_period). 검출기를 한 번 시작해 끝까지 돌린다. 시작 뒤 W 일은 배경이 없어 STALE 이다. 결과 행의
  segment 는 "all" 이다(태양주기별 집계는 주 결과에 하지 않음).
판정: 코어 Detector.step_tick(집계 캐시 입력), always_on_rule.
채점: match.score(카탈로그 begin 이 그 덩어리 안인 이벤트), 이벤트 수준 지표. 5기 합산은 TP·FP·FN 을 더해
  match.event_metrics 로 다시 계산한다.
선택 규칙: F1 최고 → FP/유효 관측일 낮음 → N 작음 → W 짧음 → k 작음. 여기서는 5기 합산 선택
  (채널 순위·흩어짐 보고용)만 하고, 소스별 선택과 표 후보는 code/lib/rule_select.py 가 grid 로 한다.
floor: 1계수 해상도 = quantum × 채널 누적 간격 ÷ 집계 길이. quantum 은 ATBD 사양(poes_io.quantum_spec).
  개발 구간 자료에서 찾은 값은 사양과 같은지 확인에만 쓰고, 다르면 멈춘다.
SAA: 고른 조합의 FP 중 |B| < 25000 nT 비율을 기록만 한다(poes_io.saa_at, 판정에는 쓰지 않음).
N 격자는 1~6. --n-grid 6 --append 는 기존 grid.csv 에 그 N 만 계산해 붙인다(기존 행은 그대로).
결과는 "카탈로그 기준 예비 선택"이다.
--reference hand_labels: 같은 격자를 위성별 손라벨(--label-commit, labels-v1)로 채점한다.
  출력은 --out(예: results/rule_sweep_wkn_hand)에 따로 두고 카탈로그 결과는 그대로 보관한다. 상태 문구 STATUS_HAND.

출력: <--out>/  (기본 results/rule_sweep_wkn)
  grid.csv               위성(+pooled) × 덩어리(+all) × 채널 × W × k × N 지표(grid.parquet 는 TP 탐지 지연 목록 포함)
  channel_best.csv       채널별 고른 조합, 채널 순위, 덩어리별 지표, 비교용 탐색 표(OLD_MASTER)의 순위(old_rank), FP 중 SAA 비율
  source_best.csv        위성별 고른 조합(같은 규칙), source_spread.csv 채널별 흩어짐
  segment_best.csv       덩어리별 고른 조합(같은 규칙, 5기 합산, 덩어리가 여럿일 때만)
  fp_saa.csv             고른 조합의 위성별 FP 중 SAA 비율
  heatmap_<채널>.png      N별 W·k 합산 F1
  quantum.csv, rule_sweep_wkn.xlsx, _rule_sweep_manifest.json

사용법(sem2/ 에서):
        python code/lib/rule_sweep.py --jobs 20
        python code/lib/rule_sweep.py --jobs 20 --n-grid 6 --append          # 22채널 기존 grid 에 N=6 추가
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import dataset as dsm
import match
import poes_io
import replay
from onboard_detector import tables as tbm
from onboard_detector.actionpoint import APConfig
from onboard_detector.step import ChannelParams, Detector

OUT = poes_io.HERE / "results" / "rule_sweep_wkn"
STATUS = "카탈로그 기준 예비 선택"
STATUS_HAND = "손라벨 기준 선택(labels-v1)"
SOURCES = ["noaa15", "noaa18", "noaa19", "metop01", "metop02"]
CHANNELS = [poes_io.nc_var_to_channel(v) for v in poes_io.MEPED_VARS]
W_GRID = [1, 3, 5, 7, 10, 15, 30]           # 배경 창 격자 [day]
K_GRID = [0, 1, 3, 5, 7, 10, 15, 20]        # 임계 배수 격자 [무차원]
N_GRID = [1, 2, 3, 4, 5, 6]                 # 지속 tick 수 격자 [tick]: 비SAA 연속 초과는 최대 6 tick
MODE = "always_on_rule"
OLD_MASTER = poes_io.REPO / "C_PD" / "etc" / "4_summary_0724" / "noaa" / "master_table.csv"
OBS_KEYS = ["n_ticks", "n_inferable", "n_judgeable", "n_alert_ticks", "obs_days", "alert_occupancy_h"]
SUM_KEYS = ["n_events", "tp", "fn", "fp", "fp_duplicate", "fp_during_event", "fp_no_event", "n_alerts"] + OBS_KEYS
METRICS = ["pod", "precision", "far", "f1", "csi", "fp_per_obs_day", "onset_offset_h_median"]
KEYS = ["bg_window_days", "k", "gate_n"]
SEQ_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # 한 색상 연→진(크기)


def ms(s) -> int:
    return pd.Timestamp(s, tz="UTC").value // 10**6


def dev_segments() -> list:
    """개발 구간 [(이름, start_ms, end_ms)]: 소스 위성별 연속 한 덩어리(split 파일에 test 블록이 있으면 멈춘다)."""
    split = json.loads(((_EW / "sem2/data/splits/pretrain_test_period.json")).read_text(encoding="utf-8"))
    if split["blocks"]:
        raise ValueError("split 에 test 블록이 있다(개발 구간은 test 블록 없이 연속 한 덩어리여야 한다)")
    p = split["development_period"]
    return [("development", ms(p["start"]), ms(p["end"]))]


def _build_cache(args):
    sat, ch = args
    poes_io.load_agg(sat, ch)
    return sat, ch


def _quantum(args):
    sat, spans, channels = args
    return sat, poes_io.lowest_values(sat, channels, periods=spans)


def run_combo(sat, ch, w, k, n, floor, ratio, segs, tables):
    """조합 1개를 덩어리마다 새 검출기로 돌린다. 반환: [(덩어리 이름, Recorder)]."""
    t = tbm.from_tables(tables["watchpoint"], tables["actionpoint"], MODE)
    ap = APConfig(MODE, n, t.ap.alert_m, t.ap.combine, t.ap.alert_by)
    agg = poes_io.load_agg(sat, ch, tables)
    t_end = agg.index.asi8 // 10**6
    x = agg["mean"].to_numpy()
    out = []
    for name, a, b in segs:
        sel = (t_end > a) & (t_end <= b)
        det = Detector({ch: ChannelParams(w, k, floor, ratio)}, ap, t.bin_ms, t.nominal)
        out.append((name, replay.run_bins(det, t_end[sel], {ch: x[sel]}, replay.Recorder(t.bin_ms))))
    return out


def _score(al, refs, obs, meta):
    al = al.reset_index(drop=True)
    al["alert_id"] = np.arange(1, len(al) + 1)
    a_log, ev, s = match.score(al, refs, "hand_labels" if "end_ms" in refs else "catalogue", obs)
    s.update({**meta, "n_alerts": len(al),
              "onset_offsets_h": json.dumps(ev.loc[ev["verdict"] == "TP", "onset_offset_h"].round(4).tolist())})
    return s, a_log


def run_cell(args):
    """(위성, 채널, W, N, floor, ratio, 덩어리, 정답) -> k 별, 덩어리별(+ all) 지표 행."""
    sat, ch, w, n, floor, ratio, segs, refs = args
    tables = poes_io.load_tables()
    rows = []
    for k in K_GRID:
        meta = {"sat": sat, "channel": ch, "bg_window_days": w, "k": k, "gate_n": n, "floor": floor}
        alerts, obs_all = [], dict.fromkeys(OBS_KEYS, 0)
        for (name, rec), (_, a, b) in zip(run_combo(sat, ch, w, k, n, floor, ratio, segs, tables), segs):
            obs = {key: rec.summary()[key] for key in OBS_KEYS}
            r = refs[match.in_periods(refs["onset_ms"], [(a, b)])].reset_index(drop=True)
            if len(segs) > 1:                        # 한 덩어리면 "all" 행과 같으므로 내지 않는다
                rows.append({**_score(rec.alerts(), r, obs, {**meta, "segment": name})[0], **obs})
            alerts.append(rec.alerts())
            for key in OBS_KEYS:
                obs_all[key] += obs[key]
        rows.append({**_score(pd.concat(alerts, ignore_index=True), refs, obs_all, {**meta, "segment": "all"})[0],
                     **obs_all})
    return rows


def fp_saa_cell(args):
    """고른 조합의 FP 중 SAA 비율(기록용). FP 시각 = ALERT 를 낸 첫 초과 tick 의 시작."""
    sat, ch, w, k, n, floor, ratio, segs, refs = args
    tables = poes_io.load_tables()
    bin_ms = tbm.from_tables(tables["watchpoint"], tables["actionpoint"], MODE).bin_ms
    times = []
    for (name, rec), (_, a, b) in zip(run_combo(sat, ch, w, k, n, floor, ratio, segs, tables), segs):
        r = refs[match.in_periods(refs["onset_ms"], [(a, b)])].reset_index(drop=True)
        al = rec.alerts()
        _, a_log = _score(al, r, rec.summary(), {})
        times.append(al.loc[(a_log["verdict"] == "FP").to_numpy(), "alert_ms"].to_numpy() - n * bin_ms)
    t = np.concatenate(times) if times else np.zeros(0, np.int64)
    saa = poes_io.saa_at(sat, t)
    return {"sat": sat, "channel": ch, "bg_window_days": w, "k": k, "gate_n": n, "n_fp": len(t),
            "n_fp_saa": int(saa["in_saa"].sum()), "fp_saa_frac": float(saa["in_saa"].mean()) if len(t) else np.nan}


def pooled(grid: pd.DataFrame) -> pd.DataFrame:
    """5기 합산: TP·FP·FN 등을 더해 지표를 다시 계산한다."""
    rows = []
    for (seg, ch, w, k, n), g in grid.groupby(["segment", "channel"] + KEYS):
        s = {key: g[key].sum() for key in SUM_KEYS}
        offs = [o for v in g["onset_offsets_h"] for o in json.loads(v)]
        s.update({"sat": "pooled", "segment": seg, "channel": ch, "bg_window_days": w, "k": k, "gate_n": n,
                  "reference_set": "catalogue", **match.event_metrics(s["tp"], s["fp"], s["fn"], s["obs_days"]),
                  "onset_offset_h_median": float(np.median(offs)) if offs else np.nan,
                  "alert_occupancy_frac": s["n_alert_ticks"] / s["n_ticks"] if s["n_ticks"] else np.nan,
                  "onset_offsets_h": json.dumps(offs)})
        rows.append(s)
    return pd.DataFrame(rows)


SELECT_ORDER = ["f1", "fp_per_obs_day", "gate_n", "bg_window_days", "k"]      # 선택 규칙의 정렬 순서
SELECT_ASC = [False, True, True, True, True]


def select(df: pd.DataFrame, by: list) -> pd.DataFrame:
    """선택 규칙: F1 최고 → FP/유효 관측일 낮음 → N 작음 → W 짧음 → k 작음.
    tie_after_fp = F1·FP/유효 관측일까지 같은 조합이 여럿이라 N·W·k 순서로 정했는지."""
    d = df.sort_values(by + SELECT_ORDER, ascending=[True] * len(by) + SELECT_ASC, na_position="last", kind="stable")
    best = d.groupby(by, sort=False).head(1)
    top = d.merge(best[by + ["f1", "fp_per_obs_day"]], on=by + ["f1", "fp_per_obs_day"])
    best = best.merge(top.groupby(by).size().rename("n_top").reset_index(), on=by, how="left")
    best["tie_after_fp"] = best.pop("n_top") > 1
    return best.set_index(by)


def old_ranking() -> pd.Series:
    """비교용 탐색 표(OLD_MASTER: metop03, NOAA 카탈로그, quietoff, maglat 배경 없음)의 채널별 최고 F1. 순위 비교용."""
    m = pd.read_csv(OLD_MASTER)
    q = m[(m["detector"] == "metop03") & (m["catalog"] == "noaa") & (m["baseline"] == "quietoff") & m["maglat_bins"].isna()]
    return q.groupby("channel")["f1"].max()


def plot_heatmaps(pool: pd.DataFrame, best: pd.DataFrame, out_dir, label: str = "5 sources pooled",
                  channels=None) -> None:
    """채널마다 N 별 W·k 합산 F1 히트맵(한 색상 연→진, 값이 없으면 빈 칸). 고른 조합은 테두리."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    cmap.set_bad("#ffffff")
    for ch in channels or CHANNELS:
        g = pool[pool["channel"] == ch]
        vmax = max(float(np.nanmax(g["f1"])) if g["f1"].notna().any() else 0.0, 1e-9)
        ns = sorted(int(n) for n in g["gate_n"].unique())
        fig, axes = plt.subplots(1, len(ns), figsize=(3.2 * len(ns) + 1.2, 3.6), sharey=True)
        for ax, n in zip(axes, ns):
            m = g[g["gate_n"] == n].pivot(index="bg_window_days", columns="k", values="f1").reindex(index=W_GRID,
                                                                                                 columns=K_GRID)
            im = ax.imshow(np.ma.masked_invalid(m.to_numpy()), cmap=cmap, vmin=0, vmax=vmax, aspect="auto",
                           origin="lower")
            ax.set_xticks(range(len(K_GRID)), K_GRID, fontsize=8)
            ax.set_yticks(range(len(W_GRID)), W_GRID, fontsize=8)
            ax.set_title(f"N = {n}", fontsize=10, color="#333333")
            ax.set_xlabel("k [dimensionless]", fontsize=9, color="#555555")
            b = best.loc[ch]
            if b["gate_n"] == n:
                ax.add_patch(plt.Rectangle((K_GRID.index(b["k"]) - 0.5, W_GRID.index(b["bg_window_days"]) - 0.5), 1, 1,
                                           fill=False, edgecolor="#111111", lw=2))
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0].set_ylabel("W [day]", fontsize=9, color="#555555")
        cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
        cb.set_label(f"F1 ({label})", fontsize=9, color="#555555")
        b = best.loc[ch]
        fig.suptitle(f"{ch} ({label}): always_on_rule, NOAA catalogue, development period (preliminary)  "
                     f"selected W{b['bg_window_days']} k{b['k']} N{b['gate_n']}, F1 {b['f1']:.3f}",
                     fontsize=10, color="#222222")
        fig.savefig(out_dir / f"heatmap_{ch}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1, help="프로세스 수(결과에 영향 없음)")
    ap.add_argument("--channels", default=",".join(CHANNELS), help="콤마로 구분(기본 MEPED 22채널)")
    ap.add_argument("--n-grid", default=",".join(map(str, N_GRID)), help="계산할 N(콤마)")
    ap.add_argument("--append", action="store_true", help="기존 <out>/grid.csv 에 계산한 N 의 행을 붙인다")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--reference", choices=["catalogue", "hand_labels"], default="catalogue")
    ap.add_argument("--label-commit", default=dsm.LABEL_COMMIT, help="--reference hand_labels 일 때 손라벨 커밋")
    args = ap.parse_args()
    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    sweep(args.jobs, channels, Path(args.out), [int(n) for n in args.n_grid.split(",")], args.append, args.reference,
          args.label_commit)


def sweep(jobs, channels, out, n_grid=N_GRID, append=False, reference="catalogue", label_commit=dsm.LABEL_COMMIT):
    STATUS = globals()["STATUS"] if reference == "catalogue" else STATUS_HAND
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    tables = poes_io.load_tables()
    t = tbm.from_tables(tables["watchpoint"], tables["actionpoint"], MODE)
    dt_s = tables["watchpoint"]["sample_interval_s"]["value"]

    segs = dev_segments()
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(_build_cache, [(s, c) for s in SOURCES for c in channels]))
        print(f"[sweep] 집계 캐시 {len(SOURCES) * len(channels)}개 준비 {time.time() - t0:.0f} s", flush=True)
        low = dict(ex.map(_quantum, [(s, [(a, b) for _, a, b in segs], channels) for s in SOURCES]))
    ratio = {c: poes_io.sample_ratio(c, tables) for c in channels}
    qrows = [{"sat": s, "channel": c, "quantum_spec_per_s": poes_io.quantum_spec(c),
              "quantum_dev_estimate_per_s": low[s][c][0], "lowest_values_dev": json.dumps(low[s][c]),
              "same_as_spec": low[s][c][0] == poes_io.quantum_spec(c), "sample_interval_s": dt_s * ratio[c],
              "floor_per_s": poes_io.quantum_spec(c) * dt_s * ratio[c] / (t.bin_ms / 1000)}
             for s in SOURCES for c in channels]
    qdf = pd.DataFrame(qrows)
    qdf.to_csv(out / "quantum.csv", index=False, lineterminator="\n")
    if not qdf["same_as_spec"].all():
        sys.exit(f"[sweep] 양자화 간격 추정값이 ATBD 사양과 다르다(멈춤): "
                 f"{qdf.loc[~qdf['same_as_spec'], ['sat', 'channel', 'quantum_dev_estimate_per_s']].to_dict('records')}")
    floor = {(r["sat"], r["channel"]): r["floor_per_s"] for r in qrows}

    seg_utc = {n: [match.iso(a), match.iso(b)] for n, a, b in segs}
    cat = pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv"))
    refs = match.catalogue_refs(cat, t.bin_ms)
    refs = refs[match.in_periods(refs["onset_ms"], [(a, b) for _, a, b in segs])].reset_index(drop=True)
    if reference == "hand_labels":
        hand = {s: dsm.event_refs(dsm.load_hand_labels(s, commit=label_commit), t.bin_ms) for s in SOURCES}
        sat_refs = {s: r[match.in_periods(r["onset_ms"], [(a, b) for _, a, b in segs])].reset_index(drop=True)
                    for s, r in hand.items()}
    else:
        sat_refs = {s: refs for s in SOURCES}
    cells = [(s, c, w, n, floor[(s, c)], ratio[c], segs, sat_refs[s])
             for s in SOURCES for c in channels for w in W_GRID for n in n_grid]
    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        for i, r in enumerate(ex.map(run_cell, cells, chunksize=4)):
            rows += r
            if (i + 1) % 385 == 0:
                print(f"[sweep] {i + 1}/{len(cells)} 칸 {time.time() - t0:.0f} s", flush=True)
    grid = pd.DataFrame(rows)
    pool = pooled(grid)
    allg = pd.concat([grid, pool], ignore_index=True)
    if append:                                       # 기존 행(위성·합산)은 그대로 두고 새 N 의 행만 붙인다
        old = pd.read_csv(out / "grid.csv").drop(columns="status")
        if set(old["gate_n"]) & set(n_grid):
            sys.exit(f"[sweep] 기존 grid 에 이미 있는 N: {sorted(set(old['gate_n']) & set(n_grid))}")
        allg = pd.concat([old, allg], ignore_index=True)
        grid, pool = allg[allg["sat"] != "pooled"], allg[allg["sat"] == "pooled"]
    allg.insert(0, "status", STATUS)
    allg.to_parquet(out / "grid.parquet", index=False, compression="zstd")
    allg.drop(columns="onset_offsets_h").to_csv(out / "grid.csv", index=False, lineterminator="\n")

    pall = pool[pool["segment"] == "all"]
    best = select(pall, ["channel"])
    multi = len(segs) > 1
    seg_best = select(pool[pool["segment"] != "all"], ["segment", "channel"]) if multi else None
    src_best = select(grid[grid["segment"] == "all"], ["sat", "channel"])

    # 고른 조합의 FP 중 SAA 비율(기록용)
    fjobs = [(s, c, *best.loc[c, KEYS].astype(int).tolist(), floor[(s, c)], ratio[c], segs, sat_refs[s])
             for c in channels for s in SOURCES]
    with ProcessPoolExecutor(jobs) as ex:
        fp_saa = pd.DataFrame(list(ex.map(fp_saa_cell, fjobs)))
    fp_saa.insert(0, "status", STATUS)
    fp_saa.to_csv(out / "fp_saa.csv", index=False, lineterminator="\n")
    saa_ch = fp_saa.groupby("channel")[["n_fp", "n_fp_saa"]].sum()

    cb = best[KEYS + ["n_events", "tp", "fp", "fn"] + METRICS + ["alert_occupancy_frac", "tie_after_fp"]].copy()
    cb["rank"] = cb["f1"].rank(ascending=False, method="min").astype(int)
    for name in [s[0] for s in segs] if multi else []:
        g = pool[pool["segment"] == name].set_index(["channel"] + KEYS)
        sel = g.loc[[(c, *best.loc[c, KEYS]) for c in cb.index]]
        for mcol in ("pod", "f1", "fp_per_obs_day", "n_events"):
            cb[f"{mcol}_{name}"] = sel[mcol].to_numpy()
    cb["fp_saa_frac"] = (saa_ch["n_fp_saa"] / saa_ch["n_fp"]).reindex(cb.index)
    old = old_ranking()
    cb["old_best_f1_metop03"] = old.reindex(cb.index)
    cb["old_rank"] = cb["old_best_f1_metop03"].rank(ascending=False, method="min").astype("Int64")
    cb = cb.sort_values(["rank", "old_rank"]).reset_index()
    cb.insert(0, "status", STATUS)
    cb.to_csv(out / "channel_best.csv", index=False, lineterminator="\n")
    same_order = list(cb["channel"]) == list(cb.sort_values("old_rank", kind="stable")["channel"])
    rho = cb[["rank", "old_rank"]].astype(float).corr(method="spearman").iat[0, 1]

    sb = src_best[KEYS + ["n_events", "tp", "fp", "fn"] + METRICS + ["tie_after_fp"]].reset_index()
    sb.insert(0, "status", STATUS)
    sb.to_csv(out / "source_best.csv", index=False, lineterminator="\n")
    at_pooled = grid[grid["segment"] == "all"].merge(best[KEYS].reset_index(), on=["channel"] + KEYS)
    spread = pd.DataFrame({
        "n_distinct_combos": sb.groupby("channel")[KEYS].apply(lambda g: len(set(map(tuple, g.to_numpy())))),
        "W_values": sb.groupby("channel")["bg_window_days"].apply(lambda v: json.dumps(sorted(set(v)))),
        "k_values": sb.groupby("channel")["k"].apply(lambda v: json.dumps(sorted(set(v)))),
        "N_values": sb.groupby("channel")["gate_n"].apply(lambda v: json.dumps(sorted(set(v)))),
        "source_best_f1_min": sb.groupby("channel")["f1"].min(), "source_best_f1_max": sb.groupby("channel")["f1"].max(),
        "f1_at_pooled_choice_min": at_pooled.groupby("channel")["f1"].min(),
        "f1_at_pooled_choice_max": at_pooled.groupby("channel")["f1"].max(),
        "f1_at_pooled_choice_std": at_pooled.groupby("channel")["f1"].std(ddof=0)}).reindex(cb["channel"])
    spread.insert(0, "status", STATUS)
    spread.reset_index().to_csv(out / "source_spread.csv", index=False, lineterminator="\n")
    if multi:
        segb = seg_best[KEYS + ["n_events", "tp", "fp", "fn"] + METRICS + ["tie_after_fp"]].reset_index()
        segb.insert(0, "status", STATUS)
        segb.to_csv(out / "segment_best.csv", index=False, lineterminator="\n")

    plot_heatmaps(pall, best, out, channels=channels)
    n_tie = {"channel": int(best["tie_after_fp"].sum()), "source": int(src_best["tie_after_fp"].sum()),
             **({"segment": int(seg_best["tie_after_fp"].sum())} if multi else {})}
    run_info = pd.DataFrame([
        ("status", STATUS), ("mode", MODE), ("reference_set", reference), ("W_grid", json.dumps(W_GRID)),
        ("k_grid", json.dumps(K_GRID)), ("N_grid", json.dumps(sorted(int(n) for n in grid["gate_n"].unique()))),
        ("segments", json.dumps(seg_utc)),
        ("n_events_dev", len(refs)), ("catalogue_ids", json.dumps(refs["ref_id"].tolist())),
        ("selection", "F1 → FP/유효 관측일 → N 작음 → W 짧음 → k 작음"), ("tie_after_fp", json.dumps(n_tie)),
        ("undecided", json.dumps(t.undecided)), ("same_order_as_old", same_order), ("spearman_rho_vs_old", rho)],
        columns=["key", "value"])
    with pd.ExcelWriter(out / "rule_sweep_wkn.xlsx", engine="openpyxl") as xw:
        run_info.to_excel(xw, sheet_name="run", index=False)
        cb.to_excel(xw, sheet_name="channel_best", index=False)
        sb.to_excel(xw, sheet_name="source_best", index=False)
        spread.reset_index().to_excel(xw, sheet_name="source_spread", index=False)
        if multi:
            segb.to_excel(xw, sheet_name="segment_best", index=False)
        fp_saa.to_excel(xw, sheet_name="fp_saa", index=False)
        qdf.to_excel(xw, sheet_name="quantum", index=False)
    (out / "_rule_sweep_manifest.json").write_text(json.dumps({
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(),
        "core_sha256": poes_io.core_sha256(),
        "core_resample": {c: poes_io._core_signature(t.bin_ms, t.nominal, ratio[c], poes_io.zero_frame_channel(tables))
                          for c in channels},
        "tables": {"paths": tables["paths"], "sha256": tables["sha256"], "undecided": t.undecided},
        "status": STATUS, "mode": MODE, "W_grid": W_GRID, "k_grid": K_GRID,
        "N_grid": sorted(int(n) for n in grid["gate_n"].unique()), "N_computed_this_run": n_grid, "append": append,
        "ifc": "교정 표본은 평균에서 뺌(대기 상한 25 s)",
        "grid_source": "W·k: 이 모듈의 W_GRID × K_GRID. "
                       "N: N_GRID(1~6 tick)",
        "selection": {"rule": "F1 최고 → FP/유효 관측일 낮음 → N 작음 → W 짧음 → k 작음",
                      "tie_after_fp": n_tie},
        "sources": SOURCES, "channels": channels,
        "split": {"file": "splits/pretrain_test_period.json",
                  "sha256": poes_io.sha256_text((_EW / "sem2/data/splits/pretrain_test_period.json")),
                  "dev_segments_utc": seg_utc},
        "catalogue_csv_sha256": poes_io.sha256_text((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")),
        "catalogue_ids_dev": refs["ref_id"].tolist(),
        "match": {"tol_h": match.TOL_H, "TOL_INCLUSIVE": match.TOL_INCLUSIVE,
                  "CATALOGUE_BEGIN_TO_BIN": match.CATALOGUE_BEGIN_TO_BIN, "obs_days": "판정 가능한 tick ÷ 96"},
        "saa": {"definition": f"IGRF |B| < {poes_io.SAA_BMAG_NT} nT", "use": "기록용(판정·선택에 쓰지 않음)"},
        "old_ranking": {"file": str(OLD_MASTER.relative_to(poes_io.REPO)), "sha256": poes_io.sha256_text(OLD_MASTER),
                        "filter": "detector=metop03, catalog=noaa, baseline=quietoff, maglat_bins 없음, 채널별 f1 최댓값"},
        "same_order_as_old": same_order, "spearman_rho_vs_old": rho,
        "reference_set": reference,
        "labels": dsm.label_record(SOURCES, label_commit) if reference == "hand_labels" else None,
        "seed": None, "checkpoint": None, "runtime_s": round(time.time() - t0, 1),
    }, indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")
    print(cb[["channel", "rank", "bg_window_days", "k", "gate_n", "f1", "pod", "precision", "fp_per_obs_day",
              "fp_saa_frac", "old_rank"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"[sweep] 기존 순위와 같음: {same_order}, Spearman {rho:.3f}, F1·FP율 동률 {n_tie}. {STATUS} "
          f"{time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
