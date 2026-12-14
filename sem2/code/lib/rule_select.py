"""Select the rule parameters (W, k, N) per training source from the rule sweep grid and write per-source candidate parameter tables.
code/lib/rule_select.py -- 규칙 W·k·N 소스별 선택, N별 최고 조합, 소스별 표 후보.

입력: code/lib/rule_sweep.py 의 grid.csv(위성 × 덩어리 × 채널 × W × k × N), 폴더는 --sweep-dir. 전체 스윕은 다시 돌리지 않는다.
소스(1차 시나리오): noaa_all(noaa15+18+19), noaa15, noaa18, noaa19, metop_all(metop01+02), metop01, metop02.
  묶음 소스는 묶음 안 위성의 TP·FP·FN·유효 관측일을 더해 지표를 다시 계산한다. pooled5(5기 합산)는 비교용.
선택 규칙: F1 최고 → FP/유효 관측일 낮음 → N 작음 → W 짧음 → k 작음(rule_sweep.select).
탐지 지연 중앙값은 grid 에 TP 목록이 없어, 고른 조합만 코어로 다시 돌려 구한다(TP·FP·FN 이 grid 와 같은지도 확인).
표 후보: params/ 는 건드리지 않고 소스별로 watchpoint table(C5 채널 W·k)과 actionpoint table(C1, N) 후보를
  낸다. C3/C5 의 N·결합은 조합 비교 뒤에 정하므로 후보에 넣지 않는다. 결과는 "카탈로그 기준 예비 선택"이다.
tick 점검: 처리 tick 수 = 덩어리 길이 ÷ 15분, 판정 가능 tick 수는 k·N 과 무관해야 하고,
  배열 배경(onboard_detector.background.daily_background)으로 따로 센 값과 같아야 한다.

출력: <sweep-dir>/source_selection/
  source_best.csv, n_best.csv, tick_check.csv, heatmaps/<소스>/heatmap_<채널>.png, _select_manifest.json
  <sweep-dir>/table_candidates/<소스>/watchpoint_table.yaml, actionpoint_table_C1.yaml

사용법(sem2/ 에서): python code/lib/rule_select.py --jobs 20 --sweep-dir results/rule_sweep_wkn
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import copy
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import match
import poes_io
from onboard_detector import background as bgm
from onboard_detector import tables as tbm

sw = importlib.import_module("rule_sweep")
GROUPS = {"noaa_all": ["noaa15", "noaa18", "noaa19"], "noaa15": ["noaa15"], "noaa18": ["noaa18"], "noaa19": ["noaa19"],
          "metop_all": ["metop01", "metop02"], "metop01": ["metop01"], "metop02": ["metop02"]}
POOLED5 = "pooled5"
ALL5 = "all5"            # 5기 전체 학습 소스. FSM 선택은 pooled5(같은 5기 합산)를 쓴다.
TRAIN_SOURCES = {**GROUPS, ALL5: sw.SOURCES}     # 학습·시험 소스 8개


def fsm_source(source: str) -> str:
    """학습 소스 이름 → FSM 선택표(source_best*.csv)의 source 이름."""
    return POOLED5 if source == ALL5 else source
C5 = ["omni_p6", "pro_tel0_p5", "pro_tel90_p5", "ele_tel0_e3", "ele_tel90_e3"]     # C5 채널 구성(고정)
SUM = ["n_events", "tp", "fp", "fn", "n_alerts", "n_ticks", "n_judgeable", "n_alert_ticks", "obs_days",
       "alert_occupancy_h"]
BIN = poes_io.aggregation_params()[0]        # 집계 길이 [ms], 표의 bin_minutes


def group_table(grid: pd.DataFrame, sats: list, name: str) -> pd.DataFrame:
    g = grid[grid["sat"].isin(sats)].groupby(["segment", "channel"] + sw.KEYS, as_index=False)[SUM].sum()
    m = pd.DataFrame([match.event_metrics(r.tp, r.fp, r.fn, r.obs_days) for r in g.itertuples()])
    g = pd.concat([g, m], axis=1)
    g["alert_occupancy_frac"] = g["n_alert_ticks"] / g["n_ticks"]
    g.insert(0, "source", name)
    return g


def rerun_cell(args):
    """(위성, 채널, W, k, N) 을 덩어리마다 돌려 TP 탐지 지연 목록과 TP·FP·FN 을 낸다."""
    sat, ch, w, k, n, segs, refs = args
    tables = poes_io.load_tables()
    floor = poes_io.quantum_spec(ch) * tables["watchpoint"]["sample_interval_s"]["value"] \
        * poes_io.sample_ratio(ch, tables) / (BIN / 1000)
    offs, tp, fp, fn = [], 0, 0, 0
    for (name, rec), (_, a, b) in zip(sw.run_combo(sat, ch, w, k, n, floor, poes_io.sample_ratio(ch, tables), segs,
                                                   tables), segs):
        r = refs[match.in_periods(refs["onset_ms"], [(a, b)])].reset_index(drop=True)
        _, ev, s = match.score(rec.alerts(), r, "catalogue", rec.summary())
        offs += ev.loc[ev["verdict"] == "TP", "onset_offset_h"].tolist()
        tp, fp, fn = tp + s["tp"], fp + s["fp"], fn + s["fn"]
    return (sat, ch, w, k, n), {"offsets": offs, "tp": tp, "fp": fp, "fn": fn}


def judgeable_cell(args):
    """배열 배경으로 판정 가능 tick 수를 따로 센다(스트리밍 코어와 다른 경로)."""
    sat, ch, w, segs = args
    agg = poes_io.load_agg(sat, ch)
    t = agg.index.asi8 // 10**6
    x = agg["mean"].to_numpy()
    out = []
    for name, a, b in segs:
        sel = (t > a) & (t <= b)
        ts, xs = t[sel], x[sel]
        bg = bgm.daily_background(ts, xs, w, BIN)
        day = (ts // bgm.DAY_MS) * bgm.DAY_MS
        m = pd.Series(bg["m"], index=bg["day_ms"]).reindex(day).to_numpy()
        out.append({"sat": sat, "channel": ch, "bg_window_days": w, "segment": name,
                    "n_judgeable_array": int((np.isfinite(xs) & np.isfinite(m)).sum())})
    return out


def candidate_tables(name, sats, sel, wp, ap, basis):
    """소스 1개의 표 후보(params/ 와 같은 형식). W·k·N 은 status UNDECIDED, note 에 근거를 적는다."""
    w2, a2 = copy.deepcopy(wp), copy.deepcopy(ap)
    for ch in C5:
        r = sel.loc[ch]
        note = (f"후보({sw.STATUS}, 소스 {name}): 채널 단독 최적 W{r.bg_window_days}·k{r.k}·N{r.gate_n}, "
                f"F1 {r.f1:.3f}, FP/유효 관측일 {r.fp_per_obs_day:.4f}")
        e = w2["watchpoints"][ch]
        e["bg_window_days"] = {"value": int(r.bg_window_days), "unit": "day", "status": "UNDECIDED", "note": note}
        e["k"] = {"value": int(r.k), "unit": "dimensionless", "status": "UNDECIDED", "note": note}
        e["quantum"]["note"] = "ATBD 사양(poes_io.quantum_spec)"
        e["quantum"]["value"] = poes_io.quantum_spec(ch)
    r = sel.loc["omni_p6"]
    a2["watchpoints"] = {"value": ["omni_p6"], "unit": None, "status": "UNDECIDED", "note": "C1 후보"}
    a2["gate_n"] = {"value": int(r.gate_n), "unit": "tick", "status": "UNDECIDED",
                    "note": f"후보({sw.STATUS}, 소스 {name}): omni_p6 단독 최적 N. C3/C5 의 N 은 조합 비교 뒤에 정함"}
    block = {**basis, "source": name, "sats": sats,
             "l1a_parquet_manifest_sha256": {s: poes_io.sha256_text(poes_io.l1a_parquet_dir(s) / "_l1a_parquet_manifest.json")
                                             for s in sats},
             "scores": {ch: {k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                             for k, v in sel.loc[ch, sw.KEYS + ["f1", "pod", "precision", "fp_per_obs_day"]].items()}
                        for ch in C5}}
    w2["candidate"], a2["candidate"] = block, block
    tbm.from_tables(w2, a2, "always_on_rule")              # 형식·floor 검사
    return w2, a2


def write_yaml(path, obj, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = header + yaml.safe_dump(obj, allow_unicode=True, sort_keys=False, default_flow_style=None, width=200)
    path.write_text(text, encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1, help="프로세스 수(결과에 영향 없음)")
    ap.add_argument("--sweep-dir", default=str(sw.OUT), help="code/lib/rule_sweep.py 출력 폴더(grid.csv 가 있는 곳)")
    args = ap.parse_args()
    t0 = time.time()
    sdir = Path(args.sweep_dir)
    OUT, CAND = sdir / "source_selection", sdir / "table_candidates"
    OUT.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(sdir / "grid.csv")
    grid = grid[grid["sat"] != "pooled"]
    channels = sorted(grid["channel"].unique(), key=sw.CHANNELS.index)
    segs = sw.dev_segments()
    refs = match.catalogue_refs(pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")), BIN)
    refs = refs[match.in_periods(refs["onset_ms"], [(a, b) for _, a, b in segs])].reset_index(drop=True)

    tabs = {g: group_table(grid, s, g) for g, s in {**GROUPS, POOLED5: sw.SOURCES}.items()}
    allg = pd.concat(tabs.values(), ignore_index=True)
    a = allg[allg["segment"] == "all"]
    best = sw.select(a, ["source", "channel"]).reset_index()
    nbest = sw.select(a, ["source", "channel", "gate_n"]).reset_index()

    with ProcessPoolExecutor(args.jobs) as ex:                 # 캐시를 먼저 만든다(같은 파일을 동시에 쓰지 않게)
        list(ex.map(sw._build_cache, [(s, c) for s in sw.SOURCES for c in channels]))

    # 고른 조합만 다시 돌려 탐지 지연 중앙값(그리고 TP·FP·FN 일치 확인)
    need = {}
    for df in (best, nbest):
        for r in df.itertuples():
            for s in {**GROUPS, POOLED5: sw.SOURCES}[r.source]:
                need[(s, r.channel, int(r.bg_window_days), int(r.k), int(r.gate_n))] = None
    with ProcessPoolExecutor(args.jobs) as ex:
        res = dict(ex.map(rerun_cell, [(*key, segs, refs) for key in need], chunksize=8))
    print(f"[select] 다시 돌린 조합 {len(res)}개 {time.time() - t0:.0f} s", flush=True)
    gsat = grid[grid["segment"] == "all"].set_index(["sat", "channel"] + sw.KEYS)
    mism = [k for k, v in res.items() if (v["tp"], v["fp"], v["fn"]) != tuple(gsat.loc[k, ["tp", "fp", "fn"]])]

    def delay(df):
        med = []
        for r in df.itertuples():
            offs = [o for s in {**GROUPS, POOLED5: sw.SOURCES}[r.source]
                    for o in res[(s, r.channel, int(r.bg_window_days), int(r.k), int(r.gate_n))]["offsets"]]
            med.append(float(np.median(offs)) if offs else np.nan)
        df["onset_offset_h_median"] = med
        return df

    cols = ["source", "channel"] + sw.KEYS + ["n_events", "tp", "fp", "fn", "pod", "precision", "far", "f1", "csi",
                                               "fp_per_obs_day", "onset_offset_h_median", "alert_occupancy_h",
                                               "alert_occupancy_frac", "tie_after_fp"]
    best, nbest = delay(best)[cols], delay(nbest)[cols]
    for name, _, _ in segs if len(segs) > 1 else []:        # 고른 조합의 덩어리별 F1·POD·FP율(덩어리가 여럿일 때)
        s = allg[allg["segment"] == name].set_index(["source", "channel"] + sw.KEYS)
        sel = s.reindex(list(best[["source", "channel"] + sw.KEYS].itertuples(index=False, name=None)))
        for m in ("n_events", "f1", "pod", "fp_per_obs_day"):
            best[f"{m}_{name}"] = sel[m].to_numpy()
    for df in (best, nbest):
        df.insert(0, "status", sw.STATUS)
        df["grid_edge"] = (df["gate_n"] == max(sw.N_GRID)) | df["bg_window_days"].isin([min(sw.W_GRID), max(sw.W_GRID)]) \
            | df["k"].isin([min(sw.K_GRID), max(sw.K_GRID)])
    best.to_csv(OUT / "source_best.csv", index=False, lineterminator="\n")
    nbest.to_csv(OUT / "n_best.csv", index=False, lineterminator="\n")

    # tick 점검
    exp = {n: (b - a) // BIN for n, a, b in segs}
    exp["all"] = sum(exp.values())
    gs = grid.copy()
    gs["n_ticks_expected"] = gs["segment"].map(exp)
    tick = gs.groupby(["sat", "channel", "bg_window_days", "segment"]).agg(
        n_ticks_min=("n_ticks", "min"), n_ticks_max=("n_ticks", "max"), n_ticks_expected=("n_ticks_expected", "first"),
        n_judgeable_min=("n_judgeable", "min"), n_judgeable_max=("n_judgeable", "max")).reset_index()
    with ProcessPoolExecutor(args.jobs) as ex:
        arr = [r for rows in ex.map(judgeable_cell, [(s, c, w, segs) for s in sw.SOURCES for c in channels
                                                     for w in sw.W_GRID]) for r in rows]
    arr = pd.DataFrame(arr)
    arr_all = arr.groupby(["sat", "channel", "bg_window_days"], as_index=False)["n_judgeable_array"].sum()
    arr = pd.concat([arr, arr_all.assign(segment="all")], ignore_index=True)
    tick = tick.merge(arr, on=["sat", "channel", "bg_window_days", "segment"], how="left")
    tick["ok"] = (tick["n_ticks_min"] == tick["n_ticks_expected"]) & (tick["n_ticks_max"] == tick["n_ticks_expected"]) \
        & (tick["n_judgeable_min"] == tick["n_judgeable_max"]) & (tick["n_judgeable_min"] == tick["n_judgeable_array"])
    tick.to_csv(OUT / "tick_check.csv", index=False, lineterminator="\n")

    # 소스별 히트맵(최적점 주변 평탄도)
    for g in GROUPS:
        d = OUT / "heatmaps" / g
        d.mkdir(parents=True, exist_ok=True)
        sw.plot_heatmaps(a[a["source"] == g], best[best["source"] == g].set_index("channel"), d,
                         label=f"source {g}", channels=channels)

    # 소스별 표 후보(params/ 는 그대로)
    tables = poes_io.load_tables()
    basis = {"status": sw.STATUS, "git": poes_io.git_info(), "grid": {"W": sw.W_GRID, "k": sw.K_GRID, "N": sw.N_GRID},
             "selection_rule": "F1 최고 → FP/유효 관측일 낮음 → N 작음 → W 짧음 → k 작음",
             "reference_set": "NOAA 카탈로그(개발 구간)", "label_files": None,
             "catalogue_csv_sha256": poes_io.sha256_text((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")),
             "grid_csv_sha256": poes_io.sha256_text(sdir / "grid.csv"),
             "split_sha256": poes_io.sha256_text((_EW / "sem2/data/splits/pretrain_test_period.json")),
             "core_sha256": poes_io.core_sha256(), "params_sha256": tables["sha256"],
             "c5_note": "C1/C3/C5 구성은 고정이다. C5 의 ele e3 는 순위가 아니라 Telescope ATBD 의 양성자 오염 근거로 "
                        "넣은 채널이다. 손라벨은 omni_p6 만 하고 나머지 채널은 입력으로만 쓴다."}
    for g, sats in GROUPS.items():
        sel = best[best["source"] == g].set_index("channel")
        w2, a2 = candidate_tables(g, sats, sel, tables["watchpoint"], tables["actionpoint"], basis)
        head = f"# 표 후보({sw.STATUS}, 소스 {g}). params/ 에는 자동으로 반영하지 않는다(결과를 확인한 뒤 직접 옮긴다).\n"
        write_yaml(CAND / g / "watchpoint_table.yaml", w2, head)
        write_yaml(CAND / g / "actionpoint_table_C1.yaml", a2, head)

    (OUT / "_select_manifest.json").write_text(json.dumps({
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "created_utc": datetime.now(timezone.utc).isoformat(), **basis,
        "groups": GROUPS, "n_reruns": len(res), "rerun_mismatch_vs_grid": [list(k) for k in mism],
        "tick_check_all_ok": bool(tick["ok"].all()), "c5_frozen": C5,
        "runtime_s": round(time.time() - t0, 1)}, indent=1, ensure_ascii=False, default=str),
        encoding="utf-8", newline="\n")
    show = best[best["channel"].isin(C5)][["source", "channel"] + sw.KEYS + ["f1", "pod", "precision", "fp_per_obs_day",
                                                                          "onset_offset_h_median", "grid_edge"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"[select] 재실행 불일치 {len(mism)}개, tick 점검 {bool(tick['ok'].all())}. {sw.STATUS} "
          f"{time.time() - t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
