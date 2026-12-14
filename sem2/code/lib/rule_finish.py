"""Write the closing tables of rule development (channel ranking, gate candidates, channel-combination comparison) from the rule sweep grid.
code/lib/rule_finish.py -- 규칙 개발 마무리 표(새 튜닝 없음).

  c  채널 순위표(22채널, IFC 제외, X = 0, results/rule_sweep_wkn/grid.csv 의 N = 1~6): 5기 합산, noaa 각 위성·합산,
     metop 각 위성·합산. 채널마다 N = 1~6 중 최고(선택 규칙)와 N = 2·3 고정 최고를 따로 둔다. 탐지 지연 중앙값은 고른
     조합만 코어로 다시 돌려 구한다(TP·FP·FN 이 grid 와 같은지도 확인). 단일 채널 순위로 다채널 효과를 주장하지 않는다.
  d  게이트 후보표(게이트 = omni_p6 단일 채널 규칙 C1): gated 모드에서 분류기 없이 돌려 게이트 열림
     (PRE_ALERT)만 본다. 소스별 기준선 W·k(results/rule_sweep_wkn 소스별 선택)를 고정하고 N = 1~6 마다 POD(열림이 begin±24h 안), 열림 비율
     (열림 tick ÷ 전체 tick), 유효 관측일당 열림 횟수, 열림 지연 중앙값(열림 − begin), 열림 중 SAA 태그 비율을 낸다.
     같은 N 에서 POD 가 가장 높은 W·k(동률이면 열림 비율 낮음 → W 짧음 → k 작음, 설명용 순서)와 그 열림 비율도 적는다.
     최장 열림 시간과 그 기간(NOMINAL->PRE_ALERT ~ PRE_ALERT->NOMINAL, 닫히지 않으면 구간 끝까지)도 적는다. 게이트는 현재 임계로
     판정한 FALSE 한 tick 이나 결측 3번째 tick 에서 닫힌다(actionpoint.py, 저장 임계를 쓰지 않음).
  e  C1/C3/C5 × OR/AND × N = 1~6 규칙 단독(always_on_rule, X = 0): 채널별 W·k 는 소스별 기준선으로 고정(튜닝 아님).
결과는 "카탈로그 기준 예비"다. W·k 격자는 code/lib/rule_sweep.py 와 같다.

출력: results/rule_finish/ (channel_rank.csv, gate_grid.csv, gate_candidates.csv, combo_eval.csv, rule_finish.xlsx,
      _rule_finish_manifest.json)
사용법(sem2/ 에서): python code/lib/rule_finish.py --jobs 20
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import match
import poes_io
import replay
from onboard_detector import tables as tbm
from onboard_detector.actionpoint import APConfig
from onboard_detector.step import ChannelParams, Detector

sw = importlib.import_module("rule_sweep")
sel = importlib.import_module("rule_select")
OUT = poes_io.HERE / "results" / "rule_finish"
GRID22 = poes_io.HERE / "results" / "rule_sweep_wkn" / "grid.csv"
BASE = poes_io.HERE / "results" / "rule_sweep_wkn" / "source_selection" / "source_best.csv"
STATUS = "카탈로그 기준 예비"
GROUPS = {"pooled5": sw.SOURCES, "noaa15": ["noaa15"], "noaa18": ["noaa18"], "noaa19": ["noaa19"],
          "noaa_all": ["noaa15", "noaa18", "noaa19"], "metop01": ["metop01"], "metop02": ["metop02"],
          "metop_all": ["metop01", "metop02"]}
COMBOS = {"C1": ["omni_p6"], "C3": ["omni_p6", "pro_tel0_p5", "pro_tel90_p5"], "C5": sel.C5}
GATE_CHANNELS = COMBOS["C1"]                  # gated 의 게이트는 omni_p6 단일 채널 규칙
BIN = poes_io.aggregation_params()[0]        # 집계 길이 [ms], 표의 bin_minutes


def ch_params(ch, w, k, tables):
    ratio = poes_io.sample_ratio(ch, tables)
    floor = poes_io.quantum_spec(ch) * tables["watchpoint"]["sample_interval_s"]["value"] * ratio / 900
    return ChannelParams(w, k, floor, ratio)


def run_segments(sat, params: dict, ap: APConfig, segs, tables):
    """여러 채널(같은 tick 격자) 검출기를 덩어리마다 새로 돌린다. 반환: [(덩어리, Recorder)]."""
    t = tbm.from_tables(tables["watchpoint"], tables["actionpoint"], "always_on_rule")
    aggs = {ch: poes_io.load_agg(sat, ch, tables) for ch in params}
    te = next(iter(aggs.values())).index.asi8 // 10**6
    out = []
    for name, a, b in segs:
        s = (te > a) & (te <= b)
        det = Detector(params, ap, t.bin_ms, t.nominal)
        out.append((name, replay.run_bins(det, te[s], {ch: aggs[ch]["mean"].to_numpy()[s] for ch in params},
                                          replay.Recorder(t.bin_ms))))
    return out


def gate_cell(args):
    """gated, 분류기 없음: 게이트 열림(NOMINAL->PRE_ALERT)을 경보처럼 채점한다. with_saa 면 열림 SAA 태그도."""
    sat, ch, w, k, n, segs, refs, with_saa = args
    tables = poes_io.load_tables()
    t = tbm.from_tables(tables["watchpoint"], tables["actionpoint"], "gated")
    ap = APConfig("gated", n, t.ap.alert_m, t.ap.combine, t.ap.alert_by)
    r = {"sat": sat, "channel": ch, "bg_window_days": w, "k": k, "gate_n": n, "n_ticks": 0, "n_open_ticks": 0,
         "n_opens": 0, "tp": 0, "fn": 0, "obs_days": 0.0, "offsets": [], "open_ms": [],
         "longest_open_h": 0.0, "longest_open_start_ms": None, "longest_open_end_ms": None}
    for (name, rec), (_, a, b) in zip(run_segments(sat, {ch: ch_params(ch, w, k, tables)}, ap, segs, tables), segs):
        opens = [tt for tt, ev, _ in rec.log if ev == "NOMINAL->PRE_ALERT"]
        cur = None
        for tt, ev, _ in rec.log + [(b, "END", None)]:            # 열림 구간(닫히지 않으면 구간 끝까지)
            if ev == "NOMINAL->PRE_ALERT":
                cur = tt
            elif cur is not None and ev in ("PRE_ALERT->NOMINAL", "END"):
                if (tt - cur) / 3_600_000 > r["longest_open_h"]:
                    r.update({"longest_open_h": (tt - cur) / 3_600_000, "longest_open_start_ms": cur, "longest_open_end_ms": tt})
                cur = None
        al = pd.DataFrame({"alert_id": np.arange(1, len(opens) + 1), "alert_ms": np.asarray(opens, dtype=np.int64),
                           "cleared_ms": np.nan})
        rr = refs[match.in_periods(refs["onset_ms"], [(a, b)])].reset_index(drop=True)
        _, ev, s = match.score(al, rr, "catalogue", rec.summary())
        r["n_ticks"] += rec.n_ticks
        r["n_open_ticks"] += rec.n_pre_alert_ticks
        r["n_opens"] += len(opens)
        r["tp"] += s["tp"]
        r["fn"] += s["fn"]
        r["obs_days"] += rec.summary()["obs_days"]
        r["offsets"] += ev.loc[ev["verdict"] == "TP", "onset_offset_h"].tolist()
        r["open_ms"] += opens
    r["n_open_saa"] = int(poes_io.saa_at(sat, np.asarray(r["open_ms"], dtype=np.int64) - n * BIN)["in_saa"].sum()) \
        if with_saa and r["open_ms"] else None
    del r["open_ms"]
    return r


def combo_cell(args):
    """C1/C3/C5 × OR/AND × N, 채널별 W·k 고정, always_on_rule, X = 0."""
    sat, source, combo, combine, n, wk, segs, refs = args
    tables = poes_io.load_tables()
    params = {ch: ch_params(ch, *wk[ch], tables) for ch in COMBOS[combo]}
    ap = APConfig("always_on_rule", n, 4, combine)
    out = {"source": source, "sat": sat, "combo": combo, "combine": combine, "gate_n": n, "tp": 0, "fp": 0, "fn": 0,
           "obs_days": 0.0, "n_ticks": 0, "n_alert_ticks": 0, "offsets": []}
    for (name, rec), (_, a, b) in zip(run_segments(sat, params, ap, segs, tables), segs):
        rr = refs[match.in_periods(refs["onset_ms"], [(a, b)])].reset_index(drop=True)
        _, ev, s = match.score(rec.alerts(), rr, "catalogue", rec.summary())
        for key in ("tp", "fp", "fn", "obs_days"):
            out[key] += s[key]
        out["n_ticks"] += rec.n_ticks
        out["n_alert_ticks"] += rec.n_alert_ticks
        out["offsets"] += ev.loc[ev["verdict"] == "TP", "onset_offset_h"].tolist()
    return out


def agg_gate(df, sats):
    g = df[df["sat"].isin(sats)]
    keys = ["channel", "bg_window_days", "k", "gate_n"]
    s = g.groupby(keys).agg(n_ticks=("n_ticks", "sum"), n_open_ticks=("n_open_ticks", "sum"), n_opens=("n_opens", "sum"),
                            tp=("tp", "sum"), fn=("fn", "sum"), obs_days=("obs_days", "sum"),
                            offsets=("offsets", lambda v: [o for x in v for o in x])).reset_index()
    lo = g.sort_values("longest_open_h", ascending=False).groupby(keys).head(1)[
        keys + ["sat", "longest_open_h", "longest_open_start_ms", "longest_open_end_ms"]]
    s = s.merge(lo.rename(columns={"sat": "longest_open_sat"}), on=keys, how="left")
    s["pod"] = s["tp"] / (s["tp"] + s["fn"])
    s["open_frac"] = s["n_open_ticks"] / s["n_ticks"]
    s["opens_per_obs_day"] = s["n_opens"] / s["obs_days"]
    s["open_delay_h_median"] = [float(np.median(o)) if o else np.nan for o in s["offsets"]]
    return s.drop(columns="offsets")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1, help="프로세스 수(결과에 영향 없음)")
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tables = poes_io.load_tables()
    segs = sw.dev_segments()
    refs = match.catalogue_refs(pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")), BIN)
    refs = refs[match.in_periods(refs["onset_ms"], [(a, b) for _, a, b in segs])].reset_index(drop=True)

    # c: 22채널 순위표
    g22 = pd.read_csv(GRID22)
    g22 = g22[g22["sat"] != "pooled"]
    if sorted(g22["gate_n"].unique()) != sw.N_GRID:
        sys.exit(f"[finish] 22채널 grid 의 N 이 {sorted(g22['gate_n'].unique())} (N = 1~6 이어야 함)")
    tabs = pd.concat([sel.group_table(g22, s, g) for g, s in GROUPS.items()], ignore_index=True)
    a22 = tabs[tabs["segment"] == "all"]
    picks = {"best": sw.select(a22, ["source", "channel"]).reset_index()}
    for n in (2, 3):
        picks[f"N{n}"] = sw.select(a22[a22["gate_n"] == n], ["source", "channel"]).reset_index()
    need = {(s, r.channel, int(r.bg_window_days), int(r.k), int(r.gate_n))
            for df in picks.values() for r in df.itertuples() for s in GROUPS[r.source]}
    with ProcessPoolExecutor(args.jobs) as ex:
        res = dict(ex.map(sel.rerun_cell, [(*key, segs, refs) for key in need], chunksize=8))
    gsat = g22[g22["segment"] == "all"].set_index(["sat", "channel"] + sw.KEYS)
    mism = [k for k, v in res.items() if (v["tp"], v["fp"], v["fn"]) != tuple(gsat.loc[k, ["tp", "fp", "fn"]])]
    rank = None
    for tag, df in picks.items():
        med = [float(np.median(o)) if (o := [x for s in GROUPS[r.source] for x in res[(s, r.channel, int(r.bg_window_days),
                                                                                      int(r.k), int(r.gate_n))]["offsets"]])
               else np.nan for r in df.itertuples()]
        d = df[["source", "channel"] + sw.KEYS + ["f1", "pod", "precision", "fp_per_obs_day", "alert_occupancy_frac"]].copy()
        d["onset_offset_h_median"] = med
        d = d.rename(columns={c: f"{tag}_{c}" for c in d.columns if c not in ("source", "channel")})
        rank = d if rank is None else rank.merge(d, on=["source", "channel"])
    rank["rank_best"] = rank.groupby("source")["best_f1"].rank(ascending=False, method="min").astype(int)
    rank = rank.sort_values(["source", "rank_best"])
    rank.insert(0, "status", STATUS)
    rank.to_csv(OUT / "channel_rank.csv", index=False, lineterminator="\n")
    print(f"[finish] 순위표 재실행 {len(res)}개, grid 불일치 {len(mism)}개 {time.time() - t0:.0f} s", flush=True)

    # d: 게이트 후보표(게이트 채널, 전체 W·k 격자에서 게이트 열림)
    base = pd.read_csv(BASE)
    gbase = base[base["channel"].isin(GATE_CHANNELS)]
    cells = [(s, c, w, k, n, segs, refs, False) for s in sw.SOURCES for c in GATE_CHANNELS for w in sw.W_GRID
             for k in sw.K_GRID for n in sw.N_GRID]
    with ProcessPoolExecutor(args.jobs) as ex:
        gate = pd.DataFrame(list(ex.map(gate_cell, cells, chunksize=8)))
    bkeys = {(r.channel, int(r.bg_window_days), int(r.k)) for r in gbase.itertuples()}
    saa_cells = [(s, c, w, k, n, segs, refs, True) for (c, w, k) in bkeys for s in sw.SOURCES for n in sw.N_GRID]
    with ProcessPoolExecutor(min(args.jobs, 8)) as ex:
        saa = pd.DataFrame(list(ex.map(gate_cell, saa_cells, chunksize=4)))
    gate.drop(columns="offsets").assign(status=STATUS).to_csv(OUT / "gate_grid.csv", index=False, lineterminator="\n")
    rows = []
    for src, sats in GROUPS.items():
        if src not in set(gbase["source"]):
            continue
        ag = agg_gate(gate, sats)
        sg = saa[saa["sat"].isin(sats)].groupby(["channel", "bg_window_days", "k", "gate_n"])[["n_opens", "n_open_saa"]].sum()
        for r in gbase[gbase["source"] == src].itertuples():
            for n in sw.N_GRID:
                b = ag[(ag["channel"] == r.channel) & (ag["bg_window_days"] == r.bg_window_days) & (ag["k"] == r.k)
                       & (ag["gate_n"] == n)].iloc[0]
                cand = ag[(ag["channel"] == r.channel) & (ag["gate_n"] == n)].sort_values(
                    ["pod", "open_frac", "bg_window_days", "k"], ascending=[False, True, True, True]).iloc[0]
                key = (r.channel, r.bg_window_days, r.k, n)
                rows.append({"source": src, "channel": r.channel, "gate_n": n, "base_W": r.bg_window_days, "base_k": r.k,
                             "pod": b.pod, "open_frac": b.open_frac, "opens_per_obs_day": b.opens_per_obs_day,
                             "open_delay_h_median": b.open_delay_h_median,
                             "open_saa_frac": sg.loc[key, "n_open_saa"] / sg.loc[key, "n_opens"] if sg.loc[key, "n_opens"] else np.nan,
                             "longest_open_h": b.longest_open_h, "longest_open_sat": b.longest_open_sat,
                             "longest_open_start_utc": match.iso(b.longest_open_start_ms) if pd.notna(b.longest_open_start_ms) else "",
                             "longest_open_end_utc": match.iso(b.longest_open_end_ms) if pd.notna(b.longest_open_end_ms) else "",
                             "podmax_W": cand.bg_window_days, "podmax_k": cand.k, "podmax_pod": cand.pod,
                             "podmax_open_frac": cand.open_frac, "podmax_opens_per_obs_day": cand.opens_per_obs_day})
    gc = pd.DataFrame(rows)
    gc.insert(0, "status", STATUS)
    gc.to_csv(OUT / "gate_candidates.csv", index=False, lineterminator="\n")
    print(f"[finish] 게이트 표 {time.time() - t0:.0f} s", flush=True)

    # e: C1/C3/C5 × OR/AND × N
    ccells = []
    for src, sats in GROUPS.items():
        bs = base[base["source"] == src].set_index("channel")
        if bs.empty:
            continue
        wk = {c: (int(bs.loc[c, "bg_window_days"]), int(bs.loc[c, "k"])) for c in sel.C5}
        for combo in COMBOS:
            for combine in (["OR"] if combo == "C1" else ["OR", "AND"]):
                for n in sw.N_GRID:
                    ccells += [(s, src, combo, combine, n, wk, segs, refs) for s in sats]
    with ProcessPoolExecutor(args.jobs) as ex:
        cr = pd.DataFrame(list(ex.map(combo_cell, ccells, chunksize=4)))
    ce = []
    for (src, combo, combine, n), g in cr.groupby(["source", "combo", "combine", "gate_n"]):
        tp, fp, fn, od = g["tp"].sum(), g["fp"].sum(), g["fn"].sum(), g["obs_days"].sum()
        offs = [o for x in g["offsets"] for o in x]
        ce.append({"source": src, "combo": combo, "combine": combine, "gate_n": n, "tp": tp, "fp": fp, "fn": fn,
                   **match.event_metrics(tp, fp, fn, od), "onset_offset_h_median": float(np.median(offs)) if offs else np.nan,
                   "alert_occupancy_frac": g["n_alert_ticks"].sum() / g["n_ticks"].sum()})
    ce = pd.DataFrame(ce)
    ce.insert(0, "status", STATUS)
    ce.to_csv(OUT / "combo_eval.csv", index=False, lineterminator="\n")

    with pd.ExcelWriter(OUT / "rule_finish.xlsx", engine="openpyxl") as xw:
        rank.to_excel(xw, sheet_name="channel_rank", index=False)
        gc.to_excel(xw, sheet_name="gate_candidates", index=False)
        ce.to_excel(xw, sheet_name="combo_eval", index=False)
    (OUT / "_rule_finish_manifest.json").write_text(json.dumps({
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(),
        "core_sha256": poes_io.core_sha256(), "tables_sha256": tables["sha256"], "status": STATUS,
        "inputs": {"grid22": str(GRID22.relative_to(poes_io.HERE)), "grid22_sha256": poes_io.sha256_text(GRID22),
                   "baseline": str(BASE.relative_to(poes_io.HERE)), "baseline_sha256": poes_io.sha256_text(BASE)},
        "ifc": "교정 표본은 평균에서 뺌(대기 상한 25 s)", "groups": GROUPS, "combos": COMBOS,
        "gate": "gated 모드, 분류기 없음: 열림 = NOMINAL->PRE_ALERT, 열림 비율 = PRE_ALERT tick ÷ 전체 tick",
        "podmax_order": "POD 높음 → 열림 비율 낮음 → W 짧음 → k 작음(설명용)",
        "rank_rerun_mismatch": [list(k) for k in mism], "runtime_s": round(time.time() - t0, 1)},
        indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")
    print(f"-> {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
