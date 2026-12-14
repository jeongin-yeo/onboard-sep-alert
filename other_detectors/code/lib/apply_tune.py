"""Apply the final operating points unchanged, and a Rule-only tuning grid, to any detector's 15-minute tick parquet and score against the NOAA SEP list.
다른 검출기 공통 시험: 15분 tick 자료에 (1) 최종 운용점(Jetson 묶음)을 그대로, (2) Rule 운용점만 격자로 조정해 적용.

목적: 개발한 판정 코어(배경·Rule·상태기계·TCN)를 그대로 두고 운용점 파라미터만 바꾸면 다른 검출기에도 쓸 수 있는지 본다.
입력: 검출기마다 만든 15분 tick parquet(t_end_ms + 채널 열, 값 #/s, 결측 NaN). 빈 bin 은 이 스크립트가 NaN 으로 채워 격자를 잇는다.
(1) 그대로: 묶음(sem2/data/bundles/consecutive)의 always_on_rule·always_on_classifier·gated 표와 deploy.pt, 채널은 묶음의 omni_p6 자리에.
(2) Rule 조정(결과를 보기 전에 고정한 격자): k ∈ {0.5, 1, 1.5, 2, 3}, 진입·해제 연속 tick N ∈ {3, 4, 5, 6, 8}(진입 = 해제),
    log 배경 s 하한 ∈ {없음, 0.05, 0.1} dex(코어의 z 하한 0.05 dex 와 그 두 배). 배경(log median/MAD, W 1일, 3/4)은 그대로.
    자료가 듬성듬성한 검출기(큐브위성)는 하루 배경 유효 tick 비율(--bg-fracs, 설계 3/4)도 격자에 넣는다(SAMPEX 조정과 같은 방식,
    코어 파일은 그대로, 이 프로세스 안에서만 background.MIN_VALID_FRACTION 을 바꿈). 그대로 적용(1)은 늘 설계 3/4.
    선택: NOAA SPE 목록 F1 최대(같은 기간에서 고르고 채점하므로 낙관적인 값; 손라벨 없음). 상위 5개도 남긴다.
채점: NOAA SWPC SEP 목록(sem2/data/catalogue/sep_page_20260930.html)의 자료 기간 항목, ±24 h 일대일(match·operating 그대로).
  NOAA 목록은 정지궤도 >10 MeV ≥10 pfu 기준이라 다른 궤도·에너지의 작은 사건은 FP 로 셈해질 수 있다.
load_ticks()·catalogue()·tables()·run() 은 다른 스크립트(uni, gap_eval, gap_cubesat, code/0_data/17_unify.py)도 불러 쓴다.
Usage (from other_detectors/):
  python code/lib/apply_tune.py --ticks <parquet> --name <이름> --channels A,B [--start 2001-01-01] [--end 2026-10-01]
         [--asis-modes always_on_rule,always_on_classifier,gated] [--no-tune] [--out-root <폴더>]
Output: <out-root>/<이름>/{asis.csv, tune_grid_<ch>.csv, tune_best.csv, alerts.csv, noaa_sep_catalogue.csv, manifest.json}
        (--out-root 를 주지 않으면 other_detectors/<이름의 첫 '_' 앞부분>/results/<이름>/)
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import dataclasses
import importlib
import itertools
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
for _p in (str(HERE), str(ACTA)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import match, poes_io  # noqa: E402
from operating import Replay, prepare_refs, score_arrays, pool  # noqa: E402
from onboard_detector import tables as tbm, classifier as clm, rule as rule_mod, background as bgm  # noqa: E402
from onboard_detector.step import Detector  # noqa: E402
from onboard_detector.actionpoint import ALERT  # noqa: E402

BUNDLE = (_EW / "sem2/data/bundles/consecutive")
CAT_HTML = ACTA / "data" / "catalogue" / "sep_page_20260930.html"
SLOT = "omni_p6"
BIN_MS = 900_000
GRID_K = [0.5, 1.0, 1.5, 2.0, 3.0]
GRID_N = [3, 4, 5, 6, 8]
GRID_SF = [None, 0.05, 0.1]
_ORIG_THR = rule_mod.threshold
_SF = {"v": None}


def _thr(m, s, k, floor, space="linear", offset_min=0.0):   # 코어 v4 서명(offset_min)을 그대로 넘긴다
    f = _SF["v"]
    if f is not None and space == "log10" and s == s:
        s = max(s, f)
    return _ORIG_THR(m, s, k, floor, space, offset_min)


rule_mod.threshold = _thr                      # s 하한(_SF) 이 None 이면 원래 함수와 같음


def load_ticks(path, start, end):
    d = pd.read_parquet(path).sort_values("t_end_ms").drop_duplicates("t_end_ms")
    lo = max(int(d.t_end_ms.min()), int(pd.Timestamp(start, tz="UTC").value // 10**6)) if start else int(d.t_end_ms.min())
    hi = min(int(d.t_end_ms.max()), int(pd.Timestamp(end, tz="UTC").value // 10**6)) if end else int(d.t_end_ms.max())
    lo = (lo + BIN_MS - 1) // BIN_MS * BIN_MS
    grid = np.arange(lo, hi + 1, BIN_MS, dtype=np.int64)
    return d.set_index("t_end_ms").reindex(grid), grid


def catalogue(t0, t1, out_csv):
    b = importlib.import_module("catalogue_build")
    full, _ = b.parse_html(CAT_HTML.read_text(encoding="utf-8"))
    lo, hi = pd.Timestamp(t0, unit="ms", tz="UTC"), pd.Timestamp(t1, unit="ms", tz="UTC")
    cat = full[(full.begin_time >= lo) & (full.begin_time < hi)].reset_index(drop=True)
    cat.insert(0, "catalogue_id", range(1, len(cat) + 1))
    out = cat.copy()
    for c in ("begin_time", "max_time", "flare_time"):
        out[c] = out[c].map(lambda t: t.isoformat() if pd.notna(t) else "")
    tmp = out_csv.with_name(f"{out_csv.stem}.{os.getpid()}.tmp")
    out.to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n")
    refs = match.catalogue_refs(pd.read_csv(tmp), BIN_MS).assign(end_ms=np.nan)
    os.replace(tmp, out_csv)
    return refs


def tables(mode, k=None, n=None):
    w = poes_io.load_tables(BUNDLE / mode / "watchpoint_table.yaml", BUNDLE / mode / f"actionpoint_table_{mode}.yaml")
    tb = tbm.from_tables(w["watchpoint"], w["actionpoint"], mode)
    if k is not None:
        tb.channels[SLOT] = dataclasses.replace(tb.channels[SLOT], k=float(k))
    if n is not None:
        tb.ap = dataclasses.replace(tb.ap, gate_n=int(n), release_n=int(n))
    return tb


def run(tb, mode, t_end, x, net=None):
    clf = None
    if mode != "always_on_rule":
        import tcn
        if net is None:
            net, meta = tcn.load(BUNDLE / mode / "deploy.pt")
        else:
            net, meta = net
        clf = clm.from_tables(tcn.TorchModel(net), tb, meta)
    det = Detector(tb.channels, tb.ap, tb.bin_ms, tb.nominal, classifier=clf, watchpoints=tb.watchpoints, classifier_inputs=tb.classifier_inputs)
    n = len(t_end)
    thr = np.full(n, np.nan)
    state = np.empty(n, dtype=object)
    starts, ends, prev = [], [], None
    for i in range(n):
        tk = det.step_tick(int(t_end[i]), {SLOT: float(x[i])})
        thr[i], state[i] = tk.channels[SLOT].threshold, tk.ap.state
        if tk.ap.state == ALERT and prev != ALERT:
            starts.append(i)
        if "ALERT_CLEARED" in tk.ap.events:
            ends.append(i)
        prev = tk.ap.state
    if len(ends) < len(starts):
        ends.append(n)
    p = np.full(n, np.nan)
    if clf is not None:
        idx = np.searchsorted(t_end, np.fromiter(clf.probs.keys(), np.int64))
        p[idx] = np.fromiter(clf.probs.values(), float)
    gate = np.isin(state, ["PRE_ALERT", "ALERT"]) if mode == "gated" else np.zeros(n, bool)
    return dict(starts=np.asarray(starts, int), ends=np.asarray(ends, int), thr=thr, p=p, state=state, gate=gate,
                n_infer=int(clf.n_infer) if clf is not None else 0)


def scored(r, te, x, mode, refs, exc, period):
    rep = Replay(te, x, r["thr"], r["p"])
    P = pool([score_arrays(rep, r["starts"], r["ends"], [], refs, exc, period)], "ai" if mode == "always_on_classifier" else "fsm")
    return {"n_alerts": int(len(r["starts"])), "tp": P["tp"], "fp": P["fp"], "fn": P["fn"], "f1": P["strict_f1"], "pod": P["strict_pod"],
            "far": P["strict_far"], "fp_per_day": P["strict_fp_per_obs_day"], "delay_med_h": P["delays_median_h"],
            "alert_frac": P["alert_occupancy_frac"], "gate_open": float(r["gate"].mean()), "infer_frac": r["n_infer"] / len(te)}


def alert_rows(r, te, x, refs, tag):
    pairs = match.match_onsets(te[r["starts"]], refs.onset_ms.to_numpy(np.int64), int(match.TOL_H * match.H_MS))
    out = []
    for i, (a, b) in enumerate(zip(r["starts"], r["ends"])):
        j = pairs.get(i)
        out.append({**tag, "start_utc": pd.Timestamp(int(te[a]), unit="ms", tz="UTC").isoformat(),
                    "end_utc": pd.Timestamp(int(te[min(b, len(te) - 1)]), unit="ms", tz="UTC").isoformat(),
                    "catalogue_id": int(refs.ref_id.iloc[j]) if j is not None else None, "x_at_start": float(x[a])})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--channels", required=True)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--asis-modes", default="always_on_rule,always_on_classifier,gated")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--grid-k", default=None, help="k 격자를 바꿀 때, 예: 3,4,5,7(기본 격자 끝에서 고른 경우의 넓힌 격자)")
    ap.add_argument("--grid-n", default=None)
    ap.add_argument("--grid-sf", default=None, help="s 하한 격자, none 은 하한 없음")
    ap.add_argument("--bg-fracs", default="3/4", help="하루 배경 유효 tick 비율 격자, 예: 3/4,1/2,1/4,1/8")
    ap.add_argument("--out-root", default=None, help="결과 상위 폴더(기본: ticks 파일이 있는 검출기 폴더의 results)")
    a = ap.parse_args()
    global GRID_K, GRID_N, GRID_SF
    if a.grid_k:
        GRID_K = [float(v) for v in a.grid_k.split(",")]
    if a.grid_n:
        GRID_N = [int(v) for v in a.grid_n.split(",")]
    if a.grid_sf:
        GRID_SF = [None if v == "none" else float(v) for v in a.grid_sf.split(",")]
    import torch
    torch.set_num_threads(1)
    tpath = Path(a.ticks).resolve()
    out = Path(a.out_root) if a.out_root else MULTI / a.name.split("_")[0] / "results"
    out = out / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d, te = load_ticks(tpath, a.start, a.end)
    period = (int(te[0]), int(te[-1]))
    refs, exc = prepare_refs(catalogue(period[0], period[1], out / "noaa_sep_catalogue.csv"), period)
    print(f"{a.name}: ticks {len(te)} {pd.Timestamp(period[0], unit='ms')} ~ {pd.Timestamp(period[1], unit='ms')}, NOAA {len(refs)}", flush=True)
    asis, best, alerts = [], [], []
    for ch in a.channels.split(","):
        x = d[ch].to_numpy(np.float64)
        base = {"name": a.name, "channel": ch, "n_ticks": int(len(te)), "valid_frac": float(np.isfinite(x).mean()), "n_cat": int(len(refs))}
        for mode in [m for m in a.asis_modes.split(",") if m]:
            _SF["v"] = None
            bgm.MIN_VALID_FRACTION = (3, 4)
            r = run(tables(mode), mode, te, x)
            row = {**base, "mode": mode, **scored(r, te, x, mode, refs, exc, period), "seconds": round(time.time() - t0, 1)}
            asis.append(row)
            alerts += alert_rows(r, te, x, refs, {"channel": ch, "set": f"asis_{mode}"})
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False), flush=True)
            pd.DataFrame(asis).to_csv(out / "asis.csv", index=False, lineterminator="\n")
        if a.no_tune:
            continue
        grid = []
        bgf = [tuple(int(v) for v in f.split("/")) for f in a.bg_fracs.split(",")]
        for k, n, sf, gf in itertools.product(GRID_K, GRID_N, GRID_SF, bgf):
            _SF["v"] = sf
            bgm.MIN_VALID_FRACTION = gf
            r = run(tables("always_on_rule", k, n), "always_on_rule", te, x)
            grid.append({**base, "k": k, "n": n, "s_floor": sf, "bg_frac": f"{gf[0]}/{gf[1]}", "bg_valid": float(np.isfinite(r["thr"]).mean()),
                         **scored(r, te, x, "always_on_rule", refs, exc, period)})
        _SF["v"] = None
        g = pd.DataFrame(grid).sort_values(["f1", "pod"], ascending=False)
        g.to_csv(out / f"tune_grid_{ch}.csv", index=False, lineterminator="\n")
        b = g.iloc[0].to_dict()
        best.append({**b, "rank": 1})
        _SF["v"] = None if pd.isna(b["s_floor"]) else float(b["s_floor"])
        bgm.MIN_VALID_FRACTION = tuple(int(v) for v in b["bg_frac"].split("/"))
        r = run(tables("always_on_rule", b["k"], int(b["n"])), "always_on_rule", te, x)
        _SF["v"] = None
        bgm.MIN_VALID_FRACTION = (3, 4)
        alerts += alert_rows(r, te, x, refs, {"channel": ch, "set": "tuned_rule"})
        print(json.dumps({"tuned": ch, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items() if k in
                                          ("k", "n", "s_floor", "bg_frac", "f1", "pod", "far", "n_alerts", "alert_frac")}}, ensure_ascii=False), flush=True)
        pd.DataFrame(best).to_csv(out / "tune_best.csv", index=False, lineterminator="\n")
    pd.DataFrame(alerts).to_csv(out / "alerts.csv", index=False, lineterminator="\n")
    man = {"created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(), "core_sha256": poes_io.core_sha256(),
           "argv": [sys.executable, *sys.argv], "ticks": str(tpath), "ticks_sha256": poes_io.sha256_text(tpath) if hasattr(poes_io, "sha256_text") else None,
           "period_utc": [str(pd.Timestamp(v, unit="ms")) for v in period], "n_cat": int(len(refs)), "excluded_boundary": int(len(exc)),
           "grid": {"k": GRID_K, "n": GRID_N, "s_floor": GRID_SF, "bg_frac": a.bg_fracs}, "seconds": round(time.time() - t0, 1)}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
