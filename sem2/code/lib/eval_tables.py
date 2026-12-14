"""Build the operating-point comparison table: pick settings on the source OOF grids and score them on source OOF and Metop-C.

Operational form: gated = latch only, no end constraint, no partial search.
Settings: entry = release (v1 form: N_end = N_start, M_end = M_start, tau_end = tau_start via the v1 path) and
split entry/release (full grid), both chosen on source OOF from results/full_grid_1014/grid (no retraining).
Scorings: h = hand one-to-one, r = hand with in-event re-alerts removed, s = hand without small events, c = catalogue.
  small event = intensity < EDGE (the lowest tertile edge of the hand-labelled event intensities, fixed before the test);
  small events are dropped from the reference set BEFORE matching (the remaining events are matched again),
  alerts not matched to a kept event but starting inside a small event (and not inside a kept event) are dropped.
Each scoring row carries its own counts n_tp / n_fp / n_fn (the tp / fp / fn columns stay the h counts).
infer = actual inference fraction (ticks where the TCN ran = gate open and a complete input window) / ticks;
  call = gate-open fraction (not the inference count).
Periods: source OOF 2013-2018 (FSM: whole-period replay), metop03 2019-01-01 ~ 2026-09-30 (detector runs from launch;
  events within 24 h of either boundary are excluded, as in the main period).
Input: results/full_grid_1014/grid/*.parquet (sweep_full.py)
Output: results/full_grid_1014/tables_1015b.csv
Usage (from sem2/): python code/lib/eval_tables.py [workers]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json, sys, time
import numpy as np
import pandas as pd
import sweep_full as S
import finalize as FZ
import match

GRID = S.OUT / "grid"
EDGE = 1.2                         # small-event cutoff: event intensity (in-event / pre-onset 24-h median) below this
TOL = int(match.TOL_H * match.H_MS)


def with_small(refs, t, x):
    r = refs.copy()
    inten = S.tr8.event_intensity(r, t, x)
    r["small"] = np.isfinite(inten) & (inten < EDGE)
    return r


def score_small(rep, starts, refs, excluded, period):
    t = rep.t
    times = t[starts]
    keep = np.ones(len(times), dtype=bool)
    if period is not None:
        keep &= (times > period[0]) & (times <= period[1])
    for e in excluded:
        keep &= np.abs(times - e) > TOL
    times = times[keep]
    on = refs.onset_ms.to_numpy(dtype=np.int64); off = refs.end_ms.to_numpy(dtype=float)
    small = refs.small.to_numpy(dtype=bool)
    pairs = match.match_onsets(times, on[~small], TOL)          # 큰 이벤트만으로 다시 매칭
    tp, fp, dropped = len(pairs), 0, 0
    for i, a in enumerate(times):
        if i in pairs:
            continue
        inside = (on <= a) & (a <= off)
        if inside.any() and not (inside & ~small).any():
            dropped += 1
        else:
            fp += 1
    return tp, fp, int((~small).sum()) - tp, dropped


def evaluate(parts, c, runner=None):
    """parts: list of (rep, hand_with_small, ex_h, cat, ex_c, period). Returns {scoring: metrics}."""
    runner = runner or S.run_cfg
    mh, mc, sm = [], [], [0, 0, 0, 0]
    for rep, hand, exh, cat, exc, period in parts:
        a, b, g = runner(rep, c)
        mh.append(S.score_arrays(rep, a, b, g, hand, exh, period))
        mc.append(S.score_arrays(rep, a, b, g, cat, exc, period))
        sm = [u + v for u, v in zip(sm, score_small(rep, a, hand, exh, period))]
    pmode = "ai" if c["mode"] == "ai" else "fsm"
    H, C = S.pool(mh, pmode), S.pool(mc, pmode)
    days = H["obs_days"]
    out = {}
    for sc, m, pre in (("h", H, "strict"), ("r", H, "realert_excluded"), ("c", C, "strict")):
        nfp = m["fp"] - (m["in_event_realert"] if sc == "r" else 0)
        out[sc] = dict(f1=m[pre + "_f1"], pod=m[pre + "_pod"], far=m[pre + "_far"], fpd=m[pre + "_fp_per_obs_day"],
                       n_tp=m["tp"], n_fp=nfp, n_fn=m["fn"])
    ms = match.event_metrics(sm[0], sm[1], sm[2], days)
    out["s"] = dict(f1=ms["f1"], pod=ms["pod"], far=ms["far"], fpd=ms["fp_per_obs_day"], dropped_alerts=sm[3],
                    n_tp=sm[0], n_fp=sm[1], n_fn=sm[2])
    common = dict(tp=H["tp"], fp=H["fp"], fn=H["fn"], realert=H["in_event_realert"], outside_fp=H["outside_event_fp"],
                  d1=H["delays_median_h"], d2=C["delays_median_h"], call=H["ai_call_frac"],
                  infer=(H["n_infer"] / H["n_ticks"] if H["n_ticks"] else np.nan) if c["mode"] != "fsm" else 0.0)
    return out, common


def test_period():
    a = int(pd.Timestamp(S.tr8.RUN_START, tz="UTC").value // 10**6)
    b = S.tr8.periods(False)["main"][1]
    return (a, b)


def src_parts(source, basis, seed, with_p=True):
    out = []
    for sat, (rep, hand, cat) in zip(S.sel.TRAIN_SOURCES[source], S.src_inputs(source, basis, seed, with_p=with_p)):
        t, x, _, _ = S.src_raw(sat)
        out.append((rep, with_small(hand, t, x), np.empty(0, np.int64), cat, np.empty(0, np.int64), None))
    return out


def test_parts(source, basis, seed, rep=None):
    if rep is None:                                             # rep 를 받으면 저장된 체크포인트 확률을 읽지 않는다
        rep = S.test_inputs(source, basis, seed)[0]
    period = test_period()
    refs = S.tr8.reference_sets(S.TEST_LABEL, S.BIN)[0]
    hand, exh = S.prepare_refs(refs["hand_labels"], period)
    cat, exc = S.prepare_refs(S.catalogue_all(), period)
    return [(rep, with_small(hand, rep.t, rep.x), exh, cat, exc, period)]


def rows_for(source, basis, seed, setting, mode, c, src, tst, runner=None, extra=None):
    rows = []
    for where, parts in (("src", src), ("test", tst)):
        out, common = evaluate(parts, c, runner)
        for sc, m in out.items():
            rows.append({"source": source, "basis": basis, "seed": seed, "setting": setting, **c, "where": where,
                         "scoring": sc, **m, **common, **(extra or {})})
    return rows


KEYS = ["gc", "ns", "ne", "ms", "me", "ts", "te"]


def mean_pick(grids):
    """one combination for all seeds: max mean source OOF F1 over seeds -> mean FP/obs day -> usual order."""
    g = pd.concat([d.assign(_seed=i) for i, d in enumerate(grids)])
    m = g.groupby(KEYS + ["mode"], dropna=False)[["strict_f1", "strict_fp_per_obs_day"]].mean().reset_index()
    return FZ.cfg_of(FZ.pick(m, "strict_f1", "strict_fp_per_obs_day"))


def job(args):
    source, basis = args
    rows = []
    g = pd.read_parquet(GRID / f"fsm_{source}_{basis}.parquet")
    f1c, fpc = ("cat_strict_f1", "cat_strict_fp_per_obs_day") if basis == "catalogue" else ("strict_f1", "strict_fp_per_obs_day")
    src, tst = src_parts(source, basis, 0, with_p=False), test_parts(source, basis, 0, rep=S.test_inputs(source, basis, 0, with_p=False)[0])
    fsm = {}
    for setting, d in (("entry_eq_release", g[g.ns == g["ne"]]), ("split", g)):
        fsm[setting] = FZ.cfg_of(FZ.pick(d, f1c, fpc))
        rows += rows_for(source, basis, -1, setting, "fsm", fsm[setting], src, tst)
    tag = S.model_tag(source, basis) or "cat"
    ga = [pd.concat([pd.read_parquet(GRID / f"ai_{source}_{tag}_s{sd}_m{m}.parquet") for m in S.COUNTS]) for sd in (0, 1, 2)]
    gg = [pd.concat([pd.read_parquet(GRID / f"gated_{source}_{basis}_s{sd}_latch_n{n}.parquet") for n in S.COUNTS]) for sd in (0, 1, 2)]
    sel = {}
    for mode, gs in (("ai", ga), ("gated", gg)):
        for setting in ("entry_eq_release", "split"):
            f = (lambda d: d[(d.te < 0) & (d.me == d.ms)]) if setting == "entry_eq_release" else (lambda d: d)
            sel[(mode, setting)] = mean_pick([f(d) for d in gs])
    for setting in ("entry_eq_release", "split"):        # merged: FSM best gate (N_start) + AI best (M, tau), latch
        a, fz = sel[("ai", setting)], fsm[setting]
        sel[("merged", setting)] = dict(mode="gated", gc="latch", ns=fz["ns"], ne=fz["ns"], ms=a["ms"], me=a["me"], ts=a["ts"], te=a["te"])
    for sd in (0, 1, 2):
        src, tst = src_parts(source, basis, sd), test_parts(source, basis, sd)
        for (mode, setting), c in sel.items():
            rr = rows_for(source, basis, sd, setting, "gated" if mode == "merged" else mode, c, src, tst)
            rows += [{**r, "variant": "merged" if mode == "merged" else "tuned"} for r in rr]
    return rows, f"{source} {basis}"


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(s, b) for s in S.SOURCES for b in S.TAGS]
    rows = []
    t0 = time.time()
    with mp.get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as p:
        for r, msg in p.imap_unordered(job, jobs):
            rows += r; print(msg, f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(S.OUT / "tables_1015b.csv", index=False)
    print("saved", S.OUT / "tables_1015b.csv", flush=True)
