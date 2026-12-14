"""Closed-loop test of freezing the TCN-input background (m, s) during ALERT (or from gated PRE_ALERT); inference only, no retraining.

Closed loop on metop03 with the core Actionpoint per tick. z of tick i uses the background in effect at tick i
(frozen copy of the daily m, s at the entry tick while frozen, daily otherwise); the 14-tick buffer keeps the z each
tick was given. Probabilities are taken from the stored cache unless the window contains a frozen z, in which case
the deploy model re-infers (batch 1). Settings are fixed (v1 official / v2 full-grid end_any from final_rows.csv);
nothing is re-selected. freeze='none' must reproduce the stored-probability replay (checked).
Two freeze triggers are compared as candidates: 'alert' (ALERT entry -> release), 'pre_alert'
(gated gate opening -> gate close or release).
Input: results/full_grid_1014/final_rows.csv (finalize.py). Output: results/full_grid_1014/freeze_bg.csv
Usage (from sem2/): python code/lib/freeze_bg.py [all|test] [workers]     (test = one source/basis/seed only -> freeze_bg_test.csv)
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys, time
import numpy as np
import pandas as pd
import sweep_full as S
from onboard_detector import rule
from onboard_detector.actionpoint import APConfig, Actionpoint, ALERT, PRE_ALERT
from onboard_detector.classifier import Z_EPS, Z_CLIP, WINDOW_LEN
import tcn


def closed_loop(rep, c, m_d, s_d, infer, freeze):
    n = rep.n
    x, thr, t = rep.x, rep.threshold, rep.t
    z_d = np.clip((x - m_d) / np.maximum(s_d, Z_EPS), -Z_CLIP, Z_CLIP)
    z = z_d.copy()
    te = None if c["te"] < 0 else c["te"]
    hyst = te is not None
    mode = "always_on_classifier" if c["mode"] == "ai" else "gated"
    cfg = APConfig(mode=mode, gate_n=c["ns"], alert_m=c["ms"], gate_close="rule" if c["gc"] == "rule" else "classifier",
                   release_m=c["me"], tau_start=c["ts"] if hyst else None, tau_end=te if hyst else None)
    ap = Actionpoint(cfg)
    frozen, fm, fs = False, np.nan, np.nan
    dirty_until = -1                       # last tick whose window still contains a frozen z
    miss = 0
    starts, ends, gates = [], [], []
    gate_from = None
    n_reinfer = 0
    for i in range(n):
        if frozen:
            z[i] = np.clip((x[i] - fm) / max(fs, Z_EPS), -Z_CLIP, Z_CLIP) if np.isfinite(x[i]) else np.nan
            dirty_until = i + WINDOW_LEN - 1

        def prob(i=i):
            nonlocal n_reinfer
            if i < WINDOW_LEN - 1:
                return None
            if i <= dirty_until:
                w = z[i - WINDOW_LEN + 1:i + 1]
                if not np.isfinite(w).all():
                    return None
                p = infer(i, w)
                if p is None:
                    return None
                n_reinfer += 1
            else:
                p = rep.p[i]
                if not np.isfinite(p):
                    return None
            return p if hyst else (p >= c["ts"])
        miss = miss + 1 if not np.isfinite(x[i]) else 0
        w = rule.watch(x[i], thr[i]) if c["mode"] == "gated" else None
        prev = ap.state
        r = ap.step(w, {"omni_p6": x[i]}, {"omni_p6": thr[i]}, prob, gap_reset=(miss == 3))
        if r.gate_open and gate_from is None:
            gate_from = i
        if not r.gate_open and gate_from is not None:
            gates.append((gate_from, i)); gate_from = None
        if r.state == ALERT and prev != ALERT:
            starts.append(i)
        if prev == ALERT and r.state != ALERT:
            ends.append(i)
        want = (freeze == "alert" and r.state == ALERT) or (freeze == "pre_alert" and r.state in (ALERT, PRE_ALERT))
        if want and not frozen:
            frozen, fm, fs = True, m_d[i], s_d[i]
        elif not want and frozen:
            frozen = False
    if gate_from is not None:
        gates.append((gate_from, n))
    if c["mode"] == "ai":
        gates = [(0, n)]
    if len(ends) < len(starts):
        ends.append(n)
    return np.asarray(starts, int), np.asarray(ends, int), gates, n_reinfer


def bg(t, x, W):
    b = S.daily_background(t, x, W, S.BIN)
    j = np.searchsorted(b["day_ms"], t, side="right") - 1
    return (np.where(j >= 0, b["m"][np.maximum(j, 0)], np.nan), np.where(j >= 0, b["s"][np.maximum(j, 0)], np.nan))


def predictor(model):
    return lambda i, w: float(tcn.predict_proba(model, w[None, None, :].astype(np.float32))[0])


def job(args):
    source, basis, seed, label, c = args
    t0 = time.time()
    import torch
    torch.set_num_threads(1)
    prm, _ = S.param_of(source, basis)
    tag = S.model_tag(source, basis)
    ck = S.tr7.ckpt_dir(source, "C1", tag) / f"seed{seed}"
    rows = []
    pmode = "ai" if c["mode"] == "ai" else "fsm"
    # metop03, deploy model
    rep, hand, exh, cat, exc, period, h = S.test_inputs(source, basis, seed)
    m_d, s_d = bg(rep.t, rep.x, prm.bg_window_days)
    dep = predictor(tcn.load(ck / "deploy.pt")[0])
    # source OOF, fold model of each tick
    folds = [tcn.load(ck / f"fold{k}.pt")[0] for k in range(5)]
    oof = pd.read_parquet(S.tr7.run_dir(source, "C1", tag) / f"seed{seed}" / "oof.parquet")
    src = []
    for sat, (r_, hh, cc) in zip(S.sel.TRAIN_SOURCES[source], S.src_inputs(source, basis, seed)):
        fr = oof[oof.sat == sat]
        fold = np.full(r_.n, -1)
        jj = np.searchsorted(r_.t, fr.t_end_ms.to_numpy())
        ok = (jj < r_.n)
        ok[ok] &= r_.t[jj[ok]] == fr.t_end_ms.to_numpy()[ok]
        fold[jj[ok]] = fr.fold.to_numpy()[ok]
        md, sd = bg(r_.t, r_.x, prm.bg_window_days)
        src.append((r_, hh, cc, md, sd, fold))
    ref_a, _, _ = S.run_cfg(rep, c)
    for freeze in ("none", "alert", "pre_alert"):
        if freeze == "pre_alert" and c["mode"] != "gated":
            continue
        out = {}
        a, e, g, nre = closed_loop(rep, c, m_d, s_d, dep, freeze)
        if freeze == "none" and not np.array_equal(a, ref_a):
            raise RuntimeError(f"closed loop != replay {source} {basis} {seed} {label}: {len(a)} vs {len(ref_a)}")
        out["test"] = ([(rep, a, e, g, hand, exh, period)], [(rep, a, e, g, cat, exc, period)], nre)
        ph, pc, ntot = [], [], 0
        for r_, hh, cc, md, sd, fold in src:
            inf = (lambda fold: (lambda i, w: None if fold[i] < 0 else float(tcn.predict_proba(folds[fold[i]], w[None, None, :].astype(np.float32))[0])))(fold)
            a2, e2, g2, n2 = closed_loop(r_, c, md, sd, inf, freeze)
            if freeze == "none":
                ra, _, _ = S.run_cfg(r_, c)
                if not np.array_equal(a2, ra):
                    raise RuntimeError(f"OOF closed loop != replay {source} {basis} {seed} {label}")
            ph.append((r_, a2, e2, g2, hh, np.empty(0, np.int64), None)); pc.append((r_, a2, e2, g2, cc, np.empty(0, np.int64), None)); ntot += n2
        out["src"] = (ph, pc, ntot)
        for where, (gh, gcat, nre) in out.items():
            mh = S.pool([S.score_arrays(*p_[:4], *p_[4:]) for p_ in gh], pmode)
            mc = S.pool([S.score_arrays(*p_[:4], *p_[4:]) for p_ in gcat], pmode)
            for sc, pm, pre in (("h", mh, "strict"), ("r", mh, "realert_excluded"), ("c", mc, "strict")):
                rows.append(dict(source=source, basis=basis, seed=seed, setting=label, mode=c["mode"], freeze=freeze, where=where,
                                 scoring=sc, f1=pm[pre + "_f1"], pod=pm[pre + "_pod"], far=pm[pre + "_far"],
                                 fpd=pm[pre + "_fp_per_obs_day"], realert=mh["in_event_realert"], d1=mh["delays_median_h"],
                                 d2=mc["delays_median_h"], call=mh["ai_call_frac"], n_reinfer=nre))
    return rows, f"{source} {basis} s{seed} {label} {time.time()-t0:.0f}s"


if __name__ == "__main__":
    import multiprocessing as mp
    F = pd.read_csv(S.OUT / "final_rows.csv")
    q = F[(F["where"] == "test") & (F.scoring == "h") & (F["mode"].isin(["ai", "gated"])) &
          (((F.proto == "v1") & (F.variant == "official")) | ((F.proto == "v2") & (F.variant == "end_any")))]
    jobs = []
    for r in q.itertuples():
        c = dict(mode=r.mode, gc=r.gc if isinstance(r.gc, str) else "", ns=int(r.ns), ne=int(r.ne), ms=int(r.ms), me=int(r.me),
                 ts=float(r.ts), te=float(r.te))
        jobs.append((r.source, r.basis, int(r.seed), f"{r.proto}_{r.mode}", c))
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        jobs = [j for j in jobs if j[0] == "noaa15" and j[1] == "hand" and j[2] == 0]
    rows = []
    with mp.get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 20) as p:
        for r, msg in p.imap_unordered(job, jobs):
            rows += r
            print(msg, flush=True)
    out = S.OUT / ("freeze_bg_test.csv" if len(sys.argv) > 1 and sys.argv[1] == "test" else "freeze_bg.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)
