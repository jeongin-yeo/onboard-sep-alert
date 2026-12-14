"""Pick operating settings from the source-OOF grids and score them on source OOF and the Metop-C main period.

Select from results/full_grid_1014 grids (source OOF only) and evaluate selected + v1 official settings
on source OOF and metop03 main period with hand / hand re-alert-excluded / catalogue scoring.

Selection keys: F1 (FSM: the basis' own scoring; AI·gated: hand one-to-one) -> FP/obs day -> N_start ->
M_start -> M_end -> N_end -> tau_start high -> tau_end high (equal-tau v1 path last) -> rule before latch.
Variants: end_any / end_ge_start; gated additionally pooled (rule+latch) / latch only.
Output: results/full_grid_1014/final_rows.csv, invariant_check.csv, manifest.json
Usage (from sem2/): python code/lib/finalize.py [workers]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import sweep_full as S

GRID = S.OUT / "grid"


def pick(df, f1col, fpcol):
    d = df.copy()
    d["_te"] = np.where(d.te < 0, d.ts, d.te)          # equal-tau (v1 path) ranks like tau_end = tau_start
    d["_gc"] = (d.gc == "latch").astype(int)
    d = d.sort_values([f1col, fpcol, "ns", "ms", "me", "ne", "ts", "_te", "_gc"],
                      ascending=[False, True, True, True, True, True, False, False, True], kind="stable")
    return d.iloc[0]


def cfg_of(r):
    return dict(mode=r["mode"], gc=r["gc"], ns=int(r["ns"]), ne=int(r["ne"]), ms=int(r["ms"]), me=int(r["me"]),
                ts=float(r["ts"]), te=float(r["te"]))


def eval_all(c, src_ins, test_in):
    """Returns rows for where in (src, test) x scoring in (h, r, c)."""
    out = []
    ph = [(r, h, np.empty(0, np.int64), None) for r, h, cc in src_ins]
    pc = [(r, cc, np.empty(0, np.int64), None) for r, h, cc in src_ins]
    groups = {"src": (ph, pc)}
    if test_in is not None:
        rep, hand, exh, cat, exc, period, _ = test_in
        groups["test"] = ([(rep, hand, exh, period)], [(rep, cat, exc, period)])
    for where, (gh, gc) in groups.items():
        mh, mc = S.evaluate(gh, c), S.evaluate(gc, c)
        base = dict(where=where, tp=mh["tp"], fp=mh["fp"], fn=mh["fn"], realert=mh["in_event_realert"],
                    late_first=mh["in_event_first_unmatched"], outside_fp=mh["outside_event_fp"],
                    d1=mh["delays_median_h"], d2=mc["delays_median_h"], call=mh["ai_call_frac"])
        for sc, m, pre in (("h", mh, "strict"), ("r", mh, "realert_excluded"), ("c", mc, "strict")):
            out.append({**base, "scoring": sc, "f1": m[pre + "_f1"], "pod": m[pre + "_pod"], "far": m[pre + "_far"],
                        "fpd": m[pre + "_fp_per_obs_day"]})
    return out


def v1_official(source, basis, seed, mode):
    s = pd.read_csv(S.tr7.run_dir(source, "C1", S.model_tag(source, basis) if mode == "ai" else S.TAGS[basis])
                    / f"seed{seed}" / "selection.csv")
    name = "gated" if mode == "gated" else "always_on_classifier"
    z = s[(s["mode"] == name) & s.note.isna()].iloc[0]
    if mode == "ai":
        return dict(mode="ai", gc="", ns=1, ne=1, ms=int(z.alert_m), me=int(z.alert_m), ts=float(z.tau), te=-1.0), z
    gc = "rule" if z.gate_close == "rule" else "latch"
    return dict(mode="gated", gc=gc, ns=int(z.gate_n), ne=int(z.gate_n), ms=int(z.alert_m), me=int(z.alert_m),
                ts=float(z.tau), te=-1.0), z


def job(args):
    source, basis, seed = args
    rows, inv = [], []
    t0 = time.time()
    common = dict(source=source, basis=basis)
    if seed == 0:                                   # FSM is deterministic: once per source x basis
        g = pd.read_parquet(GRID / f"fsm_{source}_{basis}.parquet")
        f1c, fpc = ("cat_strict_f1", "cat_strict_fp_per_obs_day") if basis == "catalogue" else ("strict_f1", "strict_fp_per_obs_day")
        ins = S.src_inputs(source, basis, 0, with_p=False)
        ti = S.test_inputs(source, basis, 0)
        _, rule_n = S.param_of(source, basis)
        v1c = dict(mode="fsm", gc="", ns=rule_n, ne=rule_n, ms=1, me=1, ts=0.5, te=-1.0)
        sels = {("v1", "official"): v1c}
        for var, d in (("end_any", g), ("end_ge_start", g[g["ne"] >= g.ns])):
            sels[("v2", var)] = cfg_of(pick(d, f1c, fpc))
        v1sel = g[(g.ns == rule_n) & (g["ne"] == rule_n)].iloc[0][f1c]
        for (proto, var), c in sels.items():
            sf1 = g[(g.ns == c["ns"]) & (g["ne"] == c["ne"])].iloc[0][f1c]
            inv.append({**common, "seed": -1, "mode": "fsm", "variant": var, "sel_f1": sf1, "v1_f1": v1sel})
            for r in eval_all(c, ins, ti):
                rows.append({**common, "seed": -1, "proto": proto, "variant": var, **c, **r})
    ins = S.src_inputs(source, basis, seed)
    ti = S.test_inputs(source, basis, seed)
    for mode in ("ai", "gated"):
        if mode == "ai":
            tag = S.model_tag(source, basis) or "cat"
            g = pd.concat([pd.read_parquet(GRID / f"ai_{source}_{tag}_s{seed}_m{m}.parquet") for m in S.COUNTS])
        else:
            g = pd.concat([pd.read_parquet(GRID / f"gated_{source}_{basis}_s{seed}_{gc}_n{n}.parquet")
                           for gc in ("latch", "rule") for n in S.COUNTS])
        v1c, z = v1_official(source, basis, seed, mode)
        hit = g[(g.gc == v1c["gc"]) & (g.ns == v1c["ns"]) & (g.ms == v1c["ms"]) & (g.me == v1c["me"]) &
                (np.isclose(g.ts, v1c["ts"])) & (g.te < 0)]
        assert len(hit) == 1, (source, basis, seed, mode, len(hit))
        hit = hit.iloc[0]
        if (int(hit.tp), int(hit.fp), int(hit.fn)) != (int(z.tp), int(z.fp), int(z.fn)):
            raise RuntimeError(f"v1 mismatch {source} {basis} {seed} {mode}: {(hit.tp, hit.fp, hit.fn)} vs {(z.tp, z.fp, z.fn)}")
        sels = {("v1", "official"): v1c}
        variants = [("end_any", g), ("end_ge_start", g[g.me >= g.ms])]
        if mode == "gated":
            variants += [("latch_end_any", g[g.gc == "latch"]), ("latch_end_ge_start", g[(g.gc == "latch") & (g.me >= g.ms)])]
        for var, d in variants:
            sels[("v2", var)] = cfg_of(pick(d, "strict_f1", "strict_fp_per_obs_day"))
        for (proto, var), c in sels.items():
            q = g[(g.gc == c["gc"]) & (g.ns == c["ns"]) & (g.ms == c["ms"]) & (g.me == c["me"]) &
                  np.isclose(g.ts, c["ts"]) & np.isclose(g.te, c["te"])].iloc[0]
            inv.append({**common, "seed": seed, "mode": mode, "variant": var, "sel_f1": q.strict_f1, "v1_f1": hit.strict_f1})
            for r in eval_all(c, ins, ti):
                rows.append({**common, "seed": seed, "proto": proto, "variant": var, **c, **r})
    return rows, inv, f"{source} {basis} s{seed} {time.time()-t0:.0f}s"


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(s, b, seed) for s in S.SOURCES for b in S.TAGS for seed in (0, 1, 2)]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rows, inv = [], []
    with mp.get_context("spawn").Pool(workers) as p:
        for r, i, msg in p.imap_unordered(job, jobs):
            rows += r; inv += i
            print(msg, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(S.OUT / "final_rows.csv", index=False)
    iv = pd.DataFrame(inv)
    iv["ok"] = iv.sel_f1 >= iv.v1_f1 - 1e-12
    iv.to_csv(S.OUT / "invariant_check.csv", index=False)
    (S.OUT / "manifest.json").write_text(json.dumps({
        "selection": "source OOF only; F1 (FSM: basis scoring, AI/gated: hand one-to-one) -> FP/obs day -> N_start -> M_start -> M_end -> N_end -> tau_start high -> tau_end high -> rule before latch",
        "tau_pairs": "tau_end < tau_start (p <= tau_end releases) plus tau_end == tau_start via v1 path (p < tau releases)",
        "grid": "FSM N 1-6 x 1-6 at basis W.k; AI M 1-6 x 1-6 x 210 tau pairs; gated {rule, latch} x N 1-6 x M 1-6 x 1-6 x 210 tau pairs",
        "variants": "end_any / end_ge_start; gated also latch-only",
        "fsm_seed": "FSM deterministic, seed -1",
        "scoring": "h = hand one-to-one, r = hand with in-event re-alerts removed from FP, c = catalogue begin one-to-one",
        "far": "FP/(TP+FP)", "fp_per_year": "FP / valid observation day x 365.25",
        "ai_call": "gate-open tick fraction (not inference count)",
        "invariant_all_ok": bool(iv.ok.all())}, indent=1), encoding="utf-8")
    print("invariant ok:", bool(iv.ok.all()), "rows", len(df), flush=True)
