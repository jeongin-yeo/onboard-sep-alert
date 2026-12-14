"""Full-grid operating-point selection with the TCN-input background frozen at ALERT entry (freeze_engine), without retraining.
Same candidate grid, tau pairs, selection keys and variants as sweep_full / finalize; source OOF uses the
fold model of each tick for the re-inferred windows; metop03 (deploy model) is read only after selections are frozen.
FSM is unaffected by the AI background and is not re-run.
Outputs: results/full_grid_1014/grid_freeze/*.parquet, freeze_rows.csv, freeze_invariant.csv
Usage (from sem2/): python code/lib/sweep_freeze.py grid [workers]   then   python code/lib/sweep_freeze.py final [workers]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import sweep_full as S
import finalize as FZ
import freeze_engine as E

GRID = S.OUT / "grid_freeze"


def infer_fn(models, fold=None):
    import torch

    def infer(ends, w):
        x = torch.from_numpy(w[:, None, :].astype(np.float32))
        out = np.full(len(ends), np.nan)
        with torch.inference_mode():
            if fold is None:
                out[:] = torch.softmax(models(x), dim=1)[:, 1].numpy()
            else:
                f = fold[ends]
                for k in np.unique(f):
                    if k < 0:
                        continue
                    sel = f == k
                    out[sel] = torch.softmax(models[k](x[sel]), dim=1)[:, 1].numpy()
        return out
    return infer


_CTX = {}


def src_ctx(source, basis, seed):
    key = (source, basis, seed)
    if key in _CTX:
        return _CTX[key]
    import torch, tcn
    torch.set_num_threads(1)
    _CTX.clear()
    prm, _ = S.param_of(source, basis)
    tag = S.model_tag(source, basis)
    ck = S.tr7.ckpt_dir(source, "C1", tag) / f"seed{seed}"
    folds = [tcn.load(ck / f"fold{k}.pt")[0] for k in range(5)]
    oof = pd.read_parquet(S.tr7.run_dir(source, "C1", tag) / f"seed{seed}" / "oof.parquet")
    parts = []
    for sat, (rep, hand, cat) in zip(S.sel.TRAIN_SOURCES[source], S.src_inputs(source, basis, seed)):
        fr = oof[oof.sat == sat]
        fold = np.full(rep.n, -1)
        jj = np.searchsorted(rep.t, fr.t_end_ms.to_numpy())
        ok = jj < rep.n
        ok[ok] &= rep.t[jj[ok]] == fr.t_end_ms.to_numpy()[ok]
        fold[jj[ok]] = fr.fold.to_numpy()[ok]
        import freeze_bg as Z
        md, sd = Z.bg(rep.t, rep.x, prm.bg_window_days)
        parts.append((rep, hand, cat, E.Provider(rep, md, sd, infer_fn(folds, fold))))
    _CTX[key] = parts
    return parts


def evaluate(parts, c, which="hand"):
    res = []
    for rep, hand, cat, prov in parts:
        a, b, g = E.Engine(rep, prov, c).run()
        res.append(S.score_arrays(rep, a, b, g, hand if which == "hand" else cat, np.empty(0, np.int64), None))
    return S.pool(res, "ai" if c["mode"] == "ai" else "fsm")


def task_path(t):
    if t[0] == "ai":
        return GRID / f"ai_{t[1]}_{t[2]}_s{t[3]}_m{t[4]}.parquet"
    return GRID / f"gated_{t[1]}_{t[2]}_s{t[3]}_{t[4]}_n{t[5]}.parquet"


def run_task(t):
    path = task_path(t)
    if path.exists():
        return str(path), 0.0, "skip"
    t0 = time.time()
    try:
        if t[0] == "ai":
            _, source, basis, seed, ms = t
            cands = list(S.candidates("ai", ms=ms))
        else:
            _, source, basis, seed, gc, ns = t
            cands = [c for ms in S.COUNTS for c in S.candidates("gated", gc=gc, ns=ns, ms=ms)]
        parts = src_ctx(source, basis, seed)
        cands.sort(key=lambda c: (c["ts"], c["te"], c["ns"], c["ms"], c["me"]))
        rows, cur = [], None
        for c in cands:
            if c["ts"] != cur:
                for rep, *_ in parts:
                    rep.hi.clear()
                cur = c["ts"]
            rows.append(S.row(c, evaluate(parts, c)))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        tmp.replace(path)
        return str(path), time.time() - t0, "ok"
    except Exception:
        return str(path), time.time() - t0, "ERROR " + traceback.format_exc()


def all_tasks():
    order = ["all5", "noaa_all", "metop_all", "noaa19", "noaa15", "noaa18", "metop01", "metop02"]
    tasks = []
    for s in order:                                   # AI: hand basis only differs where the model differs
        bases = ["catalogue"] + (["hand"] if S.model_tag(s, "hand") else [])
        tasks += [("ai", s, b, seed, ms) for b in bases for seed in (0, 1, 2) for ms in S.COUNTS]
    for s in order:
        tasks += [("gated", s, b, seed, gc, ns) for b in S.TAGS for seed in (0, 1, 2) for gc in ("latch", "rule") for ns in S.COUNTS]
    return tasks


def final_job(args):
    source, basis, seed = args
    import torch, tcn
    torch.set_num_threads(1)
    rows, inv = [], []
    parts = src_ctx(source, basis, seed)
    prm, _ = S.param_of(source, basis)
    rep_t, hand, exh, cat, exc, period, _ = S.test_inputs(source, basis, seed)
    import freeze_bg as Z
    md, sd = Z.bg(rep_t.t, rep_t.x, prm.bg_window_days)
    dep = tcn.load(S.tr7.ckpt_dir(source, "C1", S.model_tag(source, basis)) / f"seed{seed}" / "deploy.pt")[0]
    prov_t = E.Provider(rep_t, md, sd, infer_fn(dep))
    for mode in ("ai", "gated"):
        if mode == "ai":
            ab = basis if S.model_tag(source, basis) else "catalogue"
            g = pd.concat([pd.read_parquet(GRID / f"ai_{source}_{ab}_s{seed}_m{m}.parquet") for m in S.COUNTS])
        else:
            g = pd.concat([pd.read_parquet(GRID / f"gated_{source}_{basis}_s{seed}_{gc}_n{n}.parquet")
                           for gc in ("latch", "rule") for n in S.COUNTS])
        v1c, _ = FZ.v1_official(source, basis, seed, mode)
        hit = g[(g.gc == v1c["gc"]) & (g.ns == v1c["ns"]) & (g.ms == v1c["ms"]) & (g.me == v1c["me"]) &
                np.isclose(g.ts, v1c["ts"]) & (g.te < 0)].iloc[0]
        sels = {("fz", "v1_settings"): v1c,
                ("fz", "v1_form"): FZ.cfg_of(FZ.pick(g[(g.te < 0) & (g.me == g.ms)], "strict_f1", "strict_fp_per_obs_day")),
                ("fz", "end_any"): FZ.cfg_of(FZ.pick(g, "strict_f1", "strict_fp_per_obs_day"))}
        if mode == "gated":
            sels[("fz", "latch_end_any")] = FZ.cfg_of(FZ.pick(g[g.gc == "latch"], "strict_f1", "strict_fp_per_obs_day"))
        for (proto, var), c in sels.items():
            q = g[(g.gc == c["gc"]) & (g.ns == c["ns"]) & (g.ms == c["ms"]) & (g.me == c["me"]) &
                  np.isclose(g.ts, c["ts"]) & np.isclose(g.te, c["te"])].iloc[0]
            inv.append(dict(source=source, basis=basis, seed=seed, mode=mode, variant=var, sel_f1=q.strict_f1, v1_f1=hit.strict_f1))
            for where in ("src", "test"):
                if where == "src":
                    mh, mc = evaluate(parts, c, "hand"), evaluate(parts, c, "cat")
                else:
                    a, b, gg = E.Engine(rep_t, prov_t, c).run()
                    mh = S.pool([S.score_arrays(rep_t, a, b, gg, hand, exh, period)], "ai" if mode == "ai" else "fsm")
                    mc = S.pool([S.score_arrays(rep_t, a, b, gg, cat, exc, period)], "ai" if mode == "ai" else "fsm")
                base = dict(where=where, tp=mh["tp"], fp=mh["fp"], fn=mh["fn"], realert=mh["in_event_realert"],
                            late_first=mh["in_event_first_unmatched"], outside_fp=mh["outside_event_fp"],
                            d1=mh["delays_median_h"], d2=mc["delays_median_h"], call=mh["ai_call_frac"])
                for sc, m, pre in (("h", mh, "strict"), ("r", mh, "realert_excluded"), ("c", mc, "strict")):
                    rows.append({"source": source, "basis": basis, "seed": seed, "proto": proto, "variant": var, **c, **base,
                                 "scoring": sc, "f1": m[pre + "_f1"], "pod": m[pre + "_pod"], "far": m[pre + "_far"],
                                 "fpd": m[pre + "_fp_per_obs_day"]})
    return rows, inv, f"{source} {basis} s{seed}"


if __name__ == "__main__":
    import multiprocessing as mp
    cmd = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 22
    if cmd == "grid":
        todo = [t for t in all_tasks() if not task_path(t).exists()]
        if len(sys.argv) > 3:
            todo = [t for t in todo if t[0] == sys.argv[3]]
        print(f"todo {len(todo)}", flush=True)
        t0 = time.time()
        with mp.get_context("spawn").Pool(workers, maxtasksperchild=6) as p:
            for i, (pth, dt, st) in enumerate(p.imap_unordered(run_task, todo), 1):
                print(f"[{i}/{len(todo)} {time.time()-t0:7.0f}s] {Path(pth).name} {dt:6.1f}s {st[:300]}", flush=True)
        print("DONE", time.time() - t0, flush=True)
    else:
        jobs = [(s, b, seed) for s in S.SOURCES for b in S.TAGS for seed in (0, 1, 2)]
        rows, inv = [], []
        with mp.get_context("spawn").Pool(workers) as p:
            for r, i, msg in p.imap_unordered(final_job, jobs):
                rows += r; inv += i; print(msg, flush=True)
        pd.DataFrame(rows).to_csv(S.OUT / "freeze_rows.csv", index=False)
        iv = pd.DataFrame(inv); iv["ok"] = iv.sel_f1 >= iv.v1_f1 - 1e-12
        iv.to_csv(S.OUT / "freeze_invariant.csv", index=False)
        print("saved; invariant (non-latch variants):", bool(iv[~iv.variant.str.startswith("latch")].ok.all()), flush=True)
