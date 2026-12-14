"""Apply the omni P6 TCN and rule, without retraining, to another SEM-2 channel and score it (per-channel grids, scores, selection and result rows out).

Cross-channel transfer: as if a satellite carried only a directional proton detector, the all5
hand-basis model trained on omni_p6 is applied WITHOUT retraining to pro_tel0_p5 or pro_tel90_p5.
Gate (rule) and AI both use that channel. Preprocessing = the training recipe with the channel's own hand-basis
watchpoint values: background = core daily median + MAD over the past W days (W = 1 for both p5 channels), rule threshold
= max(m + k s, floor) with floor = the channel's 1-count resolution, AI input z = clip((x - m) / max(s, 1), +-10), 14 ticks.
Source OOF probabilities: every window is scored by the fold model whose validation fold holds its block
(results/training/all5/C1/blocks.csv, the run that trained the models). Selections use source OOF only, one combination
for all seeds: FSM N_start x N_end at the channel's hand-basis W.k; always-on AI M x tau; gated = latch with a joint search
over gate k (K_GRID), gated_N, M and tau; merged = FSM best N_start + always-on AI best. Event references, the small-event
flag (intensity from omni_p6, as in every other table) and scoring are unchanged. metop03 2019-01-01 ~ 2026-09-30.
Usage (from sem2/): python code/lib/eval_channel.py <channel> [workers]
Output: results/eval_1015/x_<channel>/{grid/, oof_s*.parquet, probs_s*.npz, rows.csv, selection.json}
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import functools, json, sys, time
import numpy as np
import pandas as pd
import sweep_full as S
import finalize as FZ
import eval_tables as T
import folds as fdm

OUT = S.ACTA / "results" / "eval_1015"
K_GRID = [0, 1, 3, 5, 7, 10, 15, 20]
SEEDS = (0, 1, 2)
KEYS = ["gc", "ns", "ne", "ms", "me", "ts", "te", "k"]


@functools.lru_cache(maxsize=None)
def ch_params(ch):
    tables = S.poes_io.load_tables(watchpoint_path=S.tr7.table_path("all5", "hand"))
    return S.dsm.channel_params(tables["watchpoint"], [ch], S.BIN)[ch]


def raw(sat, ch, bounds):
    d = pd.read_parquet(S.poes_io.agg_file(sat, ch))          # data/cache_agg/<sat>/<sat>_<ch>_15min.parquet(없으면 만듦)
    keep = (d.t_end_ms > bounds[0]) & (d.t_end_ms <= bounds[1])
    return d.loc[keep, "t_end_ms"].to_numpy(dtype=np.int64), d.loc[keep, "mean"].to_numpy(dtype=float)


def background(t, x, W):
    b = S.daily_background(t, x, W, S.BIN)
    j = np.searchsorted(b["day_ms"], t, side="right") - 1
    return (np.where(j >= 0, b["m"][np.maximum(j, 0)], np.nan), np.where(j >= 0, b["s"][np.maximum(j, 0)], np.nan))


@functools.lru_cache(maxsize=None)
def series(sat, ch):
    """(t, x, m, s) of the channel. sat == 'metop03' -> test bounds, else the source development segment."""
    if sat == "metop03":
        bounds = (int(pd.Timestamp(S.tr8.RUN_START, tz="UTC").value // 10**6), int(pd.Timestamp(S.tr8.run_end(), tz="UTC").value // 10**6))
    else:
        (_, da, db), = S.sw.dev_segments()
        bounds = (da, db)
    t, x = raw(sat, ch, bounds)
    m, s = background(t, x, ch_params(ch).bg_window_days)
    return t, x, m, s


def z_of(x, m, s):
    from onboard_detector.classifier import Z_EPS, Z_CLIP
    return np.clip((x - m) / np.maximum(s, Z_EPS), -Z_CLIP, Z_CLIP).astype(np.float32)


def windows(z):
    from onboard_detector.classifier import WINDOW_LEN
    w = np.lib.stride_tricks.sliding_window_view(z, WINDOW_LEN)
    good = np.isfinite(w).all(axis=1)
    return w[good].copy()[:, None, :], np.flatnonzero(good) + WINDOW_LEN - 1


def predict(model, data):
    import torch, tcn
    p = np.empty(len(data))
    with torch.inference_mode():
        for i in range(0, len(data), 4096):
            p[i:i + 4096] = torch.softmax(model(torch.from_numpy(data[i:i + 4096])), dim=1)[:, 1].numpy()
    near = np.min(np.abs(p[:, None] - np.array(S.TAU)[None, :]), axis=1) <= 1e-6
    if near.any():
        p[near] = tcn.predict_proba(model, data[near])
    return p


def ckpt(seed, name):
    return S.tr7.ckpt_dir("all5", "C1", S.model_tag("all5", "hand")) / f"seed{seed}" / name


def oof_probs(ch, seed):
    path = OUT / f"x_{ch}" / f"oof_s{seed}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import torch, tcn
    torch.set_num_threads(8)
    blocks = pd.read_csv(S.tr7.run_dir("all5", "C1", S.model_tag("all5", "hand")) / "blocks.csv")
    models = {f: tcn.load(ckpt(seed, f"fold{f}.pt"))[0] for f in sorted(blocks.fold.unique())}
    out = []
    for sat in S.sel.TRAIN_SOURCES["all5"]:
        t, x, m, s = series(sat, ch)
        data, idx = windows(z_of(x, m, s))
        bid = fdm.block_of(t[idx], blocks)
        keep = bid >= 0
        data, idx, fold = data[keep], idx[keep], blocks.fold.to_numpy()[bid[keep]]
        p = np.full(len(idx), np.nan)
        for f, model in models.items():
            sel = fold == f
            if sel.any():
                p[sel] = predict(model, data[sel])
        out.append(pd.DataFrame({"sat": sat, "t_end_ms": t[idx], "fold": fold, "p": p}))
    o = pd.concat(out, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    o.to_parquet(path, index=False)
    return o


def test_probs(ch, seed):
    path = OUT / f"x_{ch}" / f"probs_s{seed}.npz"
    if path.exists():
        return np.load(path)["p"]
    import torch, tcn
    torch.set_num_threads(8)
    t, x, m, s = series("metop03", ch)
    data, idx = windows(z_of(x, m, s))
    pp = np.full(len(t), np.nan)
    pp[idx] = predict(tcn.load(ckpt(seed, "deploy.pt"))[0], data)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, p=pp)
    return pp


def src_parts(ch, k, oof):
    prm = ch_params(ch)
    out = []
    for sat in S.sel.TRAIN_SOURCES["all5"]:
        t, x, m, s = series(sat, ch)
        p = S.align(t, oof[oof.sat == sat].reset_index(drop=True)) if oof is not None else np.full(len(t), np.nan)
        rep = S.Replay(t, x, np.maximum(m + k * s, prm.floor), p)
        t0, x0, hand, cat = S.src_raw(sat)                       # references and small flag from omni_p6 (unchanged)
        out.append((rep, T.with_small(hand, t0, x0), np.empty(0, np.int64), cat, np.empty(0, np.int64), None))
    return out


def test_parts(ch, k, p):
    prm = ch_params(ch)
    t, x, m, s = series("metop03", ch)
    rep = S.Replay(t, x, np.maximum(m + k * s, prm.floor), p)
    period = T.test_period()
    refs = S.tr8.reference_sets(S.TEST_LABEL, S.BIN)[0]
    hand, exh = S.prepare_refs(refs["hand_labels"], period)
    cat, exc = S.prepare_refs(S.catalogue_all(), period)
    t0, x0 = S.test_raw()[:2]
    return [(rep, T.with_small(hand, t0, x0), exh, cat, exc, period)]


def grid_task(args):
    ch, seed, mode, k, n = args
    path = OUT / f"x_{ch}" / "grid" / f"{mode}_s{seed}_k{k}_n{n}.parquet"
    if path.exists():
        return str(path)
    oof = None if mode == "fsm" else oof_probs(ch, seed)
    parts = [(p[0], p[1], p[2], None) for p in src_parts(ch, k, oof)]
    if mode == "fsm":
        cands = list(S.candidates("fsm"))
    elif mode == "ai":
        cands = list(S.candidates("ai", ms=n))
    else:
        cands = [c for ms in S.COUNTS for c in S.candidates("gated", gc="latch", ns=n, ms=ms)]
    rows = S.sweep(parts, cands)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(k=k).to_parquet(path, index=False)
    return str(path)


def mean_pick(grids):
    g = pd.concat(grids)
    m = g.groupby(KEYS + ["mode"], dropna=False)[["strict_f1", "strict_fp_per_obs_day"]].mean().reset_index()
    z = FZ.pick(m, "strict_f1", "strict_fp_per_obs_day")
    return {**FZ.cfg_of(z), "k": float(z.k)}


def eval_task(args):
    ch, seed, sel = args
    rows = []
    oof = oof_probs(ch, seed)
    p = test_probs(ch, seed)
    for key, c in sel.items():
        mode, setting, variant = key.split("|")
        k = c["k"]
        cc = {kk: v for kk, v in c.items() if kk != "k"}
        src, tst = src_parts(ch, k, oof if mode != "fsm" else None), test_parts(ch, k, p if mode != "fsm" else np.full(len(p), np.nan))
        rows += [{**r, "tag": f"x_{ch}", "channel": ch, "k": k, "variant": variant}
                 for r in T.rows_for("all5", "hand", seed if mode != "fsm" else -1, setting, mode, cc, src, tst)]
    return rows


def run(ch, workers=22):
    import multiprocessing as mp
    t0 = time.time()
    prm = ch_params(ch)
    for sd in SEEDS:                                       # probabilities first (cached)
        oof_probs(ch, sd); test_probs(ch, sd)
        print(f"[{ch}] probs seed {sd} {time.time()-t0:.0f}s", flush=True)
    kf = int(prm.k) if float(prm.k).is_integer() else prm.k
    tasks = [(ch, 0, "fsm", kf, 0)]
    tasks += [(ch, sd, "ai", 1, ms) for sd in SEEDS for ms in S.COUNTS]
    tasks += [(ch, sd, "gated", k, n) for sd in SEEDS for k in K_GRID for n in S.COUNTS]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for i, _ in enumerate(pool.imap_unordered(grid_task, tasks), 1):
            if i % 20 == 0:
                print(f"[{ch}] grid {i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    G = OUT / f"x_{ch}" / "grid"
    gf = pd.read_parquet(G / f"fsm_s0_k{kf}_n0.parquet")
    ga = [pd.concat([pd.read_parquet(G / f"ai_s{sd}_k1_n{m}.parquet") for m in S.COUNTS]) for sd in SEEDS]
    gg = [pd.concat([pd.read_parquet(G / f"gated_s{sd}_k{k}_n{n}.parquet") for k in K_GRID for n in S.COUNTS]) for sd in SEEDS]
    eq = lambda d: d[(d.te < 0) & (d.me == d.ms)]
    sel = {}
    for setting, f in (("entry_eq_release", lambda d: d[d.ns == d["ne"]]), ("split", lambda d: d)):
        sel[f"fsm|{setting}|tuned"] = {**FZ.cfg_of(FZ.pick(f(gf), "strict_f1", "strict_fp_per_obs_day")), "k": float(prm.k)}
    for setting, f in (("entry_eq_release", eq), ("split", lambda d: d)):
        sel[f"ai|{setting}|tuned"] = {**mean_pick([f(d) for d in ga]), "k": 1.0}
        sel[f"gated|{setting}|tuned"] = mean_pick([f(d) for d in gg])
        a, fz = sel[f"ai|{setting}|tuned"], sel[f"fsm|{setting}|tuned"]
        sel[f"gated|{setting}|merged"] = dict(mode="gated", gc="latch", ns=int(fz["ns"]), ne=int(fz["ns"]), ms=a["ms"],
                                              me=a["me"], ts=a["ts"], te=a["te"], k=float(prm.k))
    (OUT / f"x_{ch}" / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    rows = []
    with mp.get_context("spawn").Pool(3) as pool:
        for r in pool.imap(eval_task, [(ch, sd, sel) for sd in SEEDS]):
            rows += r                                    # imap(시드 순): 끝난 순서로 쓰면 실행마다 줄 순서가 달라진다
    d = pd.DataFrame(rows)
    d = d[~((d["mode"] == "fsm") & d.duplicated(["mode", "setting", "where", "scoring"]))]   # FSM is seed-free
    d.sort_values("seed", kind="stable").to_csv(OUT / f"x_{ch}" / "rows.csv", index=False)
    print(f"[{ch}] saved {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 22)
