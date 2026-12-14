"""Evaluate a trained TCN (always-on and rule-gated) on the development OOF scores and the Metop-C test period, and write the selected settings and result rows.

Generic model evaluation in the operational table form:
background method (bg_methods) used for both the AI input z and the rule threshold; one combination for all seeds
(max mean source OOF F1 over seeds); gated = latch, joint search over gate k (W fixed to the model's W), gated_N,
M_start, M_end and tau pairs; always-on AI over M_start x M_end x tau pairs; 'merged' = FSM best gate (this background,
hand basis) + always-on AI best; settings entry = release / split; source OOF and metop03 2019-01-01 ~ 2026-09-30;
scorings h / r / s(small < 1.2x removed) / c. No retraining; metop03 is read only after the selections are fixed.
Usage (from sem2/): python code/3_tcn/02_eval_model.py <tag> <bg> <W> <root|base> [source] [z|logcount]   (root holds seed*/oof.parquet and seed*/deploy.pt)
Output: results/eval_1015/<tag>/{grid/, probs_*.npz, rows.csv, selection.json}
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import sweep_full as S
import finalize as FZ
import eval_tables as T

OUT = S.ACTA / "results" / "eval_1015"
BGD = S.ACTA / "results" / "bg_methods_1015"
K_GRID = [0, 1, 3, 5, 7, 10, 15, 20]
BGD16 = S.ACTA / "results" / "bg_methods_1016"
LOG_METHODS = ("madlog",)                               # log-space backgrounds of bg_methods (threshold 10 ** (m + k s))
K_LOG = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
Z_EPS_LOG = 0.05                                       # dex floor of s for the log-space z


def k_grid(method):
    return K_LOG if method in LOG_METHODS else K_GRID


def thr(m, s, k, method):
    if method in LOG_METHODS:
        return np.maximum(10 ** (m + k * np.maximum(s, 0)), floor())
    return np.maximum(m + k * s, floor())
SEEDS = (0, 1, 2)


def roots(spec, source, seed):
    if spec == "base":
        return S.tr7.run_dir(source, "C1", "") / f"seed{seed}" / "oof.parquet", S.tr7.ckpt_dir(source, "C1", "") / f"seed{seed}" / "deploy.pt"
    r = Path(spec) / f"seed{seed}"
    return r / "oof.parquet", r / "deploy.pt"


def bg_path(sat, method, W):
    """배경 (m, s) 파일. code/1_background/01_bg_methods.py compute 가 mad·madlog 모두 results/bg_methods_1016 에 쓴다."""
    return BGD16 / f"bg_{method}_W{W}_{sat}.npz"


def bg(sat, method, W):
    z = np.load(bg_path(sat, method, W))
    return z["m"], z["s"]


def floor():
    return S.param_of("all5", "hand")[0].floor


SRC_UNTIL = os.environ.get("EM_SRC_UNTIL", "")       # 앞쪽 일부만 학습한 모델이면 소스 OOF 선택도 그 구간만(예: 2014-01-01)


def src_parts(source, method, W, k, oof):
    out = []
    for sat in S.sel.TRAIN_SOURCES[source]:
        t, x, hand, cat = S.src_raw(sat)
        m, s = bg(sat, method, W)
        if SRC_UNTIL:
            u = int(pd.Timestamp(SRC_UNTIL, tz="UTC").value // 10**6)
            keep = t < u
            t, x, m, s = t[keep], x[keep], m[keep], s[keep]
            hand = hand[hand.onset_ms < u].reset_index(drop=True)
            cat = cat[cat.onset_ms < u].reset_index(drop=True)
        p = S.align(t, oof[oof.sat == sat].reset_index(drop=True)) if oof is not None else np.full(len(t), np.nan)
        rep = S.Replay(t, x, thr(m, s, k, method), p)
        out.append((rep, T.with_small(hand, t, x), np.empty(0, np.int64), cat, np.empty(0, np.int64), None))
    return out


def test_probs(tag, spec, source, method, W, seed, inp="z"):
    path = OUT / tag / f"probs_s{seed}.npz"
    import hashlib
    msha = hashlib.sha256(Path(roots(spec, source, seed)[1]).read_bytes()).hexdigest()
    if path.exists():                                   # 파일 존재만으로 쓰지 않고 모델 해시 대조
        z = np.load(path)
        if "model_sha256" not in z.files or str(z["model_sha256"]) == msha:
            if "model_sha256" not in z.files:
                print(f"[test_probs] {path.name}: 모델 해시가 없는 캐시(그대로 사용)", flush=True)
            return z["p"]
        print(f"[test_probs] {path.name}: 모델이 바뀌어 다시 계산", flush=True)
    import torch, tcn
    from onboard_detector.classifier import Z_EPS, Z_CLIP, WINDOW_LEN
    torch.set_num_threads(4)
    rep = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    t, x = rep.t, rep.x
    m, s = bg("metop03", method, W)
    if inp == "logcount":                                # train_full --input logcount
        z = np.log10(np.maximum(x, floor())).astype(np.float32)
    elif method in LOG_METHODS:                          # train_full --bg madlog: z in log space, same clip
        z = np.clip((np.log10(np.maximum(x, floor())) - m) / np.maximum(s, Z_EPS_LOG), -Z_CLIP, Z_CLIP).astype(np.float32)
    else:
        z = np.clip((x - m) / np.maximum(s, Z_EPS), -Z_CLIP, Z_CLIP).astype(np.float32)
    model, meta = tcn.load(roots(spec, source, seed)[1])
    WINDOW_LEN = int(meta.get("window_len", WINDOW_LEN))     # 입력 길이 실험(train_full --window)
    w = np.lib.stride_tricks.sliding_window_view(z, WINDOW_LEN)
    good = np.isfinite(w).all(axis=1)
    data = w[good].copy()[:, None, :]
    p = np.empty(len(data))
    with torch.inference_mode():
        for i in range(0, len(data), 4096):
            p[i:i + 4096] = torch.softmax(model(torch.from_numpy(data[i:i + 4096])), dim=1)[:, 1].numpy()
    near = np.min(np.abs(p[:, None] - np.array(S.TAU)[None, :]), axis=1) <= 1e-6
    if near.any():
        p[near] = tcn.predict_proba(model, data[near])
    pp = np.full(len(t), np.nan); pp[np.flatnonzero(good) + WINDOW_LEN - 1] = p
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, p=pp, model_sha256=msha)
    return pp


def test_parts(tag, spec, source, method, W, k, seed, inp="z"):
    p = test_probs(tag, spec, source, method, W, seed, inp)
    rep0 = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    m, s = bg("metop03", method, W)
    rep = S.Replay(rep0.t, rep0.x, thr(m, s, k, method), p)
    return T.test_parts("all5", "hand", seed, rep=rep)


def grid_task(args):
    tag, spec, source, method, W, seed, mode, k, n = args
    path = OUT / tag / "grid" / f"{mode}_s{seed}_k{k}_n{n}.parquet"
    if path.exists():
        return str(path)
    oof = pd.read_parquet(roots(spec, source, seed)[0])
    parts = [(p[0], p[1], p[2], None) for p in src_parts(source, method, W, k, oof)]
    if mode == "ai":
        cands = list(S.candidates("ai", ms=n))
    else:
        cands = [c for ms in S.COUNTS for c in S.candidates("gated", gc="latch", ns=n, ms=ms)]
    rows = S.sweep(parts, cands)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(k=k).to_parquet(path, index=False)
    return str(path)


KEYS = ["gc", "ns", "ne", "ms", "me", "ts", "te", "k"]


def mean_pick(grids):
    g = pd.concat(grids)
    m = g.groupby(KEYS + ["mode"], dropna=False)[["strict_f1", "strict_fp_per_obs_day"]].mean().reset_index()
    z = FZ.pick(m, "strict_f1", "strict_fp_per_obs_day")
    return {**FZ.cfg_of(z), "k": float(z.k)}


def eval_task(args):
    tag, spec, source, method, W, seed, sel, inp = args
    rows = []
    oof = pd.read_parquet(roots(spec, source, seed)[0])
    for key, c in sel.items():
        mode, setting, variant = key.split("|")
        k = c["k"]
        cc = {kk: v for kk, v in c.items() if kk != "k"}
        src = src_parts(source, method, W, k, oof)
        tst = test_parts(tag, spec, source, method, W, k, seed, inp)
        rows += [{**r, "tag": tag, "bg": method, "W": W, "k": k, "variant": variant, "input": inp}
                 for r in T.rows_for(source, "hand", seed, setting, mode, cc, src, tst)]
    return rows


def run(tag, method, W, spec, source="all5", workers=22, inp="z"):
    import multiprocessing as mp
    t0 = time.time()
    for sd in SEEDS:                                     # deploy probabilities first (single process each, cached)
        test_probs(tag, spec, source, method, W, sd, inp)
    tasks = [(tag, spec, source, method, W, sd, "ai", 1, ms) for sd in SEEDS for ms in S.COUNTS]
    tasks += [(tag, spec, source, method, W, sd, "gated", k, n) for sd in SEEDS for k in k_grid(method) for n in S.COUNTS]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as p:
        for i, r in enumerate(p.imap_unordered(grid_task, tasks), 1):
            if i % 20 == 0:
                print(f"[{tag}] grid {i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    G = OUT / tag / "grid"
    ga = [pd.concat([pd.read_parquet(G / f"ai_s{sd}_k1_n{m}.parquet") for m in S.COUNTS]) for sd in SEEDS]
    gg = [pd.concat([pd.read_parquet(G / f"gated_s{sd}_k{k}_n{n}.parquet") for k in k_grid(method) for n in S.COUNTS]) for sd in SEEDS]
    eq = lambda d: d[(d.te < 0) & (d.me == d.ms)]
    sel = {}
    for setting, f in (("entry_eq_release", eq), ("split", lambda d: d)):
        sel[f"ai|{setting}|tuned"] = {**mean_pick([f(d) for d in ga]), "k": 1.0}
        sel[f"gated|{setting}|tuned"] = mean_pick([f(d) for d in gg])
    fs = pd.read_csv((BGD16 if method in LOG_METHODS else BGD) / "fsm_selected.csv")
    if "basis" not in fs:
        fs["basis"] = "hand"                             # a selection file without a basis column is hand-basis
    for setting in ("entry_eq_release", "split"):
        z = fs[(fs.method == method) & (fs.basis == "hand") & (fs.setting == setting)].iloc[0]
        if "cfg" in fs and z.cfg != f"W{W}":
            raise ValueError(f"FSM selection {z.cfg} does not match the model background W{W}")
        a = sel[f"ai|{setting}|tuned"]
        sel[f"gated|{setting}|merged"] = dict(mode="gated", gc="latch", ns=int(z.ns), ne=int(z.ns), ms=a["ms"], me=a["me"],
                                              ts=a["ts"], te=a["te"], k=float(z.k))
    (OUT / tag / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    rows = []
    with mp.get_context("spawn").Pool(3) as p:
        for r in p.imap(eval_task, [(tag, spec, source, method, W, sd, sel, inp) for sd in SEEDS]):
            rows += r                                    # imap(시드 순): 끝난 순서로 쓰면 실행마다 줄 순서가 달라진다
    pd.DataFrame(rows).sort_values("seed", kind="stable").to_csv(OUT / tag / "rows.csv", index=False)
    print(f"[{tag}] saved {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv
    run(a[1], a[2], int(a[3]), a[4], a[5] if len(a) > 5 else "all5", inp=a[6] if len(a) > 6 else "z")
