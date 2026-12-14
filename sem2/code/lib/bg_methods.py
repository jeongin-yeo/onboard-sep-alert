"""Compute eight causal background estimators on the omni P6 15-min means and select a rule threshold for each (background files and selection tables out).

Each method is tuned to its best; inputs are counts only (position is never an input).
Every method is causal and updated once per day at 00 UTC from the past W days of 15-min means (current day excluded,
>= 3/4 of the nominal bins present, as the core). Methods that work in log space use y = log10(max(x, floor)) because an SEP
is multiplicative; their rule threshold is 10 ** (m + k s) (k in dex units of s), else max(m + k s, floor).
  mad       linear median + MAD (the core; reference)
  madlog    median + MAD of y
  harm      orbital-harmonic regression of y with the Earth-rotation sidebands that carry the SAA recurrence:
            1, h f_orb (h = 1..H), h f_orb +- n f_day, n f_day (n = 1..D); f_orb from a Lomb-Scargle peak of the window in
            [13.4, 15.0] cycles/day; robust (iterative 3-sigma clipping on the MAD); m(t) = fit extrapolated over the next
            day, s = MAD of the clipped residual. All frequencies stay below the 15-min Nyquist (48 / day).
  hilb      time-of-day profile of the Hilbert envelope: within the past window r = y - median(y), envelope |H(r)|
            (the transform runs only on past samples); m(t), s(t) = median of y and of the envelope in the same UTC
            time-of-day bin (+- B bins) over the W days.
  comb      orbit-synchronous (comb) background, i.e. the time-domain notch of every orbital harmonic: m(t) = median of y
            at t - j P (j = 1..J, linear interpolation between bins, P = the lag (6.40-7.10 bins, step 0.01) that minimises the MAD
            of y - y(t - P) over the past W days, updated daily; the Lomb-Scargle peak was not accurate enough on 15-min bins), s = MAD of y - m over the past W days (daily). m follows the counts every tick, so a
            long event enters the background after one orbit unless the background is frozen at entry (the FSM releases on
            the threshold stored at entry). Motivation (smoke test on quiet periods): one orbit earlier predicts the
            15-min count far better than any day-level estimate (residual MAD 0.21-0.23 dex vs 0.32, 99th pct 2.3 vs 3.0).
  hilbloc   local Hilbert envelope over the last Lw bins (2 or 4 orbits), every tick: m = median of the window,
            s = mean |H(y - m)| over the window (the transform only sees past bins; the window must be complete)
  gp        quasi-periodic Gaussian process on y: C * ExpSineSquared(P_orb) * RBF(L) + White, P_orb from the same
            Lomb-Scargle peak, hyper-parameters fitted each day on <= 384 evenly thinned window points; m(t), s(t) =
            predictive mean and std over the next day.
Configuration grids (same budget idea: a few settings per method) are in CONFIGS. Choices beyond this docstring are
provisional and listed in the manifest (key "undecided").
FSM only here (k x N_start x N_end, source OOF hand scoring); TCN retraining is a separate step.
Usage (from sem2/): python code/1_background/01_bg_methods.py compute [workers] | fsm [workers] | smoke <sat> <method> <cfg-index>
Outputs: results/bg_methods_1016/bg_<method>_<cfg>_<sat>.npz (m, s, space), fsm_grid.csv, fsm_selected.csv, fsm_selected_eval.csv
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json, sys, time
import numpy as np
import pandas as pd
import sweep_full as S
import eval_tables as T
import finalize as FZ

OUT = S.ACTA / "results" / "bg_methods_1016"
DAY = 86_400_000
NOM = 96
SATS = S.sel.TRAIN_SOURCES["all5"] + ["metop03"]
CONFIGS = {
    "mad":    [dict(W=1), dict(W=3), dict(W=7)],
    "madlog": [dict(W=1), dict(W=3), dict(W=7)],
    "harm":   [dict(W=3, H=3, D=1), dict(W=3, H=3, D=2), dict(W=7, H=3, D=2), dict(W=7, H=3, D=3)],
    "hilb":   [dict(W=1, B=1), dict(W=3, B=1), dict(W=3, B=2), dict(W=7, B=2)],
    "gp":     [dict(W=2, L=3.0), dict(W=3, L=3.0), dict(W=3, L=1.0)],
    "comb":   [dict(W=1, J=1), dict(W=3, J=1), dict(W=3, J=2)],
    "hilbloc": [dict(Lw=14), dict(Lw=28)],
    "madloglag": [dict(W=1, L=1), dict(W=2, L=1), dict(W=3, L=1), dict(W=3, L=2)],   # 배경은 적어도 1일 전 자료로
}
LOG = {"mad": False, "madlog": True, "harm": True, "hilb": True, "gp": True, "comb": True, "hilbloc": True, "madloglag": True}
K_LIN = [0, 1, 3, 5, 7, 10, 15, 20]
K_LOG = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


def cfg_name(c):
    return "_".join(f"{k}{v:g}" if isinstance(v, (int, float)) else f"{k}{v}" for k, v in c.items())


def series(sat):
    if sat == "metop03":
        rep = S.test_inputs("all5", "hand", 0, with_p=False)[0]
        return rep.t, rep.x
    t, x, _, _ = S.src_raw(sat)
    return t, x


def floor():
    return S.param_of("all5", "hand")[0].floor


def f_orb(th_day, y):
    from scipy.signal import lombscargle
    f = np.linspace(13.4, 15.0, 161)
    p = lombscargle(th_day, y - np.median(y), 2 * np.pi * f)
    return f[int(np.argmax(p))]


def _harm(th, y, tn, H, D):
    fo = f_orb(th, y)
    freqs = [h * fo for h in range(1, H + 1)] + [n * 1.0 for n in range(1, D + 1)]
    freqs += [h * fo + sgn * n for h in range(1, H + 1) for n in range(1, D + 1) for sgn in (1, -1)]
    freqs = [f for f in freqs if 0 < f < 47.5]
    X = lambda tt: np.column_stack([np.ones_like(tt)] + [g(2 * np.pi * f * tt) for f in freqs for g in (np.cos, np.sin)])
    A = X(th)
    w = np.ones(len(y), bool)
    for _ in range(5):
        coef, *_ = np.linalg.lstsq(A[w], y[w], rcond=None)
        r = y - A @ coef
        sd = 1.4826 * np.median(np.abs(r[w] - np.median(r[w])))
        nw = np.abs(r - np.median(r[w])) <= 3 * max(sd, 1e-6)
        if nw.sum() < A.shape[1] + 10 or (nw == w).all():
            break
        w = nw
    return X(tn) @ coef, np.full(len(tn), sd)


def _hilb(th, y, tn, B):
    """결측 tick 을 빼고 이어 붙이면 시간이 압축되므로, 15분 격자에 놓고 결측은 선형 보간한 뒤
    Hilbert 포락선을 구하고, 관측 tick 의 포락선만 쓴다."""
    from scipy.signal import hilbert
    r = y - np.median(y)
    gi = np.rint((th - th[0]) * NOM).astype(int)
    grid = np.full(gi.max() + 1, np.nan)
    grid[gi] = r
    good = np.flatnonzero(np.isfinite(grid))
    grid = np.interp(np.arange(len(grid)), good, grid[good])
    env = np.abs(hilbert(grid))[gi]
    tod = np.floor((th % 1.0) * NOM).astype(int) % NOM
    tdn = np.floor((tn % 1.0) * NOM).astype(int) % NOM
    m = np.full(NOM, np.nan); s = np.full(NOM, np.nan)
    for b in range(NOM):
        sel = np.isin(tod, [(b + d) % NOM for d in range(-B, B + 1)])
        if sel.sum() >= 3:
            m[b] = np.median(y[sel]); s[b] = np.median(env[sel])
    return m[tdn], s[tdn]


def _gp(th, y, tn, L):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel as C, ExpSineSquared, RBF, WhiteKernel
    fo = f_orb(th, y)
    step = max(1, int(np.ceil(len(y) / 384)))
    tt, yy = th[::step], y[::step]
    mu = np.median(yy)
    k = C(0.1) * ExpSineSquared(length_scale=1.0, periodicity=1.0 / fo, periodicity_bounds="fixed") * RBF(L, length_scale_bounds="fixed") \
        + WhiteKernel(0.05)
    gp = GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=0)
    gp.fit((tt - tt[0])[:, None], yy - mu)
    m, sd = gp.predict((tn - tt[0])[:, None], return_std=True)
    return m + mu, sd


LAGS = np.round(np.arange(6.40, 7.101, 0.01), 2)                    # 96-106.5 min in 15-min bins


def shifted(y, L):
    """y(t - L) by linear interpolation between bins (NaN where unavailable)."""
    i0 = int(np.floor(L)); w = L - i0
    out = np.full(len(y), np.nan)
    if len(y) > i0 + 1:
        out[i0 + 1:] = (1 - w) * y[1:len(y) - i0] + w * y[:len(y) - i0 - 1]
        if w == 0:
            out[i0:] = y[:len(y) - i0]
    return out


def best_lag(yw):
    """Lag (bins) minimising the MAD of y - y(t - L) inside the past window (counts-only period estimate)."""
    best, bl = np.inf, np.nan
    for L in LAGS:
        r = yw - shifted(yw, L)
        r = r[np.isfinite(r)]
        if len(r) < 50:
            continue
        v = np.median(np.abs(r - np.median(r)))
        if v < best:
            best, bl = v, L
    return bl


def _comb(t, y, W, J):
    """t on a continuous 15-min grid (checked). Period per day from the past W days; m every tick; s daily."""
    n = len(t)
    if n > 1 and not (np.diff(t) == S.BIN).all():
        raise ValueError("comb needs a continuous 15-min grid")
    day = (t - 1) // DAY
    days = np.unique(day)
    lag = np.full(n, np.nan)
    for d in days:
        cur = np.flatnonzero(day == d)
        lo, hi = np.searchsorted(day, d - W), np.searchsorted(day, d)
        ok = np.arange(lo, hi); ok = ok[np.isfinite(y[ok])]
        if len(ok) < 0.75 * W * NOM:
            continue
        lag[cur] = best_lag(y[lo:hi])                                 # orbital period in bins, from counts only
    idx = np.arange(n, dtype=float)
    vals = []
    for j in range(1, J + 1):
        pos = idx - j * lag
        i0 = np.floor(pos); w1 = pos - i0
        ok = np.isfinite(pos) & (i0 >= 0)
        a = np.full(n, np.nan); i0c = np.where(ok, i0, 0).astype(int); i1c = np.minimum(i0c + 1, n - 1)
        a[ok] = (1 - w1[ok]) * y[i0c[ok]] + w1[ok] * y[i1c[ok]]
        vals.append(a)
    m = np.nanmedian(np.vstack(vals), axis=0) if J > 1 else vals[0]
    r = y - m
    s = np.full(n, np.nan)
    for d in days:
        cur = np.flatnonzero(day == d)
        lo, hi = np.searchsorted(day, d - W), np.searchsorted(day, d)
        rr = r[lo:hi]; rr = rr[np.isfinite(rr)]
        if len(rr) >= 0.75 * W * NOM:
            s[cur] = 1.4826 * np.median(np.abs(rr - np.median(rr)))
    return m, s


def _hilbloc(y, Lw):
    from scipy.signal import hilbert
    n = len(y)
    m = np.full(n, np.nan); s = np.full(n, np.nan)
    w = np.lib.stride_tricks.sliding_window_view(y, Lw)          # window ending at index i + Lw - 1
    good = np.isfinite(w).all(axis=1)
    ww = w[good]
    med = np.median(ww, axis=1)
    env = np.abs(hilbert(ww - med[:, None], axis=1)).mean(axis=1)
    end = np.flatnonzero(good) + Lw - 1
    nxt = end + 1                                                # background for the NEXT tick (past bins only)
    keep = nxt < n
    m[nxt[keep]] = med[keep]; s[nxt[keep]] = env[keep]
    return m, s


def compute(args):
    method, ci, sat = args
    c = CONFIGS[method][ci]
    path = OUT / f"bg_{method}_{cfg_name(c)}_{sat}.npz"
    if path.exists():
        return str(path), 0.0
    t0 = time.time()
    t, x = series(sat)
    log = LOG[method]
    y = np.log10(np.maximum(x, floor())) if log else x
    m = np.full(len(t), np.nan); s = np.full(len(t), np.nan)
    if method == "comb":
        m, s = _comb(t, y, c["W"], c["J"])
    elif method == "hilbloc":
        m, s = _hilbloc(y, c["Lw"])
    elif method == "mad":
        b = S.daily_background(t, x, c["W"], S.BIN)
        j = np.searchsorted(b["day_ms"], t, side="right") - 1
        m = np.where(j >= 0, b["m"][np.maximum(j, 0)], np.nan); s = np.where(j >= 0, b["s"][np.maximum(j, 0)], np.nan)
    else:
        day = (t - 1) // DAY
        n_fail, fail_msg = 0, ""                                   # 실패를 숨기지 않고 기록
        for d in np.unique(day):
            cur = np.flatnonzero(day == d)
            lag = c.get("L", 0)                                    # 최근 L일은 빼고 그 앞 W일로 배경(이벤트를 먹지 않게)
            lo, hi = np.searchsorted(day, d - c["W"] - lag), np.searchsorted(day, d - lag)
            win = np.arange(lo, hi)
            ok = win[np.isfinite(y[win])]
            if len(ok) < 0.75 * c["W"] * NOM:
                continue
            th, tn = t[ok] / DAY, t[cur] / DAY
            try:
                if method in ("madlog", "madloglag"):
                    med = np.median(y[ok])
                    mm, ss = np.full(len(cur), med), np.full(len(cur), 1.4826 * np.median(np.abs(y[ok] - med)))
                elif method == "harm":
                    mm, ss = _harm(th, y[ok], tn, c["H"], c["D"])
                elif method == "hilb":
                    mm, ss = _hilb(th, y[ok], tn, c["B"])
                else:
                    mm, ss = _gp(th, y[ok], tn, c["L"])
            except Exception as e:
                n_fail += 1
                fail_msg = fail_msg or repr(e)[:200]
                continue
            m[cur], s[cur] = mm, ss
        if n_fail:
            print(f"[bg] {method} {cfg_name(c)} {sat}: {n_fail} 일 계산 실패(배경 없음으로 둠), 첫 오류 {fail_msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")                     # 다 쓴 뒤 이름 바꾸기(멈췄다 이어 돌려도 잘린 파일을 건너뛰지 않게)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, t=t, m=m, s=s, log=log, n_fail=locals().get("n_fail", 0))
    tmp.replace(path)
    return str(path), time.time() - t0


def threshold(z, k):
    if bool(z["log"]):
        return np.maximum(10 ** (z["m"] + k * np.maximum(z["s"], 0)), floor())
    return np.maximum(z["m"] + k * z["s"], floor())


def fsm_grid(args):
    method, ci = args
    c = CONFIGS[method][ci]
    rows = []
    parts0 = []
    for sat in S.sel.TRAIN_SOURCES["all5"]:
        t, x, hand, cat = S.src_raw(sat)
        parts0.append((t, x, np.load(OUT / f"bg_{method}_{cfg_name(c)}_{sat}.npz"), T.with_small(hand, t, x), cat))
    for k in (K_LOG if LOG[method] else K_LIN):
        reps = [(S.Replay(t, x, threshold(z, k), np.full(len(t), np.nan)), h, ct) for t, x, z, h, ct in parts0]
        ph = [(r, h, np.empty(0, np.int64), None) for r, h, ct in reps]
        pc = [(r, ct, np.empty(0, np.int64), None) for r, h, ct in reps]
        for c_ in S.candidates("fsm"):
            rows.append({"method": method, "cfg": cfg_name(c), "k": k, **S.row(c_, S.evaluate(ph, c_)),
                         **{"cat_" + kk: v for kk, v in S.row({}, S.evaluate(pc, c_)).items()}})
    return pd.DataFrame(rows)


def evaluate_selected(sel):
    rows = []
    for _, r in sel.iterrows():
        c = FZ.cfg_of(r)
        src = []
        for sat in S.sel.TRAIN_SOURCES["all5"]:
            t, x, hand, cat = S.src_raw(sat)
            z = np.load(OUT / f"bg_{r.method}_{r.cfg}_{sat}.npz")
            src.append((S.Replay(t, x, threshold(z, r.k), np.full(len(t), np.nan)), T.with_small(hand, t, x),
                        np.empty(0, np.int64), cat, np.empty(0, np.int64), None))
        tp0 = T.test_parts("all5", "hand", 0, rep=S.test_inputs("all5", "hand", 0, with_p=False)[0])   # t·x 만 씀(체크포인트 확률 불필요)
        r0 = tp0[0][0]
        z = np.load(OUT / f"bg_{r.method}_{r.cfg}_metop03.npz")
        tst = [(S.Replay(r0.t, r0.x, threshold(z, r.k), np.full(len(r0.t), np.nan)), *tp0[0][1:])]
        rows += [{**x_, "method": r.method, "cfg": r.cfg, "k": r.k} for x_ in T.rows_for("all5", r.basis, -1, r.setting, "fsm", c, src, tst)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import multiprocessing as mp
    cmd = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 and cmd != "smoke" else 22
    t0 = time.time()
    if cmd == "smoke":
        sat, method, ci = sys.argv[2], sys.argv[3], int(sys.argv[4])
        print(compute((method, ci, sat)))
    elif cmd == "compute":
        jobs = [(m, i, sat) for m in CONFIGS for i in range(len(CONFIGS[m])) for sat in SATS]
        jobs.sort(key=lambda j: j[0] != "gp")                 # slowest first
        with mp.get_context("spawn").Pool(workers) as p:
            for path, dt in p.imap_unordered(compute, jobs):
                print(f"{path.split('bg_methods_1016')[-1]} {dt:.0f}s {time.time()-t0:.0f}s", flush=True)
    elif cmd == "fsm":
        with mp.get_context("spawn").Pool(workers) as p:
            g = pd.concat(p.map(fsm_grid, [(m, i) for m in CONFIGS for i in range(len(CONFIGS[m]))]), ignore_index=True)
        g.to_csv(OUT / "fsm_grid.csv", index=False)
        sel = []
        for m, gm in g.groupby("method"):
            for basis, f1c, fpc in (("hand", "strict_f1", "strict_fp_per_obs_day"), ("catalogue", "cat_strict_f1", "cat_strict_fp_per_obs_day")):
                for setting, d in (("entry_eq_release", gm[gm.ns == gm["ne"]]), ("split", gm)):
                    d = d.sort_values([f1c, fpc, "ns", "ne", "k"], ascending=[False, True, True, True, True], kind="stable")
                    sel.append({**d.iloc[0].to_dict(), "setting": setting, "basis": basis})
        sel = pd.DataFrame(sel)
        sel.to_csv(OUT / "fsm_selected.csv", index=False)
        evaluate_selected(sel).to_csv(OUT / "fsm_selected_eval.csv", index=False)
        (OUT / "manifest.json").write_text(json.dumps({"configs": CONFIGS, "k_lin": K_LIN, "k_log": K_LOG,
            "undecided": ["harmonic counts H, D", "Hilbert time-of-day smoothing B", "GP kernel and thinning",
                          "log floor = 1-count resolution", "selection: source OOF hand F1 per method (all configs pooled)"]},
            indent=1), encoding="utf-8")
        print("saved", f"{time.time()-t0:.0f}s", flush=True)
