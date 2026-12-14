"""Full N/M/tau grid selection of the operating points (rule, always-on TCN, rule-gated TCN) on stored TCN probabilities, without retraining.

Usage (from sem2/): python code/lib/sweep_full.py [--workers 20] [--only fsm,ai,gated] [--limit N]
Writes only under results/full_grid_1014/. Importing this module changes the working directory to sem2/.
Grid: FSM (fixed W.k) N_start 1-6 x N_end 1-6; AI M_start 1-6 x M_end 1-6 x tau pairs;
gated gate_close {rule, latch} x gated_N 1-6 x M_start 1-6 x M_end 1-6 x tau pairs.
tau pairs: tau_end < tau_start from TAU_GRID (p <= tau_end releases), plus tau_end == tau_start,
which uses the v1 path (p < tau releases) so every v1 setting is a candidate.
Selection: source OOF, one-to-one hand-label F1 (FSM: the basis' own scoring) -> FP/obs day ->
N_start -> M_start -> M_end -> N_end -> tau_start high -> tau_end high -> rule before latch.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse, functools, hashlib, importlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
os.chdir(ACTA)
import dataset as dsm, match, poes_io, training as trm          # noqa: E402
from onboard_detector.background import daily_background          # noqa: E402
from operating import Replay, prepare_refs, score_arrays, pool  # noqa: E402

tr7 = importlib.import_module("train_cv"); tr8 = importlib.import_module("metopc_run")
sw = importlib.import_module("rule_sweep"); sel = importlib.import_module("rule_select")
OUT = ACTA / "results" / "full_grid_1014"
BIN = 900000
TRAIN_LABEL = "67575749e0253823e5d1408cda5f15d015f0a415"
TEST_LABEL = "16bf6e89b36b9e68a435aa7eb7f4894fc9df4a12"      # 시험 라벨 v2 의 커밋(data/labels/v2). v1 = 2b3e828b8ce34ea67ce984eca120018ba9268032(data/labels/)
SOURCES = ["noaa15", "noaa18", "noaa19", "noaa_all", "metop01", "metop02", "metop_all", "all5"]
TAGS = {"catalogue": "", "hand": "hand"}
TAU = list(trm.TAU_GRID)
PAIRS = [(ts, None) for ts in TAU] + [(ts, te) for ts in TAU for te in TAU if te < ts]
COUNTS = range(1, 7)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def raw_input(sat, bounds):
    d = pd.read_parquet(poes_io.agg_file(sat, "omni_p6"))          # data/cache_agg/<sat>/<sat>_omni_p6_15min.parquet(없으면 만듦)
    keep = (d.t_end_ms > bounds[0]) & (d.t_end_ms <= bounds[1])
    return d.loc[keep, "t_end_ms"].to_numpy(dtype=np.int64), d.loc[keep, "mean"].to_numpy(dtype=float)


def threshold(t, x, W, k, floor):
    b = daily_background(t, x, W, BIN)
    j = np.searchsorted(b["day_ms"], t, side="right") - 1
    m = np.where(j >= 0, b["m"][np.maximum(j, 0)], np.nan)
    s = np.where(j >= 0, b["s"][np.maximum(j, 0)], np.nan)
    return np.maximum(m + k * s, floor)


def align(t, frame):
    p = np.full(len(t), np.nan)
    tt = frame.t_end_ms.to_numpy(dtype=np.int64)
    j = np.searchsorted(t, tt)
    keep = j < len(t)
    keep[keep] &= t[j[keep]] == tt[keep]
    p[j[keep]] = frame.loc[keep, "p"].to_numpy(dtype=float)
    return p


@functools.lru_cache(maxsize=None)
def catalogue_all():
    c = match.catalogue_refs(pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")), BIN).copy()
    c["end_ms"] = np.nan
    return c


@functools.lru_cache(maxsize=None)
def param_of(source, basis):
    wpath = tr7.table_path(source, TAGS[basis])
    tables = poes_io.load_tables(watchpoint_path=wpath)
    prm = dsm.channel_params(tables["watchpoint"], ["omni_p6"], BIN)["omni_p6"]
    from onboard_detector import tables as tbm
    rt = poes_io.load_tables(wpath, wpath.parent / "actionpoint_table_always_on_rule.yaml")
    rule_n = tbm.from_tables(rt["watchpoint"], rt["actionpoint"], "always_on_rule").ap.gate_n
    return prm, int(rule_n)


@functools.lru_cache(maxsize=None)
def src_raw(sat):
    (_, da, db), = sw.dev_segments()
    t, x = raw_input(sat, (da, db))
    hand = dsm.event_refs(dsm.load_hand_labels(sat, commit=TRAIN_LABEL), BIN)
    hand = hand[(hand.onset_ms > da) & (hand.onset_ms <= db)].reset_index(drop=True)
    cat = catalogue_all()
    cat = cat[(cat.onset_ms > da) & (cat.onset_ms <= db)].reset_index(drop=True)
    return t, x, hand, cat


@functools.lru_cache(maxsize=None)
def test_raw():
    period = tr8.periods(False)["main"]
    bounds = (int(pd.Timestamp(tr8.RUN_START, tz="UTC").value // 10**6), int(pd.Timestamp(tr8.run_end(), tz="UTC").value // 10**6))
    t, x = raw_input("metop03", bounds)
    refs = tr8.reference_sets(TEST_LABEL, BIN)[0]
    hand, exh = prepare_refs(refs["hand_labels"], period)
    cat = catalogue_all()
    cat, exc = prepare_refs(cat, period)
    return t, x, hand, exh, cat, exc, period


def model_tag(source, basis):
    """Hand basis reuses catalogue weights unless C1_hand has its own (non-reuse) training."""
    if basis == "hand" and not (tr7.run_dir(source, "C1", "hand") / "_reuse_manifest.json").exists():
        return "hand"
    return ""


def src_inputs(source, basis, seed, with_p=True):
    prm, _ = param_of(source, basis)
    oof = pd.read_parquet(tr7.run_dir(source, "C1", model_tag(source, basis)) / f"seed{seed}" / "oof.parquet") if with_p else None
    out = []
    for sat in sel.TRAIN_SOURCES[source]:
        t, x, hand, cat = src_raw(sat)
        th = threshold(t, x, prm.bg_window_days, prm.k, prm.floor)
        p = align(t, oof[oof.sat == sat].reset_index(drop=True)) if with_p else np.full(len(t), np.nan)
        out.append((Replay(t, x, th, p), hand, cat))
    return out


def test_inputs(source, basis, seed, with_p=True):
    """with_p=False: 시험 기간 시각·계수율·임계만(확률은 NaN, 체크포인트를 읽지 않음). t·x 만 쓰는 호출은 이 값을 줘서
    C1 학습 체크포인트(results/checkpoints)가 없어도 돌게 한다."""
    prm, _ = param_of(source, basis)
    t, x, hand, exh, cat, exc, period = test_raw()
    if not with_p:
        th = threshold(t, x, prm.bg_window_days, prm.k, prm.floor)
        return Replay(t, x, th, np.full(len(t), np.nan)), hand, exh, cat, exc, period, None
    ck = tr7.ckpt_dir(source, "C1", model_tag(source, basis)) / f"seed{seed}" / "deploy.pt"
    h = sha(ck)
    cache = tr8.OUT / "probs_cache" / f"{h[:16]}_W{prm.bg_window_days:g}.parquet"
    if not cache.exists():
        # 확률 캐시가 없으면 같은 체크포인트로 추론해 만든다.
        # 확인한 재현 정도: all5 손라벨 시드 0–2 에서 tick 251,799 개 모두 |dp| ≤ 1.1e-6, 임계 20 개에서 판정이 바뀐 tick 0
        import operating_diag as OD
        OD.build_missing_probability_cache(t, x, prm, ck, cache)
    p = align(t, pd.read_parquet(cache))
    th = threshold(t, x, prm.bg_window_days, prm.k, prm.floor)
    return Replay(t, x, th, p), hand, exh, cat, exc, period, h


# ---------------- state machines
def rule_gate_cache(rep):
    if not hasattr(rep, "_false_idx"):
        valid = np.isfinite(rep.x) & np.isfinite(rep.threshold)
        rep._false_idx = np.flatnonzero(valid & (rep.x < rep.threshold))
    return rep._false_idx


def first_vec(q, starts, count):
    """Vectorised Qualifier.first (same arithmetic)."""
    n = len(q.cum)
    if count not in q.indices:
        q.first(0, count)
    starts = np.asarray(starts, dtype=np.int64)
    out = np.full(len(starts), n, dtype=np.int64)
    ok = starts < n
    s = starts[ok]
    base = np.where(s > 0, q.cum[np.maximum(s - 1, 0)], 0)
    target = base + count - 1
    has = target < len(q.positions)
    j = np.maximum(s[has], q.positions[target[has]])
    r = np.full(len(s), n, dtype=np.int64)
    r[has] = q.indices[count][j]
    out[ok] = r
    return out


def rule_gates(rep, ns):
    """Gate open/close sequence of the rule-close gate without any ALERT (depends only on the rule)."""
    key = ("_rg", ns)
    if key not in rep.__dict__:
        fidx = rule_gate_cache(rep)
        n = rep.n
        G, C = [], []
        pos = 0
        while pos < n:
            g = rep.rule.first(pos, ns)
            if g == n:
                break
            j = np.searchsorted(fidx, g + 1); f = int(fidx[j]) if j < len(fidx) else n
            j = np.searchsorted(rep.reset_idx, g + 1); r = int(rep.reset_idx[j]) if j < len(rep.reset_idx) else n
            c = min(f, r)
            G.append(g); C.append(c)
            if c >= n:
                break
            pos = c + 1
        rep.__dict__[key] = (np.asarray(G, dtype=np.int64), np.asarray(C, dtype=np.int64))
    return rep.__dict__[key]


def _close_of(rep, g):
    fidx = rule_gate_cache(rep); n = rep.n
    j = np.searchsorted(fidx, g + 1); f = int(fidx[j]) if j < len(fidx) else n
    j = np.searchsorted(rep.reset_idx, g + 1); r = int(rep.reset_idx[j]) if j < len(rep.reset_idx) else n
    return min(f, r)


def run_rule_gated(rep, ns, ms, me, ts, te):
    """gated, gate_close=rule: gate opens on ns consecutive rule TRUE and closes (before ALERT) at the first
    rule FALSE tick or third-missing reset; inside, ALERT on ms consecutive AI positives; release on me negatives.
    Non-alerting gates follow the precomputed rule-only sequence; after a release the scan is scalar until the
    next close, after which the rule-only sequence is in sync again."""
    hi, lo = rep.probability_qualifiers(ts, te)
    G, C = rule_gates(rep, ns)
    n = rep.n
    A = first_vec(hi, G, ms)
    alert_k = np.flatnonzero(A < C)
    starts, ends, gates = [], [], []
    pos = 0
    while pos < n:
        i = int(np.searchsorted(G, pos))
        if i < len(G) and G[i] == rule_first_cached(rep, pos, ns):
            k = np.searchsorted(alert_k, i)
            if k == len(alert_k):
                gates.extend(zip(G[i:].tolist(), C[i:].tolist()))
                break
            m = int(alert_k[k])
            gates.extend(zip(G[i:m].tolist(), C[i:m].tolist()))
            a = int(A[m])
            b = lo.first(a + 1, me)
            gates.append((int(G[m]), min(b + 1, n)))
            starts.append(a); ends.append(b)
            pos = b + 1
            continue
        g = rep.rule.first(pos, ns)
        if g == n:
            break
        close = _close_of(rep, g)
        a = hi.first(g, ms)
        if a >= close:
            gates.append((g, close))
            if close >= n:
                break
            pos = close + 1
            continue
        b = lo.first(a + 1, me)
        gates.append((g, min(b + 1, n)))
        starts.append(a); ends.append(b)
        pos = b + 1
    return np.asarray(starts, dtype=int), np.asarray(ends, dtype=int), gates


def rule_first_cached(rep, pos, ns):
    return rep.rule.first(pos, ns)


def run_rule_gated_scalar(rep, ns, ms, me, ts, te):
    hi, lo = rep.probability_qualifiers(ts, te)
    n = rep.n
    starts, ends, gates = [], [], []
    pos = 0
    while pos < n:
        g = rep.rule.first(pos, ns)
        if g == n:
            break
        close = _close_of(rep, g)
        a = hi.first(g, ms)
        if a >= close:
            gates.append((g, close))
            if close >= n:
                break
            pos = close + 1
            continue
        b = lo.first(a + 1, me)
        gates.append((g, min(b + 1, n)))
        starts.append(a); ends.append(b)
        pos = b + 1
    return np.asarray(starts, dtype=int), np.asarray(ends, dtype=int), gates


def run_latch_fast(rep, ns, ms, me, ts, te):
    """Same result as Replay.run('gated', ...) (latch). Every gate start is a rule-TRUE tick, so the per-gate
    outcome (ALERT tick, AI close, reset) is computed for all TRUE ticks at once; the walk only follows pointers."""
    hi, lo = rep.probability_qualifiers(ts, te)
    n = rep.n
    if not hasattr(rep, "_yes_idx"):
        rep._yes_idx = np.flatnonzero(rep.rule_yes).astype(np.int64)
        pi = np.full(n + 1, -1, dtype=np.int64); pi[rep._yes_idx] = np.arange(len(rep._yes_idx))
        rep._pos_idx = pi
    cand = rep._yes_idx
    A = first_vec(hi, cand, ms)
    CL = first_vec(lo, cand, me)
    j = np.searchsorted(rep.reset_idx, cand + 1)
    GAP = np.where(j < len(rep.reset_idx), rep.reset_idx[np.minimum(j, max(len(rep.reset_idx) - 1, 0))] if len(rep.reset_idx) else n, n)
    cgap = GAP <= np.minimum(A, CL)
    cai = ~cgap & (CL < A)
    closed = cgap | cai
    endless = ~closed & (A == n)
    P = np.where(cgap, GAP + 1, CL + 1)
    gend = np.where(cgap, GAP, CL + 1)
    NG = first_vec(rep.rule, np.where(closed, P, n), ns)
    closed, endless, A_, gend, NG = closed.tolist(), endless.tolist(), A.tolist(), gend.tolist(), NG.tolist()
    pidx = rep._pos_idx
    starts, ends, gates = [], [], []
    g = rep.rule.first(0, ns)
    while g < n:
        k = int(pidx[g])
        if closed[k]:
            gates.append((g, gend[k])); g = NG[k]
            continue
        if endless[k]:
            gates.append((g, n)); break
        a = A_[k]
        b = lo.first(a + 1, me)
        gates.append((g, min(b + 1, n))); starts.append(a); ends.append(b)
        pos = b + 1
        if pos >= n:
            break
        g = rep.rule.first(pos, ns)
    return np.asarray(starts, dtype=int), np.asarray(ends, dtype=int), gates


def run_cfg(rep, c):
    te = None if c["te"] < 0 else c["te"]
    if c["mode"] == "gated" and c["gc"] == "rule":
        return run_rule_gated(rep, c["ns"], c["ms"], c["me"], c["ts"], te)
    if c["mode"] == "gated":
        return run_latch_fast(rep, c["ns"], c["ms"], c["me"], c["ts"], te)
    return rep.run(c["mode"], c["ns"], c["ms"], c["ne"], c["me"], c["ts"], te)


def evaluate(parts, c, which="hand"):
    """parts: list of (replay, refs, excluded, period). Returns pooled metrics dict."""
    res = []
    for rep, refs, ex, period in parts:
        a, b, g = run_cfg(rep, c)
        res.append(score_arrays(rep, a, b, g, refs, ex, period))
    return pool(res, "ai" if c["mode"] == "ai" else "fsm")


def row(c, m, prefix=""):
    keep = ["tp", "fp", "fn", "in_event_realert", "in_event_first_unmatched", "outside_event_fp",
            "strict_f1", "strict_pod", "strict_far", "strict_fp_per_obs_day",
            "realert_excluded_f1", "realert_excluded_pod", "realert_excluded_far", "realert_excluded_fp_per_obs_day",
            "ai_call_frac", "delays_median_h", "alert_occupancy_frac", "obs_days"]
    return {**c, **{prefix + k: m[k] for k in keep}}


def sweep(parts, cands):
    """tau_start-major order; start qualifiers of a finished tau_start are dropped (memory only, same results)."""
    cands = sorted(cands, key=lambda c: (c["ts"], c["te"], c["ns"], c["ms"], c["me"]))
    rows, cur = [], None
    for c in cands:
        if c["ts"] != cur:
            for rep, *_ in parts:
                rep.hi.clear()
            cur = c["ts"]
        rows.append(row(c, evaluate(parts, c)))
    return rows


# ---------------- tasks
def candidates(mode, gc=None, ns=None, ms=None):
    if mode == "fsm":
        for a in COUNTS:
            for b in COUNTS:
                yield dict(mode="fsm", gc="", ns=a, ne=b, ms=1, me=1, ts=0.5, te=-1.0)
        return
    for ts, te in PAIRS:
        for me in COUNTS:
            if mode == "ai":
                yield dict(mode="ai", gc="", ns=1, ne=1, ms=ms, me=me, ts=ts, te=-1.0 if te is None else te)
            else:
                yield dict(mode="gated", gc=gc, ns=ns, ne=ns, ms=ms, me=me, ts=ts, te=-1.0 if te is None else te)


def task_path(t):
    kind = t[0]
    if kind == "fsm":
        return OUT / "grid" / f"fsm_{t[1]}_{t[2]}.parquet"
    if kind == "ai":
        return OUT / "grid" / f"ai_{t[1]}_{t[2] or 'cat'}_s{t[3]}_m{t[4]}.parquet"
    return OUT / "grid" / f"gated_{t[1]}_{t[2]}_s{t[3]}_{t[4]}_n{t[5]}.parquet"


def run_task(t):
    path = task_path(t)
    if path.exists():
        return str(path), 0.0, "skip"
    t0 = time.time()
    try:
        kind = t[0]
        rows = []
        if kind == "fsm":
            _, source, basis = t
            ins = src_inputs(source, basis, 0, with_p=False)
            ph = [(r, h, np.empty(0, np.int64), None) for r, h, c in ins]
            pc = [(r, c, np.empty(0, np.int64), None) for r, h, c in ins]
            for c in candidates("fsm"):
                rows.append({**row(c, evaluate(ph, c)), **{"cat_" + k: v for k, v in row({}, evaluate(pc, c)).items()}})
        elif kind == "ai":
            _, source, mtag, seed, ms = t
            basis = "hand" if mtag else "catalogue"
            ins = src_inputs(source, basis, seed)
            ph = [(r, h, np.empty(0, np.int64), None) for r, h, c in ins]
            rows = sweep(ph, list(candidates("ai", ms=ms)))
        else:
            _, source, basis, seed, gc, ns = t
            ins = src_inputs(source, basis, seed)
            ph = [(r, h, np.empty(0, np.int64), None) for r, h, c in ins]
            rows = sweep(ph, [c for ms in COUNTS for c in candidates("gated", gc=gc, ns=ns, ms=ms)])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        tmp.replace(path)
        return str(path), time.time() - t0, "ok"
    except Exception:
        return str(path), time.time() - t0, "ERROR " + traceback.format_exc()


def all_tasks():
    order = ["all5", "noaa_all", "metop_all", "noaa19", "noaa15", "noaa18", "metop01", "metop02"]
    tasks = [("fsm", s, b) for s in order for b in TAGS]
    for s in order:
        tags = [""] + (["hand"] if model_tag(s, "hand") else [])
        tasks += [("ai", s, tg, seed, ms) for tg in tags for seed in (0, 1, 2) for ms in COUNTS]
    for s in order:
        tasks += [("gated", s, b, seed, gc, ns) for b in TAGS for seed in (0, 1, 2) for gc in ("latch", "rule") for ns in COUNTS]
    return tasks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tasks = all_tasks()
    if a.only:
        tasks = [t for t in tasks if t[0] in a.only.split(",")]
    if a.limit:
        tasks = tasks[:a.limit]
    todo = [t for t in tasks if not task_path(t).exists()]
    print(f"tasks {len(tasks)}, todo {len(todo)}", flush=True)
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=8) as pool_:
        for i, (p, dt, st) in enumerate(pool_.imap_unordered(run_task, todo), 1):
            print(f"[{i}/{len(todo)} {time.time()-t0:7.0f}s] {Path(p).name} {dt:6.1f}s {st[:400]}", flush=True)
    print("DONE", time.time() - t0, flush=True)
