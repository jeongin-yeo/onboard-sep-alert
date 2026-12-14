"""Sweep every background estimator over all 22 SEM-2 channels (15-min means in, per-channel background files, selection grid and selected operating points out).

배경 추정법 × SEM-2 채널: 배경마다 22채널을 독립적으로 sweep 했을 때 가장 좋은 채널을 찾는다.
code/1_background/01_bg_methods.py 는 omni P6 고정 입력(S.src_raw·S.test_inputs → raw_input 이 {sat}_omni_p6_15min.parquet 만 읽음, floor 도 omni P6).
여기서는 같은 배경 8종·같은 설정 격자(CONFIGS)·같은 k 격자·같은 진입/해제 후보(S.candidates("fsm"))를 채널마다 따로 돌린다.
  입력  = data/cache_agg/<sat>/<sat>_<ch>_15min.parquet(eval_channel.raw 와 같은 구간: 개발 = sw.dev_segments, 시험 = RUN_START–run_end)
  floor = 그 채널의 1계수 해상도(rule_sweep.py 와 같은 식, 22채널 Rule sweep 의 grid.parquet floor 열과 비트까지 같음)
  배경 계산 = bg_methods 의 함수 그대로(_harm, _hilb, _gp, _comb, _hilbloc, daily_background)
  선택 = 배경 × 채널마다 개발(5기 합산)에서 cfg(창)·k·N_start·N_end 를 고름(bg_methods 와 같은 순서: F1 → FP/유효 관측일 → ns → ne → k),
         수동 라벨 기준(basis hand, strict_f1)과 NOAA 목록 기준(basis catalogue, cat_strict_f1)을 따로. 시험(Metop-C)은 선택에 쓰지 않음.
  채점 = 개발 F1(선택에 쓴 값) + 시험 F1, 수동 라벨(h)·NOAA 목록(c). 이벤트·작은 이벤트 표시는 omni P6 기준 그대로.
확인: ch = omni_p6 의 배경 npz 와 선택 결과가 results/bg_methods_1016 과 같아야 한다(check 명령).
Usage (from sem2/): python code/lib/bg_channel.py compute [workers] [m1,m2] | fsm [workers] [m1,m2] | select | check   (m = 배경 이름, 생략하면 전부)
Output: results/bg_channel_1026/{bg/<ch>/bg_<method>_<cfg>_<sat>.npz, grid/<ch>_<method>_<cfg>.parquet, selected.csv, selected_eval.csv}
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
import eval_tables as T
import finalize as FZ
import bg_methods as B16
from eval_channel import raw

OUT = S.ACTA / "results" / "bg_channel_1026"
CHANNELS = ["omni_p6", "omni_p7", "omni_p8", "omni_p9"] + [f"pro_tel{a}_p{i}" for a in (0, 90) for i in range(1, 7)] + \
           [f"ele_tel{a}_e{i}" for a in (0, 90) for i in range(1, 4)]
DEV = S.sel.TRAIN_SOURCES["all5"]
SATS = DEV + ["metop03"]


def bounds(sat):
    if sat == "metop03":
        return (int(pd.Timestamp(S.tr8.RUN_START, tz="UTC").value // 10**6), int(pd.Timestamp(S.tr8.run_end(), tz="UTC").value // 10**6))
    (_, da, db), = S.sw.dev_segments()
    return (da, db)


@functools.lru_cache(maxsize=None)
def series(sat, ch):
    return raw(sat, ch, bounds(sat))


@functools.lru_cache(maxsize=None)
def floors():
    """채널별 1계수 해상도 = quantum × 표본 간격 × 채널 누적 비율 ÷ 집계 길이. code/lib/rule_sweep.py 의 floor_per_s 와 같은 식·같은 순서라
    22채널 Rule sweep 이 쓴 값(results/rule_sweep_wkn/grid.parquet 의 floor 열)과 비트까지 같다(22채널 확인).
    그 grid.parquet 는 저장소에 없으므로 읽지 않고 식으로 계산한다.
    저장소의 quantum.csv 의 floor_per_s 는 CSV 반올림으로 2e-17 까지 달라(1계수 = floor 인 tick 의 비교가 뒤집힐 수 있어) 쓰지 않는다."""
    import poes_io
    from onboard_detector import tables as tbm
    tables = poes_io.load_tables()
    t = tbm.from_tables(tables["watchpoint"], tables["actionpoint"], "always_on_rule")
    dt_s = tables["watchpoint"]["sample_interval_s"]["value"]
    chans = [poes_io.nc_var_to_channel(v) for v in poes_io.MEPED_VARS]
    return {c: poes_io.quantum_spec(c) * dt_s * poes_io.sample_ratio(c, tables) / (t.bin_ms / 1000) for c in chans}


def floor(ch):
    return floors()[ch]


def bg_path(ch, method, c, sat):
    return OUT / "bg" / ch / f"bg_{method}_{B16.cfg_name(c)}_{sat}.npz"


def compute(args):
    """bg_methods.compute 와 같은 계산, 입력·floor 만 채널별."""
    ch, method, ci, sat = args
    c = B16.CONFIGS[method][ci]
    path = bg_path(ch, method, c, sat)
    if path.exists():
        return str(path), 0.0
    t0 = time.time()
    t, x = series(sat, ch)
    log = B16.LOG[method]
    y = np.log10(np.maximum(x, floor(ch))) if log else x
    m = np.full(len(t), np.nan); s = np.full(len(t), np.nan)
    n_fail, fail_msg = 0, ""
    if method == "comb":
        m, s = B16._comb(t, y, c["W"], c["J"])
    elif method == "hilbloc":
        m, s = B16._hilbloc(y, c["Lw"])
    elif method == "mad":
        b = S.daily_background(t, x, c["W"], S.BIN)
        j = np.searchsorted(b["day_ms"], t, side="right") - 1
        m = np.where(j >= 0, b["m"][np.maximum(j, 0)], np.nan); s = np.where(j >= 0, b["s"][np.maximum(j, 0)], np.nan)
    else:
        day = (t - 1) // B16.DAY
        for d in np.unique(day):
            cur = np.flatnonzero(day == d)
            lag = c.get("L", 0) if method == "madloglag" else 0      # gp 의 L 은 RBF 길이(일)라 지연이 아님(results/bg_methods_1016 의 GP 파일은
                                                                     # 지연 없이 계산된 것; 같은 결과를 내려면 여기서 구분)
            lo, hi = np.searchsorted(day, d - c["W"] - lag), np.searchsorted(day, d - lag)
            win = np.arange(lo, hi)
            ok = win[np.isfinite(y[win])]
            if len(ok) < 0.75 * c["W"] * B16.NOM:
                continue
            th, tn = t[ok] / B16.DAY, t[cur] / B16.DAY
            try:
                if method in ("madlog", "madloglag"):
                    med = np.median(y[ok])
                    mm, ss = np.full(len(cur), med), np.full(len(cur), 1.4826 * np.median(np.abs(y[ok] - med)))
                elif method == "harm":
                    mm, ss = B16._harm(th, y[ok], tn, c["H"], c["D"])
                elif method == "hilb":
                    mm, ss = B16._hilb(th, y[ok], tn, c["B"])
                else:
                    mm, ss = B16._gp(th, y[ok], tn, c["L"])
            except Exception as e:
                n_fail += 1
                fail_msg = fail_msg or repr(e)[:200]
                continue
            m[cur], s[cur] = mm, ss
        if n_fail:
            print(f"[bg] {ch} {method} {B16.cfg_name(c)} {sat}: {n_fail} 일 계산 실패(배경 없음), 첫 오류 {fail_msg}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")                     # 다 쓴 뒤 이름 바꾸기 — 멈췄다 이어 돌릴 때 잘린 파일을 '있음'으로 건너뛰지 않게
    with open(tmp, "wb") as f:
        np.savez_compressed(f, t=t, m=m, s=s, log=log, n_fail=n_fail)
    tmp.replace(path)
    return str(path), time.time() - t0


def threshold(z, k, fl):
    if bool(z["log"]):
        return np.maximum(10 ** (z["m"] + k * np.maximum(z["s"], 0)), fl)
    return np.maximum(z["m"] + k * z["s"], fl)


@functools.lru_cache(maxsize=None)
def dev_refs(sat):
    """수동 라벨·NOAA 목록 refs(개발 구간). 작은 이벤트 표시는 omni P6 기준(bg_methods 와 같음)."""
    t0, x0, hand, cat = S.src_raw(sat)
    return T.with_small(hand, t0, x0), cat


def grid_path(ch, method, c):
    return OUT / "grid" / f"{ch}_{method}_{B16.cfg_name(c)}.parquet"


def fsm_grid(args):
    """bg_methods.fsm_grid 와 같은 격자(k × S.candidates('fsm')), 수동 라벨·NOAA 목록 채점을 함께."""
    ch, method, ci = args
    c = B16.CONFIGS[method][ci]
    path = grid_path(ch, method, c)
    if path.exists():
        return str(path), 0.0
    t0 = time.time()
    fl = floor(ch)
    parts0 = []
    for sat in DEV:
        t, x = series(sat, ch)
        z = np.load(bg_path(ch, method, c, sat))
        assert (z["t"] == t).all()
        h, ct = dev_refs(sat)
        parts0.append((t, x, z, h, ct))
    rows = []
    for k in (B16.K_LOG if B16.LOG[method] else B16.K_LIN):
        reps = [(S.Replay(t, x, threshold(z, k, fl), np.full(len(t), np.nan)), h, ct) for t, x, z, h, ct in parts0]
        ph = [(r, h, np.empty(0, np.int64), None) for r, h, ct in reps]
        pc = [(r, ct, np.empty(0, np.int64), None) for r, h, ct in reps]
        for c_ in S.candidates("fsm"):
            rows.append({"channel": ch, "method": method, "cfg": B16.cfg_name(c), "k": k, **S.row(c_, S.evaluate(ph, c_)),
                         **{"cat_" + kk: v for kk, v in S.row({}, S.evaluate(pc, c_)).items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    return str(path), time.time() - t0


def select(g):
    """배경 × 채널마다, 기준(hand / catalogue)마다 한 조합(진입·해제 분리, bg_methods 의 'split' 과 같은 순서)."""
    sel = []
    for (ch, m), gm in g.groupby(["channel", "method"]):
        for basis, f1c, fpc in (("hand", "strict_f1", "strict_fp_per_obs_day"), ("catalogue", "cat_strict_f1", "cat_strict_fp_per_obs_day")):
            d = gm.sort_values([f1c, fpc, "ns", "ne", "k"], ascending=[False, True, True, True, True], kind="stable")
            sel.append({**d.iloc[0].to_dict(), "basis": basis})
    return pd.DataFrame(sel)


@functools.lru_cache(maxsize=None)
def test_refs():
    period = T.test_period()
    refs = S.tr8.reference_sets(S.TEST_LABEL, S.BIN)[0]
    hand, exh = S.prepare_refs(refs["hand_labels"], period)
    cat, exc = S.prepare_refs(S.catalogue_all(), period)
    return hand, exh, cat, exc, period


def evaluate_selected(sel):
    """선택한 조합의 개발 F1(선택에 쓴 값을 다시 계산)과 시험 F1, 두 채점."""
    hand, exh, cat, exc, period = test_refs()
    rows = []
    for _, r in sel.iterrows():
        c = FZ.cfg_of(r)
        cfg = next(cc for cc in B16.CONFIGS[r.method] if B16.cfg_name(cc) == r.cfg)
        fl = floor(r.channel)
        out = {"channel": r.channel, "method": r.method, "basis": r.basis, "cfg": r.cfg, "k": r.k, "ns": int(r.ns), "ne": int(r["ne"])}
        dev = []
        for sat in DEV:
            t, x = series(sat, r.channel)
            z = np.load(bg_path(r.channel, r.method, cfg, sat))
            h, ct = dev_refs(sat)
            dev.append((S.Replay(t, x, threshold(z, r.k, fl), np.full(len(t), np.nan)), h, ct))
        mh = S.evaluate([(rp, h, np.empty(0, np.int64), None) for rp, h, ct in dev], c)
        mc = S.evaluate([(rp, ct, np.empty(0, np.int64), None) for rp, h, ct in dev], c)
        t, x = series("metop03", r.channel)
        z = np.load(bg_path(r.channel, r.method, cfg, "metop03"))
        rp = S.Replay(t, x, threshold(z, r.k, fl), np.full(len(t), np.nan))
        th = S.evaluate([(rp, hand, exh, period)], c)
        tc = S.evaluate([(rp, cat, exc, period)], c)
        for pre, m in (("dev_h", mh), ("dev_c", mc), ("test_h", th), ("test_c", tc)):
            out.update({f"{pre}_f1": m["strict_f1"], f"{pre}_pod": m["strict_pod"], f"{pre}_far": m["strict_far"],
                        f"{pre}_tp": m["tp"], f"{pre}_fp": m["fp"], f"{pre}_fn": m["fn"]})
        rows.append(out)
    return pd.DataFrame(rows)


def check():
    """omni_p6: 배경 npz 와 선택·평가가 results/bg_methods_1016 과 같은지."""
    bad = 0
    for method in B16.CONFIGS:
        for c in B16.CONFIGS[method]:
            for sat in SATS:
                a, b = np.load(bg_path("omni_p6", method, c, sat)), np.load(B16.OUT / f"bg_{method}_{B16.cfg_name(c)}_{sat}.npz")
                same = (a["t"] == b["t"]).all() and np.allclose(a["m"], b["m"], equal_nan=True) and np.allclose(a["s"], b["s"], equal_nan=True)
                bad += not same
                if not same:
                    print("다름:", method, B16.cfg_name(c), sat, flush=True)
    ev = pd.read_csv(OUT / "selected_eval.csv")
    old = pd.read_csv(B16.OUT / "fsm_selected_eval.csv")
    old = old[(old.setting == "split") & (old["where"].isin(["src", "test"]))]
    for _, r in ev[ev.channel == "omni_p6"].iterrows():
        sc = "h" if r.basis == "hand" else "c"
        o = old[(old.method == r.method) & (old.basis == r.basis) & (old.scoring == sc)].set_index("where").f1
        ok = np.isclose(o["src"], r[f"dev_{sc}_f1"]) and np.isclose(o["test"], r[f"test_{sc}_f1"])
        bad += not ok
        print(f"{r.method:10s} {r.basis:9s} dev {r[f'dev_{sc}_f1']:.3f}/{o['src']:.3f} test {r[f'test_{sc}_f1']:.3f}/{o['test']:.3f}", "" if ok else "← 다름", flush=True)
    print("check:", "OK" if bad == 0 else f"{bad} 건 다름", flush=True)


if __name__ == "__main__":
    import multiprocessing as mp
    cmd = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    methods = sys.argv[3].split(",") if len(sys.argv) > 3 else list(B16.CONFIGS)
    t0 = time.time()
    if cmd == "compute":
        jobs = [(ch, m, i, sat) for ch in CHANNELS for m in methods for i in range(len(B16.CONFIGS[m])) for sat in SATS]
        jobs.sort(key=lambda j: (j[1] != "gp", j[1] != "harm", j[1] != "hilb"))          # 느린 것 먼저
        done = 0
        with mp.get_context("spawn").Pool(workers) as p:
            for path, dt in p.imap_unordered(compute, jobs, chunksize=1):
                done += 1
                if dt > 60 or done % 100 == 0:
                    print(f"{done}/{len(jobs)} {path.split('bg_channel_1026')[-1]} {dt:.0f}s {time.time()-t0:.0f}s", flush=True)
        print("compute done", len(jobs), f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "fsm":
        jobs = [(ch, m, i) for ch in CHANNELS for m in methods for i in range(len(B16.CONFIGS[m]))]
        done = 0
        with mp.get_context("spawn").Pool(workers) as p:
            for path, dt in p.imap_unordered(fsm_grid, jobs, chunksize=1):
                done += 1
                if done % 25 == 0:
                    print(f"{done}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
        print("fsm done", f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "select":
        g = pd.concat([pd.read_parquet(p) for p in sorted((OUT / "grid").glob("*.parquet"))], ignore_index=True)
        n_cfg = g.groupby(["method", "channel"]).cfg.nunique().unstack()                     # 배경마다 22채널 × 모든 cfg 가 다 있을 때만
        full = [m for m in n_cfg.index if n_cfg.loc[m].notna().sum() == len(CHANNELS) and (n_cfg.loc[m] == len(B16.CONFIGS[m])).all()]
        g = g[g.method.isin(full)]
        print("선택에 넣는 배경:", full, flush=True)
        sel = select(g)
        sel.to_csv(OUT / "selected.csv", index=False)
        evaluate_selected(sel).to_csv(OUT / "selected_eval.csv", index=False)
        (OUT / "manifest.json").write_text(json.dumps({"channels": CHANNELS, "configs": B16.CONFIGS, "k_lin": B16.K_LIN, "k_log": B16.K_LOG,
            "selection": "dev 5 spacecraft pooled; F1 -> FP/obs day -> ns -> ne -> k; entry/release separate; test not used",
            "floor": {ch: floor(ch) for ch in CHANNELS}}, indent=1), encoding="utf-8")
        print("select done", f"{time.time()-t0:.0f}s", flush=True)
    elif cmd == "check":
        check()
