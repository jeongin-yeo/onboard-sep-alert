"""Grid search of k-of-N (window-fraction) persistence for the always-on TCN and the rule-gated TCN, on stored OOF/test scores.

kofn_rule.py 의 Rule 형식(최근 T 분 중 비율 q 가 임계 이상이면 진입, 최근 Te 분 중 진입 임계 이상 비율 ≤ qe 면 해제)을 TCN 점수 p 에 그대로 적용한다.

  always-on TCN   진입: 최근 T 분(관측 3/4 이상)에서 p ≥ ts 인 비율 ≥ q.   해제: 최근 Te 분에서 p > te 인 비율 ≤ qe.
  rule-gated TCN  게이트: 최근 Tg 분에서 x ≥ 10^(m + kg·s) 인 비율 ≥ qg 이면 열림(래치, TCN 해제 때까지). 열린 동안 위 진입·해제.
                  점수는 저장된 always-on 점수(배경 고정 없음 — 배경을 고정하면 재추론이 필요해 여기서는 다루지 않음).
  연속 지속 설정과의 대응: always-on 4 tick 연속 ≥ 0.99 = (T 60, q 1, ts 0.99); 해제 6 tick ≤ 0.5 = (Te 90, te 0.5, qe 0).
                       게이트 5 tick 연속 ≥ 10^m = (kg 0, Tg 75, qg 1).
  결측: 창 안 관측 비율 3/4 미만이면 조건 거짓(세 번째 연속 결측 리셋은 쓰지 않음 — kofn_rule.py 와 같음).
  선택: 개발 5기 합산 손라벨 F1 을 시드 0·1·2 평균으로, 같으면 유효 관측일당 FP, T 짧은 순, ts 높은 순. 해제는 먼저 (Te 120, te 0.5, qe 0.2) 로
        진입 격자를 훑고, 상위 10 진입에서 해제 격자. Metop-C 는 고른 뒤에만 채점(시드별, 평균 보고).
  다른 모델(3채널 입력 등)은 환경 변수 KOFN_OUT(출력 폴더)·KOFN_TAG·KOFN_SPEC(학습 결과 폴더)으로 바꾼다.
Usage (from sem2/): python code/lib/kofn_tcn.py grid [workers] [ai|gated ...] | select
Output: results/kofn_tcn_1107/{grid_ai.parquet, grid_gated.parquet, selected.csv, summary.md}
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
os.chdir(ACTA)
import match  # noqa: E402
import operating as OV  # noqa: E402
import eval_model as EM  # noqa: E402

OUT = ACTA / "results" / os.environ.get("KOFN_OUT", "kofn_tcn_1107")          # 다른 모델(3채널 입력 등)은 환경 변수로 바꾼다
TAG = os.environ.get("KOFN_TAG", "v_madlog_W1_win40")
SPEC = os.environ.get("KOFN_SPEC", str(ACTA / "results/training_full_1015/all5/madlog_W1_win40"))
SEEDS = (0, 1, 2)
RES = 15
OBS = 0.75
TSS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]
TS = [15, 30, 45, 60, 90, 120, 180, 240, 360, 480]
QS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
TE0, TEL0, QE0 = 120, 0.5, 0.2
TES, TELS, QES = [30, 60, 120, 240, 480], [0.3, 0.5, 0.6, 0.8], [0.0, 0.1, 0.2]
TOP = 10                                                 # 해제 격자를 도는 진입 상위 개수(표 생성기도 이 상수를 읽는다)
GATES = [(kg, Tg, qg) for kg in (0.0, 0.5) for Tg in (75, 180, 360) for qg in (0.6, 1.0)]
METRICS = ["strict_f1", "strict_pod", "strict_far", "strict_fp_per_obs_day", "tp", "fp", "fn", "delays_median_h", "ai_call_frac"]
TOL = int(match.TOL_H * match.H_MS)
_PARTS = {}


# ---------------------------------------------------------------- 입력
def load_parts(which):
    """which = 'dev' | 'test' → {seed: [(rep, hand, excluded, period, m, s), ...]}"""
    key = which
    if key in _PARTS:
        return _PARTS[key]
    out = {}
    for seed in SEEDS:
        parts = []
        if which == "dev":
            oof = pd.read_parquet(EM.roots(SPEC, "all5", seed)[0])
            for (rep, hand, ex, cat, exc, period), sat in zip(EM.src_parts("all5", "madlog", 1, 0.5, oof), EM.S.sel.TRAIN_SOURCES["all5"]):
                m, s = EM.bg(sat, "madlog", 1)
                parts.append((rep, hand, ex, period, m, s))
        else:
            rep, hand, ex, cat, exc, period = EM.test_parts(TAG, SPEC, "all5", "madlog", 1, 0.5, seed)[0]
            m, s = EM.bg("metop03", "madlog", 1)
            parts.append((rep, hand, ex, period, m, s))
        out[seed] = parts
    _PARTS[key] = out
    return out


# ---------------------------------------------------------------- 조건 배열
def roll(v, n):
    c = np.r_[0, np.cumsum(v, dtype=np.int64)]
    out = np.zeros(len(v), np.int64)
    out[n - 1:] = c[n:] - c[:-n]
    out[:n - 1] = c[1:n]
    return out


def cond(valid, yes, T, q):
    """최근 n = T/RES tick 에서 관측 ≥ OBS·n 이고 yes 비율 ≥ q (yes 는 valid 안에서)."""
    n = max(1, T // RES)
    o, a = roll(valid, n), roll(valid & yes, n)
    return (o >= np.ceil(OBS * n)) & (a >= q * o - 1e-9) & (a > 0)


def cond_release(valid, above, Te, qe):
    n = max(1, Te // RES)
    o, a = roll(valid, n), roll(valid & above, n)
    return (o >= np.ceil(OBS * n)) & (a <= qe * o + 1e-9)


def first_at_or_after(idx, pos):
    j = np.searchsorted(idx, pos)
    return int(idx[j]) if j < len(idx) else None


def run_ai(entry, release, N):
    ei, ri = np.flatnonzero(entry), np.flatnonzero(release)
    starts, ends, pos = [], [], 0
    while True:
        a = first_at_or_after(ei, pos)
        if a is None:
            break
        b = first_at_or_after(ri, a + 1)
        starts.append(a)
        ends.append(N if b is None else b)
        if b is None:
            break
        pos = b + 1
    return np.asarray(starts, int), np.asarray(ends, int), [(0, N)]


def run_gated(gate, entry, release, N):
    gi, ei, ri = np.flatnonzero(gate), np.flatnonzero(entry), np.flatnonzero(release)
    starts, ends, gates, pos = [], [], [], 0
    while True:
        g = first_at_or_after(gi, pos)
        if g is None:
            break
        a = first_at_or_after(ei, g)
        c = first_at_or_after(ri, g)
        a = N if a is None else a
        c = N if c is None else c
        if c < a:                       # 경보 전에 게이트가 닫힘
            gates.append((g, c + 1))
            pos = c + 1
            continue
        if a >= N:
            gates.append((g, N))
            break
        b = first_at_or_after(ri, a + 1)
        b = N if b is None else b
        gates.append((g, min(b + 1, N)))
        starts.append(a)
        ends.append(b)
        if b >= N:
            break
        pos = b + 1
    return np.asarray(starts, int), np.asarray(ends, int), gates


# ---------------------------------------------------------------- 평가
def small_pod(rep, starts, hand, ex, period):
    t = rep.t
    times = t[starts]
    keep = np.ones(len(times), bool)
    if period is not None:
        keep &= (times > period[0]) & (times <= period[1])
    for e in ex:
        keep &= np.abs(times - e) > TOL
    times = times[keep]
    on = hand.onset_ms.to_numpy(np.int64)
    small = hand.small.to_numpy(bool)
    pairs = match.match_onsets(times, on, TOL)
    hit = np.zeros(len(on), bool)
    for j in pairs.values():
        hit[j] = True
    return (hit & small).sum() / max(1, small.sum()), (hit & ~small).sum() / max(1, (~small).sum())


def evaluate(parts, mode, c, want_small=False):
    """c = dict(ts, T, q, Te, te, qe[, kg, Tg, qg]) → pooled metrics (+ small/large POD)."""
    rows, sp, lp = [], [], []
    for rep, hand, ex, period, m, s in parts:
        p = rep.p
        valid = np.isfinite(p)
        cache = rep.score_cache.setdefault("_kofn", {})
        ke = ("e", c["ts"], c["T"], c["q"])
        if ke not in cache:
            cache[ke] = cond(valid, p >= c["ts"], c["T"], c["q"])
        kr = ("r", c["te"], c["Te"], c["qe"])
        if kr not in cache:
            cache[kr] = cond_release(valid, p > c["te"], c["Te"], c["qe"])
        N = len(p)
        if mode == "ai":
            a, b, g = run_ai(cache[ke], cache[kr], N)
        else:
            kg = ("g", c["kg"], c["Tg"], c["qg"])
            if kg not in cache:
                thr = np.maximum(10 ** (m + c["kg"] * np.maximum(s, 0)), EM.floor())
                vx = np.isfinite(rep.x) & np.isfinite(m)
                cache[kg] = cond(vx, rep.x >= thr, c["Tg"], c["qg"])
            a, b, g = run_gated(cache[kg], cache[ke], cache[kr], N)
        rows.append(OV.score_arrays(rep, a, b, g, hand, ex, period))
        if want_small:
            s_, l_ = small_pod(rep, a, hand, ex, period)
            sp.append(s_); lp.append(l_)
    r = OV.pool(rows, "ai" if mode == "ai" else "gated")
    out = {k: r[k] for k in METRICS}
    if want_small:
        out["small_pod"], out["large_pod"] = float(np.mean(sp)), float(np.mean(lp))
    return out


def eval_seeds(mode, c, which="dev", want_small=False):
    parts = load_parts(which)
    per = [evaluate(parts[seed], mode, c, want_small) for seed in SEEDS]
    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    out.update({f"{k}_s{seed}": per[i][k] for i, seed in enumerate(SEEDS) for k in ("strict_f1", "strict_pod", "strict_far")})
    return out


def _job(args):
    mode, c = args
    return {**c, **eval_seeds(mode, c)}


def entry_grid(mode):
    cands = []
    gates = GATES if mode == "gated" else [(None, None, None)]
    for kg, Tg, qg in gates:
        for ts in TSS:
            for T in TS:
                for q in QS:
                    c = dict(ts=ts, T=T, q=q, Te=TE0, te=TEL0, qe=QE0)
                    if mode == "gated":
                        c.update(kg=kg, Tg=Tg, qg=qg)
                    cands.append(c)
    return cands


def release_grid(top):
    cands = []
    for _, r in top.iterrows():
        base = {k: r[k] for k in ("ts", "T", "q") + (("kg", "Tg", "qg") if "kg" in r else ())}
        base["T"] = int(base["T"])
        if "Tg" in base:
            base["Tg"] = int(base["Tg"])
        for Te in TES:
            for te in TELS:
                for qe in QES:
                    if (Te, te, qe) == (TE0, TEL0, QE0):
                        continue
                    cands.append({**base, "Te": Te, "te": te, "qe": qe})
    return cands


def order(g):
    return g.sort_values(["strict_f1", "strict_fp_per_obs_day", "T", "ts"], ascending=[False, True, True, False])


def grid(mode, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"grid_{mode}.parquet"
    t0 = time.time()
    cands = entry_grid(mode)
    print(f"[{mode}] entry grid {len(cands)} configs × {len(SEEDS)} seeds, workers {workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=load_parts, initargs=("dev",)) as ex:
        rows = list(ex.map(_job, [(mode, c) for c in cands], chunksize=8))
    g = pd.DataFrame(rows)
    g.to_parquet(path, index=False)
    print(f"[{mode}] entry done {time.time() - t0:.0f}s; best dev F1 {g.strict_f1.max():.3f}", flush=True)
    top = order(g).head(TOP)
    cands = release_grid(top)
    print(f"[{mode}] release grid {len(cands)} configs", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=load_parts, initargs=("dev",)) as ex:
        rows += list(ex.map(_job, [(mode, c) for c in cands], chunksize=8))
    g = pd.DataFrame(rows)
    g.to_parquet(path, index=False)
    print(f"[{mode}] grid done {time.time() - t0:.0f}s; best dev F1 {g.strict_f1.max():.3f}", flush=True)


def select():
    rows = []
    for mode in ("ai", "gated"):
        path = OUT / f"grid_{mode}.parquet"
        if not path.exists():
            continue
        g = pd.read_parquet(path)
        best = order(g).iloc[0]
        keys = ("ts", "T", "q", "Te", "te", "qe") + (("kg", "Tg", "qg") if mode == "gated" else ())
        c = {k: (int(best[k]) if k in ("T", "Te", "Tg") else float(best[k])) for k in keys}
        dev = eval_seeds(mode, c, "dev", True)
        tst = eval_seeds(mode, c, "test", True)
        rows.append(dict(mode=mode, setting="k-of-N (dev-selected)", **c,
                         **{"dev_" + k: v for k, v in dev.items()}, **{"test_" + k: v for k, v in tst.items()}))
        # 운용점 숫자는 코드에 적지 않는다(고른 값은 selected.csv 에만)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "selected.csv", index=False)
    cols = ["mode", "setting", "ts", "T", "q", "Te", "te", "qe", "kg", "Tg", "qg", "dev_strict_f1", "test_strict_f1", "test_strict_pod",
            "test_strict_far", "test_small_pod", "test_large_pod", "test_delays_median_h", "test_ai_call_frac", "test_fp", "test_tp", "test_fn"]
    cols = [c for c in cols if c in d]
    # summary.md 에는 실행 시각을 적지 않는다(다시 돌려도 같은 파일). 비교 기준인 Rule 행은 rule_paper.csv 에서 읽는다
    rp = pd.read_csv(ACTA / "results" / "kofn_tcn_1107" / "rule_paper.csv").set_index("setting").loc["k-of-N rule (dev-selected)"]
    md = ["# k-of-N persistence for the TCN modes (stored scores, no freeze)", "",
          d[cols].round(3).to_string(index=False), "",
          f"Reference (results/kofn_tcn_1107/rule_paper.csv, k-of-N rule (dev-selected)): test F1 {rp.test_strict_f1:.3f}, "
          f"POD {rp.test_strict_pod:.3f}, FAR {rp.test_strict_far:.3f}, median delay {rp.test_delays_median_h:.1f} h.",
          "Per-seed test F1: " + "; ".join(f"{r['mode']} {r['setting']}: " + ", ".join(f"{r[f'test_strict_f1_s{s}']:.3f}" for s in SEEDS) for _, r in d.iterrows())]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "select"
    if cmd == "grid":
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 16
        modes = sys.argv[3:] or ["ai", "gated"]
        for mode in modes:
            grid(mode, w)
        select()
    else:
        select()
