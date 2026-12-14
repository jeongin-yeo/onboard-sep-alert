"""Repeat the background-estimator comparison on short bins (1 or 5 min): 2-s L1a samples in, RES-min inputs and results/bg_fine_<RES>min out.
배경 추정법 × 짧은 bin(1분·5분) 비교: 15분 평균이 지연 말고 이득이 있는지, 각 배경법을 최선으로 튜닝해서 본다. 15분 판(bg_channel · fft_orbit)과 같은 엔진(선택 순서·채점·k 격자)을 쓰고, bin 길이에 걸린 값만 바꾼다.
기존 15분 코드·결과·탑재 코어는 바꾸지 않는다(이 모듈이 실행 중에만 값을 바꿈, 출력은 results/bg_fine_<RES>min).

  입력   2초 L1a 표본(IFC·유효 범위 밖 제외, 코어와 같은 규칙) → RES 분 평균, 유효 표본이 명목의 3/4 이상인 bin 만(15분 판과 같은 3/4 규칙).
         omni_p6 = 그 평균. omni_p6_orbres = 1분 궤도 제거 잔차(fft_orbit 의 W3·H30 모형)의 RES 분 중앙값(포락선 채널).
  bin 에 걸린 값(15분 → RES 분)
         연속 횟수 N(진입·해제): 분으로 5·10·15·30·45·60·90·120 → tick = 분 ÷ RES  (15분 판은 1–6 tick = 15–90분)
         결측 리셋: 15분 판 '3 tick 연속 결측'(45분)을 같은 시간으로 → 45 ÷ RES tick
         하루 bin 수(배경 3/4 규칙 등): 1440 ÷ RES
         comb 의 궤도 지연 후보: 96–106.5 분(15분 판과 같은 범위)을 bin 단위로, 간격 0.05 분(15분 판 0.15 분)
         Hilbert(시각별): 포락선은 RES 분, 시각 칸은 15분 단위 ±0–4 칸  /  Hilbert(최근): 창 3.5·7·14 시간, 15분마다 갱신(48시간 창은 계산량 때문에 뺌)
         고조파 회귀: 상한이 나이퀴스트(720 / RES 회/일) → 1분 H ≤ 30, 5분 H ≤ 10. 궤도 주파수는 고조파 합 DFT(fft_orbit)
  GP 는 짧은 bin 에서 계산량이 커서 뺀다. 고조파 회귀는 D = 3 만(15분 판에서 D 1–3 차이 작음).
  유효 관측일(동점일 때만 쓰는 순위 기준)은 operating.pool 이 96 으로 나누므로 RES 판끼리만 비교 가능(F1 은 영향 없음).
Usage (from sem2/): python code/lib/bg_fine.py <RES> prep | compute [w] | fsm [w] [m1,m2] | select
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import functools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
if len(sys.argv) > 1 and sys.argv[1].isdigit():
    os.environ["BG_FINE_RES"] = sys.argv[1]                     # spawn 작업 프로세스도 같은 해상도(인자는 바뀌어 전달됨)
RES = int(os.environ.get("BG_FINE_RES", "1"))
BIN, PER_DAY = RES * 60_000, 1440 // RES
DATA = ACTA / "data" / "bg_fine" / f"{RES}min"

import sweep_full as S  # noqa: E402
import bg_methods as B16  # noqa: E402
import bg_channel as BC  # noqa: E402
import operating as OV  # noqa: E402
import fft_orbit as FO  # noqa: E402

# ---------------------------------------------------------------- bin 에 걸린 값 바꾸기
S.BIN = BIN
S.COUNTS = [m // RES for m in (5, 10, 15, 30, 45, 60, 75, 90, 120) if m % RES == 0]
B16.NOM = PER_DAY
B16.LAGS = np.round(np.arange(96.0, 106.501, 0.05) / RES, 4)
RESET_TICKS = 45 // RES
BC.OUT = ACTA / "results" / f"bg_fine_{RES}min"
BC.CHANNELS = os.environ.get("BG_FINE_CH", "omni_p6").split(",")      # 궤도 제거 채널은 BG_FINE_CH=omni_p6_orbres 로 따로
HMAX = 30 if RES == 1 else 10


class ReplayRes(OV.Replay):
    """결측 리셋을 같은 시간(45분)으로: 15분 판 3 tick → RES 분 판 45/RES tick."""
    def __init__(self, t, x, threshold, p):
        self.t, self.x, self.threshold, self.p = map(np.asarray, (t, x, threshold, p))
        self.n = len(t)
        observed = np.isfinite(x)
        run = np.arange(self.n) - np.maximum.accumulate(np.where(observed, np.arange(self.n), -1))
        self.reset = ~observed & (run == RESET_TICKS)
        self.reset_idx = np.flatnonzero(self.reset)
        valid_rule = observed & np.isfinite(threshold)
        self.rule_yes = valid_rule & (x >= threshold)
        self.rule = OV.Qualifier(self.rule_yes, (valid_rule & ~self.rule_yes) | self.reset)
        self.hi, self.lo, self.fsm_low = {}, {}, {}
        self.score_cache = {}


S.Replay = ReplayRes


def harm_fine(th, y, tn, H, D):
    """고조파 회귀(bg_methods._harm 와 같은 꼴: 3σ 반복 잘라내기, s = 잘린 잔차의 MAD) — 궤도 주파수는 고조파 합 DFT, 상한은 나이퀴스트."""
    import scipy.linalg
    fo = FO.f_orb_fft(th, y)
    A = FO.design(th, fo, H, D)
    w = np.ones(len(y), bool)
    sd = np.nan
    for _ in range(5):
        coef = scipy.linalg.lstsq(A[w], y[w], lapack_driver="gelsy")[0]
        r = y - A @ coef
        sd = 1.4826 * np.median(np.abs(r[w] - np.median(r[w])))
        nw = np.abs(r - np.median(r[w])) <= 3 * max(sd, 1e-6)
        if nw.sum() < A.shape[1] + 10 or (nw == w).all():
            break
        w = nw
    return FO.design(tn, fo, H, D) @ coef, np.full(len(tn), sd)


B16._harm = lambda th, y, tn, H, D: harm_fine(th, y, tn, H, D)


TOD = 96                                                          # 시각 칸은 15분 단위(1440 칸을 매일 돌면 계산이 너무 큼)


def hilb_fine(th, y, tn, B):
    """bg_methods._hilb 와 같은 계산(결측 선형 보간한 RES 분 격자에서 Hilbert 포락선), 시각 칸만 15분 단위 ±B 칸."""
    from scipy.signal import hilbert
    r = y - np.median(y)
    gi = np.rint((th - th[0]) * PER_DAY).astype(int)
    grid = np.full(gi.max() + 1, np.nan)
    grid[gi] = r
    good = np.flatnonzero(np.isfinite(grid))
    grid = np.interp(np.arange(len(grid)), good, grid[good])
    env = np.abs(hilbert(grid))[gi]
    tod = np.floor((th % 1.0) * TOD).astype(int) % TOD
    tdn = np.floor((tn % 1.0) * TOD).astype(int) % TOD
    m = np.full(TOD, np.nan); s = np.full(TOD, np.nan)
    order = np.argsort(tod, kind="stable")
    bounds = np.searchsorted(tod[order], np.arange(TOD + 1))
    for b in range(TOD):
        idx = np.concatenate([order[bounds[(b + d) % TOD]:bounds[(b + d) % TOD + 1]] for d in range(-B, B + 1)])
        if len(idx) >= 3:
            m[b] = np.median(y[idx]); s[b] = np.median(env[idx])
    return m[tdn], s[tdn]


B16._hilb = hilb_fine
STRIDE = 15 // RES


def hilbloc_fine(y, Lw):
    """bg_methods._hilbloc 와 같은 정의(최근 Lw tick 의 중앙값, |H(y − m)| 의 평균)를 15분마다 갱신(그 사이 tick 은 직전 값)."""
    from scipy.signal import hilbert
    n = len(y)
    m = np.full(n, np.nan); s = np.full(n, np.nan)
    ends = np.arange(Lw - 1, n - 1, STRIDE)
    for c0 in range(0, len(ends), 20000):
        e = ends[c0:c0 + 20000]
        w = y[e[:, None] - np.arange(Lw - 1, -1, -1)[None, :]]
        good = np.isfinite(w).all(axis=1)
        if not good.any():
            continue
        ww = w[good]
        med = np.median(ww, axis=1)
        env = np.abs(hilbert(ww - med[:, None], axis=1)).mean(axis=1)
        for ee, mm, ss in zip(e[good], med, env):
            m[ee + 1:ee + 1 + STRIDE] = mm; s[ee + 1:ee + 1 + STRIDE] = ss
    return m, s


B16._hilbloc = hilbloc_fine

h = lambda hrs: int(round(hrs * 60 / RES))
B16.CONFIGS = {
    "madlog": [dict(W=w) for w in (1, 2, 3, 7)],
    "mad": [dict(W=w) for w in (1, 3, 7)],
    "madloglag": [dict(W=1, L=1), dict(W=2, L=1), dict(W=3, L=1)],
    "harm": [dict(W=w, H=hh, D=3) for w in (2, 3, 7) for hh in sorted({10, HMAX})],
    "hilb": [dict(W=w, B=b) for w in (1, 3, 7) for b in (0, 1, 2, 4)],             # B: 15분 시각 칸 ±B(±0–60분)
    "hilbloc": [dict(Lw=h(x)) for x in (3.5, 7, 14)],
    "comb": [dict(W=w, J=j) for w in (1, 3) for j in (1, 2, 4, 7, 14)],
}
B16.LOG.update({"madlog": True, "mad": False, "madloglag": True, "harm": True, "hilb": True, "hilbloc": True, "comb": True})
_floor0 = BC.floor
BC.floor = lambda ch: 1e-3 if ch == "omni_p6_orbres" else _floor0("omni_p6")


def _raw(sat, ch, bounds):
    d = pd.read_parquet(DATA / f"{sat}_{ch}.parquet")
    keep = (d.t_end_ms > bounds[0]) & (d.t_end_ms <= bounds[1])
    return d.loc[keep, "t_end_ms"].to_numpy(np.int64), d.loc[keep, "mean"].to_numpy(float)


BC.raw = _raw


def _src_raw(sat):
    """개발 구간 입력 + 라벨(15분 판 S.src_raw 와 같은 라벨·구간, bin 만 RES 분)."""
    (_, da, db), = S.sw.dev_segments()
    t, x = _raw(sat, "omni_p6", (da, db))
    hand = S.dsm.event_refs(S.dsm.load_hand_labels(sat, commit=S.TRAIN_LABEL), BIN)
    hand = hand[(hand.onset_ms > da) & (hand.onset_ms <= db)].reset_index(drop=True)
    cat = S.catalogue_all()
    cat = cat[(cat.onset_ms > da) & (cat.onset_ms <= db)].reset_index(drop=True)
    return t, x, hand, cat


_src_raw15 = S.src_raw
S.src_raw = _src_raw


@functools.lru_cache(maxsize=None)
def _dev_refs(sat):
    """수동 라벨·NOAA 목록 refs(RES 분 bin). 작은 이벤트 표시는 15분 omni P6 기준 그대로(15분 판과 같은 사건이 작은 사건)."""
    t15, x15, _, _ = _src_raw15(sat)
    _, _, hand, cat = _src_raw(sat)
    return BC.T.with_small(hand, t15, x15), cat


BC.dev_refs = _dev_refs


# ---------------------------------------------------------------- 입력 만들기
def prep_sat(sat):
    """2초 표본 → RES 분 평균(3/4 규칙), 그리고 궤도 제거 잔차 채널. 연속 격자(bin 끝 시각)."""
    import pyarrow.parquet as pq
    import poes_io
    from onboard_detector import resample as rs
    a, b = BC.bounds(sat)
    a0 = a - 8 * 86_400_000
    var, parts = poes_io.nc_var("omni_p6"), []
    for ym in poes_io._months(pd.Timestamp(a0, unit="ms").strftime("%Y%m%d"), pd.Timestamp(b - 1, unit="ms").strftime("%Y%m%d")):
        f = poes_io.l1a_parquet_path(sat, ym)
        if not f.exists():
            continue
        g = pq.read_table(f, columns=["time", var, "mep_IFC_on"]).to_pandas().sort_values("time")
        t = g["time"].to_numpy(np.int64)
        v, fl = g[var].to_numpy(float), g["mep_IFC_on"].to_numpy()
        ok = (rs.ifc_mask(t, fl) != 1) & np.isfinite(v) & (v >= rs.VALID_RANGE[0]) & (v <= rs.VALID_RANGE[1]) & (t >= a0) & (t < b)
        parts.append(pd.DataFrame({"t_end_ms": t[ok] // BIN * BIN + BIN, "x": v[ok]}))
    d = pd.concat(parts, ignore_index=True).groupby("t_end_ms")["x"].agg(["sum", "size"])
    nominal = RES * 60 / 2.0
    mean = (d["sum"] / d["size"]).where(d["size"] >= 0.75 * nominal)
    grid = np.arange((a0 // BIN) * BIN + BIN, b + 1, BIN, dtype=np.int64)
    DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"t_end_ms": grid, "mean": mean.reindex(grid).to_numpy()}).to_parquet(DATA / f"{sat}_omni_p6.parquet", index=False)
    # 궤도 제거 잔차: fft_orbit 의 W3·H30 모형(1분 잔차)을 RES 분 중앙값으로
    m1 = pd.read_parquet(FO.DATA / "min" / f"{sat}.parquet")
    tt = m1.t_ms.to_numpy(np.int64)
    y = np.log10(np.maximum(m1.x.to_numpy(float), FO.FLOOR))
    day = tt // FO.DAY
    r = np.full(len(tt), np.nan)
    for dd in range(a // FO.DAY, (b - 1) // FO.DAY + 1):
        cur = np.flatnonzero(day == dd)
        if not len(cur):
            continue
        lo, hi = np.searchsorted(day, dd - 3), np.searchsorted(day, dd)
        if hi - lo < 0.75 * 3 * 1440:
            continue
        th = (tt[lo:hi] - (dd - 3) * FO.DAY) / FO.DAY
        try:
            import scipy.linalg
            fo = FO.f_orb_fft(th, y[lo:hi])
            A = FO.design(th, fo, 30, 3)
            coef = scipy.linalg.lstsq(A, y[lo:hi], lapack_driver="gelsy")[0]
        except Exception:
            continue
        r[cur] = y[cur] - (FO.design((tt[cur] - (dd - 3) * FO.DAY) / FO.DAY, fo, 30, 3) @ coef - coef[0])
    tb = tt // BIN * BIN + BIN
    q = pd.DataFrame({"t_end_ms": tb, "r": r}).dropna().groupby("t_end_ms")["r"].agg(["median", "size"])
    q = q[q["size"] >= max(1, int(0.75 * RES))]
    pd.DataFrame({"t_end_ms": grid, "mean": (10 ** q["median"]).reindex(grid).to_numpy()}).to_parquet(
        DATA / f"{sat}_omni_p6_orbres.parquet", index=False)
    return sat


if __name__ == "__main__":
    import multiprocessing as mp
    cmd = sys.argv[2]
    t0 = time.time()
    if cmd == "prep":
        with mp.get_context("spawn").Pool(6) as p:
            for s in p.imap_unordered(prep_sat, BC.SATS):
                print("prep", s, f"{time.time() - t0:.0f}s", flush=True)
    else:
        sys.argv = [sys.argv[0]] + sys.argv[2:]                    # bg_channel 의 main 인자 꼴로
        src = open(BC.__file__, encoding="utf-8").read()
        main_src = src[src.index('if __name__ == "__main__":'):].replace('if __name__ == "__main__":', "if True:", 1)
        exec(compile(main_src, BC.__file__, "exec"), BC.__dict__)
    print(cmd, "done", f"{time.time() - t0:.0f}s", flush=True)
