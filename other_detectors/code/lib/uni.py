"""Transfer to other orbits and detectors: evaluate minimal-tuning alert rules (R1–R6) on every downloaded 15-minute tick series against the NOAA SEP list.
다른 궤도·검출기로의 전이 — 최소 튜닝 경보 규칙(내려받은 자료 모두에, 최소한의 튜닝으로 SEP 경보).
code/0_data/17_unify.py(9개 자료, D 고정 연속 규칙)를 넓힌다: 자료 추가(SAMPEX, SOHO EPHIN, STEREO-A/B, BioSentinel)와 지속 규칙(k-of-N).
결과를 보기 전에 고정한 것:
  배경   전날 UTC 하루 log10 중앙값 m, s = 1.4826 MAD. 그날 tick 이 1/4(24개) 이상일 때만, 없으면 마지막 배경을 3일까지 이어 씀(unify 와 같음).
         log 입력 하한 = 그 자료 양수 값의 0.1 백분위수 × 0.5(라벨 없이 자료에서).
  D 격자 0.05–1.0 dex.
  규칙   R1  Metop 운용점 그대로: 임계 10^(m + 0.5 s), 5 tick 연속(진입·해제)
         R2  임계 10^(m + D), N tick 연속(진입 = 해제 N)                 D ∈ DS, N ∈ {3, 5, 8}
         R3  임계 10^(m + D), k-of-N: 최근 T 분 중 비율 ≥ q 진입, 최근 Te 분 중 진입 임계 위 비율 ≤ 0.2 해제
                                                                        D ∈ DS, T ∈ {75, 180, 360}, q ∈ {0.4, 0.6, 0.8}, Te ∈ {75, 240}
         R5  임계 10^(m + max(a·s, D_min)) — 흔들림이 크면 a·s, 작으면 하한 D_min, N tick 연속   a ∈ {0.5–3}, D_min ∈ {0.1–0.4}
         R6  R5 의 임계 + k-of-N(T ∈ {180, 360}, q ∈ {0.6, 0.8}, Te = 240)
         연속·k-of-N 모두 창 안 관측 비율 하한 OBS ∈ {0.75, 0.4}(듬성한 자료용) — 격자의 일부.
  선택   R2·R3: 한 자료를 빼고 나머지 자료 평균 F1 최대인 설정을 그 자료에(leave-one-out, 범용 상수). 자기 자료 최고(낙관)도 나란히.
         R4: 그 자료 앞 절반 기간에서 a 하나만(나머지는 R5 의 LOO 설정 그대로) 고르고 뒤 절반에 적용(최소 튜닝, 한 숫자).
  채점   NOAA SWPC SEP 목록 ±24 h 일대일(지구 근처 기준). 손라벨 없음.
         STEREO 는 지구와 가까운 기간만(평균 이동 22°/년 근사로 각거리 ≲25°): A 2022-07–2024-06, B 2006-11–2008-06.
         BioSentinel 은 지구를 뒤따르는 태양 궤도(2022-11–) — 목록 기준이 갈수록 안 맞을 수 있음(그대로 보고).
         제외: PSP·Rosetta(지구에서 멂), MAVEN(하루치뿐), CSSWE(목록 사건에 자료 없음).
SETS·load()·background()·run_rule()·score() 는 다른 스크립트(uni_recipe, uni_more, recipe_core, code/1_eval/*)도 불러 쓴다.
Usage (from other_detectors/): python code/lib/uni.py [workers]  → results/uni_1031/{grid.parquet, summary.md, summary.csv}
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import itertools
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
for _p in (str(HERE), str(ACTA), str((_EW / "sem2/code/lib"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import apply_tune as AT  # noqa: E402
from operating import score_arrays, pool, prepare_refs  # noqa: E402

OUT = MULTI / "results" / "uni_1031"
BIN = 900_000
DAY = 86_400_000
DS = [0.05, 0.07, 0.09, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]   # 0.5 까지만 두면 끝값이 골라지므로 1.0 까지 둔다
SETS = [  # 이름, 궤도, 파일, 열, 시작, 끝, 메모
    ("Metop-C", "LEO", MULTI / "data/gap/agg/metop03_omni_p6_none_bf3-4.parquet", "omni_p6", "2019-01-01", "2026-10-01", ""),
    ("PROBA-1", "LEO", MULTI / "data/srem/proba1_15min.parquet", "S14", None, None, ""),
    ("SAMPEX", "LEO", (_EW / "other_detectors/results/sampex/sampex_1019/ticks_PLO.parquet"), "x", None, None, "PET PLO"),
    ("CIRBE |λm|≥45°", "LEO", MULTI / "data/gap/cubesat/cirbe_lat45_bf1-8.parquet", "PEN", None, None, "sparse"),
    ("INTEGRAL", "HEO", MULTI / "data/srem/integral_15min.parquet", "S14", None, None, ""),
    ("SOHO EPHIN", "L1", MULTI / "data/soho_ephin/ephin_15min.parquet", "B", None, None, "B detector (A 는 잡음 증가로 1996→2024 200배)"),
    ("Herschel", "L2", MULTI / "data/srem/herschel_15min.parquet", "S14", None, None, ""),
    ("Planck", "L2", MULTI / "data/srem/planck_15min.parquet", "S14", None, None, ""),
    ("CRaTER", "Moon", MULTI / "data/lro_crater/crater_15min.parquet", "GOOD", None, None, ""),
    ("STEREO-A", "helio (near Earth)", MULTI / "data/stereo_het/sta_15min.parquet", "PSUM", "2022-07-01", "2024-07-01", "13.6–40.5 MeV sum"),
    ("STEREO-B", "helio (near Earth)", MULTI / "data/stereo_het/stb_15min.parquet", "PSUM", "2006-11-01", "2008-07-01", "13.6–40.5 MeV sum"),
    ("BioSentinel", "helio (trailing)", MULTI / "data/biosentinel/bios_15min.parquet", "DOSE", None, None, "dose rate"),
]
_D = {}


class Lite:
    def __init__(self, t, x, thr):
        self.t, self.x, self.threshold = t, x, thr
        self.p = np.full(len(t), np.nan)
        self.score_cache = {}


def background(t, x):
    """전날 UTC 하루 log10 중앙값·MAD(1/4 규칙), 없으면 3일까지 이어 씀. 반환 (m, s, floor, y) — m·s·y(log10 입력)는 tick 별, floor 는 값 하나."""
    pos = x[np.isfinite(x) & (x > 0)]
    floor = 0.5 * np.percentile(pos, 0.1) if len(pos) else 1e-9
    y = np.log10(np.maximum(x, floor))
    y[~np.isfinite(x)] = np.nan
    day = (t - 1) // DAY
    d0, d1 = int(day.min()), int(day.max())
    md, sd = np.full(d1 - d0 + 2, np.nan), np.full(d1 - d0 + 2, np.nan)
    df = pd.DataFrame({"d": day - d0, "y": y}).dropna()
    g = df.groupby("d")["y"]
    med = g.median()
    cnt = g.size()
    mad = df.assign(r=lambda q: (q.y - q.d.map(med)).abs()).groupby("d")["r"].median() * 1.4826
    ok = cnt >= 24
    md[med.index[ok] + 1] = med[ok].to_numpy()                 # 날 d 의 배경 = 날 d−1 의 통계
    sd[mad.index[ok] + 1] = mad[ok].to_numpy()
    last, age = np.nan, 99
    lasts = np.nan
    for i in range(len(md)):                                   # 3일까지 이어 씀
        if np.isfinite(md[i]):
            last, lasts, age = md[i], sd[i], 0
        else:
            age += 1
            if age <= 3:
                md[i], sd[i] = last, lasts
    j = day - d0
    return md[j], sd[j], floor, y


def load(i):
    if i in _D:
        return _D[i]
    name, orbit, path, col, a, b, note = SETS[i]
    d, te = AT.load_ticks(path, a, b)
    x = d[col].to_numpy(np.float64)
    m, s, floor, y = background(te, x)
    per = (int(te[0]), int(te[-1]))
    # 목록 사본은 실행마다 pid 이름으로 새로 생기므로 results 가 아니라 임시 폴더에 쓴다(내용은 그대로 읽어 씀)
    import tempfile
    refs, exc = prepare_refs(AT.catalogue(per[0], per[1], Path(tempfile.gettempdir()) / f"noaa_{i}_{os.getpid()}.csv"), per)
    _D[i] = dict(te=te, x=x, y=y, m=m, s=s, floor=floor, refs=refs, exc=exc, per=per,
                 valid=float(np.isfinite(x).mean()), s_med=float(np.nanmedian(s)))
    return _D[i]


def roll(v, n):
    c = np.r_[0, np.cumsum(v, dtype=np.int64)]
    out = np.zeros(len(v), np.int64)
    out[n - 1:] = c[n:] - c[:-n]
    out[:n - 1] = c[1:n]
    return out


def run_rule(x, thr, n, q, ne, qe, obs):
    """k-of-N(q = 1, ne = n, qe = 0 이면 연속 N tick 진입·해제). 결측 tick 은 관측 비율로만 셈."""
    N = len(x)
    ok = np.isfinite(x) & np.isfinite(thr)
    on, ab = roll(ok, n), roll(ok & (x >= thr), n)
    entry = (on >= np.ceil(obs * n)) & (ab >= q * on - 1e-9) & (ab > 0)
    cand = np.flatnonzero(entry)
    starts, ends, pos = [], [], 0
    while True:
        k = np.searchsorted(cand, pos)
        if k >= len(cand):
            break
        a = int(cand[k]); st = thr[a]
        lo, b = a + 1, None
        while lo < N:
            hi = min(N, lo + max(ne * 8, 4000))
            s0 = max(0, lo - ne + 1)
            okk = ok[s0:hi]
            above = okk & (x[s0:hi] >= st)
            ca, co = np.r_[0, np.cumsum(above)], np.r_[0, np.cumsum(okk)]
            idx = np.arange(lo, hi)
            l0 = np.maximum(idx - ne + 1, s0) - s0; r1 = idx - s0 + 1
            na, no = ca[r1] - ca[l0], co[r1] - co[l0]
            f = np.flatnonzero((no >= np.ceil(obs * ne)) & (na <= qe * no + 1e-9))
            if len(f):
                b = int(idx[f[0]]); break
            lo = hi
        starts.append(a); ends.append(N if b is None else b)
        if b is None:
            break
        pos = b + 1
    return np.asarray(starts, int), np.asarray(ends, int)


def score(z, thr, starts, ends, keep_period=None):
    per = keep_period or z["per"]
    lite = Lite(z["te"], z["x"], thr)
    refs = z["refs"]
    if keep_period is not None:
        refs = refs[(refs.onset_ms > per[0]) & (refs.onset_ms <= per[1])]
    P = pool([score_arrays(lite, starts, ends, [], refs, z["exc"], per)], "fsm")
    f1 = P["strict_f1"] if P["strict_f1"] == P["strict_f1"] else 0.0
    return dict(f1=f1, pod=P["strict_pod"], far=P["strict_far"], tp=P["tp"], fp=P["fp"], fn=P["fn"], n_cat=int(len(refs)),
                delay_h=P["delays_median_h"])


A_S = [0.5, 1.0, 1.5, 2.0, 3.0]
DMIN = [0.1, 0.15, 0.2, 0.3, 0.4]


def configs():
    """(규칙, D 또는 D_min, a, n, q, ne, qe, obs). 임계 오프셋 = max(a·s, D)."""
    out = [("R1", 0.0, 0.5, 5, 1.0, 5, 0.0, obs) for obs in (0.75, 0.4)]
    out += [("R2", D, 0.0, n, 1.0, n, 0.0, obs) for D in DS for n in (3, 5, 8) for obs in (0.75, 0.4)]
    out += [("R3", D, 0.0, T // 15, q, Te // 15, 0.2, obs) for D in DS for T in (75, 180, 360) for q in (0.4, 0.6, 0.8)
            for Te in (75, 240) for obs in (0.75, 0.4)]
    out += [("R5", d, a, n, 1.0, n, 0.0, obs) for a in A_S for d in DMIN for n in (3, 5, 8) for obs in (0.75, 0.4)]
    out += [("R6", d, a, T // 15, q, 16, 0.2, obs) for a in A_S for d in DMIN for T in (180, 360) for q in (0.6, 0.8) for obs in (0.75, 0.4)]
    return out


def job(arg):
    i, cfg = arg
    z = load(i)
    rule, D, aa, n, q, ne, qe, obs = cfg
    thr = 10 ** (z["m"] + np.maximum(aa * np.maximum(z["s"], 0), D))
    thr = np.where(np.isfinite(z["m"]), np.maximum(thr, z["floor"]), np.nan)
    a, b = run_rule(z["x"], thr, n, q, ne, qe, obs)
    full = score(z, thr, a, b)
    mid = int(z["te"][0] + (z["te"][-1] - z["te"][0]) // 2)
    keep = z["te"][a] <= mid
    early = score(z, thr, a[keep], b[keep], (z["per"][0], mid))
    late = score(z, thr, a[~keep], b[~keep], (mid, z["per"][1]))
    name = SETS[i][0]
    return dict(set=name, rule=rule, D=D, a=aa, n=n, q=q, ne=ne, qe=qe, obs=obs, **full,
                early_f1=early["f1"], early_n=early["n_cat"], late_f1=late["f1"], late_n=late["n_cat"],
                late_pod=late["pod"], late_far=late["far"], s_med=z["s_med"], valid=z["valid"])


def summarize(g):
    key = ["rule", "D", "a", "n", "q", "ne", "qe", "obs"]
    g = g.copy()
    rows = []
    sets = [s[0] for s in SETS if s[0] in set(g.set)]
    piv = g.pivot_table(index=key, columns="set", values="f1")
    for name in sets:
        r = dict(set=name, orbit=next(s[1] for s in SETS if s[0] == name))
        gs = g[g.set == name]
        r1 = gs[(gs["rule"] == "R1") & (gs["obs"] == 0.75)].iloc[0]
        r.update(n_cat=int(r1.n_cat), s_med=r1.s_med, valid=r1.valid, R1=r1.f1)
        for rule in ("R2", "R3", "R5", "R6"):
            pr = piv.loc[rule].drop(columns=[name])
            best = pr.mean(axis=1).idxmax()
            row = gs[gs["rule"] == rule].set_index(key[1:]).loc[best]
            r[f"{rule}_loo"] = float(row.f1)
            r[f"{rule}_loo_cfg"] = dict(zip(key[1:], best))
            own = gs[gs["rule"] == rule].sort_values("f1", ascending=False).iloc[0]
            r[f"{rule}_own"] = float(own.f1)
        # R4: R5 LOO 설정 꼴(D_min, n, obs 고정)에서 a 하나만 그 자료 앞 절반으로 고르고 뒤 절반(최소 튜닝, 한 숫자)
        c5 = r["R5_loo_cfg"]
        fam = gs[(gs["rule"] == "R5") & (gs["D"] == c5["D"]) & (gs["n"] == c5["n"]) & (gs["obs"] == c5["obs"])]   # gs.ne 는 pandas 메서드라 [] 로
        e = fam.sort_values(["early_f1", "a"], ascending=[False, True]).iloc[0]
        r["R4_a"] = float(e.a); r["R4_late"] = float(e.late_f1)
        r["R5_loo_late"] = float(fam[fam["a"] == c5["a"]].iloc[0].late_f1)
        r["late_n"] = int(e.late_n)
        rows.append(r)
    return pd.DataFrame(rows)


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    avail = [i for i, s in enumerate(SETS) if Path(s[2]).exists()]
    miss = [f"{s[0]}: {s[2]}" for i, s in enumerate(SETS) if i not in avail]
    # 없는 자료를 말없이 빼면 표가 달라지므로 멈춘다. 일부 자료로만 돌릴 때는 SEP_ALLOW_MISSING_SETS=1
    if miss and os.environ.get("SEP_ALLOW_MISSING_SETS") != "1":
        raise FileNotFoundError("자료 파일 없음(code/0_data 의 받기·15분 빌드를 먼저): " + "; ".join(miss))
    for m in miss:
        print("[경고] 자료 없음, 뺌:", m, flush=True)
    args = [(i, c) for i in avail for c in configs()]
    t0 = time.time()
    with Pool(workers) as p:
        rows = []
        for k, r in enumerate(p.imap_unordered(job, args, chunksize=8)):
            rows.append(r)
            if k % 500 == 0:
                print(k, len(args), f"{time.time() - t0:.0f}s", flush=True)
    g = pd.DataFrame(rows)
    g.to_parquet(OUT / "grid.parquet", index=False)
    s = summarize(g)
    s.to_csv(OUT / "summary.csv", index=False)
    fmt = lambda c: ", ".join(f"{k}={v:g}" for k, v in c.items())
    L = ["| 자료 | 궤도 | NOAA | 유효 tick | 하루 s | R1 Metop 그대로 | R2 D 범용 | R3 D+kofN 범용 | R5 max(a·s,D) 범용 | R6 R5+kofN 범용 | 자기 최고 R2·R3·R5·R6 | R4 뒤 절반(a 만 앞 절반) | R5 범용 뒤 절반 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        L.append(f"| {r.set} | {r.orbit} | {r.n_cat} | {r.valid:.2f} | {r.s_med:.3f} | {r.R1:.2f} | {r.R2_loo:.2f} | {r.R3_loo:.2f} | {r.R5_loo:.2f} | "
                 f"{r.R6_loo:.2f} | {r.R2_own:.2f}·{r.R3_own:.2f}·{r.R5_own:.2f}·{r.R6_own:.2f} | {r.R4_late:.2f} (a {r.R4_a:g}, {r.late_n}건) | {r.R5_loo_late:.2f} |")
    L.append("")
    for _, r in s.iterrows():
        L.append(f"- {r.set}: R2 {fmt(r.R2_loo_cfg)}; R3 {fmt(r.R3_loo_cfg)}; R5 {fmt(r.R5_loo_cfg)}; R6 {fmt(r.R6_loo_cfg)}")
    L.append("")
    L.append("평균 F1(자료 전체) 상위 — 범용 상수 후보:")
    piv = g.pivot_table(index=["rule", "D", "a", "n", "q", "ne", "qe", "obs"], columns="set", values="f1")
    top = piv.mean(axis=1).sort_values(ascending=False).head(8)
    for k_, v in top.items():
        L.append(f"- {k_}: 평균 {v:.3f}, 최저 {piv.loc[k_].min():.2f}")
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
