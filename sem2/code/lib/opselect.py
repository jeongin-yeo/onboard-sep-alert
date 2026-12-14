"""Operating-point selection functions (grids, fast evaluation engines, scoring) shared by the Metop-C selection and the other-detector transfer.

운용점 선택(평가 엔진 v4) — Metop(code/3_tcn/09_select_operating_points.py)과 다른 검출기 전이(other_detectors/code/1_eval/10_transfer_hand.py)가
같은 알고리즘으로 같은 격자를 만들어 그 중에서 고르도록 함께 쓰는 선택 함수들.
  score_wins           손라벨 onset ±24 h 1:1 짝짓기, 여러 채점 구간의 합(엄격 F1 = 원고 채점)
  select_rule_grid · select_ai_grid · select_gated_grid   세 방식의 공통 격자(GRID) 전체에서 고름(본문 운용점)
  rule_engine_select   Rule: kofn_rule 격자(진입 K × TS × QS → 상위 TOP 진입의 해제 TES × QES), 엔진 engine_v4.run_kofn_v4
  select_dev("ai")     상시 TCN: kofn_tcn 2단계 격자(진입 TSS × TS × QS → 상위 TOP 의 해제 TES × TELS × QES), 엔진 engine_v4.run_ai_v4, 시드 평균 F1
  gated_engine_select  Rule-gated: 전체 격자(게이트 k GATED_K × N × M_start × M_end × τ 쌍), 엔진 engine_v4.EngineGateV4, 시드 공통 한 조합
  ai_engine_starts · gated_engine_starts · same_starts   고른 운용점의 엔진 경보 시작과 탑재 코어 대조
  apply_op · op_from_tables   운용점 dict ↔ 배포 표(yaml) 값
  zseries              v4 C 코어(배포 표 4, 통일 결측 규칙 GAP_V4)가 낸 배경 m·s 와 TCN 입력 z — 세 운용점 엔진의 배경
"""
from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import match
import recipe_core as RC

BIN, H, DAY = 900_000, 3_600_000, 86_400_000
TOL = int(match.TOL_H * match.H_MS)
GAP_V4 = dict(bg_carry_days=1, expire=96)                          # 배포 표의 통일 결측 규칙: 배경 이월 1 일, 결측 만료 96 tick


MODE_TABLE = {"rule": "always_on_rule", "ai": "always_on_classifier", "gated": "gated"}   # 운용점 이름 → 배포 표 모드


def apply_op(w, a, mode, op):
    """운용점 op(선택 함수가 낸 dict, 분 단위 창) → 배포 표 yaml(w = watchpoint, a = actionpoint, 둘 다 dict)의 값만 바꾼다(배포 표와
    전이 채점 코어가 같은 대응을 쓴다 — 10_transfer_hand.core_tables 도 이것을 부른다). 창은 15분 tick 으로. mode = rule | ai | gated.
    op["te"] < 0 = Metop 격자의 (τ, 없음) 쌍: tau_start/tau_end 를 빼고 tau 만 — 코어는 그때 p ≥ τ 진입, p < τ 해제(actionpoint)."""
    v = lambda k, val: a[k].__setitem__("value", val)
    if "D" in op and mode in ("rule", "gated"):                 # 최소 여유 D(D 격자로 고른 경우) → 탑재 코어 offset_min. op 에 D 가 없으면 표 그대로
        for ch in w["watchpoints"].values():
            ch["offset_min"] = {"value": float(op["D"]), "unit": "dex", "status": "decided",
                                "note": "최소 여유 D: 임계 10^(m + max(k·s, D)) (code/3_tcn/09_select_operating_points.py --rule-D/--gated-D)"}
    if mode == "rule":
        for ch in w["watchpoints"].values():
            ch["k"]["value"] = float(op["k"])
        v("entry_window", int(op["T"]) // 15); v("entry_fraction", float(op["q"]))
        v("release_window", int(op["Te"]) // 15); v("release_fraction", float(op["qe"]))
        return
    v("tau", float(op["ts"]))
    if float(op["te"]) < 0:
        a.pop("tau_start", None)
        a.pop("tau_end", None)
    else:
        v("tau_start", float(op["ts"])); v("tau_end", float(op["te"]))
    if mode == "ai":
        v("entry_window", int(op["T"]) // 15); v("entry_fraction", float(op["q"]))
        v("release_window", int(op["Te"]) // 15); v("release_fraction", float(op["qe"]))
    else:
        v("gate_n", int(op["Tg"]) // 15); v("alert_m", int(op["T"]) // 15); v("release_m", int(op["Te"]) // 15)
        for ch in w["watchpoints"].values():
            ch["k"]["value"] = float(op["kg"])


def op_from_tables(w, a, mode):
    """apply_op 의 거꾸로: 배포 표 → 운용점 dict(선택 함수가 내는 이름·분 단위)."""
    g = lambda k: a[k]["value"]
    ch0 = next(iter(w["watchpoints"].values()))
    k = float(ch0["k"]["value"])
    Dd = {"D": float(ch0["offset_min"]["value"])} if "offset_min" in ch0 else {}    # 표에 offset_min 이 있을 때만 D 를 넣는다
    if mode == "rule":
        return dict(k=k, **Dd, T=15 * g("entry_window"), q=float(g("entry_fraction")), Te=15 * g("release_window"), qe=float(g("release_fraction")))
    te = float(g("tau_end")) if "tau_end" in a else -1.0
    ts = float(g("tau_start")) if "tau_start" in a else float(g("tau"))
    if mode == "ai":
        return dict(ts=ts, T=15 * g("entry_window"), q=float(g("entry_fraction")), te=te, Te=15 * g("release_window"), qe=float(g("release_fraction")))
    return dict(ts=ts, te=te, T=15 * g("alert_m"), Te=15 * g("release_m"), Tg=15 * g("gate_n"), kg=k, **Dd, q=1.0, qe=0.0)


def rule_engine_episodes(x, m, s, floor, op, mr=None):
    """Rule 운용점 하나를 평가 엔진(engine_v4.run_kofn_v4)으로 → (경보 시작, 해제 tick). rule_engine_select 의 후보 계산과 같은 식."""
    import kofn_rule as KR
    import engine_v4 as V4
    # op 에 최소 여유 D 가 있으면 임계 10^(m + max(k·s, D))(_grid_rule_job 과 같은 식), 없으면 D = 0
    thr = np.where(np.isfinite(m), np.maximum(10 ** (m + np.maximum(op["k"] * np.maximum(s, 0), float(op.get("D", 0.0)))), floor), np.nan)
    n, ne = int(op["T"]) // 15, int(op["Te"]) // 15
    valid = np.isfinite(x) & np.isfinite(thr)
    return V4.run_kofn_v4(x, thr, KR.roll(valid, n), KR.roll(valid & (x >= thr), n), n, op["q"], ne, op["qe"], V4.missing_run(x) if mr is None else mr)


def ai_engine_episodes(p, op, x):
    """상시 TCN 운용점 하나를 평가 엔진(engine_v4.run_ai_v4)으로 → (경보 시작, 해제 tick)."""
    import kofn_tcn as KT
    import engine_v4 as V4
    valid = np.isfinite(p)
    r = V4.run_ai_v4(KT.cond(valid, p >= op["ts"], op["T"], op["q"]), KT.cond_release(valid, p > op["te"], op["Te"], op["qe"]), V4.missing_run(x), len(p))
    return np.asarray(r[0], int), np.asarray(r[1], int)


def zseries(d, work):
    RC.WORK = Path(work)
    cfg = RC.WORK / "asis4.bin"
    RC.table(cfg, 4, floor=float(d["floor"]), **GAP_V4)
    o = RC.core("asis4", cfg, d["te"].astype(np.int64), d["x"])
    y = np.log10(np.maximum(o["x"], float(d["floor"])))
    return np.clip((y - o["m"]) / np.maximum(o["s"], 0.05), -10, 10), o

DEV_K = 5


def score_wins(te, st, refs, wins, drop=None):
    """떨어진 여러 구간을 구간마다 짝짓고 합친다(지연은 모든 짝의 중앙값). drop = 뺄 사건의 onset[ms]: 그 사건과 ±24 h 안의 경보를 뺀다."""
    a_all = te[np.asarray(st, int)] if len(st) else np.array([], np.int64)
    on_all = refs.onset_ms.to_numpy(np.int64)
    if drop is not None and len(drop):
        on_all = on_all[~np.isin(on_all, drop)]
        if len(a_all):
            a_all = a_all[np.min(np.abs(a_all[:, None] - np.asarray(drop)[None, :]), axis=1) > TOL]
    ext_all = refs.ext_end.to_numpy(np.int64) if "ext_end" in refs else refs.end_ms.to_numpy(np.int64)
    if drop is not None and len(drop):
        ext_all = ext_all[~np.isin(refs.onset_ms.to_numpy(np.int64), drop)]
    tp = fp = fn = ne = re_ = 0
    dl = []
    for lo, hi in wins:
        a = a_all[(a_all > lo) & (a_all <= hi)]
        k = (on_all > lo) & (on_all <= hi)
        on, ext = on_all[k], ext_all[k]
        pairs = match.match_onsets(a, on, TOL) if len(on) and len(a) else {}
        seen = set()                                               # 재경보 = 원고 operating.score_arrays 와 같은 규칙: 시각 순으로, 짝지은 경보의 사건과
        for i in np.argsort(a, kind="stable"):                    # 짝 없이 사건 구간 안에서 처음 울린 경보의 사건을 '본 사건'으로 두고, 본 사건 구간 안의
            if i in pairs:                                         # 짝 없는 나중 경보를 재경보로 센다(늦은 첫 경보는 FP 그대로)
                seen.add(pairs[i]); continue
            inside = np.flatnonzero((on <= a[i]) & (a[i] <= ext))
            if len(inside):
                prior = [j for j in inside if j in seen]
                j = sorted(prior or inside.tolist(), key=lambda j: -on[j])[0]
                re_ += int(j in seen)
                seen.add(j)
        tp += len(pairs); fp += len(a) - len(pairs); fn += len(on) - len(pairs); ne += len(on)
        dl += [(a[i] - on[j]) / H for i, j in pairs.items()]
    f1 = lambda f: (2 * tp / (2 * tp + f + fn)) if (tp + f + fn) else np.nan   # 기본 = 엄격(원고 채점), 재경보 뺀 값은 보조
    return dict(n_events=ne, tp=tp, fp=fp, fn=fn, f1=f1(fp), pod=tp / ne if ne else np.nan, far=fp / (tp + fp) if (tp + fp) else np.nan,
                delay_h=float(np.median(dl)) if dl else np.nan, realert=re_, fp_re=fp - re_, f1_re=f1(fp - re_))


# 2단계 격자 선택(rule_engine_select · select_dev · gated_engine_select): 빠른 평가 엔진으로 운용점을 고르고,
# 채점은 고른 운용점을 탑재 코어로 자료 처음부터 끝까지 돌려 라벨 기간에서 한다.
#   Rule       = kofn_rule: 엔진 run_kofn, 격자 K × TS × QS → 상위 TOP 진입의 해제 TES × QES                                   (rule_engine_select)
#   상시 TCN   = kofn_tcn: 저장 점수 엔진(cond·cond_release·run_ai), 같은 2단계 격자                                              (select_dev "ai")
#   Rule-gated = freeze_engine_gate.EngineGate(게이트 시점 배경 고정, 고정 구간은 tick 마다
#                그 tick 을 학습에 안 쓴 fold 모델로 다시 추론), 전체 격자, 시드 공통 한 조합, 정렬 순서는 gated_engine_select 설명     (gated_engine_select)
# kofn_rule · kofn_tcn · freeze_engine_gate 의 엔진에는 코어 v4 의 통일 결측 규칙이 없어, 결측이 많은 검출기에서 코어와 판정이 크게 다르다
# (Metop-C 운용점 Rule-gated 경보 시작 엔진/코어 PROBA-1 27/79, CRaTER 89/143, GPS 30/380). 그래서 code/lib/engine_v4.py 가 그 엔진 함수를
# 그대로 불러 쓰고 v4 에서 다른 것(코어 배경, 결측 만료 96 tick, Rule-gated 배경 고정 288 tick 상한, 해제 창 관측 = STALE 아님)만 더한다.
# 탑재 코어와 tick 마다 경보 시작·끝이 같음을 확인한 뒤 자료 처음부터 끝까지 돌린다.
# 격자 범위는 Metop 선택과 같고 하나만 다르다: Rule-gated 의 τ 는 training.TAU_GRID 20개 대신 아래 8개(쌍 210 → 36).
GATED_K = (0.0, 0.5, 1.0)                                          # 게이트 임계 계수 k
GATED_N = (1, 2, 3, 4, 5, 6)                                       # sweep_full.COUNTS: gate N, M_start, M_end
GATED_TAU = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99)


# ---------------------------------------------------------------- 운용점 고르기: Metop 평가 엔진 그대로(위 GATED_* 설명)
def rule_engine_select(te, x, m, s, floor, refs, wins, drop=None, cache=None):
    """kofn_rule 절차 그대로, 엔진은 v4(engine_v4.run_kofn_v4 = kofn_rule.run_kofn + 결측 만료·STALE 해제 창): 임계 10^(m + k·max(s, 0))
    (floor 이상, m·s = v4 C 코어 배경), 진입 격자 K × TS × QS(해제 TE0·QE0) → F1 상위 TOP 진입에서 해제 TES × QES, 같으면 FP 적은·T 짧은·Te 짧은.
    cache = {후보: 경보 시작} 를 여러 채점 창(작은 사건 빼기 등)이 같이 씀. → (운용점, 격자표)"""
    import kofn_rule as KR
    import engine_v4 as V4
    cache = {} if cache is None else cache
    if "_mr" not in cache:
        cache["_mr"] = V4.missing_run(x)
    mr = cache["_mr"]

    def run(cs):
        out = []
        for c in cs:
            key = (float(c["k"]), int(c["T"]), float(c["q"]), int(c["Te"]), float(c["qe"]))
            if key not in cache:
                thr = np.where(np.isfinite(m), np.maximum(10 ** (m + c["k"] * np.maximum(s, 0)), floor), np.nan)   # kofn_rule.evaluate 와 같은 식
                n, ne = int(c["T"]) // 15, int(c["Te"]) // 15
                valid = np.isfinite(x) & np.isfinite(thr)
                cache[key] = V4.run_kofn_v4(x, thr, KR.roll(valid, n), KR.roll(valid & (x >= thr), n), n, c["q"], ne, c["qe"], mr)[0]
            out.append(dict(c, **score_wins(te, cache[key], refs, wins, drop)))
        return out

    order = lambda g: g.assign(f1z=g.f1.fillna(0)).sort_values(["f1z", "fp", "T", "Te"], ascending=[False, True, True, True], kind="stable").drop(columns="f1z")
    g1 = pd.DataFrame(run([dict(k=k, T=T, q=q, Te=KR.TE0, qe=KR.QE0) for k in KR.K for T in KR.TS for q in KR.QS]))
    rel = [dict(k=r.k, T=int(r.T), q=r.q, Te=Te, qe=qe) for r in order(g1).head(KR.TOP).itertuples() for Te in KR.TES for qe in KR.QES
           if not (Te == KR.TE0 and qe == KR.QE0)]
    g = pd.concat([g1, pd.DataFrame(run(rel))], ignore_index=True)
    b = order(g).iloc[0]
    return dict(k=float(b.k), T=int(b["T"]), q=float(b.q), Te=int(b.Te), qe=float(b.qe)), g


def gated_candidates(ns):
    """sweep_full.candidates("gated", gc="latch", ns, ms) 를 M_start 마다 이은 것과 같은 후보(τ 쌍은 GATED_TAU 로 sweep_full.PAIRS 와 같은 식)."""
    pairs = [(ts, None) for ts in GATED_TAU] + [(ts, te) for ts in GATED_TAU for te in GATED_TAU if te < ts]
    return [dict(mode="gated", gc="latch", ns=ns, ne=ns, ms=ms, me=me, ts=ts, te=-1.0 if te is None else te)
            for ms in GATED_N for ts, te in pairs for me in GATED_N]


_GW = {}


def _gated_init(te, x, m, s, floor, P, MP, fold, refs, wins, drop):
    import torch
    import freeze_engine_gate as E2
    torch.set_num_threads(1)
    E2.set_window(40)                                              # 입력 40 tick 모델
    _GW.clear()
    import engine_v4 as V4
    _GW.update(te=te, x=x, m=m, s=s, floor=floor, P=P, MP=MP, fold=fold, refs=refs, wins=wins, drop=drop, key=None, ctx=None, mr=V4.missing_run(x))


def _gated_ctx(seed, kg, D=0.0):
    """(시드, 게이트 k) 의 Replay(저장 점수·게이트 임계)와 ProviderV4(고정 구간 재추론, 고정 상한). 작업자마다 하나만.
    게이트 임계의 최소 여유 D — 10^(m + max(k·s, D)), 탑재 코어 rule_threshold(offset_min)와 같은 식. D = 0 이면 10^(m + k·s)."""
    import engine_v4 as V4
    import operating as OV
    import sweep_freeze as SF
    import tcn
    W = _GW
    if W["key"] != (seed, kg, D):
        W["ctx"] = None
        mp = W["MP"][seed]                                         # {fold: 가중치 경로}, -1 = 전체 학습 모델
        if W["fold"] is None:
            infer = SF.infer_fn(tcn.load(mp[-1])[0].eval())
        else:                                                      # 라벨 기간 밖(fold -1) tick 은 전체 학습 모델(자리 DEV_K) — infer_fn 은 음수 fold 를 건너뜀
            infer = SF.infer_fn([tcn.load(mp[f])[0].eval() for f in range(DEV_K)] + [tcn.load(mp[-1])[0].eval()],
                                np.where(W["fold"] >= 0, W["fold"], DEV_K))
        thr = np.maximum(10 ** (W["m"] + np.maximum(kg * np.maximum(W["s"], 0), D)), W["floor"])   # eval_model.thr(madlog) 와 같은 식(+ D)
        rep = OV.Replay(W["te"], W["x"], thr, W["P"][seed])
        W["ctx"], W["key"] = (rep, V4.ProviderV4(rep, W["m"], W["s"], infer, W["floor"])), (seed, kg, D)
    return W["ctx"]


def _gated_job(a):
    """(시드, 게이트 k, N) → 그 N 의 후보 전부를 엔진으로 [(후보, F1, FP)]. 후보는 τ_start 순으로 돌고 τ_start 가 바뀔 때 캐시를 비운다."""
    import engine_v4 as V4
    seed, kg, ns = a
    rep, prov = _gated_ctx(seed, kg)
    W = _GW
    out, cur = [], None
    for c in sorted(gated_candidates(ns), key=lambda c: (c["ts"], c["te"], c["ms"], c["me"])):
        if c["ts"] != cur:
            rep.hi.clear()
            cur = c["ts"]
        st = V4.EngineGateV4(rep, prov, c, W["mr"]).run()[0]
        sc = score_wins(W["te"], st, W["refs"], W["wins"], W["drop"])
        out.append((c, 0.0 if np.isnan(sc["f1"]) else sc["f1"], sc["fp"]))
    return seed, kg, out


def gated_engine_select(workers, seeds, te, x, m, s, floor, P, MP, fold, refs, wins, drop=None):
    """Rule-gated 전체 격자: 게이트 k × N × M_start × M_end × τ 쌍 전체를 배경 고정 엔진(engine_v4.EngineGateV4)으로, 시드 평균 F1 로 시드 공통 한 조합,
    정렬 순서(F1 ↓, FP ↑, N ↑, M_start ↑, M_end ↑, τ_start ↓, τ_end ↓, 같으면 k 작은). m·s = TCN 입력 z 의 배경(학습과 같은 것).
    P = {시드: 고정 없는 저장 점수}, MP = {시드: {fold: 경로}}, fold = tick 마다 fold(None = 한 모델). → (운용점, 격자표)"""
    with get_context("spawn").Pool(workers, initializer=_gated_init, initargs=(te, x, m, s, floor, P, MP, fold, refs, wins, drop)) as pool:
        res = pool.map(_gated_job, [(sd, kg, ns) for sd in seeds for kg in GATED_K for ns in GATED_N], chunksize=1)
    acc = {}
    for sd, kg, out in res:
        for c, f1, fp in out:
            acc.setdefault((kg, c["ns"], c["ms"], c["me"], c["ts"], c["te"]), []).append((f1, fp))
    g = pd.DataFrame([dict(kg=k[0], ns=k[1], ms=k[2], me=k[3], ts=k[4], te=k[5], f1=float(np.mean([v[0] for v in vs])),
                           fp=float(np.mean([v[1] for v in vs])), n_seeds=len(vs)) for k, vs in acc.items()])
    assert (g.n_seeds == len(seeds)).all() and len(g) == len(GATED_K) * len(GATED_N) * len(gated_candidates(1)), len(g)
    g = g.sort_values(["f1", "fp", "ns", "ms", "me", "ts", "te", "kg"], ascending=[False, True, True, True, True, False, False, True], kind="stable")
    b = g.iloc[0]
    return dict(ts=float(b.ts), te=float(b.te), T=15 * int(b.ms), Te=15 * int(b.me), Tg=15 * int(b.ns), kg=float(b.kg), q=1.0, qe=0.0), g


def gated_engine_starts(seed, kg, op, te, x, m, s, floor, P, MP, fold):
    """고른 운용점 하나를 엔진으로 다시(엔진 대 코어 대조용) → 경보 시작."""
    import torch
    import engine_v4 as V4
    nt = torch.get_num_threads()
    _gated_init(te, x, m, s, floor, P, MP, fold, None, None, None)
    torch.set_num_threads(nt)
    rep, prov = _gated_ctx(seed, kg, float(op.get("D", 0.0)))
    c = dict(mode="gated", gc="latch", ns=op["Tg"] // 15, ne=op["Tg"] // 15, ms=op["T"] // 15, me=op["Te"] // 15, ts=op["ts"], te=op["te"])
    st = V4.EngineGateV4(rep, prov, c, _GW["mr"]).run()[0]
    _GW.clear()
    return st


def ai_engine_starts(p, op, x):
    """v4 엔진(kofn_tcn + 결측 만료)으로 상시 TCN 운용점 하나의 경보 시작(엔진 대 코어 대조용)."""
    import kofn_tcn as KT
    import engine_v4 as V4
    valid = np.isfinite(p)
    return np.asarray(V4.run_ai_v4(KT.cond(valid, p >= op["ts"], op["T"], op["q"]), KT.cond_release(valid, p > op["te"], op["Te"], op["qe"]),
                                   V4.missing_run(x), len(p))[0], int)


def same_starts(te_a, a, te_b, b, wins):
    """엔진(te_a 축의 a) 대 코어(te_b 축의 b): 채점 창 안 경보 시작 수와 같은 시작 수."""
    inw = lambda tt, st: {int(tt[i]) for i in st if any(lo < tt[i] <= hi for lo, hi in wins)}
    A, B = inw(te_a, a), inw(te_b, b)
    return dict(n_engine=len(A), n_core=len(B), n_same=len(A & B))


def select_dev(mode, ps, te, x, m, s, floor, refs, wins, drop=None):
    """상시 TCN: Metop 개발 선택(kofn_tcn.grid·select)과 같은 엔진·절차: 진입 격자(해제 기본값) → 시드 평균 F1 상위 TOP 진입에서 해제 격자,
    시드 평균 strict F1 최대(같으면 FP 적은, T 짧은, ts 높은). 점수는 저장 점수(상시 TCN 은 배경 고정 없음, Metop 개발 선택과 같음). → (운용점, 격자표)
    Rule-gated 는 gated_engine_select · select_gated_grid 로 고른다 — 여기 gated 가지(kofn_tcn 의 배경 고정 없는 비교용)는 쓰지 않는다.
    drop = 운용점 채점에서 뺄 사건 onset(작은 사건 빼기)."""
    import kofn_tcn as KT
    import engine_v4 as V4
    assert mode == "ai", mode
    mr = V4.missing_run(x)                                             # v4: 결측 만료(engine_v4.run_ai_v4)
    vx = np.isfinite(x) & np.isfinite(m)
    gate_c = {}

    def run(c):
        f1s, fps = [], []
        for p in ps:
            valid = np.isfinite(p)
            e = KT.cond(valid, p >= c["ts"], c["T"], c["q"])
            r = KT.cond_release(valid, p > c["te"], c["Te"], c["qe"])
            if mode == "ai":
                st = V4.run_ai_v4(e, r, mr, len(p))[0]
            else:
                kk = (c["kg"], c["Tg"])
                if kk not in gate_c:
                    with np.errstate(invalid="ignore", over="ignore"):
                        gate_c[kk] = KT.cond(vx, x >= np.maximum(10 ** (m + c["kg"] * np.maximum(s, 0)), floor), c["Tg"], 1.0)
                st = KT.run_gated(gate_c[kk], e, r, len(p))[0]
            sc = score_wins(te, st, refs, wins, drop)
            f1s.append(0.0 if np.isnan(sc["f1"]) else sc["f1"]); fps.append(sc["fp"])
        return dict(c, f1=float(np.mean(f1s)), fp=float(np.mean(fps)))

    if mode == "ai":
        ent = [dict(ts=ts, T=T, q=q, Te=KT.TE0, te=KT.TEL0, qe=KT.QE0) for ts in KT.TSS for T in KT.TS for q in KT.QS]
    else:
        raise ValueError("select_dev 는 상시 TCN 만(Rule-gated 는 select_gated_grid)")
    ent = [c for c in ent if c["te"] < c["ts"]]                       # 탑재 코어는 해제 임계 < 진입 임계만 받음(APConfig) — 평가 엔진만 되는 조합은 뺌
    order = lambda g: g.sort_values(["f1", "fp", "T", "ts"], ascending=[False, True, True, False])
    g = pd.DataFrame([run(c) for c in ent])
    rel = []
    for _, r in order(g).head(KT.TOP).iterrows():
        b = {k: (int(r[k]) if k in ("T", "Tg") else float(r[k])) for k in ("ts", "T", "q", "kg", "Tg") if k in r}   # iterrows 는 float 로 줌
        for Te in KT.TES:
            for te_ in KT.TELS:
                for qe in (KT.QES if mode == "ai" else [0.0]):
                    if te_ < b["ts"]:
                        rel.append(dict(b, Te=Te, te=te_, qe=qe))
    g = pd.concat([g, pd.DataFrame([run(c) for c in rel])], ignore_index=True).drop_duplicates(
        subset=[c for c in ("ts", "T", "q", "kg", "Tg", "Te", "te", "qe") if c in g], keep="first")
    best = order(g).iloc[0]
    op = {k: (int(best[k]) if k in ("T", "Te", "Tg") else float(best[k])) for k in ("ts", "T", "q", "Te", "te", "qe", "kg", "Tg") if k in best}
    return op, g


# ================================================================ 공통 격자(본문 운용점 선택)
# 세 방식이 같은 종류의 칸에 같은 값을 쓰고, 진입·해제도 같은 격자점을 쓴다(임계 값은 따로 고름). 후보는 모두 한 번에 훑는다(2단계 없음).
#   임계 k      Rule 계수율 임계 10^(m + k·s), Rule-gated 게이트 임계(상시 TCN 은 계수율 임계가 없음 — 배경 m·s 는 입력 z 정규화에만)
#   확률 τ      상시 TCN · Rule-gated: 진입 τs, 해제 τe 를 같은 격자에서 따로(τe ≤ τs). Rule 해제는 진입 tick 의 계수율 임계(코어 설계)
#   창 길이     진입 창 T · 해제 창 Te [분]
#   진입 비율   최근 T 분의 관측 tick 중 임계를 넘는 비율 ≥ q_s 이면 진입
#   해제 비율   최근 Te 분의 관측 tick 중 임계를 넘는 비율 ≤ q_e 이면 해제
#   Rule-gated 는 탑재 코어가 연속 지속만 받아 이 격자의 (q_s 1.0, q_e 0) 점만: 게이트 N · 진입 M · 해제 M′ = 창 길이 / 15 tick
GRID = dict(k=(0.0, 0.5, 1.0, 2.0),
            tau=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99),
            win=(15, 30, 60, 75, 90, 120, 180),                 # 75 분 = 5 tick. 240 분은 넣지 않는다(선택된 적이 없고 Rule-gated 계산 시간이 늘어남)
            q_s=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            q_e=(0.0, 0.1, 0.2, 0.3, 0.4))
# 고르는 규칙(_choose): 기본(PICK = "best")은 개발 F1 최고. PICK = "band" 는 최고 개발 F1 에서 F1_TOL 안의 후보 가운데 TCN 호출(게이트 열림)이
# 가장 적은 것 — Rule·상시 TCN 은 호출이 후보마다 같아(없음 · 매 tick) 격자표에 calls 열이 없고 최고 F1 그대로. 같은 F1 이면: 오경보 적은 → (Rule-gated 게이트 창 짧은) → 진입 창 짧은 → 해제 창 짧은 → τs · τe 높은 → 진입 비율 높은 → 해제 비율 낮은 → k 작은(세 방식 공통)
ORDER = [("f1", False), ("fp", True), ("Tg", True), ("T", True), ("Te", True), ("ts", False), ("te", False), ("q", False), ("qe", True), ("k", True)]


F1_TOL = 0.005                                                      # 최고 F1 에서 이만큼 안이면 같은 성능으로 봄
PICK = "best"   # 기본 "best" = _order 1순위(개발 F1 최고, 같으면 ORDER). "band" = 최고 F1 에서 F1_TOL 안 최소 calls(비교용). 10_transfer_hand --pick 이 바꾼다


def _order(g):
    cols = [(c, a) for c, a in ORDER if c in g]
    return g.assign(f1=g.f1.fillna(0)).sort_values([c for c, _ in cols], ascending=[a for _, a in cols], kind="stable").reset_index(drop=True)


def _choose(g):
    """_order 한 격자표에서 고를 줄: PICK == "best"(기본) 면 1순위. "band" 면 최고 F1 에서 F1_TOL 안의 후보 중 calls(있으면)가 가장 적은 것, 같으면 ORDER 순."""
    if PICK == "best" or "calls" not in g:
        return g.iloc[0]
    near = g[g.f1 >= g.f1.iloc[0] - F1_TOL - 1e-12]
    return near.sort_values("calls", kind="stable").iloc[0]                  # near 는 이미 ORDER 순이라 stable 정렬이 같은 calls 안에서 ORDER 를 지킴


_GR = {}


def _grid_rule_init(te, x, m, s, floor, refs, wins, drop, grid):
    import engine_v4 as V4
    _GR.update(te=te, x=x, m=m, s=s, floor=floor, refs=refs, wins=wins, drop=drop, grid=grid, mr=V4.missing_run(x))


def _grid_rule_job(a):
    """(k, T) 하나 → 그 진입 창의 모든 (q_s, Te, q_e). 엔진 = engine_v4.run_kofn_v4(rule_engine_episodes 와 같은 식)."""
    import kofn_rule as KR
    import engine_v4 as V4
    k, T, Dj = a
    W = _GR
    x, m, s, g = W["x"], W["m"], W["s"], W["grid"]
    n = T // 15
    out = []
    # 다른 궤도 레시피(other_detectors/code/1_eval/16_recipe_common_grid.py)는 격자에 최소 여유 D 를 더한다 — 임계 10^(m + max(k·s, D)),
    # 탑재 코어 offset_min 과 같은 식. grid 에 "D" 가 없으면 D = 0 한 값이고 출력에 D 열이 없다(Metop-C·센서 전이 선택).
    # D 는 작업 단위로 나눈다(작업 (k, T, D)). 줄 순서는 k → T → D → q_s → Te → q_e.
    for D in ((0.0,) if Dj is None else (Dj,)):
        thr = np.where(np.isfinite(m), np.maximum(10 ** (m + np.maximum(k * np.maximum(s, 0), D)), W["floor"]), np.nan)
        valid = np.isfinite(x) & np.isfinite(thr)
        obs_n, above_n = KR.roll(valid, n), KR.roll(valid & (x >= thr), n)
        for q in g["q_s"]:
            for Te in g["win"]:
                for qe in g["q_e"]:
                    st = V4.run_kofn_v4(x, thr, obs_n, above_n, n, q, Te // 15, qe, W["mr"])[0]
                    sc = score_wins(W["te"], st, W["refs"], W["wins"], W["drop"])
                    out.append(dict(k=k, **({"D": D} if "D" in g else {}), T=T, q=q, Te=Te, qe=qe,
                                    f1=sc["f1"], fp=sc["fp"], tp=sc["tp"], fn=sc["fn"], delay_h=sc["delay_h"]))
    return out


def select_rule_grid(workers, te, x, m, s, floor, refs, wins, drop=None, grid=GRID):
    """Rule: 공통 격자 전체(k × T × q_s × Te × q_e). → (운용점, 격자표)"""
    jobs = [(k, T, D) for k in grid["k"] for T in grid["win"] for D in grid.get("D", (None,))]
    with get_context("spawn").Pool(workers, initializer=_grid_rule_init, initargs=(te, x, m, s, floor, refs, wins, drop, grid)) as pool:
        rows = [r for part in pool.map(_grid_rule_job, jobs, chunksize=1) for r in part]
    g = _order(pd.DataFrame(rows))
    return op_from_grid("rule", g), g


def op_from_grid(mode, g):
    """격자표(select_*_grid 가 낸 것, 또는 저장된 grid_<mode>.csv) → 지금 고르는 규칙(PICK)의 운용점 dict. mode = rule | ai | gated.
    세 선택 함수와 운용점 발행(09_select_operating_points.py --publish-from)이 이 대응을 같이 쓴다."""
    g = _order(g)
    b = _choose(g)
    if mode == "rule":
        op = dict(k=float(b.k), T=int(b["T"]), q=float(b.q), Te=int(b.Te), qe=float(b.qe))
    elif mode == "ai":
        return dict(ts=float(b.ts), T=int(b["T"]), q=float(b.q), Te=int(b.Te), te=float(b.te), qe=float(b.qe))
    else:
        op = dict(ts=float(b.ts), te=float(b.te), T=int(b["T"]), Te=int(b.Te), Tg=int(b.Tg), kg=float(b.k), q=1.0, qe=0.0)
    if "D" in g:                                                       # 최소 여유 D 격자를 돈 경우만
        op["D"] = float(b.D)
    return op


_GA = {}


def _grid_ai_init(te, x, P, refs, wins, drop, grid):
    import engine_v4 as V4
    _GA.update(te=te, x=x, P=P, refs=refs, wins=wins, drop=drop, grid=grid, mr=V4.missing_run(x))


def _grid_ai_job(a):
    """(τs, T) 하나 → 그 진입의 모든 (q_s, τe ≤ τs, Te, q_e), 시드마다. 진입 = 창 안 p ≥ τs 비율 ≥ q_s, 해제 = 창 안 p > τe 비율 ≤ q_e
    (탑재 코어 tau_start · tau_end 와 같은 셈, 엔진 run_ai_v4)."""
    import kofn_tcn as KT
    import engine_v4 as V4
    ts, T = a
    W = _GA
    g = W["grid"]
    acc = {}
    for sd, p in W["P"].items():
        valid = np.isfinite(p)
        ent = {q: KT.cond(valid, p >= ts, T, q) for q in g["q_s"]}
        for tl in [t for t in g["tau"] if t <= ts]:
            over = p > tl
            for Te in g["win"]:
                for qe in g["q_e"]:
                    rel = KT.cond_release(valid, over, Te, qe)
                    for q in g["q_s"]:
                        st = V4.run_ai_v4(ent[q], rel, W["mr"], len(p))[0]
                        sc = score_wins(W["te"], st, W["refs"], W["wins"], W["drop"])
                        acc.setdefault((q, tl, Te, qe), []).append((0.0 if np.isnan(sc["f1"]) else sc["f1"], sc["fp"], sc["delay_h"]))
    return [dict(ts=ts, T=T, q=q, te=tl, Te=Te, qe=qe, f1=float(np.mean([v[0] for v in vs])), fp=float(np.mean([v[1] for v in vs])),
                 delay_h=float(np.nanmean([v[2] for v in vs])) if any(np.isfinite(v[2]) for v in vs) else np.nan, n_seeds=len(vs))
            for (q, tl, Te, qe), vs in acc.items()]


def select_ai_grid(workers, P, te, x, refs, wins, drop=None, grid=GRID):
    """상시 TCN: 공통 격자 전체(τs × T × q_s × τe(≤ τs) × Te × q_e), 시드 평균 F1. P = {시드: OOF 점수}. → (운용점, 격자표)"""
    jobs = [(ts, T) for ts in grid["tau"] for T in grid["win"]]
    with get_context("spawn").Pool(workers, initializer=_grid_ai_init, initargs=(te, x, P, refs, wins, drop, grid)) as pool:
        rows = [r for part in pool.map(_grid_ai_job, jobs, chunksize=1) for r in part]
    g = _order(pd.DataFrame(rows))
    return op_from_grid("ai", g), g


def gated_candidates_grid(ns, grid=GRID):
    """Rule-gated 후보(연속 지속 = 공통 격자의 q_s 1.0 · q_e 0 점): 게이트 N = ns, 진입 M · 해제 M′ = 창 길이 / 15,
    진입 p ≥ τs 가 M 연속, 해제 p ≤ τe 가 M′ 연속(τe ≤ τs, 탑재 코어 tau_start · tau_end)."""
    ticks = [w // 15 for w in grid["win"]]
    return [dict(mode="gated", gc="latch", ns=ns, ne=ns, ms=ms, me=me, ts=ts, te=tl)
            for ms in ticks for ts in grid["tau"] for tl in grid["tau"] if tl <= ts for me in ticks]


def _grid_gated_init(te, x, m, s, floor, P, MP, fold, refs, wins, drop, grid):
    _gated_init(te, x, m, s, floor, P, MP, fold, refs, wins, drop)
    _GW["grid"] = grid


def _grid_gated_job(a):
    """_gated_job 과 같은 엔진·같은 캐시 비움, 후보만 공통 격자."""
    import engine_v4 as V4
    seed, kg, ns, D = a if len(a) == 4 else (*a, None)               # 격자에 D 가 있으면 작업 (시드, k, N, D)
    rep, prov = _gated_ctx(seed, kg, 0.0 if D is None else D)
    W = _GW
    out, cur = [], None
    for c in sorted(gated_candidates_grid(ns, W["grid"]), key=lambda c: (c["ts"], c["te"], c["ms"], c["me"])):
        if c["ts"] != cur:
            rep.hi.clear()
            cur = c["ts"]
        st, _, gates = V4.EngineGateV4(rep, prov, c, W["mr"]).run()
        sc = score_wins(W["te"], st, W["refs"], W["wins"], W["drop"])
        on = np.zeros(rep.n, bool)
        for g0, g1 in gates:
            on[int(g0):int(g1)] = True
        calls = float(on.mean())                                       # 게이트가 열린 tick 비율(= TCN 을 부르는 tick). 분모는 이어 붙인 전체 tick 이라
                                                                       # 후보끼리 비교용(06_gaprule_test 의 위성별 호출률과는 분모가 다름)
        out.append((c, 0.0 if np.isnan(sc["f1"]) else sc["f1"], sc["fp"], sc["delay_h"], calls))
    return seed, kg, D, out


def select_gated_grid(workers, seeds, te, x, m, s, floor, P, MP, fold, refs, wins, drop=None, grid=GRID):
    """Rule-gated: 공통 격자(k × 게이트 창 × 진입 창 × 해제 창 × τ, 연속 지속), 시드 평균 F1 로 시드 공통 한 조합. → (운용점, 격자표)
    grid 에 "D" 가 있으면 게이트 임계 10^(m + max(k·s, D)) 의 D 도 격자(열 D, 운용점 D)."""
    ticks = [w // 15 for w in grid["win"]]
    Ds = grid.get("D", (None,))
    with get_context("spawn").Pool(workers, initializer=_grid_gated_init, initargs=(te, x, m, s, floor, P, MP, fold, refs, wins, drop, grid)) as pool:
        res = pool.map(_grid_gated_job, [(sd, kg, ns) if D is None else (sd, kg, ns, D)
                                         for sd in seeds for kg in grid["k"] for D in Ds for ns in ticks], chunksize=1)
    acc = {}
    for sd, kg, D, out in res:
        for c, f1, fp, dl, cl in out:
            acc.setdefault((kg, D, c["ns"], c["ms"], c["me"], c["ts"], c["te"]), []).append((f1, fp, dl, cl))
    g = pd.DataFrame([dict(k=k[0], **({"D": k[1]} if k[1] is not None else {}), Tg=15 * k[2], T=15 * k[3], Te=15 * k[4], ts=k[5], te=k[6], q=1.0, qe=0.0,
                           f1=float(np.mean([v[0] for v in vs])), fp=float(np.mean([v[1] for v in vs])),
                           delay_h=float(np.nanmean([v[2] for v in vs])) if any(np.isfinite(v[2]) for v in vs) else np.nan,
                           calls=float(np.mean([v[3] for v in vs])), n_seeds=len(vs))
                      for k, vs in acc.items()])
    assert (g.n_seeds == len(seeds)).all() and len(g) == len(grid["k"]) * len(Ds) * len(ticks) ** 3 * sum(1 for x in grid["tau"] for y in grid["tau"] if y <= x), len(g)
    g = _order(g)
    return op_from_grid("gated", g), g
