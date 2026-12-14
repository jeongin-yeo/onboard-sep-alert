"""Evaluation engine that follows the onboard core v4 decision rules: the base engines (kofn_rule, kofn_tcn, freeze_engine_gate) plus missing-data expiry and the background-freeze limit.

기본 평가 엔진(sem2 code/lib 의 kofn_rule·kofn_tcn·freeze_engine_gate)에는 코어 v4 의 통일 결측 규칙이 없다.
결측이 많은 다른 검출기에서는 그 차이로 판정이 크게 달라진다(Metop-C 운용점·배포 모델, 라벨 기간 경보 시작 엔진/코어:
Rule-gated PROBA-1 27/79, CRaTER 89/143, GPS 30/380). 여기서는 그 엔진을 그대로 불러 쓰고 v4 에서 바뀐 것만 더한다.

  배경        엔진에 넘기는 m·s 를 v4 C 코어가 낸 값으로(배경 이월 1 일, 하루 관측 3/4 규칙) — 엔진 함수는 그대로, 입력만
  결측 만료   expire_missing 96 tick: 규칙 채널 자료가 96 tick 연속 없으면 그 tick 의 판정 뒤 경보 끝(onboard_detector.actionpoint._expire)
              상시 TCN   kofn_tcn.run_ai 의 해제 조건에 OR — 함수 그대로                                       (run_ai_v4)
              Rule       kofn_rule.run_kofn 의 해제 탐색에 한 줄(해제가 진입 tick 의 저장 임계에 달려 루프 안에서)  (run_kofn_v4)
              Rule-gated 해제 탐색에 같은 한 줄. PRE_ALERT 는 결측 3번째 tick 에 이미 닫혀(consecutive) 경보 중만 해당
  배경 고정 상한(Rule-gated) ai_background_freeze_max 288 tick: 경보 진입 다음 tick 부터 288 tick 만 고정, 그 뒤 해제까지 매일 배경
              (onboard_detector.classifier.observe) — freeze_engine 의 고정 구간 (a, b] 를 (a, min(b, a + 288)] 로
검증: 탑재 코어와 tick 마다 경보 시작·끝이 같은지 확인한다(code/5_deploy/05_verify_window.py).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import numpy as np

EXPIRE = 96          # 배포 표 alert_expire_missing [tick]
FREEZE_MAX = 288     # 배포 표 ai_background_freeze_max [tick]


def missing_run(x):
    """tick 마다 그 tick 까지 연속으로 자료가 없는 tick 수(관측 tick 은 0) — step.Tick.missing_run 과 같은 뜻."""
    obs = np.isfinite(np.asarray(x, dtype=float))
    idx = np.arange(len(obs))
    return idx - np.maximum.accumulate(np.where(obs, idx, -1))


# ---------------------------------------------------------------- 상시 TCN(kofn_tcn)
def run_ai_v4(entry, release, mr, N):
    """kofn_tcn.run_ai 그대로, 해제 = 원래 해제 조건 또는 결측 만료."""
    import kofn_tcn as KT
    return KT.run_ai(entry, release | (mr >= EXPIRE), N)


# ---------------------------------------------------------------- Rule(kofn_rule)
def run_kofn_v4(x, thr, obs_n, above_n, n, q, ne, qe, mr):
    """kofn_rule.run_kofn 그대로 + 결측 만료 한 줄(★). 반환 (starts, ends) tick 번호."""
    import kofn_rule as KR
    N = len(x)
    entry = (obs_n >= np.ceil(KR.OBS * n)) & (above_n >= q * obs_n - 1e-9) & (above_n > 0)
    cand = np.flatnonzero(entry)
    exp_idx = np.flatnonzero(mr >= EXPIRE)
    starts, ends = [], []
    pos = 0
    obs = np.isfinite(x) & np.isfinite(thr)                     # ★2 해제 창의 관측 = 그 tick 판정이 STALE 아님(x 와 그 tick 임계 모두 있음,
    #   actionpoint._step_window). v4 는 배경 이월이 1 일이라 자료는 있는데 배경이 없는 날이 생김 — kofn_rule 은 x 만 본다
    while True:
        i = np.searchsorted(cand, pos)
        if i >= len(cand):
            break
        a = int(cand[i])
        st = thr[a]
        b, step = None, max(ne * 8, 2000)
        lo = a + 1
        while lo < N:
            hi = min(N, lo + step)
            seg0 = max(0, lo - ne + 1)
            ab = np.where(obs[seg0:hi], x[seg0:hi] >= st, False)
            ob = obs[seg0:hi]
            ca = np.r_[0, np.cumsum(ab, dtype=np.int64)]; co = np.r_[0, np.cumsum(ob, dtype=np.int64)]
            idx = np.arange(lo, hi)
            l0 = np.maximum(idx - ne + 1, seg0) - seg0
            r1 = idx - seg0 + 1
            na, no = ca[r1] - ca[l0], co[r1] - co[l0]
            ok = (no >= np.ceil(KR.OBS * ne)) & (na <= qe * no + 1e-9)
            f = np.flatnonzero(ok)
            if len(f):
                b = int(idx[f[0]]); break
            lo = hi
        j = np.searchsorted(exp_idx, a + 1)                     # ★ 결측 만료: 진입 뒤 처음으로 결측이 EXPIRE tick 이어진 tick
        if j < len(exp_idx) and (b is None or int(exp_idx[j]) < b):
            b = int(exp_idx[j])
        starts.append(a)
        ends.append(N if b is None else b)
        if b is None:
            break
        pos = b + 1
    return np.asarray(starts, int), np.asarray(ends, int)


# ---------------------------------------------------------------- Rule-gated(freeze_engine_gate)
import dataclasses  # noqa: E402

import freeze_engine as _E  # noqa: E402
import freeze_engine_gate as _E2  # noqa: E402
from onboard_detector import rule as _rule  # noqa: E402
from onboard_detector.actionpoint import ALERT as _ALERT, Actionpoint as _Actionpoint  # noqa: E402


class ProviderV4(_E2.ProviderLog):
    """freeze_engine_gate.ProviderLog 그대로 + 고정 상한: 마지막 고정 구간이 (a, hi] 로 닫혀 있으면(hi < n) hi 까지는 원래 frozen(열린 구간과 같음),
    hi 다음 W−1 tick 은 고정·매일이 섞인 창이라 다시 추론, 그 뒤는 매일 배경의 저장 점수."""

    def frozen_v4(self, segs, i0, i1):
        a, hi, k = segs[-1]
        n = self.rep.n
        if hi >= n:
            return self.frozen(segs, i0, i1)
        W = _E.W
        parts = []
        if min(i1, hi + 1) > i0:
            parts.append(self.frozen(segs[:-1] + [(a, n, k)], i0, min(i1, hi + 1)))   # 창이 hi 를 넘지 않으면 열린 구간과 같음
        j0, j2 = max(i0, hi + 1), min(i1, hi + W)
        if j2 > j0:
            parts.append(self._run(np.arange(j0, j2), segs))
        j3 = max(i0, hi + W)
        if i1 > j3:
            parts.append(self.rep.p[j3:i1])
        return np.concatenate(parts) if parts else np.empty(0)


def release_after_v4(prov, rep, segs, me, ts, te, exp_idx):
    """freeze_engine.release_after 그대로(고정 상한이 있는 frozen_v4) + 결측 만료 한 줄(★)."""
    n = rep.n
    a = segs[-1][0]
    L = 192
    while True:
        i1 = min(n, a + 1 + L)
        p = prov.frozen_v4(segs, a + 1, i1)
        valid = np.isfinite(p)
        neg = valid & ((p <= te) if te is not None else (p < ts))
        brk = (valid & ~neg) | rep.reset[a + 1:i1]
        cum = np.cumsum(neg)
        base = np.maximum.accumulate(np.where(brk, cum, 0))
        hit = np.flatnonzero(neg & (cum - base >= me))
        if len(hit):
            b = a + 1 + int(hit[0])
            break
        if i1 >= n:
            b = n
            break
        L *= 4
    j = np.searchsorted(exp_idx, a + 1)                         # ★ 결측 만료
    if j < len(exp_idx) and int(exp_idx[j]) < b:
        b = int(exp_idx[j])
    return b


class EngineGateV4(_E2.EngineGate):
    """freeze_engine_gate.EngineGate 그대로 + ① 고정 구간 상한 FREEZE_MAX ② 해제 탐색의 결측 만료 ③ 해제 뒤 코어 단계 실행에 결측 수(만료)
    ④ 해제 뒤 코어 단계 실행에서 게이트 열림 tick 을 판정 뒤 상태로(코어와 같게 — 기본 엔진과 다른 점)."""

    def __init__(self, rep, prov, c, mr):
        super().__init__(rep, prov, c)
        self.cfg = dataclasses.replace(self.cfg, expire_missing=EXPIRE)
        self.mr = mr
        self.exp_idx = np.flatnonzero(mr >= EXPIRE)

    def run(self):
        rep, c, n = self.rep, self.c, self.rep.n
        starts, ends, gates = [], [], []
        pos, pending, hist = 0, None, []
        while pos < n or pending:
            if pending is None:
                a, g = self.entry(pos, gates)
            else:
                a, g = pending; pending = None
            if a >= n:
                break
            kref = g if (self.use_gate and c["mode"] == "gated" and g is not None and g <= a) else a
            prev = [h for h in hist if a - h[1] < _E.W]
            hi = a + FREEZE_MAX if a + FREEZE_MAX < n else n          # ① 고정은 a+1 .. a+FREEZE_MAX(classifier.observe 의 freeze_max)
            segs = prev + [(a, hi, kref)]
            b = release_after_v4(self.prov, rep, segs, c["me"], c["ts"], self.te, self.exp_idx)   # ②
            starts.append(a); ends.append(b)
            if c["mode"] == "gated":
                gates.append((g, min(b + 1, n)))
            if b >= n:
                break
            segs = prev + [(a, min(b, hi), kref)]
            hist = segs
            res = self.mini(segs, b, gates)
            if res[0] == "alert":
                pending = (res[1], res[2])
            else:
                pos = res[1]
        return np.asarray(starts, int), np.asarray(ends, int), gates

    def mini(self, segs, b0, gates):
        """freeze_engine.Engine.mini 그대로 + ③ ap.step 에 missing_run(결측 만료)."""
        rep, c, n = self.rep, self.c, self.rep.n
        W = _E.W
        ap = _Actionpoint(self.cfg)
        miss = 0
        j = b0
        while j > 0 and not np.isfinite(rep.x[j]):
            miss += 1; j -= 1
        if np.isfinite(rep.x[b0]):
            miss = 0
        g_open = None
        i = b0 + 1
        while i < n:
            if i > b0 + W - 1 and ap.state != _ALERT and ap.n_rule == 0 and ap.n_cls == 0 and ap.n_rel == 0 and ap.state == "NOMINAL":
                if g_open is not None:
                    gates.append((g_open, i)); g_open = None
                return ("clean", i)
            hi = segs[-1][1]
            if hi >= b0:                                               # 고정이 해제까지(원래 엔진과 같음)
                p = self.prov.after(segs, i) if i <= b0 + W - 1 else rep.p[i]
            else:                                                      # 고정이 상한 hi 에서 먼저 끝남: after() 는 끝 = 해제를 가정하므로 직접
                p = float(self.prov._run(np.array([i]), segs)[0]) if i < hi + W else rep.p[i]

            def clf(p=p):
                if not np.isfinite(p):
                    return None
                return p if self.hyst else (p >= c["ts"])
            miss = miss + 1 if not np.isfinite(rep.x[i]) else 0
            w = _rule.watch(rep.x[i], rep.threshold[i]) if c["mode"] == "gated" else None
            prev = ap.state
            r = ap.step(w, {"omni_p6": rep.x[i]}, {"omni_p6": rep.threshold[i]}, clf, gap_reset=(miss == 3), missing_run=int(self.mr[i]))   # ③
            if c["mode"] == "gated":                                   # ④ 게이트 열림은 판정 뒤 상태로(classifier.observe 와 같게):
                was, now = prev in ("PRE_ALERT", _ALERT), r.state in ("PRE_ALERT", _ALERT)   # r.gate_open 은 해제 처리 전 값이라, 그것을 쓰면 같은 tick 에 열렸다
                if now and not was:                                    # 닫힌 게이트를 열린 것으로 보고, N = 1 에서 바로 다시 열린 게이트를 새 게이트로
                    g_open = i                                         # 보지 못해 이전 게이트의 배경을 고정하게 된다(CRaTER·GPS 대조에서 확인)
                if not now and g_open is not None:
                    gates.append((g_open, i)); g_open = None
            if r.state == _ALERT and prev != _ALERT:
                return ("alert", i, g_open if g_open is not None else i)
            i += 1
        if g_open is not None:
            gates.append((g_open, n))
        return ("clean", n)
