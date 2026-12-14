"""Fast event-driven replay of the alert state machine with the TCN-input background frozen at ALERT entry (no retraining).

Rule (freeze 'alert'): at the ALERT entry tick a (after M_start positives; gated: inside the gate) the daily m, s of
tick a are frozen; z of ticks a+1 .. release uses them; from the tick after release the daily background returns.
The 14-tick buffer keeps the z each tick was given, so windows ending within 13 ticks after a or after the release
mix the two backgrounds. Probabilities are re-inferred only where a window contains a frozen z.

Limitation: Engine.run here remembers only the previous freeze segment;
freeze_engine_gate.EngineGate keeps every earlier segment that still reaches the input window.
Exactness: quiet stretches use the vectorised qualifier search (same as operating.Replay / sweep_full);
release is searched on the frozen-background probabilities with the same counter rules; the 13 ticks after a release
(and any counter run that continues past them) are stepped with the core Actionpoint. Checked against
freeze_bg.closed_loop (core per tick) and, with freezing disabled, against sweep_full.run_cfg.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import numpy as np
from onboard_detector import rule
from onboard_detector.actionpoint import APConfig, Actionpoint, ALERT
from onboard_detector.classifier import Z_EPS, Z_CLIP, WINDOW_LEN
from operating import Qualifier
import sweep_full as S

W = WINDOW_LEN


class Provider:
    """Probabilities with frozen-background segments. infer(ends, windows) -> p (NaN where no model).
    A freeze segment is (lo, hi, k): ticks lo < j <= hi use the daily background of tick k."""

    def __init__(self, rep, m_d, s_d, infer, enabled=True):
        self.rep, self.m, self.s, self.infer, self.enabled = rep, m_d, s_d, infer, enabled
        self.x = rep.x
        self.z = np.clip((rep.x - m_d) / np.maximum(s_d, Z_EPS), -Z_CLIP, Z_CLIP)
        self.full = {}        # (m, s) -> [start, array]: windows entirely inside one freeze
        self.heads = {}       # (entry tick, reference tick k) -> p for ticks a+1 .. a+W-1 (single open segment)
        self.afters = {}      # (segments) -> p for ticks b+1 .. b+13
        self.n_infer = 0

    def _windows(self, ends, segs):
        idx = ends[:, None] + np.arange(-W + 1, 1)[None, :]
        zz = self.z[np.maximum(idx, 0)].copy()
        for lo, hi, k in segs:
            fr = (idx > lo) & (idx <= hi)
            if fr.any():
                zz[fr] = np.clip((self.x[idx[fr]] - self.m[k]) / max(self.s[k], Z_EPS), -Z_CLIP, Z_CLIP)
        zz[idx < 0] = np.nan
        return zz

    def _run(self, ends, segs):
        ends = np.asarray(ends, dtype=np.int64)
        out = np.full(len(ends), np.nan)
        if len(ends) == 0:
            return out
        w = self._windows(ends, segs)
        good = np.isfinite(w).all(axis=1)
        if good.any():
            out[good] = self.infer(ends[good], w[good])
            self.n_infer += int(good.sum())
        return out

    def _full(self, k, i0, i1):
        """windows ending in [i0, i1), all 14 entries frozen with background of k (independent of where it began)."""
        key = (float(self.m[k]), float(self.s[k]))
        seg = [(-1, self.rep.n, k)]
        ent = self.full.get(key)
        if ent is None:
            arr = self._run(np.arange(i0, i1), seg)
            self.full[key] = [i0, arr]
            return arr
        s0, arr = ent
        if i0 < s0:
            arr = np.concatenate([self._run(np.arange(i0, s0), seg), arr]); s0 = i0
        if i1 > s0 + len(arr):
            arr = np.concatenate([arr, self._run(np.arange(s0 + len(arr), i1), seg)])
        self.full[key] = [s0, arr]
        return arr[i0 - s0:i1 - s0]

    def frozen(self, segs, i0, i1):
        """p for ticks i0..i1-1 while the last segment (a, open) is frozen; earlier segments may reach the head."""
        if not self.enabled:
            return self.rep.p[i0:i1]
        a, _, k = segs[-1]
        h1 = min(i1, a + W)
        out = np.empty(i1 - i0)
        if h1 > i0:
            if len(segs) == 1 and i0 == a + 1:
                hd = self.heads.get((a, k))           # 키에 고정 기준 tick k 도 넣는다(게이트 시점 고정은 k ≠ a, 후보마다 다를 수 있음)
                if hd is None or len(hd) < h1 - i0:
                    hd = self.heads[(a, k)] = self._run(np.arange(a + 1, min(a + W, self.rep.n)), segs)
                out[:h1 - i0] = hd[:h1 - i0]
            else:
                out[:h1 - i0] = self._run(np.arange(i0, h1), segs)
        if i1 > max(i0, a + W):
            j0 = max(i0, a + W)
            out[j0 - i0:] = self._full(k, j0, i1)
        return out

    def after(self, segs, i):
        if not self.enabled:
            return self.rep.p[i]
        key = tuple(segs)
        arr = self.afters.get(key)
        b = segs[-1][1]
        if arr is None:
            if len(self.afters) > 200000:
                self.afters.clear()
            arr = self.afters[key] = self._run(np.arange(b + 1, min(b + W, self.rep.n)), segs)
        return float(arr[i - b - 1])


def release_after(prov, rep, segs, me, ts, te):
    """First tick b > a where the frozen-background AI gives me consecutive negatives (STALE freezes the count,
    a third-missing-tick reset clears it). Returns rep.n if never."""
    n = rep.n
    a = segs[-1][0]
    L = 192
    while True:
        i1 = min(n, a + 1 + L)
        p = prov.frozen(segs, a + 1, i1)
        valid = np.isfinite(p)
        neg = valid & ((p <= te) if te is not None else (p < ts))
        brk = (valid & ~neg) | rep.reset[a + 1:i1]
        cum = np.cumsum(neg)
        base = np.maximum.accumulate(np.where(brk, cum, 0))
        hit = np.flatnonzero(neg & (cum - base >= me))
        if len(hit):
            return a + 1 + int(hit[0])
        if i1 >= n:
            return n
        L *= 4


def make_ap(c):
    te = None if c["te"] < 0 else c["te"]
    hyst = te is not None
    mode = "always_on_classifier" if c["mode"] == "ai" else "gated"
    return APConfig(mode=mode, gate_n=c["ns"], alert_m=c["ms"], gate_close="rule" if c["gc"] == "rule" else "classifier",
                    release_m=c["me"], tau_start=c["ts"] if hyst else None, tau_end=te if hyst else None), hyst, te


class Engine:
    def __init__(self, rep, prov, c):
        self.rep, self.prov, self.c = rep, prov, c
        self.cfg, self.hyst, self.te = make_ap(c)
        self.hi, self.lo = rep.probability_qualifiers(c["ts"], self.te)
        if c["mode"] == "gated" and c["gc"] != "rule":
            self._latch_tables()
        if c["mode"] == "gated" and c["gc"] == "rule":
            self.G, self.C = S.rule_gates(rep, c["ns"])
            self.A = S.first_vec(self.hi, self.G, c["ms"])
            self.alert_k = np.flatnonzero(self.A < self.C)

    def _latch_tables(self):
        rep, c = self.rep, self.c
        n = rep.n
        if not hasattr(rep, "_yes_idx"):
            rep._yes_idx = np.flatnonzero(rep.rule_yes).astype(np.int64)
            pi = np.full(n + 1, -1, dtype=np.int64); pi[rep._yes_idx] = np.arange(len(rep._yes_idx))
            rep._pos_idx = pi
        cand = rep._yes_idx
        A = S.first_vec(self.hi, cand, c["ms"]); CL = S.first_vec(self.lo, cand, c["me"])
        j = np.searchsorted(rep.reset_idx, cand + 1)
        GAP = np.where(j < len(rep.reset_idx), rep.reset_idx[np.minimum(j, max(len(rep.reset_idx) - 1, 0))] if len(rep.reset_idx) else n, n)
        cgap = GAP <= np.minimum(A, CL); cai = ~cgap & (CL < A); closed = cgap | cai
        P = np.where(cgap, GAP + 1, CL + 1); gend = np.where(cgap, GAP, CL + 1)
        NG = S.first_vec(rep.rule, np.where(closed, P, n), c["ns"])
        self.L = (closed.tolist(), (~closed & (A == n)).tolist(), A.tolist(), gend.tolist(), NG.tolist())

    # ---- clean entry search from pos (NOMINAL, all counters 0, daily probabilities from pos on)
    def entry(self, pos, gates):
        rep, c, n = self.rep, self.c, self.rep.n
        if c["mode"] == "ai":
            return self.hi.first(pos, c["ms"]), None
        if c["gc"] != "rule":
            closed, endless, A, gend, NG = self.L
            g = rep.rule.first(pos, c["ns"])
            while g < n:
                k = int(rep._pos_idx[g])
                if closed[k]:
                    gates.append((g, gend[k])); g = NG[k]; continue
                if endless[k]:
                    gates.append((g, n)); return n, None
                return A[k], g
            return n, None
        while pos < n:
            g = rep.rule.first(pos, c["ns"])
            if g == n:
                return n, None
            i = int(np.searchsorted(self.G, g))
            if i < len(self.G) and self.G[i] == g:
                k = int(np.searchsorted(self.alert_k, i))
                if k == len(self.alert_k):
                    gates.extend(zip(self.G[i:].tolist(), self.C[i:].tolist()))
                    return n, None
                m = int(self.alert_k[k])
                gates.extend(zip(self.G[i:m].tolist(), self.C[i:m].tolist()))
                return int(self.A[m]), int(self.G[m])
            close = S._close_of(rep, g)
            a = self.hi.first(g, c["ms"])
            if a < close:
                return a, g
            gates.append((g, close))
            if close >= n:
                return n, None
            pos = close + 1
        return n, None

    def mini(self, segs, b0, gates):
        """Core-stepped ticks after a release at b0 (freeze since a0). Returns ('clean', pos) or ('alert', a, g)."""
        rep, c, n = self.rep, self.c, self.rep.n
        ap = Actionpoint(self.cfg)
        miss = 0
        j = b0
        while j > 0 and not np.isfinite(rep.x[j]):      # missing run carried into the window
            miss += 1; j -= 1
        if np.isfinite(rep.x[b0]):
            miss = 0
        g_open = None
        i = b0 + 1
        while i < n:
            if i > b0 + W - 1 and ap.state != ALERT and ap.n_rule == 0 and ap.n_cls == 0 and ap.n_rel == 0 and ap.state == "NOMINAL":
                if g_open is not None:
                    gates.append((g_open, i)); g_open = None
                return ("clean", i)
            p = self.prov.after(segs, i) if i <= b0 + W - 1 else rep.p[i]

            def clf(p=p):
                if not np.isfinite(p):
                    return None
                return p if self.hyst else (p >= c["ts"])
            miss = miss + 1 if not np.isfinite(rep.x[i]) else 0
            w = rule.watch(rep.x[i], rep.threshold[i]) if c["mode"] == "gated" else None
            prev = ap.state
            r = ap.step(w, {"omni_p6": rep.x[i]}, {"omni_p6": rep.threshold[i]}, clf, gap_reset=(miss == 3))
            if c["mode"] == "gated":
                if r.gate_open and g_open is None:
                    g_open = i
                if not r.gate_open and g_open is not None:
                    gates.append((g_open, i)); g_open = None
            if r.state == ALERT and prev != ALERT:
                return ("alert", i, g_open if g_open is not None else i)
            i += 1
        if g_open is not None:
            gates.append((g_open, n))
        return ("clean", n)

    def run(self):
        rep, c, n = self.rep, self.c, self.rep.n
        starts, ends, gates = [], [], []
        pos = 0
        pending = None
        last = None                                   # (a, b) of the previous freeze
        while pos < n or pending:
            if pending is None:
                a, g = self.entry(pos, gates)
            else:
                a, g = pending; pending = None
            if a >= n:
                break
            segs = ([(last[0], last[1], last[0])] if last is not None and a - last[1] < W else []) + [(a, n, a)]
            b = release_after(self.prov, rep, segs, c["me"], c["ts"], self.te)
            starts.append(a); ends.append(b)
            if c["mode"] == "gated":
                gates.append((g, min(b + 1, n)))
            if b >= n:
                break
            segs = segs[:-1] + [(a, b, a)]
            last = (a, b)
            res = self.mini(segs, b, gates)
            if res[0] == "alert":
                pending = (res[1], res[2])
            else:
                pos = res[1]
        if c["mode"] == "ai":
            gates = [(0, n)]
        return np.asarray(starts, int), np.asarray(ends, int), gates
