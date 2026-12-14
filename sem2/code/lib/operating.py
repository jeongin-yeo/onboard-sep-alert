"""Fast, event-driven replay of the alert state machine for one channel (latch / hysteresis settings) and its event-level scoring.

The reference implementation remains onboard_detector.Actionpoint. Qualifier lists
skip ticks without a state transition while preserving its counters, STALE freezes,
third-missing-tick reset, and inference on the gate-opening tick. Tests compare the
full interval/state counts against the core, including gaps and neutral probabilities.
No background/input transformation or model change is made here.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import numpy as np
import match


class Qualifier:
    def __init__(self, yes, reset):
        self.cum = np.cumsum(yes, dtype=np.int64)
        base = np.maximum.accumulate(np.where(reset, self.cum, 0))
        self.run = self.cum - base
        self.indices = {}
        self.positions = np.flatnonzero(yes)

    def first(self, start, count):
        if start >= len(self.cum):
            return len(self.cum)
        if count not in self.indices:
            nxt = np.where(self.run >= count, np.arange(len(self.cum)), len(self.cum)).astype(np.int32)
            self.indices[count] = np.minimum.accumulate(nxt[::-1])[::-1]
        base = int(self.cum[start - 1]) if start else 0
        target = base + count - 1
        if target >= len(self.positions):
            return len(self.cum)
        j = max(start, int(self.positions[target]))
        return int(self.indices[count][j])


class Replay:
    def __init__(self, t, x, threshold, p):
        self.t, self.x, self.threshold, self.p = map(np.asarray, (t, x, threshold, p))
        self.n = len(t)
        observed = np.isfinite(x)
        missing = ~observed
        # GapCounter resets exactly at the third consecutive missing raw tick.
        run = np.arange(self.n) - np.maximum.accumulate(np.where(observed, np.arange(self.n), -1))
        self.reset = missing & (run == 3)
        self.reset_idx = np.flatnonzero(self.reset)
        valid_rule = observed & np.isfinite(threshold)
        self.rule_yes = valid_rule & (x >= threshold)
        self.rule = Qualifier(self.rule_yes, (valid_rule & ~self.rule_yes) | self.reset)
        self.hi, self.lo, self.fsm_low = {}, {}, {}
        self.score_cache = {}

    def probability_qualifiers(self, tau_s, tau_e):
        valid = np.isfinite(self.p)
        if tau_s not in self.hi:
            yes = valid & (self.p >= tau_s)
            self.hi[tau_s] = Qualifier(yes, (valid & ~yes) | self.reset)
        key = (tau_e, tau_e is None)
        if tau_e is None:
            key = (tau_s, True)
        if key not in self.lo:
            yes = valid & ((self.p < tau_s) if tau_e is None else (self.p <= tau_e))
            self.lo[key] = Qualifier(yes, (valid & ~yes) | self.reset)
        return self.hi[tau_s], self.lo[key]

    def run(self, mode, ns, ms, ne, me, ts, te):
        """Return start/clear indices and actual gate-open intervals; n denotes censored end."""
        starts, ends, gates = [], [], []
        pos = 0
        if mode != 'fsm':
            hi, lo = self.probability_qualifiers(ts, te)
        while pos < self.n:
            if mode == 'fsm':
                a = self.rule.first(pos, ns)
                if a == self.n:
                    break
                threshold = float(self.threshold[a])
                # A stored threshold changes per alert. Scan only its active suffix;
                # building whole-series qualifier arrays per snapshot would be quadratic.
                count, b = 0, self.n
                for j in range(a + 1, self.n):
                    if self.reset[j]:count=0
                    if self.x[j] < threshold:count+=1
                    elif self.x[j] >= threshold:count=0
                    if count >= ne:
                        b=j
                        break
            elif mode == 'ai':
                a = hi.first(pos, ms)
                if a == self.n:
                    break
                b = lo.first(a + 1, me)
            else:
                g = self.rule.first(pos, ns)
                if g == self.n:
                    break
                a, close = hi.first(g, ms), lo.first(g, me)
                j = np.searchsorted(self.reset_idx, g + 1)
                gap = int(self.reset_idx[j]) if j < len(self.reset_idx) else self.n
                if gap <= min(a, close):
                    gates.append((g, gap))  # reset tick itself is closed
                    pos = gap + 1
                    continue
                if close < a:
                    gates.append((g, close + 1))
                    pos = close + 1
                    continue
                if a == self.n:
                    gates.append((g, self.n))
                    break
                b = lo.first(a + 1, me)
                gates.append((g, min(b + 1, self.n)))
            starts.append(a)
            ends.append(b)
            pos = b + 1
        if mode == 'ai':
            gates = [(0, self.n)]
        return np.asarray(starts, dtype=int), np.asarray(ends, dtype=int), gates


def prepare_refs(refs, period=None):
    excluded = np.empty(0, dtype=np.int64)
    if period is not None:
        boundary = match.boundary_events(refs, *period)
        excluded = refs.loc[boundary, 'onset_ms'].to_numpy(dtype=np.int64)
        refs = refs[(refs.onset_ms > period[0]) & (refs.onset_ms <= period[1]) & ~boundary]
    return refs.reset_index(drop=True), excluded


def score_arrays(replay, starts, ends, gates, refs, excluded, period=None):
    t, p = replay.t, replay.p
    times = t[starts]
    keep = np.ones(len(times), dtype=bool)
    if period is not None:
        keep &= (times > period[0]) & (times <= period[1])
    cache_key = tuple(period) if period is not None else None
    if cache_key not in replay.score_cache:
        mask = np.ones(len(t), dtype=bool) if period is None else (t > period[0]) & (t <= period[1])
        c = np.r_[0, np.cumsum(mask)]
        ci = np.r_[0, np.cumsum(mask & np.isfinite(p))]
        replay.score_cache[cache_key] = (c, ci, int(mask.sum()),
            int((mask & np.isfinite(replay.x)).sum()),
            int((mask & np.isfinite(replay.x) & np.isfinite(replay.threshold)).sum()))
    c, ci, n_ticks, obs_ai, obs_rule = replay.score_cache[cache_key]
    for e in excluded:
        keep &= np.abs(times - e) > match.TOL_H * match.H_MS
    times, st, en = times[keep], starts[keep], ends[keep]
    on = refs.onset_ms.to_numpy(dtype=np.int64)
    off = refs.end_ms.to_numpy(dtype=float)
    ids = refs.ref_id.to_numpy(dtype=int)
    raw = refs.onset_raw_ms.to_numpy(dtype=float) if 'onset_raw_ms' in refs else on
    raw_end = refs.end_raw_ms.to_numpy(dtype=float) if 'end_raw_ms' in refs else off
    pairs = match.match_onsets(times, on, int(match.TOL_H * match.H_MS))
    seen, realert, late, outside = set(), 0, 0, 0
    delays, releases = [], []
    for i, a in enumerate(times):
        if i in pairs:
            j = pairs[i]
            seen.add(j)
            delays.append((a - raw[j]) / match.H_MS)
            if en[i] < len(t) and np.isfinite(raw_end[j]):
                releases.append((t[en[i]] - raw_end[j]) / match.H_MS)
            continue
        inside = np.flatnonzero((on <= a) & (a <= off))
        prior = [j for j in inside if j in seen]
        if len(inside):
            j = sorted(prior or inside.tolist(), key=lambda j: (-on[j], ids[j]))[0]
            realert += int(j in seen)
            late += int(j not in seen)
            seen.add(j)
        else:
            outside += 1
    # Occupancy includes all active intervals, also when alert onset predates test.
    occupancy = 0
    for a, b in zip(starts, ends):
        occupancy += int(c[b] - c[a])  # clear tick is NOMINAL
    opened = sum(int(c[b] - c[a]) for a, b in gates)
    n_infer = sum(int(ci[b] - ci[a]) for a, b in gates)
    return dict(tp=len(pairs), fp=len(times)-len(pairs), fn=len(on)-len(pairs),
                in_event_realert=realert, in_event_first_unmatched=late, outside_event_fp=outside,
                n_ticks=n_ticks, n_alert_ticks=occupancy, n_gate_open=opened, n_infer=n_infer,
                obs_ai=obs_ai, obs_rule=obs_rule,
                delays=delays, releases=releases)


def pool(parts, mode):
    keys=[k for k in parts[0] if k not in ('delays','releases')]
    r={k:sum(p[k] for p in parts) for k in keys}
    days=r['obs_ai' if mode=='ai' else 'obs_rule']/96
    for prefix, fp in [('strict',r['fp']),('realert_excluded',r['fp']-r['in_event_realert'])]:
        r.update({f'{prefix}_{k}':v for k,v in match.event_metrics(r['tp'],fp,r['fn'],days).items()})
    for key in ('delays','releases'):
        v=[x for p in parts for x in p[key]]
        r[key+'_median_h']=float(np.median(v)) if v else np.nan
    r['alert_occupancy_frac']=r['n_alert_ticks']/r['n_ticks'] if r['n_ticks'] else np.nan
    r['ai_call_frac']=r['n_gate_open']/r['n_ticks'] if r['n_ticks'] else np.nan
    r['obs_days']=days
    return r
