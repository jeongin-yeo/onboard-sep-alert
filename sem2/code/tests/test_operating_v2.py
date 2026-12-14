# Test that the fast array replay (operating.Replay) gives the same alert start/end ticks as the tick-by-tick core.
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import numpy as np
import pytest
from operating import Replay
from onboard_detector.actionpoint import Actionpoint, APConfig, ALERT
from onboard_detector import rule


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('mode', ['ai', 'gated', 'fsm'])
@pytest.mark.parametrize('split', [False, True])
def test_fast_replay_matches_core(seed, mode, split):
    rng=np.random.default_rng(seed)
    n=800
    x=rng.choice([.1, .7, 2., 5., np.nan], n)
    x[300:308]=np.nan
    th=np.repeat(rng.choice([.5,1.,3.], n//20),20)
    p=rng.choice([.1,.3,.5,.8,.9, np.nan],n)
    p[~np.isfinite(x)]=np.nan
    fast=Replay(np.arange(n),x,th,p)
    ns,ms,ne,me=2,3,(5 if split else 2),(4 if split else 3)
    ts,te=.8,(.3 if split else None)
    a,b,gates=fast.run(mode,ns,ms,ne,me,ts,te)
    cfg=APConfig({'ai':'always_on_classifier','gated':'gated','fsm':'always_on_rule'}[mode],ns,ms,
                 gate_close='classifier',release_n=ne,release_m=me,
                 tau_start=ts if split else None,tau_end=te)
    ap=Actionpoint(cfg)
    starts,ends,opened=[],[],0
    for i in range(n):
        prev=ap.state
        val=None if not np.isfinite(p[i]) else float(p[i]) if split else bool(p[i]>=ts)
        z=ap.step(rule.watch(x[i],th[i]), {'x':x[i]}, {'x':th[i]}, lambda:val,
                  bool(fast.reset[i]),bool(fast.reset[i]))
        opened+=int(z.gate_open)
        if prev!=ALERT and z.state==ALERT: starts.append(i)
        if prev==ALERT and z.state!=ALERT: ends.append(i)
    if len(ends)<len(starts):ends.append(n)
    assert list(a)==starts
    assert list(b)==ends
    assert sum(v-u for u,v in gates)==opened
