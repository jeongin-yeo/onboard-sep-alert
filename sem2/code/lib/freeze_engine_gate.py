"""Rule-gated replay engine with the log-background TCN input frozen at the gate-opening tick (extends freeze_engine).

배경 고정(Rule-gated 용): 고정은 Rule 이 연 게이트에만 쓰고, 고정 배경은 게이트가 열린 tick 의 것(적어도 이벤트 전날 자료)이다.
freeze_engine 을 그대로 쓰고 두 가지만 다르다.
  1) log 배경(madlog): TCN 입력 z = clip((log10 max(x, floor) − m) / max(s, 0.05 dex), ±10). 고정 구간도 같은 식.
  2) gated 의 고정 배경 = 게이트가 열린 tick g 의 매일 배경(freeze_engine.Engine 은 경보 진입 tick a 의 배경). 고정은 a 다음 tick 부터 해제까지.
     g 와 a 가 같은 날이면 둘이 같고, TCN 이 하루 넘게 늦게 울리면 이벤트에 먹히기 전 배경을 쓴다.
상시 TCN 은 고정하지 않는다(고정하면 경보가 풀리지 않는다). Rule 은 진입 때 저장한 임계로 해제한다.
주의: ① Provider.heads 캐시 키에는 고정 기준 tick 이 들어 있다(후보 사이에 캐시를 같이 써도 다른 게이트 tick 의 확률이 섞이지 않게),
② 이전 고정 구간은 직전 하나만이 아니라 입력 window 에 걸리는 것 모두 기억한다(짧은 간격으로 이어지는 경보).
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import numpy as np
import freeze_engine as E
from freeze_engine import Provider, Engine, release_after


def set_window(L):
    """입력 길이 L tick 모델용. freeze_engine 의 모듈 값 W 를 바꾼다(그 모듈 함수들이 실행 때 읽는다)."""
    E.W = int(L)
from onboard_detector.classifier import Z_CLIP

Z_EPS_LOG = 0.05


class ProviderLog(Provider):
    def __init__(self, rep, m_d, s_d, infer, floor, enabled=True):
        super().__init__(rep, m_d, s_d, infer, enabled)
        self.y = np.log10(np.maximum(rep.x, floor))
        self.z = np.clip((self.y - m_d) / np.maximum(s_d, Z_EPS_LOG), -Z_CLIP, Z_CLIP)

    def _windows(self, ends, segs):
        idx = ends[:, None] + np.arange(-E.W + 1, 1)[None, :]
        zz = self.z[np.maximum(idx, 0)].copy()
        for lo, hi, k in segs:
            fr = (idx > lo) & (idx <= hi)
            if fr.any():
                zz[fr] = np.clip((self.y[idx[fr]] - self.m[k]) / max(self.s[k], Z_EPS_LOG), -Z_CLIP, Z_CLIP)
        zz[idx < 0] = np.nan
        return zz


class EngineGate(Engine):
    """gated: 고정 배경의 기준 tick 을 게이트 열린 tick g 로(use_gate=False 이면 경보 진입 tick, 원래 엔진과 같음)."""
    use_gate = True

    def run(self):
        rep, c, n = self.rep, self.c, self.rep.n
        starts, ends, gates = [], [], []
        pos, pending, hist = 0, None, []            # hist: 끝난 고정 구간들(입력 window 에 아직 걸리는 것만 다음 경보에 넘김)
        while pos < n or pending:
            if pending is None:
                a, g = self.entry(pos, gates)
            else:
                a, g = pending; pending = None
            if a >= n:
                break
            kref = g if (self.use_gate and c["mode"] == "gated" and g is not None and g <= a) else a
            prev = [h for h in hist if a - h[1] < E.W]   # 직전 하나가 아니라 window 에 걸리는 이전 구간 모두(짧은 간격 연속 경보)
            segs = prev + [(a, n, kref)]
            b = release_after(self.prov, rep, segs, c["me"], c["ts"], self.te)
            starts.append(a); ends.append(b)
            if c["mode"] == "gated":
                gates.append((g, min(b + 1, n)))
            if b >= n:
                break
            segs = prev + [(a, b, kref)]
            hist = segs
            res = self.mini(segs, b, gates)
            if res[0] == "alert":
                pending = (res[1], res[2])
            else:
                pos = res[1]
        return np.asarray(starts, int), np.asarray(ends, int), gates
