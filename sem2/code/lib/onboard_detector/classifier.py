"""
classifier.py -- AI 입력 버퍼와 분류기 래퍼.

입력 버퍼는 게이트와 무관하게 매 tick 갱신하고(update), 게이트는 추론 호출만 제어한다(결정, 지시서 4장).
그래서 게이트가 열리는 tick 에 이미 완전한 window 가 있고, 어느 tick 의 분류기 출력은 게이트 상태와 무관하다.
입력: 채널별 z = (x − m) / max(s, Z_EPS) 를 ±Z_CLIP 으로 자름. Z_EPS = 1.0 #/s, Z_CLIP = 10(IAA 와 같음, 결정, 지시서 4장).
  IAA 출처: C_PD/predict_v0/2_build_dataset.py:89(Z_EPS), :90(Z_CLIP), :113-114(z 정의, 단일 채널), :182-183(다채널),
  :27-30(발산 가드 설명). s < 1 #/s 인 채널에서는 z 가 사실상 배경을 뺀 계수율(#/s)이다.
window: 최근 window_len tick(14 = 15분 × 14, 결정, 지시서 4장). 결측·배경 없음 tick 은 nan 으로 넣고,
window 안에 nan 이 있으면 추론하지 않는다(분류기 출력 없음 = None, 지시서 7장).
model: (채널 수, window_len) 배열 -> 확률(0~1). torch 등은 model 쪽에만 둔다(코어는 표준 라이브러리와 numpy 만).
StoredClassifier: 미리 계산해 저장한 tick 별 확률로 같은 상태기계를 다시 돌린다(7장 gated 선택 방법).
2026-10-17 최종 운용점 탑재용 선택지(기본값은 이전과 같음):
  space = "log10": z = clip((log10 max(x, floor) − m) / max(s, Z_EPS_LOG), ±Z_CLIP), m·s 는 log 배경(background.py, dex).
    평가·학습(eval_model_1015.test_probs, train_full_1015 --bg madlog)과 같은 식. Z_EPS_LOG = 0.05 dex 는 UNDECIDED.
  window_len: 모델 meta 의 window_len(입력 길이 실험, 27·40·96 tick). from_tables 가 meta 에서 읽는다.
  freeze = "gate_open": gated 에서 ALERT 다음 tick 부터 해제 tick 까지 AI 입력 z 를 게이트가 열린 tick 의 배경으로 만든다
    (freeze_engine_1016 과 같음). 버퍼에는 각 tick 이 받은 z 가 그대로 남는다. always-on AI 에는 쓰지 않는다(E25).
    Detector 가 tick 의 actionpoint 판정 뒤 observe(tick, 결과)를 불러 상태를 알려 준다(ROS 는 AP 의 decision 메시지).
  freeze_max(2026-11-29 통일 결측 규칙, actionpoint 표 ai_background_freeze_max): 고정한 tick(ALERT 진입 tick)에서 freeze_max tick 이
    지나면 고정을 풀고 그 경보가 끝날 때까지 매일 배경을 쓴다(경보 중 배경이 바뀌어 TCN 이 해제를 못 하던 문제). None 이면 해제까지 고정.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

Z_EPS = 1.0            # 결정(지시서 4장): IAA 값(2_build_dataset.py:89) [#/s]
Z_CLIP = 10.0          # 결정(지시서 4장): IAA 값(2_build_dataset.py:90) [무차원]
WINDOW_LEN = 14        # 결정(지시서 4장): 3.5 h, IAA 값(2_build_dataset.py:93) [tick]
Z_EPS_LOG = 0.05       # log z 의 s 하한 [dex] (UNDECIDED, 2026-10-16, eval_model_1015.Z_EPS_LOG 와 같음)
FREEZE = (None, "gate_open")


def zscore(x: float, m: float, s: float, z_eps: float = Z_EPS, z_clip: float = Z_CLIP) -> float:
    """z [무차원]. 값·배경이 없으면 nan."""
    if not (np.isfinite(x) and np.isfinite(m) and np.isfinite(s)):
        return float("nan")
    return float(np.clip((x - m) / max(s, z_eps), -z_clip, z_clip))


def zscore_log(x: float, m: float, s: float, floor: float, z_eps: float = Z_EPS_LOG, z_clip: float = Z_CLIP) -> float:
    """log 배경용 z [무차원]. m, s 는 dex. 값·배경이 없으면 nan."""
    if not (np.isfinite(x) and np.isfinite(m) and np.isfinite(s)):
        return float("nan")
    return float(np.clip((np.log10(max(x, floor)) - m) / max(s, z_eps), -z_clip, z_clip))


@dataclass
class ClassifierWrapper:
    """Detector.classifier 로 쓴다. Detector 가 매 tick update(tick) 를 부르고, 게이트가 열린 tick 에만 __call__ 이 불린다."""
    model: object                      # 함수(np.ndarray (채널 수, window_len)) -> 확률
    channels: list
    tau: float                         # 확률 임계(actionpoint table tau)
    window_len: int = WINDOW_LEN
    z_eps: float = Z_EPS
    z_clip: float = Z_CLIP
    n_updates: int = 0
    n_infer: int = 0
    probs: dict = field(default_factory=dict)        # t_end_ms -> 확률(추론한 tick 만)
    _buf: deque = field(default=None)
    space: str = "linear"              # "log10" 이면 log z(위 설명)
    floors: dict = field(default_factory=dict)       # 채널 -> floor [#/s] (log z 용)
    z_eps_log: float = Z_EPS_LOG
    freeze: str | None = None          # "gate_open": gated 게이트 시점 배경 고정
    _gate_bg: dict | None = None       # 게이트가 열린 tick 의 채널별 (m, s)
    _frozen: dict | None = None        # 지금 고정 중인 (m, s)(다음 update 에 씀)
    _gate_was_open: bool = False
    freeze_max: int | None = None      # 고정 상한 [tick](None = 해제까지)
    _frz_age: int = 0                  # 고정한 뒤 지난 tick
    _frz_done: bool = False            # 이 경보에서 상한으로 고정을 푼 뒤

    def __post_init__(self):
        if self.space not in ("linear", "log10"):
            raise ValueError(f"space {self.space!r}")
        if self.freeze not in FREEZE:
            raise ValueError(f"freeze {self.freeze!r}")
        if self.freeze_max is not None and (isinstance(self.freeze_max, bool) or int(self.freeze_max) != self.freeze_max
                                            or self.freeze_max < 1 or self.freeze is None):
            raise ValueError(f"freeze_max {self.freeze_max!r} (양의 정수, freeze 와 함께)")
        if self.space == "log10" and set(self.floors) != set(self.channels):
            raise ValueError("log z 는 채널마다 floor 가 필요하다")
        self._buf = deque(maxlen=self.window_len)

    def _z(self, ch, x, m, s) -> float:
        if self.space == "log10":
            return zscore_log(x, m, s, self.floors[ch], self.z_eps_log, self.z_clip)
        return zscore(x, m, s, self.z_eps, self.z_clip)

    def update(self, tick) -> None:
        fr = self._frozen
        self._buf.append([self._z(ch, tick.channels[ch].value, *(fr[ch] if fr is not None else
                                                                   (tick.channels[ch].m, tick.channels[ch].s)))
                          for ch in self.channels])
        self.n_updates += 1

    def observe(self, tick, result) -> None:
        """tick 의 actionpoint 판정 뒤(Detector.step_tick, ROS AI 노드는 decision 메시지). 배경 고정 상태만 갱신한다.
        게이트가 열린 tick 의 배경을 기억하고, ALERT 인 동안 다음 tick 의 z 를 그 배경으로 만든다(해제 tick 까지)."""
        if self.freeze is None:
            return
        # 게이트 열림은 판정 뒤 상태로 본다(PRE_ALERT·ALERT). APResult.gate_open 은 해제 처리 전 값이라 해제 tick 에도 True 이고,
        # 게이트 N = 1 이면 다음 tick 에 바로 다시 열려도 새 게이트로 보지 못해 옛 게이트 배경을 쓰던 문제(2026-10-18 고침)
        state = result.state
        gate_open = state in ("PRE_ALERT", "ALERT")
        if gate_open and not self._gate_was_open:
            self._gate_bg = {ch: (tick.channels[ch].m, tick.channels[ch].s) for ch in self.channels}
        if state == "ALERT":
            if self._frozen is None and not self._frz_done:
                self._frozen = self._gate_bg if self._gate_bg is not None else                     {ch: (tick.channels[ch].m, tick.channels[ch].s) for ch in self.channels}
                self._frz_age = 0
            elif self._frozen is not None and self.freeze_max is not None:
                self._frz_age += 1
                if self._frz_age >= self.freeze_max:      # 고정 상한: 이 경보 끝까지 매일 배경
                    self._frozen = None
                    self._frz_done = True
        else:
            self._frozen = None
            self._frz_done = False
        if not gate_open:
            self._gate_bg = None
        self._gate_was_open = gate_open

    def window(self):
        """(채널 수, window_len) 또는 None(아직 짧거나 nan 이 있음)."""
        if len(self._buf) < self.window_len:
            return None
        w = np.asarray(self._buf, dtype=np.float64).T
        return w if np.isfinite(w).all() else None

    def probability(self, tick):
        """이 tick 의 확률. 진입/해제 임계는 Actionpoint 에서 적용할 수 있다."""
        w = self.window()
        if w is None:
            return None
        p = float(self.model(w))
        self.n_infer += 1
        self.probs[tick.t_end_ms] = p
        return p

    def __call__(self, tick):
        p = self.probability(tick)
        return None if p is None else p >= self.tau


@dataclass
class StoredClassifier:
    """저장한 tick 별 확률로 판정한다(없는 tick 은 None = 분류기 출력 없음). 실제 추론과 결과가 같으려면 추론이 결정적이어야 한다."""
    probs: dict                        # t_end_ms -> 확률
    tau: float

    def probability(self, tick):
        p = self.probs.get(tick.t_end_ms)
        return None if p is None or not np.isfinite(p) else float(p)

    def __call__(self, tick):
        p = self.probability(tick)
        return None if p is None else p >= self.tau


def from_tables(model, tables, meta: dict | None = None, cls=None, **kw):
    """표(tables.Tables)와 모델 meta 로 분류기 래퍼를 만든다(노드·리플레이 공용). 입력 길이는 meta["window_len"](없으면 14),
    배경 공간·floor 는 AI 입력 채널의 watchpoint 값, 고정은 actionpoint 표의 ai_background_freeze(gated 만)."""
    chans = list(tables.classifier_inputs)
    spaces = {tables.channels[ch].space for ch in chans}
    if len(spaces) != 1:
        raise ValueError(f"AI 입력 채널의 배경 공간이 섞여 있다: {spaces}")
    freeze = getattr(tables, "ai_freeze", None)
    if freeze is not None and tables.ap.mode != "gated":
        raise ValueError("ai_background_freeze 는 gated 에만 쓴다(always-on AI 는 고정하면 경보가 풀리지 않음, E25)")
    return (cls or ClassifierWrapper)(model=model, channels=chans, tau=tables.tau,
                                      window_len=int((meta or {}).get("window_len", WINDOW_LEN)), space=spaces.pop(),
                                      floors={ch: tables.channels[ch].floor for ch in chans}, freeze=freeze,
                                      freeze_max=getattr(tables, "ai_freeze_max", None), **kw)
