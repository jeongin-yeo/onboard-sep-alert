"""
step.py -- 판정 코어: 원래 표본 -> 집계 -> 결측 규칙 -> 배경·규칙(WP) -> actionpoint(AP). 지시서 2·4장.

Windows 리플레이와 Jetson 노드가 같이 쓴다. ROS 에 의존하지 않는다.
  t = tables.from_tables(watchpoint_table, actionpoint_table, mode)
  det = Detector(t.channels, t.ap, t.bin_ms, t.nominal)
  ticks = det.push_sample(t_ms, {채널: #/s}, ifc_flag) ... + det.flush()

tick 안의 채널 순서: 결측 규칙 -> 배경 갱신(00:00) -> 임계 -> 판정 -> 이번 bin 을 배경 버퍼에 넣음.
그래서 이번 bin 은 이번 판정의 배경에 들어가지 않는다(지시서 4장). 결측 bin 은 STALE 이고 배경에 넣지 않는다.
분류기는 AI 입력 채널이 모두 관측된 tick 에서만 부른다(아니면 None = 돌지 않음). 분류기에 update(tick) 이 있으면(classifier.py)
게이트와 무관하게 매 tick 입력 버퍼를 갱신한다(결정, 지시서 4장). 게이트는 추론 호출만 제어한다.
watchpoints: 규칙 판정을 결합하는 채널(actionpoint table 의 watchpoints). None 이면 모든 채널. gated 는 게이트를 omni_p6
단일 채널 규칙으로 두고 AI 입력은 C1/C3/C5 로 비교하므로(결정, 지시서 6장) 채널(배경·z)과 결합 채널이 다를 수 있다.
결측 3번째 tick 의 카운터 초기화는 구성요소마다 자기가 쓰는 채널로만 센다(결정, 지시서 3장): 규칙 카운터(N, 규칙 해제)는
watchpoints, 분류기 카운터(M, 분류기 해제)는 AI 입력 채널(classifier_inputs). 쓰지 않는 채널의 결측은 상태를 바꾸지 않는다.
rerun_ap: 이미 만든 tick(WP 판정까지)에 actionpoint 만 다른 값으로 다시 돌린다(7장 gated 선택). step_tick 과 같은 호출을 쓴다.
zero_frame_channel: 계수 0 frame 기준 채널(watchpoint table). 원래 표본 입력에서 그 채널 bin 의 유효 표본이 모두 0이면 그 tick 의
모든 채널을 결측으로 넣는다(resample.zero_frame, 지시서 3장). 집계 캐시 입력은 캐시에 이미 적용되어 있다(poes_io.load_agg).
TC 에 의한 table load 로 W 를 늘린 채널은 배경 버퍼가 새 W 의 3/4 를 채우는 00:00 갱신까지 이전 W·k 로 판정하고, 그 tick 에
새 W·k 로 넘어간다(table_load.py, background.py). 넘어간 시각은 table_events 에 남긴다(TC 로그).
단위: 값·m·s·임계·floor 는 #/s, W 는 day, k 는 무차원.
log 배경 채널(ChannelParams.space = "log10", 2026-10-17): m·s 는 log10 계수의 dex, 임계는 10^(m + k·s) [#/s], k 는 무차원(k·s 가 dex).
분류기에 observe(tick, 결과)가 있으면 actionpoint 판정 뒤 부른다(게이트 시점 배경 고정, classifier.py).
Tick.missing_run: 규칙 채널(watchpoints)이 모두 결측인 연속 tick 수(채널별 연속 결측의 최솟값). actionpoint 결측 만료가 쓴다(2026-11-29).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import rule
from .actionpoint import Actionpoint, APConfig
from .background import Background
from .gap import GapCounter
from .resample import Resampler, zero_frame


@dataclass
class ChannelParams:
    bg_window_days: float          # W [day]
    k: float                       # 무차원
    floor: float                   # #/s
    sample_ratio: int = 1          # 채널 누적 간격 ÷ L1a 표본 간격(omni p8·p9 = 2, 지시서 3장)
    space: str = "linear"          # 배경 공간: linear | log10(background.py)
    offset_min: float = 0.0        # 최소 여유 D(rule.threshold), 0 = 없음(2026-11-18)
    bg_min_fraction: float = 0.75  # 배경 창 관측 bin 최소 비율(background.min_valid_bins)
    bg_carry_days: int = 0         # 배경 이월 최대 날 수(background.Background._carry)


@dataclass
class ChannelTick:
    value: float                   # bin 평균 [#/s], 결측이면 nan
    observed: bool
    m: float                       # #/s
    s: float                       # #/s
    threshold: float               # #/s
    watch: str
    bg_updated: bool


@dataclass
class Tick:
    t_end_ms: int
    channels: dict
    watch: str | None
    gap_reset: bool                # 결측 3번째 tick: 규칙 카운터 초기화(watchpoints 기준)
    inferable: bool                # AI 입력 채널이 모두 관측됨
    ap: object
    confirmed_ms: int | None = None    # bin 확정 시각(자료 시간, IFC 대기 포함). 집계 캐시 입력이면 None
    zero_frame: bool = False           # 계수 0 frame 이라 모든 채널을 결측으로 넣은 tick(원래 표본 입력)
    gap_reset_classifier: bool = False     # 결측 3번째 tick: 분류기 카운터 초기화(AI 입력 채널 기준)
    missing_run: int = 0                   # 규칙 채널이 모두 결측인 연속 tick 수(결측 만료)


@dataclass
class Detector:
    channels: dict                 # 채널 -> ChannelParams
    ap: APConfig
    bin_ms: int
    nominal: int                   # bin 당 명목 표본 수(resample.nominal_samples)
    classifier: object = None      # 함수(tick) -> True/False/None, 또는 classifier.ClassifierWrapper
    watchpoints: list | None = None    # 규칙 판정을 결합하는 채널(None = 모든 채널)
    classifier_inputs: list | None = None    # AI 입력 채널(None = 분류기의 channels, 없으면 모든 채널)
    zero_frame_channel: str | None = None    # 계수 0 frame 기준 채널(None = 적용 안 함, 원래 표본 입력에서만 쓰임)
    _rs: dict = field(default_factory=dict)
    _gap: dict = field(default_factory=dict)
    _bg: dict = field(default_factory=dict)
    table_events: list = field(default_factory=list)  # TC 로 늘린 W 의 전환 완료 기록(table_load.py)
    _pending: dict = field(default_factory=dict)     # t_end -> {채널: Bin}
    _ap: Actionpoint | None = None

    def __post_init__(self):
        if self.watchpoints is None:
            self.watchpoints = list(self.channels)
        if not set(self.watchpoints) <= set(self.channels):
            raise ValueError(f"watchpoints {self.watchpoints} 가 채널 {list(self.channels)} 안에 없다")
        if self.classifier_inputs is None:
            self.classifier_inputs = list(getattr(self.classifier, "channels", None) or self.channels)
        if not set(self.classifier_inputs) <= set(self.channels):
            raise ValueError(f"AI 입력 채널 {self.classifier_inputs} 가 채널 {list(self.channels)} 안에 없다")
        if self.zero_frame_channel is not None and self.zero_frame_channel not in self.channels:
            raise ValueError(f"계수 0 frame 기준 채널 {self.zero_frame_channel} 이 채널 목록에 없다")
        for ch, p in self.channels.items():
            self._rs[ch] = Resampler(self.bin_ms, self.nominal, p.sample_ratio)
            self._gap[ch] = GapCounter()
            self._bg[ch] = Background(p.bg_window_days, self.bin_ms, p.space, p.floor, p.bg_min_fraction, p.bg_carry_days)
        self._ap = Actionpoint(self.ap)

    def push_sample(self, t_ms: int, values: dict, ifc_flag: int) -> list[Tick]:
        for ch in self.channels:
            for b in self._rs[ch].push(t_ms, values[ch], ifc_flag):
                self._pending.setdefault(b.t_end_ms, {})[ch] = b
        return self._drain(int(t_ms))

    def flush(self) -> list[Tick]:
        for ch in self.channels:
            for b in self._rs[ch].flush():
                self._pending.setdefault(b.t_end_ms, {})[ch] = b
        last = [r._last_t for r in self._rs.values() if r._last_t is not None]
        return self._drain(max(last) if last else None)

    def _drain(self, confirmed_ms: int | None) -> list[Tick]:
        """모든 채널의 bin 이 모인 tick 을 처리한다. confirmed_ms = 그 bin 들을 확정시킨 표본의 시각."""
        out = []
        for t in sorted(self._pending):
            if len(self._pending[t]) < len(self.channels):
                break
            bins = self._pending.pop(t)
            zf = self.zero_frame_channel is not None and bool(zero_frame(bins[self.zero_frame_channel].mean))
            tick = self.step_tick(t, {ch: float("nan") if zf else bins[ch].mean for ch in self.channels})
            tick.confirmed_ms = confirmed_ms
            tick.zero_frame = zf
            out.append(tick)
        return out

    def step_tick(self, t_end_ms: int, bin_means: dict) -> Tick:
        """bin 값(채널별 #/s)으로 tick 1개. 집계 캐시로 도는 리플레이도 이 함수를 쓴다."""
        chs, resets, runs = {}, {}, {}
        for ch, p in self.channels.items():
            x = bin_means[ch]
            g = self._gap[ch].step(x)
            resets[ch] = g.reset
            runs[ch] = g.n_missing
            bg = self._bg[ch]
            upd = bg.update_if_due(t_end_ms)
            if bg.switched is not None:                  # TC 로 늘린 W 의 버퍼가 참: 이 tick 부터 새 W·k
                self.table_events.append({"t_ms": int(t_end_ms), "part": "watchpoint", "channel": ch,
                                          "event": "W 전환 완료", "before": vars(p).copy(), "after": vars(bg.switched).copy()})
                p = self.channels[ch] = bg.switched
                bg.switched = None
            thr = rule.threshold(bg.m, bg.s, p.k, p.floor, p.space, p.offset_min)
            w = rule.watch(x, thr)
            bg.push(t_end_ms, x)
            chs[ch] = ChannelTick(x, g.observed, bg.m, bg.s, thr, w, upd)
        watch = None if self.ap.mode == "always_on_classifier" else rule.combine(
            [chs[ch].watch for ch in self.watchpoints], self.ap.combine)
        inferable = all(chs[ch].observed for ch in self.classifier_inputs)
        tick = Tick(t_end_ms, chs, watch, any(resets[ch] for ch in self.watchpoints), inferable, None,
                    gap_reset_classifier=any(resets[ch] for ch in self.classifier_inputs),
                    missing_run=min(runs[ch] for ch in self.watchpoints))
        if hasattr(self.classifier, "update"):
            self.classifier.update(tick)                 # 게이트와 무관하게 매 tick
        tick.ap = _ap_step(self._ap, tick, self.classifier, self.watchpoints)
        if hasattr(self.classifier, "observe"):
            self.classifier.observe(tick, tick.ap)       # 게이트 시점 배경 고정 상태(다음 tick 의 z)
        return tick


def _ap_step(ap: Actionpoint, tick: Tick, classifier, watchpoints):
    """tick 하나의 actionpoint 호출(step_tick 과 rerun_ap 가 같이 쓴다). 분류기는 AI 입력 채널이 모두 관측된 tick 에서만 부른다."""
    clf = None
    if classifier is not None:
        if ap.cfg.tau_start is not None:
            if not hasattr(classifier, "probability"):
                raise TypeError("hysteresis requires classifier.probability(tick)")
            clf = (lambda: classifier.probability(tick)) if tick.inferable else (lambda: None)
        else:
            clf = (lambda: classifier(tick)) if tick.inferable else (lambda: None)
    return ap.step(tick.watch, {ch: tick.channels[ch].value for ch in watchpoints},
                   {ch: tick.channels[ch].threshold for ch in watchpoints}, clf, tick.gap_reset, tick.gap_reset_classifier,
                   getattr(tick, "missing_run", 0))


def rerun_ap(ticks: list, cfg: APConfig, classifier=None, watchpoints=None) -> list:
    """step_tick 이 만든 tick 목록에 새 actionpoint(cfg)만 처음부터 다시 돌린다. 반환: APResult 목록.
    입력 버퍼가 있는 분류기(update)는 쓸 수 없다(버퍼는 step_tick 에서만 갱신). StoredClassifier 처럼 tick 만 보는 분류기용.
    cfg 의 mode 가 다르면 tick.watch(always_on_classifier 는 None)가 맞지 않으므로 규칙을 쓰는 모드는 규칙 판정이 있는 tick 이어야 한다."""
    if hasattr(classifier, "update"):
        raise ValueError("입력 버퍼가 있는 분류기는 rerun_ap 에 쓸 수 없다")
    if ticks and cfg.mode != "always_on_classifier" and ticks[0].watch is None:
        raise ValueError("규칙 판정이 없는 tick(always_on_classifier 로 만든 tick)")
    ap = Actionpoint(cfg)
    wps = list(watchpoints) if watchpoints is not None else list(ticks[0].channels) if ticks else []
    return [_ap_step(ap, t, classifier, wps) for t in ticks]
