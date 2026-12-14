"""
actionpoint.py -- AP 상태기계: persistence(N·M), latch, 해제. 원고 §3.3, 지시서 4장, state_transitions.md.

상태·이벤트 이름은 IAA 코드와 같다(ap_fsm_node.py:111, sc_offboard_node.py:307).
ALERT 를 정하는 쪽(alert_by, 결정 "classifier" = 원고 §3.3):
  always_on_rule        규칙 N 연속 -> ALERT
  always_on_classifier  분류기 M 연속 -> ALERT
  gated                 규칙 N 연속 -> PRE_ALERT(게이트 열림), 게이트 안 분류기 M 연속 -> ALERT
  게이트 닫힘(gate_close, 결정 2026-10-10, 지시서 4장): "rule" = ALERT 전에는 규칙 판정이 FALSE 인 tick 에 닫힘(규칙 카운터가 N 아래로).
    "classifier" = 래치: 규칙 N 연속으로 열리고, ALERT 전에는 규칙 FALSE 로 닫지 않으며 분류기 음성이 M 연속이면 닫힘(해제 횟수 =
    진입 횟수 원칙, 별도 L 없음). 닫히면 규칙·분류기·닫힘 카운터 0 이라 다시 열리려면 규칙 N 연속이 새로 필요하다.
    PRE_ALERT 의 닫힘 카운트는 해제 카운터(n_rel)로 센다(ALERT 진입 때 0). 분류기 출력 없음은 음성으로 세지 않고,
    결측 3번째 tick 초기화는 두 방식 모두 같다(규칙 채널 결측 → PRE_ALERT 닫힘).
  alert_by="rule" 은 IAA 코드 정의(규칙 카운터가 alert_m 에 닿으면 ALERT, ap_fsm_node.py:277-282)로 비교용이다.
해제(결정): ALERT 진입 연속 횟수만큼 해제 조건이 연속이면 해제한다. 규칙이 ALERT 를 정했으면 진입 때 채널별로
  저장한 임계와 비교한 판정을 같은 결합(OR/AND)으로 합쳐 FALSE 인 tick 이 gate_n 연속, 분류기가 정했으면
  분류기 음성이 alert_m 연속(분류기가 돌지 않은 tick 은 세지 않음).
  해제 판정 채널 = 진입 tick 에 임계를 넘은 채널(결정, 지시서 4장). 그 채널만 임계를 저장하므로 진입 때 배경이 없던
  채널(임계 nan)은 자동으로 빠진다. AND 결합과 단일 채널은 모든 채널이 넘었으므로 전과 같다.
새 진입/해제 분리 프로토콜: release_n/release_m 은 해제 횟수(생략하면 기존 진입 횟수).
tau_start/tau_end 를 함께 주면 p>=tau_start 로 진입, p<=tau_end 로 해제한다.
두 임계 사이의 유효 출력은 양쪽 연속 카운터를 끊고 상태는 유지한다. 출력 없음은 기존 STALE 처리.
과거 rule 닫힘은 재현용으로 유지하며 새 비교 실행은 classifier 래치로 고정한다.
tick 구간 수와 첫 판정에서 마지막 판정까지의 경과 시간은 다르다(N회 연속의 판정 간격은 N-1 tick).
STALE: 카운터 동결(결정, ap_fsm_node.py:271-275). 결측 3번째 tick: 카운터 0, 래치된 ALERT 는 유지(결정).
  초기화는 구성요소별(결정, 지시서 3장): gap_reset(규칙 채널) → 규칙 카운터·PRE_ALERT·규칙 해제 카운터,
  gap_reset_classifier(AI 입력 채널) → 분류기 카운터·분류기 해제 카운터.
결측 만료(expire_missing, 2026-11-29 통일 결측 규칙): 규칙 채널 자료가 expire_missing tick 연속 없으면(missing_run) 그 tick 의
  판정 뒤 NOMINAL 로 끝낸다(ALERT 였으면 ALERT_CLEARED, 카운터·저장 임계 0). None 이면 쓰지 않는다(이전과 같음). 두 지속 방식 모두.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from . import rule

NOMINAL, PRE_ALERT, ALERT = "NOMINAL", "PRE_ALERT", "ALERT"
ALERT_CLEARED = "ALERT_CLEARED"
MODES = ("always_on_rule", "always_on_classifier", "gated")
PERSISTENCE = ("consecutive", "window")
WIN_CAP = 32                   # fraction-of-window 이력 길이 상한 [tick] (C 코어 SEP_WIN_CAP 과 같음)
ALERT_BY = "classifier"        # 결정
GATE_CLOSE = ("rule", "classifier")


@dataclass
class APConfig:
    mode: str
    gate_n: int                    # N [tick]
    alert_m: int                   # M [tick]
    combine: str = "OR"
    alert_by: str = ALERT_BY
    gate_close: str = "rule"       # gated 의 PRE_ALERT 닫힘 방식: rule | classifier(래치)
    release_n: int | None = None   # FSM 해제 횟수; None 은 기존 설정 재현
    release_m: int | None = None   # AI 해제 / 래치 PRE_ALERT 닫힘 횟수
    tau_start: float | None = None
    tau_end: float | None = None
    # fraction-of-window 지속(2026-11-07, k-of-N): 최근 entry_window tick 중 관측이 observed_fraction 이상이고 그중 조건 참 비율이
    # entry_fraction 이상이면 진입; ALERT 중 최근 release_window tick 중 (진입 때 저장한 임계 / tau_end) 위 비율이 release_fraction
    # 이하면 해제. always_on_rule(규칙)·always_on_classifier(분류기 확률, tau_start/tau_end 필요)만. 결측 3번째 tick 초기화는 쓰지 않는다
    # (창 안 관측 비율로 대신, 평가 엔진 bg_fine/kofn_1030·kofn_tcn_1107 과 같음).
    persistence: str = "consecutive"
    entry_window: int | None = None
    entry_fraction: float | None = None
    release_window: int | None = None
    release_fraction: float | None = None
    observed_fraction: float = 0.75
    expire_missing: int | None = None  # 결측 만료 [tick]: 규칙 채널 자료가 이만큼 연속 없으면 경보 종료(None = 안 씀)

    def __post_init__(self):
        for name in ("gate_n", "alert_m", "release_n", "release_m", "expire_missing"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or int(v) != v or v < 1):
                raise ValueError(f"{name} must be a positive integer")
        if (self.tau_start is None) != (self.tau_end is None):
            raise ValueError("tau_start and tau_end must be supplied together")
        if self.tau_start is not None and not (0 <= self.tau_end <= self.tau_start <= 1):   # 12-05: 진입·해제 같은 τ 허용(공통 격자)
            raise ValueError("require 0 <= tau_end <= tau_start <= 1")
        if self.mode not in MODES:
            raise ValueError(self.mode)
        if self.alert_by not in ("classifier", "rule"):
            raise ValueError(self.alert_by)
        if self.gate_close not in GATE_CLOSE:
            raise ValueError(self.gate_close)
        if self.mode == "always_on_classifier" and self.alert_by == "rule":
            raise ValueError("always_on_classifier 에는 규칙 카운터가 없다")
        if self.persistence not in PERSISTENCE:
            raise ValueError(self.persistence)
        if self.persistence == "window":
            if self.mode == "gated" or self.alert_by != "classifier":
                raise ValueError("persistence=window 는 always_on_rule / always_on_classifier(alert_by classifier)만")
            for name in ("entry_window", "release_window"):
                v = getattr(self, name)
                if v is None or isinstance(v, bool) or int(v) != v or not 1 <= v <= WIN_CAP:
                    raise ValueError(f"{name} must be an integer in 1..{WIN_CAP}")
            for name in ("entry_fraction", "release_fraction", "observed_fraction"):
                v = getattr(self, name)
                if v is None or not 0 <= float(v) <= 1:
                    raise ValueError(f"{name} must be in [0, 1]")
            if self.mode == "always_on_classifier" and self.tau_start is None:
                raise ValueError("persistence=window 의 분류기 모드는 tau_start/tau_end 가 필요하다")

    @property
    def rule_decides(self) -> bool:
        return self.mode == "always_on_rule" or (self.alert_by == "rule" and self.mode != "always_on_classifier")

    @property
    def entry_count(self) -> int:
        """ALERT 진입에 필요한 연속 tick 수."""
        if self.mode == "always_on_rule" and self.alert_by == "classifier":
            return self.gate_n
        return self.alert_m

    @property
    def release_count(self) -> int:
        n = self.release_n if self.rule_decides else self.release_m
        return self.entry_count if n is None else n

    @property
    def gate_release_count(self) -> int:
        return self.alert_m if self.release_m is None else self.release_m


@dataclass
class APResult:
    state: str
    events: list
    gate_open: bool
    classifier_ran: bool
    classifier_positive: bool | None
    n_rule: int
    n_classifier: int
    n_release: int


@dataclass
class Actionpoint:
    cfg: APConfig
    state: str = NOMINAL
    n_rule: int = 0
    n_cls: int = 0
    n_rel: int = 0
    stored_thr: dict = field(default_factory=dict)   # 해제 판정 채널(진입 tick 에 넘은 채널)의 임계 [#/s]
    hist: deque = field(default_factory=lambda: deque(maxlen=WIN_CAP))   # window 지속: tick 별 (watch, values, p)

    def _step_window(self, watch, values, thresholds, classifier):
        """fraction-of-window 지속(APConfig.persistence == 'window'). 창은 현재 tick 을 포함한 최근 n tick."""
        cfg, ev = self.cfg, []
        prev = self.state
        clf_mode = cfg.mode == "always_on_classifier"
        ran, p = False, None
        if clf_mode and classifier is not None:
            output = classifier()
            ran = output is not None
            if ran:
                if isinstance(output, bool):
                    raise TypeError("window persistence requires probability, not a thresholded boolean")
                p = float(output)
                if not 0 <= p <= 1:
                    raise ValueError("classifier probability must be finite and within [0, 1]")
        pos = (p >= cfg.tau_start) if ran else None
        self.hist.append((watch, {ch: values.get(ch, float("nan")) for ch in thresholds} if not clf_mode else None, p))
        n_e = n_r = 0
        if self.state != ALERT:
            n = int(cfg.entry_window)
            obs = abv = 0
            for w, v, pp in list(self.hist)[-n:]:
                if clf_mode:
                    if pp is not None:
                        obs += 1
                        abv += pp >= cfg.tau_start
                elif w is not None and w != rule.STALE:
                    obs += 1
                    abv += w == rule.TRUE
            n_e = abv
            if obs >= math.ceil(cfg.observed_fraction * n) and abv >= cfg.entry_fraction * obs - 1e-9 and abv > 0:
                self.state = ALERT
                # 진입 tick 의 임계를 그 tick 이 임계 아래여도 저장한다(평가 엔진 kofn_1030·uni_1031 과 같게, 2026-11-18. 이전에는 진입 tick 이
                # 임계 아래면 저장 임계가 없어 해제가 안 됐다 — Metop-C 평가 기간에는 그런 진입이 없어 결과 같음)
                self.stored_thr = dict(thresholds)
        elif prev == ALERT:
            n = int(cfg.release_window)
            obs = abv = 0
            for w, v, pp in list(self.hist)[-n:]:
                if clf_mode:
                    if pp is not None:
                        obs += 1
                        abv += pp > cfg.tau_end
                elif w is not None and w != rule.STALE:      # 관측 = 그 tick 판정이 STALE 아님(x·그 tick 임계 유효), 참 = x >= 저장 임계
                    hits = [v.get(ch, float("nan")) >= thr for ch, thr in self.stored_thr.items()]
                    obs += 1
                    abv += (any(hits) if cfg.combine == "OR" else (bool(hits) and all(hits)))
            n_r = abv
            if obs >= math.ceil(cfg.observed_fraction * n) and abv <= cfg.release_fraction * obs + 1e-9:
                self.state = NOMINAL
                self.stored_thr = {}
                ev.append(ALERT_CLEARED)
        if self.state != prev:
            ev.insert(0, f"{prev}->{self.state}")
        return APResult(self.state, ev, clf_mode, ran, pos, n_e, 0, n_r)

    def step(self, watch: str | None, values: dict, thresholds: dict, classifier=None,
             gap_reset: bool = False, gap_reset_classifier: bool | None = None, missing_run: int = 0) -> APResult:
        """tick 1개. watch: 결합된 규칙 판정(규칙 없는 모드는 None). values/thresholds: 채널별 [#/s].
        classifier: 이번 tick 에 필요할 때만 부르는 함수(True/False, 못 돌리면 None). 이전 tick 결과는 쓰지 않는다.
        gap_reset / gap_reset_classifier: 규칙 채널 / AI 입력 채널의 결측 3번째 tick(후자를 안 주면 전자와 같음).
        missing_run: 규칙 채널 자료가 이 tick 까지 연속으로 없는 tick 수(결측 만료, step.Tick.missing_run)."""
        prev = self.state
        if self.cfg.persistence == "window":
            r = self._step_window(watch, values, thresholds, classifier)
        else:
            r = self._step_consecutive(watch, values, thresholds, classifier, gap_reset, gap_reset_classifier)
        return self._expire(r, prev, missing_run)

    def _expire(self, r: APResult, prev: str, missing_run: int) -> APResult:
        """결측 만료: 판정 뒤 상태가 NOMINAL 이 아니고 규칙 채널 결측이 expire_missing tick 이어졌으면 NOMINAL 로 끝낸다."""
        n = self.cfg.expire_missing
        if n is None or self.state == NOMINAL or missing_run < n:
            return r
        was_alert = self.state == ALERT
        self.state = NOMINAL
        self.n_rule = self.n_cls = self.n_rel = 0
        self.stored_thr = {}
        ev = [e for e in r.events if "->" not in e]
        if was_alert:
            ev.append(ALERT_CLEARED)
        if prev != NOMINAL:
            ev.insert(0, f"{prev}->{NOMINAL}")
        return APResult(NOMINAL, ev, r.gate_open, r.classifier_ran, r.classifier_positive, 0, 0, 0)

    def _step_consecutive(self, watch, values, thresholds, classifier, gap_reset, gap_reset_classifier) -> APResult:
        cfg, ev = self.cfg, []
        prev = self.state
        if gap_reset_classifier is None:
            gap_reset_classifier = gap_reset
        if gap_reset:
            self.n_rule = 0
            if cfg.rule_decides:
                self.n_rel = 0
            if self.state != ALERT:
                self.state = NOMINAL
        if gap_reset_classifier:
            self.n_cls = 0
            if not cfg.rule_decides:
                self.n_rel = 0

        if watch == rule.TRUE:
            self.n_rule += 1
        elif watch == rule.FALSE:
            self.n_rule = 0

        latch = cfg.mode == "gated" and cfg.gate_close == "classifier"
        if self.state != ALERT and not (latch and self.state == PRE_ALERT):
            uses_pre_alert = cfg.mode == "gated" or (cfg.mode == "always_on_rule" and cfg.alert_by == "rule")
            self.state = PRE_ALERT if uses_pre_alert and self.n_rule >= cfg.gate_n else NOMINAL
        gate_open = cfg.mode == "always_on_classifier" or (cfg.mode == "gated" and self.state in (PRE_ALERT, ALERT))

        ran, pos, neg = False, None, None
        if gate_open and classifier is not None:
            output = classifier()
            ran = output is not None
            if ran and cfg.tau_start is not None:
                if isinstance(output, bool):
                    raise TypeError("hysteresis requires probability, not a thresholded boolean")
                p = float(output)
                if not 0 <= p <= 1:
                    raise ValueError("classifier probability must be finite and within [0, 1]")
                pos, neg = p >= cfg.tau_start, p <= cfg.tau_end
            elif ran:
                pos = bool(output)
                neg = not pos
        if cfg.mode == "gated" and not gate_open:
            self.n_cls = 0                           # 게이트가 닫히면 분류기 연속이 끊김(gate_aggregation_sweep.py:297-303)
            self.n_rel = 0                           # 래치 게이트의 닫힘 카운트도(닫힌 동안은 ALERT 가 아니므로 해제 카운트 없음)
        if pos is True:
            self.n_cls += 1
        elif pos is False:
            self.n_cls = 0

        if self.state != ALERT:
            count = self.n_rule if cfg.rule_decides else self.n_cls
            if count >= cfg.entry_count:
                self.state = ALERT
                self.n_rel = 0
                self.stored_thr = {ch: thr for ch, thr in thresholds.items()
                                   if rule.watch(values.get(ch, float("nan")), thr) == rule.TRUE}
            elif latch and self.state == PRE_ALERT:          # 래치 게이트: 분류기 음성 M 연속이면 닫힘
                if neg is True:
                    self.n_rel += 1
                elif neg is False:
                    self.n_rel = 0
                if self.n_rel >= cfg.gate_release_count:
                    self.state = NOMINAL
                    self.n_rule = self.n_cls = self.n_rel = 0
        elif prev == ALERT:
            if cfg.rule_decides:
                w = [rule.watch(values.get(ch, float("nan")), thr) for ch, thr in self.stored_thr.items()]
                above = rule.combine(w, cfg.combine) if w else rule.STALE
                if above == rule.FALSE:
                    self.n_rel += 1
                elif above == rule.TRUE:
                    self.n_rel = 0
            elif neg is True:
                self.n_rel += 1
            elif neg is False:
                self.n_rel = 0
            if self.n_rel >= cfg.release_count:
                self.state = NOMINAL
                self.n_rule = self.n_cls = self.n_rel = 0
                self.stored_thr = {}
                ev.append(ALERT_CLEARED)

        if self.state != prev:
            ev.insert(0, f"{prev}->{self.state}")
        return APResult(self.state, ev, gate_open, ran, pos, self.n_rule, self.n_cls, self.n_rel)
