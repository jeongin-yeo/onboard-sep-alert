"""
table_load.py -- TC 에 의한 table load(운용 중 표 변경 모사). 지시서 2장, 11장 2026-10-06 결정.

새 표(tables.from_tables 결과)를 다음 tick 부터 적용하고, 적용 tick, 이전·이후 값, 버퍼·카운터를 유지했는지 초기화했는지를
기록(dict)으로 돌려준다. 리플레이(Detector 하나)와 ROS 노드(WP·AP·AI 가 나뉨)가 같은 함수를 쓴다.
적용(결정, 2026-10-06):
  AP     진입·해제 카운터는 0 으로 초기화하고, 이미 켜진 ALERT 는 유지한다(저장 임계 포함, 결측 규칙과 같은 원칙).
         PRE_ALERT 는 NOMINAL 로. N·M·결합 등 actionpoint 값은 즉시 적용.
  배경   버퍼는 현재 W 만큼만 둔다. k·floor 만 바뀌거나 W 를 줄이면 바로 적용(W 를 줄이면 오늘 배경을 새 W 로 다시 계산).
         W 를 늘리면 버퍼가 새 W 의 3/4 를 채울 때까지 그 채널은 이전 표의 W·k 로 계속 판정하고(경보를 멈추지 않음), 버퍼를 새 W 까지
         늘려 가며 채운 뒤 00:00 갱신에서 새 W·k 로 넘어간다(background.Background.start_transition). 전환 시작은 이 함수의 기록,
         완료는 Detector.table_events 에 남는다.
  분류기 τ 는 즉시 적용, 입력 버퍼는 유지.
운용 중에 바꿀 수 없는 값(채널 구성, 집계 길이, 표본 간격, 누적 간격, 계수 0 frame 기준 채널, AI 입력 채널, 모드)이 다르면
ValueError 로 거부한다(재시작이 필요한 변경).
"""
from __future__ import annotations

from dataclasses import asdict

from .actionpoint import ALERT, NOMINAL, Actionpoint, APConfig


def _require_same(name: str, old, new) -> None:
    if old != new:
        raise ValueError(f"table load 로 바꿀 수 없는 값: {name} {old!r} -> {new!r}(재시작 필요)")


def load_watchpoints(det, new, t_ms: int) -> dict:
    """Detector(det)의 WP 부분(채널 파라미터, 결합 채널)을 새 표로 바꾼다. det 는 step.Detector."""
    _require_same("bin_ms", det.bin_ms, new.bin_ms)
    _require_same("nominal", det.nominal, new.nominal)
    _require_same("channels", sorted(det.channels), sorted(new.channels))
    _require_same("zero_frame_channel", det.zero_frame_channel, new.zero_frame_channel)
    _require_same("classifier_inputs", list(det.classifier_inputs), list(new.classifier_inputs or new.channels))
    changes = {}
    for ch, p in new.channels.items():
        old = det.channels[ch]                     # 지금 판정에 쓰는 값(W 를 늘리는 중이면 이전 표의 값)
        _require_same(f"{ch}.sample_ratio", old.sample_ratio, p.sample_ratio)
        _require_same(f"{ch}.space", old.space, p.space)
        _require_same(f"{ch}.bg_min_fraction", old.bg_min_fraction, p.bg_min_fraction)
        _require_same(f"{ch}.bg_carry_days", old.bg_carry_days, p.bg_carry_days)
        bg = det._bg[ch]
        if asdict(old) == asdict(p):
            if bg.pending is not None:             # 늘리던 W 를 되돌린 표: 전환 취소
                bg.set_window(p.bg_window_days, det.bin_ms)
                changes[ch] = {"before": asdict(old), "after": asdict(p), "w_transition": "취소"}
            continue
        c = {"before": asdict(old), "after": asdict(p)}
        if p.bg_window_days > old.bg_window_days:
            bg.start_transition(p.bg_window_days, det.bin_ms, p)
            c["w_transition"] = {"event": "W 전환 시작", "t_ms": int(t_ms), "from_w": old.bg_window_days,
                                 "to_w": p.bg_window_days, "until": "버퍼가 새 W 의 3/4 를 채우는 00:00 갱신(그때까지 이전 W·k 로 판정)"}
        else:
            det.channels[ch] = p
            if p.bg_window_days != old.bg_window_days or bg.pending is not None:
                bg.set_window(p.bg_window_days, det.bin_ms)
            c["applied"] = "즉시"
        changes[ch] = c
    wps = list(new.watchpoints or new.channels)
    if wps != list(det.watchpoints):
        changes["watchpoints"] = {"before": list(det.watchpoints), "after": wps}
        det.watchpoints = wps
    return {"t_ms": int(t_ms), "part": "watchpoint", "changes": changes, "background_buffer": "현재 W 만큼 유지",
            "buffer_span_days": {ch: det._bg[ch].span_days() for ch in det.channels}}


def load_actionpoint(ap: Actionpoint, cfg: APConfig, t_ms: int) -> dict:
    """Actionpoint 설정을 즉시 바꾸고 진입·해제 카운터를 0 으로, 켜진 ALERT 는 유지한다(결정)."""
    _require_same("mode", ap.cfg.mode, cfg.mode)
    before = {"cfg": asdict(ap.cfg), "state": ap.state, "n_rule": ap.n_rule, "n_classifier": ap.n_cls,
              "n_release": ap.n_rel, "stored_thr": dict(ap.stored_thr)}
    ap.cfg = cfg
    ap.n_rule = ap.n_cls = ap.n_rel = 0
    ap.hist.clear()
    if ap.state != ALERT:
        ap.state = NOMINAL
    return {"t_ms": int(t_ms), "part": "actionpoint",
            "changes": {"before": before, "after": {"cfg": asdict(cfg), "state": ap.state, "n_rule": ap.n_rule,
                                                    "n_classifier": ap.n_cls, "n_release": ap.n_rel}},
            "counters": "reset", "alert": "kept" if ap.state == ALERT else "none"}


def load_classifier(clf, tau: float, t_ms: int) -> dict:
    """분류기 래퍼(ClassifierWrapper)의 τ 를 바꾼다. 입력 버퍼는 유지."""
    before = clf.tau
    clf.tau = float(tau)
    return {"t_ms": int(t_ms), "part": "classifier", "changes": {"tau": {"before": before, "after": clf.tau}},
            "input_buffer": "kept"}


def require_same_classifier(clf, new) -> None:
    """분류기 쪽 바꿀 수 없는 값(2026-10-18 외부 검토: 새 표의 고정 설정이 조용히 무시되던 문제). 다르면 재시작 필요."""
    if clf is None or not hasattr(clf, "freeze"):
        return
    _require_same("ai_background_freeze", clf.freeze, getattr(new, "ai_freeze", None))
    _require_same("ai_background_freeze_max", getattr(clf, "freeze_max", None), getattr(new, "ai_freeze_max", None))


def load_detector(det, new, t_ms: int) -> list[dict]:
    """Detector 하나(리플레이)에 새 표 전체를 적용한다. 반환: 부분별 기록."""
    _require_same("mode", det.ap.mode, new.ap.mode)
    require_same_classifier(det.classifier, new)
    log = [load_watchpoints(det, new, t_ms)]
    det.ap = new.ap
    log.append(load_actionpoint(det._ap, new.ap, t_ms))
    if hasattr(det.classifier, "tau"):
        log.append(load_classifier(det.classifier, new.tau, t_ms))
    return log
