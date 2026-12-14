"""
tables.py -- watchpoint table / actionpoint table 해석. 지시서 2장.

YAML 읽기는 코어 밖(poes_io.load_tables, ROS 노드)에서 하고, 코어는 dict 만 받는다. TC 에 의한 table load 도
같은 함수로 새 표를 해석한다. 항목 형식은 {value, unit, status, note}.
검사: 단위, floor = 1계수 해상도(quantum × sample_interval_s ÷ (bin_minutes × 60), 결정), status.
채널 항목에 sample_interval_s 가 있으면 그 채널의 누적 간격이다(없으면 표 전체 값 = L1a 표본 간격, 지시서 3장).
최소 ALERT 유지 시간 X 는 없앴다(정인 결정, 2026-10-05, 지시서 4장). 표에 alert_min_hold_h 가 있으면 멈춘다.
quantum = 1계수 ÷ 누적 시간: omni P6 2초(OMNI ATBD), 망원경 1초(추정).
watchpoint table 의 zero_frame_channel 은 계수 0 frame 기준 채널이다(결정, 지시서 3장, resample.zero_frame).
actionpoint table 의 gate_close 는 gated 게이트 닫힘 방식(rule | classifier, 결정 2026-10-10, actionpoint.py)이다.
선택 항목(2026-10-17, 없으면 이전과 같음): watchpoint 채널의 background_space(linear | log10, background.py),
actionpoint table 의 ai_background_freeze(none | gate_open, gated 만, classifier.py).
통일 결측 규칙(2026-11-29, 없으면 이전과 같음): actionpoint table 의 alert_expire_missing(tick, 결측 만료 actionpoint.py),
ai_background_freeze_max(tick, 고정 상한 classifier.py, ai_background_freeze 와 함께). 배경 이월은 watchpoint 의 bg_carry_days.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .actionpoint import APConfig
from .resample import nominal_samples
from .step import ChannelParams

WATCHPOINT_UNITS = {"bg_window_days": "day", "k": "dimensionless", "quantum": "#/s", "floor": "#/s"}


@dataclass
class Tables:
    channels: dict             # 채널 -> ChannelParams
    ap: APConfig
    bin_ms: int
    nominal: int               # bin 당 명목 표본 수
    tau: float                 # 무차원
    undecided: list            # status 가 UNDECIDED 인 키
    zero_frame_channel: str | None = None    # 계수 0 frame 기준 채널(watchpoint table)
    watchpoints: list | None = None          # 규칙 판정 결합 채널(actionpoint table)
    classifier_inputs: list | None = None    # AI 입력 채널(actionpoint table)
    ai_freeze: str | None = None             # AI 입력 배경 고정(actionpoint table ai_background_freeze)
    ai_freeze_max: int | None = None         # 고정 상한 [tick](actionpoint table ai_background_freeze_max)


def _value(entry: dict, key: str, unit: str | None, undecided: list, where: str):
    if not isinstance(entry, dict) or "value" not in entry or "status" not in entry:
        raise ValueError(f"{where}.{key}: {{value, unit, status}} 형식이 아님")
    if unit is not None and entry.get("unit") != unit:
        raise ValueError(f"{where}.{key}: 단위 {entry.get('unit')!r} != {unit!r}")
    if entry["status"] not in ("decided", "UNDECIDED"):
        raise ValueError(f"{where}.{key}: status {entry['status']!r}")
    if entry["status"] == "UNDECIDED":
        undecided.append(f"{where}.{key}")
    return entry["value"]


def _space(entry: dict, und: list, where: str) -> str:
    """채널 배경 공간(선택 항목, 없으면 linear)."""
    if "background_space" not in entry:
        return "linear"
    v = _value(entry["background_space"], "background_space", None, und, where)
    if v not in ("linear", "log10"):
        raise ValueError(f"{where}.background_space {v!r}")
    return v


def _recipe(entry: dict, und: list, where: str, space: str) -> dict:
    """다른 궤도 레시피용 선택 항목(2026-11-18, 없으면 이전과 같음): offset_min(최소 여유 D, log 배경이면 dex),
    bg_min_fraction(배경 창 관측 bin 최소 비율, 기본 0.75), bg_carry_days(배경 이월 최대 날 수, 기본 0)."""
    out = {}
    if "offset_min" in entry:
        out["offset_min"] = float(_value(entry["offset_min"], "offset_min", "dex" if space == "log10" else "#/s", und, where))
    if "bg_min_fraction" in entry:
        out["bg_min_fraction"] = float(_value(entry["bg_min_fraction"], "bg_min_fraction", "dimensionless", und, where))
    if "bg_carry_days" in entry:
        out["bg_carry_days"] = int(_value(entry["bg_carry_days"], "bg_carry_days", "day", und, where))
    return out


def from_tables(watchpoint_table: dict, actionpoint_table: dict, mode: str) -> Tables:
    """mode(always_on_rule | always_on_classifier | gated)는 실험 조건이라 표 밖에서 받는다."""
    if watchpoint_table.get("table") != "watchpoint" or actionpoint_table.get("table") != "actionpoint":
        raise ValueError("table 이름이 watchpoint / actionpoint 가 아님")
    und: list[str] = []
    a, w = actionpoint_table, watchpoint_table

    def av(key, unit=None):
        return _value(a[key], key, unit, und, "actionpoint")

    bin_minutes = av("bin_minutes", "min")
    if "alert_min_hold_h" in a:
        raise ValueError("alert_min_hold_h 는 폐기된 키다(최소 ALERT 유지 시간 X 삭제, 지시서 4장)")
    ap = APConfig(mode=mode, gate_n=int(av("gate_n", "tick")), alert_m=int(av("alert_m", "tick")),
                  combine=av("combine"), alert_by=av("alert_by"),
                  gate_close=av("gate_close") if "gate_close" in a else "rule",
                  release_n=int(av("release_n", "tick")) if "release_n" in a else None,
                  release_m=int(av("release_m", "tick")) if "release_m" in a else None,
                  tau_start=float(av("tau_start", "dimensionless")) if "tau_start" in a else None,
                  tau_end=float(av("tau_end", "dimensionless")) if "tau_end" in a else None,
                  persistence=av("persistence") if "persistence" in a else "consecutive",
                  entry_window=int(av("entry_window", "tick")) if "entry_window" in a else None,
                  entry_fraction=float(av("entry_fraction", "dimensionless")) if "entry_fraction" in a else None,
                  release_window=int(av("release_window", "tick")) if "release_window" in a else None,
                  release_fraction=float(av("release_fraction", "dimensionless")) if "release_fraction" in a else None,
                  observed_fraction=float(av("observed_fraction", "dimensionless")) if "observed_fraction" in a else 0.75,
                  expire_missing=int(av("alert_expire_missing", "tick")) if "alert_expire_missing" in a else None)
    tau = float(av("tau", "dimensionless"))
    names = av("watchpoints")

    dt = float(_value(w["sample_interval_s"], "sample_interval_s", "s", und, "watchpoint"))
    chans = {}
    for ch in names:
        where = f"watchpoint.{ch}"
        entry = w["watchpoints"][ch]
        p = {k: _value(entry[k], k, u, und, where) for k, u in WATCHPOINT_UNITS.items()}
        dt_ch = float(_value(entry["sample_interval_s"], "sample_interval_s", "s", und, where))             if "sample_interval_s" in entry else dt
        ratio = dt_ch / dt
        if ratio < 1 or not ratio.is_integer():
            raise ValueError(f"{where}.sample_interval_s {dt_ch} 가 L1a 표본 간격 {dt} 의 정수배가 아님")
        expect = p["quantum"] * dt_ch / (bin_minutes * 60.0)
        if not math.isclose(p["floor"], expect, rel_tol=1e-9):
            raise ValueError(f"{where}.floor {p['floor']} != 1계수 해상도 {expect} (bin_minutes={bin_minutes})")
        sp = _space(entry, und, where)
        chans[ch] = ChannelParams(float(p["bg_window_days"]), float(p["k"]), float(p["floor"]), int(ratio), sp,
                                  **_recipe(entry, und, where, sp))
    bin_ms = int(round(bin_minutes * 60_000))
    zf = _value(w["zero_frame_channel"], "zero_frame_channel", None, und, "watchpoint") if "zero_frame_channel" in w else None
    inputs = list(av("classifier_inputs")) if "classifier_inputs" in a else list(names)
    for ch in inputs:
        if ch not in chans:
            entry = w["watchpoints"][ch]
            p = {k: _value(entry[k], k, u, und, f"watchpoint.{ch}") for k, u in WATCHPOINT_UNITS.items()}
            dt_ch = float(entry["sample_interval_s"]["value"]) if "sample_interval_s" in entry else dt
            sp = _space(entry, und, f"watchpoint.{ch}")
            chans[ch] = ChannelParams(float(p["bg_window_days"]), float(p["k"]), float(p["floor"]), int(dt_ch / dt), sp,
                                      **_recipe(entry, und, f"watchpoint.{ch}", sp))
    freeze = av("ai_background_freeze") if "ai_background_freeze" in a else "none"
    if freeze not in ("none", "gate_open"):
        raise ValueError(f"actionpoint.ai_background_freeze {freeze!r}")
    if freeze != "none" and mode != "gated":
        raise ValueError("ai_background_freeze 는 gated 에만 쓴다(E25)")
    fmax = int(av("ai_background_freeze_max", "tick")) if "ai_background_freeze_max" in a else None
    if fmax is not None and (freeze == "none" or fmax < 1):
        raise ValueError("ai_background_freeze_max 는 ai_background_freeze 와 함께, 1 tick 이상")
    return Tables(chans, ap, bin_ms, nominal_samples(bin_ms, int(round(dt * 1000))), tau, und, zf, list(names), inputs,
                  None if freeze == "none" else freeze, fmax)
