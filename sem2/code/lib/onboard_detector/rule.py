"""
rule.py -- 규칙 판정(WP). 원고 §3.1 Eq. 2, Table 7 "Rule evaluation", 지시서 4장.

threshold = max(m + k·s, floor) [#/s]. k 무차원, floor = 채널별 1계수 해상도(결정, s = 0 대비 안전장치).
log 배경(space = "log10", background.py): m, s 는 log10 계수의 median·MAD [dex], threshold = max(10^(m + k·s), floor) [#/s], k 는 무차원(k·s 가 dex)
(평가 eval_model_1015.thr 와 같은 식). 판정은 같은 #/s 값끼리 비교한다.
1계수 해상도 = 1계수 ÷ 누적 시간 ÷ bin 당 명목 표본 수. omni P6 누적 2초(OMNI ATBD), 망원경 1초(추정).
watch: TRUE (값 >= 임계, 원고 c(t) ≥ T(t), 결정), FALSE, STALE (값 없음 또는 배경 없음).
"""
from __future__ import annotations

import math

TRUE, FALSE, STALE = "TRUE", "FALSE", "STALE"


def threshold(m: float, s: float, k: float, floor: float, space: str = "linear", offset_min: float = 0.0) -> float:
    """offset_min = 최소 여유 D(2026-11-18, 다른 궤도 레시피): 여유 = max(k·s, D). 0 이면 이전 식 그대로."""
    if not (math.isfinite(m) and math.isfinite(s)):
        return float("nan")
    if space == "log10":
        off = k * max(s, 0.0)
        if offset_min > off:
            off = offset_min
        return max(10.0 ** (m + off), floor)
    off = k * s
    if offset_min > off:
        off = offset_min
    return max(m + off, floor)


def watch(x: float, thr: float) -> str:
    if not (math.isfinite(x) and math.isfinite(thr)):
        return STALE
    return TRUE if x >= thr else FALSE


def combine(watches: list[str], how: str) -> str:
    """bin 판정 단계 결합(원고 §3.4, ap_fsm_node.py:117-185 RPN 규칙).
    OR: TRUE 하나면 TRUE, 아니면 STALE 있으면 STALE. AND: FALSE 하나면 FALSE, 아니면 STALE 있으면 STALE."""
    if how == "OR":
        if TRUE in watches:
            return TRUE
        return STALE if STALE in watches else FALSE
    if how == "AND":
        if FALSE in watches:
            return FALSE
        return STALE if STALE in watches else TRUE
    raise ValueError(how)
