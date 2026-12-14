"""
gap.py -- 결측 순차 규칙(지시서 3장, 결정). 값은 채우지 않는다.

결측 tick 은 STALE(카운터 동결). 결측이 RESET_AFTER_TICKS tick 연속이면 그 tick 에서 카운터 초기화 신호(reset)를
낸다. 자료가 돌아오면 다시 시작한다. 켜진 ALERT 유지는 actionpoint 가 한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

RESET_AFTER_TICKS = 3          # 결정: 3번째 연속 결측 tick 에서 초기화


@dataclass
class GapResult:
    observed: bool
    reset: bool                # 이 tick 에서 카운터 초기화
    n_missing: int             # 이어진 결측 tick 수


class GapCounter:
    def __init__(self):
        self.n_missing = 0

    def step(self, value: float) -> GapResult:
        if math.isfinite(value):
            self.n_missing = 0
            return GapResult(True, False, 0)
        self.n_missing += 1
        return GapResult(False, self.n_missing == RESET_AFTER_TICKS, self.n_missing)
