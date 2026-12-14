"""
background.py -- 배경 m, s. 원고 §3.1 Eq. 1, Table 7 "Background update", 지시서 4장.

s = 1.4826 · median(|x - median(x)|). 매일 00:00 UTC 에 bin 종료 시각이 [D - W, D) 인 관측 bin 으로 갱신하며,
D 에 끝나는 현재 bin 은 넣지 않는다(결정). 창 안 관측 bin 이 명목 bin 수의 3/4 이상일 때만 계산하고,
모자라면 배경이 없다(nan, 그 채널은 STALE)(결정). 갱신 값은 그날 D 부터 다음 00:00 전까지 쓴다.
단위: m, s 는 #/s, W 는 day.
Background(스트리밍)와 daily_background(배열)는 같은 결과를 낸다(tests/test_core.py).
log 배경(space = "log10", 2026-10-17 최종 운용점 madlog 탑재용): 버퍼에 y = log10(max(x, floor)) 를 넣고 m, s 는 y 의 median·1.4826·MAD
(단위 dex). 날 배정은 평가(code/1_background/01_bg_methods.py)와 같게 bin 이 덮는 시간(끝 시각 − 1 ms)의 날짜로 한다: 00:00 에 끝나는 bin 은
전날 bin 이고, 갱신은 00:15 에 끝나는 bin 에서 한다. 선형 배경(기본)은 이전과 같다.
TC 에 의한 table load(table_load.py, 결정 2026-10-06): 버퍼는 현재 W 만큼만 둔다. W 를 줄이면 바로 새 W 로 오늘 배경을 다시 계산한다
(set_window). W 를 늘리면(start_transition) 버퍼를 새 W 까지 늘려 가며 채우고, 00:00 갱신 때 새 W 창의 관측 bin 이 3/4 규칙을
채우기 전까지는 이전 W 로 배경을 낸다. 채우면 그 갱신부터 새 W 를 쓰고 switched 에 전환 완료 값을 둔다(step.Detector 가 새 k 로 바꿈).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

MAD_SCALE = 1.4826            # 원고 Eq. 1 (결정)
DAY_MS = 86_400_000
MIN_VALID_FRACTION = (3, 4)   # 결정: 창 안 관측 bin >= 명목 bin 수의 3/4
SPACES = ("linear", "log10")


def min_valid_bins(bg_window_days: float, bin_ms: int, frac: float = 0.75) -> int:
    """ceil(frac × W일의 명목 bin 수). 기본 3/4(15분 bin: W7 -> 504, W30 -> 2160). 다른 궤도 레시피는 1/4(2026-11-18)."""
    nominal = int(round(bg_window_days * DAY_MS)) // bin_ms
    if frac == 0.75:
        a, b = MIN_VALID_FRACTION
        return -(-a * nominal // b)
    return int(math.ceil(frac * nominal - 1e-9))


def background_stats(values, min_bins: int) -> tuple[float, float]:
    """창 안 bin 값 -> (m, s) [#/s]. 유한값이 min_bins 보다 적으면 (nan, nan)."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < max(min_bins, 1):
        return float("nan"), float("nan")
    m = float(np.median(x))
    return m, float(MAD_SCALE * np.median(np.abs(x - m)))


def next_midnight(t_ms: int) -> int:
    return (int(t_ms) // DAY_MS + 1) * DAY_MS


class Background:
    """채널 1개 배경. tick 순서: update_if_due(t) -> (m, s) 로 판정 -> push(t, 값)."""

    def __init__(self, bg_window_days: float, bin_ms: int, space: str = "linear", floor: float = 0.0,
                 min_frac: float = 0.75, carry_days: int = 0):
        if space not in SPACES:
            raise ValueError(f"background space {space!r}")
        self.space = space
        self.floor = float(floor)
        self.off = 1 if space == "log10" else 0     # log 배경: 날 배정 = 끝 시각 − 1 ms(bin 이 덮는 시간)
        self.min_frac = float(min_frac) if min_frac > 0 else 0.75
        self.carry_days = int(carry_days)          # 배경을 못 낸 날 마지막 유효 배경을 이어 쓰는 최대 날 수(0 = 안 씀)
        self.last = None                           # (날 시작 ms, m, s) 마지막 유효 배경
        self.w_ms = int(round(bg_window_days * DAY_MS))
        self.min_bins = min_valid_bins(bg_window_days, bin_ms, self.min_frac)
        self.buf: deque[tuple[int, float]] = deque()
        self.m = float("nan")                  # #/s
        self.s = float("nan")                  # #/s
        self.next_update_ms: int | None = None
        self.updated_at_ms: int | None = None
        self.pending = None                    # (새 W [ms], 새 최소 bin 수, 전환 때 돌려줄 값) TC 로 W 를 늘리는 중
        self.switched = None                   # 이번 갱신에서 전환을 마쳤으면 그 값(읽은 쪽이 None 으로 되돌림)

    def update_if_due(self, t_end_ms: int) -> bool:
        """00:00 이후 첫 tick 이면 갱신하고 True."""
        t = int(t_end_ms) - self.off
        if self.next_update_ms is None:
            self.next_update_ms = t if t % DAY_MS == 0 else next_midnight(t)
        if t < self.next_update_ms:
            return False
        d = (t // DAY_MS) * DAY_MS
        keep = max(self.w_ms, self.pending[0]) if self.pending else self.w_ms
        while self.buf and self.buf[0][0] < d - keep:
            self.buf.popleft()
        self.updated_at_ms = d
        self.next_update_ms = d + DAY_MS
        if self.pending is not None:
            w, mb, value = self.pending
            m, s = background_stats([v for (tt, v) in self.buf if d - w <= tt < d], mb)
            if np.isfinite(m):
                self.w_ms, self.min_bins, self.pending, self.switched = w, mb, None, value
                self.m, self.s = m, s
                self._carry(d)
                return True
        self.m, self.s = background_stats([v for (tt, v) in self.buf if d - self.w_ms <= tt < d], self.min_bins)
        self._carry(d)
        return True

    def _carry(self, d: int) -> None:
        """이번 갱신 값이 유효하면 기억하고, 없으면 마지막 유효 배경이 carry_days 일 안이면 이어 쓴다."""
        if np.isfinite(self.m):
            self.last = (d, self.m, self.s)
        elif self.carry_days > 0 and self.last is not None and d - self.last[0] <= self.carry_days * DAY_MS:
            self.m, self.s = self.last[1], self.last[2]

    def set_window(self, bg_window_days: float, bin_ms: int) -> None:
        """W 를 바로 바꾸고(TC 로 W 를 줄일 때) 마지막 00:00 기준 오늘 배경을 새 W 로 다시 계산한다. 늘리는 중이던 전환은 취소."""
        self.w_ms = int(round(bg_window_days * DAY_MS))
        self.min_bins = min_valid_bins(bg_window_days, bin_ms, self.min_frac)
        self.pending = None
        if self.updated_at_ms is not None:
            d = self.updated_at_ms
            self.m, self.s = background_stats([v for (tt, v) in self.buf if d - self.w_ms <= tt < d], self.min_bins)

    def start_transition(self, bg_window_days: float, bin_ms: int, value) -> None:
        """W 를 늘린다: 새 W 창이 3/4 규칙을 채우는 00:00 갱신까지 이전 W 로 배경을 내고, 채우면 새 W 로 바꾼다(switched = value)."""
        self.pending = (int(round(bg_window_days * DAY_MS)), min_valid_bins(bg_window_days, bin_ms, self.min_frac), value)

    def span_days(self) -> float:
        """버퍼에 든 관측 bin 의 시간 폭 [day](table load 기록용)."""
        return (self.buf[-1][0] - self.buf[0][0]) / DAY_MS if len(self.buf) > 1 else 0.0

    def push(self, t_end_ms: int, value: float) -> None:
        """관측 bin 만 넣는다(결측 bin 은 배경에 넣지 않음, 결정)."""
        if np.isfinite(value):
            v = float(np.log10(max(float(value), self.floor))) if self.space == "log10" else float(value)
            self.buf.append((int(t_end_ms) - self.off, v))


def daily_background(t_end_ms, value, bg_window_days: float, bin_ms: int) -> dict:
    """배열 형태. 반환: {'day_ms', 'm', 's', 'n'} (n = 창 안 관측 bin 수, 모자란 날의 m, s 는 nan)."""
    t = np.asarray(t_end_ms, dtype=np.int64)
    v = np.asarray(value, dtype=np.float64)
    ok = np.isfinite(v)
    tt, vv = t[ok], v[ok]
    w = int(round(bg_window_days * DAY_MS))
    min_bins = min_valid_bins(bg_window_days, bin_ms)
    first = t[0] if t[0] % DAY_MS == 0 else next_midnight(t[0])
    days = np.arange(first, (t[-1] // DAY_MS) * DAY_MS + 1, DAY_MS, dtype=np.int64)
    lo = np.searchsorted(tt, days - w, side="left")
    hi = np.searchsorted(tt, days, side="left")
    m = np.full(len(days), np.nan)
    s = np.full(len(days), np.nan)
    for i in range(len(days)):
        m[i], s[i] = background_stats(vv[lo[i]:hi[i]], min_bins)
    return {"day_ms": days, "m": m, "s": s, "n": hi - lo}
