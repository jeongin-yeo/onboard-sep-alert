"""
resample.py -- 집계: L1a 원래 표본(2초) -> bin 평균. 원고 Table 7 "Resample to 15 min", 지시서 3·4장.

단위: 표본 값과 bin 평균은 #/s, 시각은 1970 이후 UTC ms(L1a `time`).
표본 시각(time stamp)은 누적 구간이 끝나기 0.2초 전이다(OMNI ATBD, Evans and Greer 2000). bin 은 time stamp 로
나누므로 bin 끝 직전 표본의 누적은 bin 경계를 최대 0.2초 넘는다.
집계 길이 bin_ms 는 actionpoint table 의 bin_minutes(실험값 15분). 바꾸면 tick 으로 센 N·M·window 의
실제 시간도 같은 비율로 바뀐다.

규칙(결정):
  - 타임스탬프는 bin 종료 시각, 포함 규칙 [t_end - bin, t_end).
  - IFC 표본은 평균에서 뺀다. 플래그는 32초 frame(16개 표본)의 13번째 표본(minor_frame 240)에만 있으므로
    플래그 시각 t_f 기준 [t_f - 25 s, t_f + 7 s) 를 그 frame 으로 본다(앞뒤 1 s = 표본 간격 절반).
  - VALID_RANGE 밖 표본은 결측.
  - bin 유효 조건: 쓴 표본 수 >= ceil(3/4 × (명목 표본 수 - IFC 표본 수) ÷ ratio). 15분, IFC 없음이면 338개.
    명목 표본 수는 L1a 표본 간격(2초) 기준이고, ratio = 채널 누적 간격 ÷ L1a 표본 간격이다(결정, 지시서 3장).
    omni p8·p9 는 누적 4초라 표본이 하나 걸러 -1(valid_range 밖)이므로 ratio 2: 15분 225개 중 169개.
  - 유효하지 않은 bin 도 mean = NaN 으로 내보낸다(결측 bin 보존).
  - 교정 플래그가 없는 frame(플래그 표본이 빠짐)의 표본은 평균에 넣는다.
  - 계수 0 frame(결정, 지시서 3장): 기준 채널(watchpoint table zero_frame_channel, omni_p6)의 bin 이 유효하고 유효 표본이
    모두 0이면 계측기 자료 프레임 전체가 0으로 채워진 이상으로 보고 그 tick 은 모든 채널 결측이다. 유효 표본은 0 이상이므로
    "유효 bin 의 평균 = 0" 과 같다. 표본 하나하나의 0 은 결측이 아니다(omni_p6 표본의 13~37%, 망원경 p5 의 약 94% 가 0).
    스트리밍은 step.Detector 가, 집계 캐시는 poes_io.load_agg 가 이 함수로 적용한다.

Resampler(스트리밍)와 resample_batch(배열)는 같은 결과를 낸다(tests/test_resample.py).
스트리밍에서 bin 은 종료 뒤 최대 약 24 s 늦게 확정된다(그 frame 의 플래그를 기다림).
IFC 플래그 대기 상한(결정, 지시서 3장): IFC_WAIT_MAX_MS = 25 s 보다 오래 기다린 표본은 '덮는 플래그 없음'(-1)으로
확정해 평균에 넣고, 그 횟수를 n_timeouts(감사 로그)에 센다. 표본 t 를 덮는 플래그 시각 t_f 는 frame 창 정의상
(t − 7 s, t + 25 s] 안에 있으므로 t + 25 s 까지 오지 않은 플래그는 오지 않는다. 그래서 배열 결과와 같다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IFC_BEFORE_MS = 25_000
IFC_AFTER_MS = 7_000
MIN_VALID_FRACTION = (3, 4)             # 결정
VALID_RANGE = (0.0, 1998848.0)          # 결정: nc valid_range [#/s], 밖이면 결측
INCLUDE_IFC_UNKNOWN = True              # 결정: 플래그가 없는 frame 의 표본은 평균에 넣음
IFC_WAIT_MAX_MS = IFC_BEFORE_MS          # 결정: 플래그 대기 상한 25 s(frame 창에서 나온 경계), 넘으면 플래그 없음으로 확정


def nominal_samples(bin_ms: int, sample_interval_ms: int) -> int:
    return bin_ms // sample_interval_ms


def required_samples(nominal, n_ifc, ratio: int = 1):
    """ceil(3/4 × (명목 표본 수 - IFC 표본 수) ÷ ratio). nominal·n_ifc 는 L1a 표본 단위. 배열도 받는다."""
    a, b = MIN_VALID_FRACTION
    base = np.maximum(np.asarray(nominal) - np.asarray(n_ifc), 0)
    return -(-a * base // (b * ratio))


def bin_end(t_ms, bin_ms: int):
    return (np.asarray(t_ms, dtype=np.int64) // bin_ms + 1) * bin_ms


def zero_frame(mean) -> np.ndarray:
    """기준 채널 bin 평균 [#/s] → 계수 0 frame 인지(유효 bin 이고 평균 = 0). 결측 bin(nan)은 False. 배열도 받는다."""
    m = np.asarray(mean, dtype=np.float64)
    return np.isfinite(m) & (m == 0.0)


def _valid(v):
    v = np.asarray(v, dtype=np.float64)
    return np.isfinite(v) & (v >= VALID_RANGE[0]) & (v <= VALID_RANGE[1])


def ifc_mask(t_ms, ifc_flag):
    """표본별 IFC 상태: 1 교정 중, 0 아님, -1 덮는 플래그 없음. t_ms 는 오름차순."""
    t = np.asarray(t_ms, dtype=np.int64)
    f = np.asarray(ifc_flag)
    fi = np.flatnonzero(f >= 0)
    out = np.full(len(t), -1, dtype=np.int8)
    if len(fi) == 0:
        return out
    tf = t[fi]
    j = np.searchsorted(tf, t + IFC_BEFORE_MS, side="right") - 1   # frame 은 겹치지 않으므로 후보는 하나
    ok = j >= 0
    jj = np.where(ok, j, 0)
    covered = ok & (t >= tf[jj] - IFC_BEFORE_MS) & (t < tf[jj] + IFC_AFTER_MS)
    out[covered] = f[fi[jj[covered]]].astype(np.int8)
    return out


def _use(valid, ifc):
    return valid & ((ifc == 0) | ((ifc == -1) & INCLUDE_IFC_UNKNOWN))


@dataclass
class Bin:
    t_end_ms: int
    mean: float                 # #/s
    n_used: int
    n_total: int
    n_ifc: int                  # IFC 표본(분모에서 뺌)
    n_invalid: int              # IFC 가 아닌 결측 표본(valid_range 밖 등)
    n_unflagged: int            # 평균에 넣은 표본 중 교정 플래그가 없는 frame 의 표본


def resample_batch(t_ms, value, ifc_flag, bin_ms: int, nominal: int,
                   t_first_end_ms=None, t_last_end_ms=None, ratio: int = 1) -> dict:
    """반환: {'t_end_ms', 'mean'(#/s), 'n_used', 'n_total', 'n_ifc', 'n_invalid', 'n_unflagged'}. 범위 안 모든 bin 을 낸다
    (기본 범위: 첫 표본 ~ 마지막 표본의 bin). nominal 은 bin 당 명목 표본 수(L1a 표본 단위), ratio 는 모듈 설명."""
    t = np.asarray(t_ms, dtype=np.int64)
    v = np.asarray(value, dtype=np.float64)
    if len(t) and np.any(np.diff(t) <= 0):
        raise ValueError("t_ms 는 엄격히 증가해야 한다")
    ifc = ifc_mask(t, ifc_flag)
    valid = _valid(v)
    use = _use(valid, ifc)
    be = bin_end(t, bin_ms)
    lo = int(t_first_end_ms if t_first_end_ms is not None else (be[0] if len(be) else 0))
    hi = int(t_last_end_ms if t_last_end_ms is not None else (be[-1] if len(be) else lo))
    ends = np.arange(lo, hi + bin_ms, bin_ms, dtype=np.int64)
    k = (be - lo) // bin_ms
    inside = (k >= 0) & (k < len(ends))
    k, use_i, valid_i, ifc_i, v_i = k[inside], use[inside], valid[inside], ifc[inside], v[inside]
    nb = len(ends)
    s = np.bincount(k[use_i], weights=v_i[use_i], minlength=nb)       # 표본 순서대로 더함(Resampler 와 같음)
    n_used = np.bincount(k[use_i], minlength=nb)
    n_ifc = np.bincount(k[ifc_i == 1], minlength=nb)
    mean = np.full(nb, np.nan)
    ok = (n_used >= np.maximum(required_samples(nominal, n_ifc, ratio), 1))
    mean[ok] = s[ok] / n_used[ok]
    return {"t_end_ms": ends, "mean": mean, "n_used": n_used,
            "n_total": np.bincount(k, minlength=nb), "n_ifc": n_ifc,
            "n_invalid": np.bincount(k[~valid_i & (ifc_i != 1)], minlength=nb),
            "n_unflagged": np.bincount(k[use_i & (ifc_i == -1)], minlength=nb)}


@dataclass
class Resampler:
    """표본을 시간 순서대로 push 하면 확정된 Bin 을 돌려준다. 확정된 bin 은 바뀌지 않는다."""
    bin_ms: int
    nominal: int                                         # bin 당 명목 표본 수(L1a 표본 단위)
    ratio: int = 1                                       # 채널 누적 간격 ÷ L1a 표본 간격
    n_timeouts: int = 0                                  # 대기 상한을 넘겨 대기 표본을 정리한 횟수(감사 로그)
    _pending: list = field(default_factory=list)       # IFC 상태를 기다리는 (t, v, valid)
    _last_flag_t: int | None = None
    _last_flag: int = -1
    _bins: dict = field(default_factory=dict)           # t_end -> [sum, n_used, n_total, n_ifc, n_invalid, n_unflagged]
    _next_end: int | None = None
    _last_t: int | None = None

    def _timeout(self, now: int) -> None:
        """IFC_WAIT_MAX_MS 보다 오래 기다린 대기 표본만 '플래그 없음'으로 확정한다(최근 표본은 계속 기다림)."""
        old = [p for p in self._pending if now - p[0] > IFC_WAIT_MAX_MS]
        self._pending = [p for p in self._pending if now - p[0] <= IFC_WAIT_MAX_MS]
        for (tp, vp, okp) in old:
            self._add(tp, vp, okp, -1)
        self.n_timeouts += 1

    def _add(self, t: int, v: float, valid: bool, ifc: int) -> None:
        b = self._bins.setdefault(int(bin_end(t, self.bin_ms)), [0.0, 0, 0, 0, 0, 0])
        b[2] += 1
        if ifc == 1:
            b[3] += 1
        elif not valid:
            b[4] += 1
        if valid and (ifc == 0 or (ifc == -1 and INCLUDE_IFC_UNKNOWN)):
            b[0] += v
            b[1] += 1
            b[5] += ifc == -1

    def push(self, t_ms: int, value: float, ifc_flag: int) -> list[Bin]:
        t = int(t_ms)
        if self._last_t is not None and t <= self._last_t:
            raise ValueError("t_ms 는 엄격히 증가해야 한다")
        self._last_t = t
        if self._pending and t - self._pending[0][0] > IFC_WAIT_MAX_MS:
            self._timeout(t)
        if self._next_end is None:
            self._next_end = int(bin_end(t, self.bin_ms))
        valid = bool(_valid(value))
        if int(ifc_flag) >= 0:
            f = int(ifc_flag)
            for (tp, vp, okp) in self._pending:
                self._add(tp, vp, okp, f if tp >= t - IFC_BEFORE_MS else -1)
            self._pending = []
            self._last_flag_t, self._last_flag = t, f
            self._add(t, value, valid, f)
        elif self._last_flag_t is not None and t < self._last_flag_t + IFC_AFTER_MS:
            self._add(t, value, valid, self._last_flag)
        else:
            self._pending.append((t, float(value), valid))
        return self._emit(t)

    def _emit(self, now: int) -> list[Bin]:
        horizon = now if not self._pending else min(now, self._pending[0][0])
        out = []
        while self._next_end is not None and self._next_end <= horizon:
            out.append(self._make(self._next_end))
            self._next_end += self.bin_ms
        return out

    def flush(self) -> list[Bin]:
        """자료 끝: 대기 표본은 '덮는 플래그 없음'으로 확정."""
        for (tp, vp, okp) in self._pending:
            self._add(tp, vp, okp, -1)
        self._pending = []
        out = []
        last = max(self._bins) if self._bins else None
        while self._next_end is not None and last is not None and self._next_end <= last:
            out.append(self._make(self._next_end))
            self._next_end += self.bin_ms
        return out

    def _make(self, e: int) -> Bin:
        s, n, nt, ni, nv, nu = self._bins.pop(e, [0.0, 0, 0, 0, 0, 0])
        mean = s / n if n >= max(int(required_samples(self.nominal, ni, self.ratio)), 1) else float("nan")
        return Bin(e, mean, n, nt, ni, nv, nu)
