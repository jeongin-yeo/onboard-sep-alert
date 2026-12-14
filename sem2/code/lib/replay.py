"""Offline replay: feed data tick by tick into the detector core (onboard_detector) and collect states and the alert list.
replay.py -- 리플레이: 자료를 tick 순서대로 판정 코어(onboard_detector)에 넣고 상태와 경보 목록을 모은다.
판정 수식은 코어에만 있고 여기서는 부르기만 한다.

입력(같은 코어):
  samples  L1a parquet 원래 표본(2초)을 시간 순서대로 Detector.push_sample 에 넣는다(탑재체 입력 모사).
  bins     집계 캐시(resample 출력)를 Detector.step_tick 에 넣는다(스윕 속도용).
두 입력은 같은 경보 목록을 내야 한다.
alert episode = ALERT 진입 tick ~ ALERT_CLEARED tick. 시각은 tick 의 bin 종료 시각(UTC ms).
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import poes_io
from onboard_detector import rule
from onboard_detector.actionpoint import ALERT, ALERT_CLEARED, NOMINAL, PRE_ALERT
from onboard_detector.step import Detector, Tick


@dataclass
class Recorder:
    """tick 을 받아 상태 변화와 집계를 모은다. keep_ticks=True 면 tick 별 행도 남긴다."""
    bin_ms: int
    keep_ticks: bool = False
    state: str = NOMINAL
    log: list = field(default_factory=list)          # (t_end_ms, event, state)
    episodes: list = field(default_factory=list)     # [alert_ms, cleared_ms, alert_confirm_ms, cleared_confirm_ms]
    rows: list = field(default_factory=list)
    n_ticks: int = 0
    n_inferable: int = 0                             # 모든 채널이 관측된 tick
    n_judgeable: int = 0                             # 판정 가능한 tick(결합 WP 판정이 STALE 아님, 분류기 모드는 inferable)
    n_alert_ticks: int = 0                           # ALERT 상태인 tick
    n_pre_alert_ticks: int = 0                       # PRE_ALERT 상태인 tick(gated 게이트 열림, ALERT 전)
    ifc_timeouts: dict = field(default_factory=dict) # 채널별 IFC 플래그 대기 상한(25 s) 초과 횟수(원래 표본 입력, 감사 로그)
    period: tuple | None = None                      # (start_ms, end_ms]: 주어지면 tick 집계(유효 관측일·점유)는 이 안만 센다
    by_year: dict = field(default_factory=dict)      # 연도(UTC) -> [판정 가능한 tick, ALERT tick](연도별 보조표)
    _year: tuple = (None, -1)                        # (연도, 그 연도 끝 ms)

    def add(self, tick: Tick) -> None:
        ap = tick.ap
        if ap.state == ALERT and self.state != ALERT:                 # episode 는 기간과 무관하게 모두 기록
            self.episodes.append([tick.t_end_ms, None, tick.confirmed_ms, None])
        for ev in ap.events:
            if ev == ALERT_CLEARED:
                self.episodes[-1][1] = tick.t_end_ms
                self.episodes[-1][3] = tick.confirmed_ms
        self.state = ap.state
        if self.period is not None and not (self.period[0] < tick.t_end_ms <= self.period[1]):
            return
        judge = (tick.watch in (rule.TRUE, rule.FALSE)) if tick.watch is not None else tick.inferable
        if tick.t_end_ms > self._year[1]:
            y = pd.Timestamp(tick.t_end_ms - 1, unit="ms").year             # bin 종료 시각이 해 첫 00:00 이면 앞 해
            self._year = (y, pd.Timestamp(f"{y + 1}-01-01").value // 10**6)
        yc = self.by_year.setdefault(self._year[0], [0, 0])
        yc[0] += judge
        yc[1] += ap.state == ALERT
        self.n_ticks += 1
        self.n_inferable += tick.inferable
        self.n_judgeable += judge
        self.n_alert_ticks += ap.state == ALERT
        self.n_pre_alert_ticks += ap.state == PRE_ALERT
        for ev in ap.events:
            self.log.append((tick.t_end_ms, ev, ap.state))
        if self.keep_ticks:
            r = {"t_end_ms": tick.t_end_ms, "confirmed_ms": tick.confirmed_ms, "state": ap.state, "watch": tick.watch,
                 "inferable": tick.inferable,
                 "gap_reset": tick.gap_reset, "gap_reset_classifier": tick.gap_reset_classifier,
                 "n_rule": ap.n_rule, "n_release": ap.n_release}
            for ch, c in tick.channels.items():
                r.update({f"{ch}_value": c.value, f"{ch}_m": c.m, f"{ch}_s": c.s,
                          f"{ch}_threshold": c.threshold, f"{ch}_watch": c.watch})
            self.rows.append(r)

    def alerts(self) -> pd.DataFrame:
        """alert episode 목록. alert_ms·cleared_ms = bin 종료 시각(탐지 지연 기준), *_confirm_ms = bin 확정 시각
        (자료 시간, 원래 표본 입력일 때만). cleared_ms 가 NaN 이면 자료 끝까지 해제되지 않음."""
        def col(i, dtype):
            return np.array([np.nan if e[i] is None else e[i] for e in self.episodes], dtype=dtype)
        a = np.array([e[0] for e in self.episodes], dtype=np.int64)
        return pd.DataFrame({"alert_id": np.arange(1, len(a) + 1), "alert_ms": a, "cleared_ms": col(1, np.float64),
                             "alert_confirm_ms": col(2, np.float64), "cleared_confirm_ms": col(3, np.float64)})

    def summary(self) -> dict:
        day_ticks = 86_400_000 / self.bin_ms
        return {"n_ticks": self.n_ticks, "n_inferable": self.n_inferable, "n_judgeable": self.n_judgeable,
                "n_alert_ticks": self.n_alert_ticks,
                "obs_days": self.n_judgeable / day_ticks,      # 유효 관측일 = 판정 가능한 tick ÷ 하루 tick(15분이면 96)
                "alert_occupancy_h": self.n_alert_ticks * self.bin_ms / 3_600_000, "n_alerts": len(self.episodes)}


def new_detector(t, channels: dict | None = None) -> Detector:
    """t: tables.from_tables 결과. channels 를 주면 표의 채널 파라미터 대신 쓴다(스윕)."""
    chs = channels or t.channels
    zf = t.zero_frame_channel if t.zero_frame_channel in chs else None   # 기준 채널을 넣지 않은 실행은 캐시 입력만 맞음
    wps = [c for c in (t.watchpoints or chs) if c in chs] or None
    inputs = [c for c in (t.classifier_inputs or chs) if c in chs] or None
    return Detector(chs, t.ap, t.bin_ms, t.nominal, watchpoints=wps, classifier_inputs=inputs, zero_frame_channel=zf)


def run_bins(det: Detector, t_end_ms, means: dict, rec: Recorder) -> Recorder:
    """집계 캐시 bin 을 tick 순서대로. means: 채널 -> bin 평균 배열 [#/s]."""
    chs = list(det.channels)
    cols = [np.asarray(means[ch], dtype=np.float64).tolist() for ch in chs]
    for i, t in enumerate(np.asarray(t_end_ms, dtype=np.int64).tolist()):
        rec.add(det.step_tick(t, {ch: cols[j][i] for j, ch in enumerate(chs)}))
    return rec


def iter_l1a(sat: str, channels: list, start_ms: int, end_ms: int):
    """[start_ms, end_ms) 의 L1a parquet 표본을 달별로: (파일 이름, time ms, {채널: #/s 배열}, mep_IFC_on)."""
    vars_ = [poes_io.nc_var(ch) for ch in channels]
    months = poes_io._months(pd.Timestamp(start_ms, unit="ms").strftime("%Y%m%d"),
                             pd.Timestamp(end_ms - 1, unit="ms").strftime("%Y%m%d"))
    for ym in months:
        p = poes_io.l1a_parquet_path(sat, ym)
        if not p.exists():
            continue
        tb = pq.read_table(p, columns=["time", *vars_, "mep_IFC_on"])
        tt = tb.column("time").to_numpy().astype(np.int64)
        k = (tt >= start_ms) & (tt < end_ms)
        yield p.name, tt[k], {ch: tb.column(v).to_numpy()[k] for ch, v in zip(channels, vars_)}, \
            tb.column("mep_IFC_on").to_numpy()[k]


def run_samples(det: Detector, sat: str, start_ms: int, end_ms: int, rec: Recorder) -> tuple[Recorder, list]:
    """원래 표본을 시간 순서대로. 반환: (rec, 읽은 L1a parquet 파일 목록)."""
    chs = list(det.channels)
    files = []
    for name, tt, vals, ifc in iter_l1a(sat, chs, start_ms, end_ms):
        files.append(name)
        cols = [vals[ch].astype(np.float64).tolist() for ch in chs]
        fl = ifc.astype(np.int64).tolist()
        for i, t in enumerate(tt.tolist()):
            for tick in det.push_sample(t, {ch: cols[j][i] for j, ch in enumerate(chs)}, fl[i]):
                rec.add(tick)
    for tick in det.flush():
        rec.add(tick)
    rec.ifc_timeouts = {ch: det._rs[ch].n_timeouts for ch in chs}
    return rec, files
