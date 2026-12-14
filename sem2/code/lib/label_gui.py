"""Interactive matplotlib GUI for hand-labelling SEP events (onset / peaks / end) on one satellite and channel; writes a CSV per channel.

code/lib/label_gui.py -- 손라벨(hand_labels) GUI. 입구는 code/0_data/05_label_gui.py(인자를 그대로 넘긴다).

위성 1기·채널 1개씩 onset / peaks(여러 개) / end 와 비고(precursor), unsure 를 기록한다.
화면: 집계 평균(onboard_detector.resample, 집계 캐시) 계단선, 보이는 폭이 RAW_SHOW_DAYS 이하면 원래 2초 표본(IFC 표본은
주황). 세로축 count rate [s⁻¹], log / linear 선택. 겹쳐 보기 체크박스: NOAA catalogue(기본 켬), rule·model(기본 끔,
코어·분류기 연결 전에는 표시할 것이 없음).
라벨 시각은 클릭한 곳에서 가장 가까운 원래 표본 시각(UTC ISO, ms)으로 저장한다. bin 시각은 저장하지 않는다.
라벨 파일: data/labels/hand_labels_<sat>_<channel>.csv, 이벤트 1개 = 1행. 조작마다 자동 저장.

조작:
  클릭                 가장 가까운 원래 표본 시각을 대기 시각으로(기존 표시선 근처면 그 표시를 선택)
  o / p / e            onset(새 이벤트) / peak 추가 / end
  u                    활성 이벤트 unsure 토글
  y                    세로축 고정(기본: 불러온 전체 기간 범위) ↔ 보이는 구간에 맞춤
  Shift+Left/Right     선택한 표시를 MOVE_MINUTES 옮긴 뒤 가장 가까운 표본으로
  Delete / Backspace   선택한 표시 삭제
  Left/Right           --pan-days 만큼 이동(보이는 폭이 그보다 좁으면 보이는 폭만큼). 인자가 없으면 보이는 폭만큼
  s                    저장
  확대·축소는 도구 막대. matplotlib 기본 키 중 위 키와 겹치는 것과 l, k, L 은 끈다.

다른 검출기: --sat sampex | proba1 | reach | crater | gps (proba1·reach·crater·gps 는 --start·--end 필요). 라벨 파일은
  other_detectors/data/labels/<폴더>/ 에 쓴다.

사용법(sem2/ 에서): python code/0_data/05_label_gui.py --sat metop03 --channel omni_p6
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.widgets import Button, CheckButtons, RadioButtons, TextBox

import poes_io
from onboard_detector import resample as rs

HERE = (_EW / "sem2")
LABEL_DIR = (_EW / "sem2/data/labels")
FIG_DIR = HERE / "results" / "figures"
CATALOGUE_CSV = (_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")

# 화면 표시·조작용 값(라벨 값과 무관)
WINDOW_DAYS = 4.0          # 처음 보이는 폭
MOVE_MINUTES = 15.0        # Shift+화살표 이동 폭(이동 뒤 가장 가까운 표본으로 맞춤)
SELECT_TOL_FRAC = 0.01     # 보이는 폭의 1% 안 클릭이면 기존 표시 선택
RAW_SHOW_DAYS = 4.0        # 이 폭 이하일 때 원래 표본을 그림
FIG_DPI = 150              # 그림 저장 해상도

CSV_COLS = ["sat", "channel", "event_id", "onset", "peaks", "end", "note", "unsure", "labeled_at_utc", "gui_git"]
MARK_COLORS = {"onset": "green", "peak": "red", "end": "blue"}
OVERLAYS = ["NOAA catalogue", "rule", "model"]
OVERLAY_DEFAULT = [True, False, False]               # catalogue 만 기본 켬

_KEYS_USED = {"o", "p", "e", "u", "s", "left", "right", "shift+left", "shift+right", "delete", "backspace"}
_KEYS_DISABLED = {"l", "k", "L"}      # 축 척도는 라디오 버튼으로만 바꾼다
Y_SCALES = ("log", "linear")          # 세로축 종류


def iso_ms(t: pd.Timestamp) -> str:
    """UTC ISO 형식(ms): 2019-01-01T00:00:01.207Z"""
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso(s) -> pd.Timestamp | None:
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip() == "":
        return None
    return pd.Timestamp(s).tz_convert("UTC") if pd.Timestamp(s).tzinfo else pd.Timestamp(s, tz="UTC")


def code_dirty(porcelain: str) -> bool:
    """git status --porcelain 출력에서 labels/ 밖의 변경이 있는지. 라벨 파일 자체의 변경은 GUI 코드 상태가 아니므로 뺀다."""
    lab = LABEL_DIR.relative_to(poes_io.REPO).as_posix() + "/"
    for line in porcelain.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if path and not path.startswith(lab):
            return True
    return False


def gui_git() -> str:
    """라벨 파일의 gui_git: HEAD 7자리, labels/ 밖에 커밋하지 않은 변경이 있으면 +dirty."""
    g = poes_io.git_info()
    if "commit" not in g:
        return "unknown"
    try:
        st = subprocess.run(["git", "-C", str(poes_io.REPO), "status", "--porcelain"], check=True, capture_output=True,
                            text=True).stdout
    except Exception:
        return g["commit"][:7] + "+unknown"
    return g["commit"][:7] + ("+dirty" if code_dirty(st) else "")


def release_default_keys():
    """matplotlib 기본 단축키 중 이 GUI 키와 겹치는 것을 끈다."""
    for name, val in list(matplotlib.rcParams.items()):
        if name.startswith("keymap.") and isinstance(val, list):
            matplotlib.rcParams[name] = [k for k in val if k not in _KEYS_USED | _KEYS_DISABLED]


class LabelGUI:
    """상태 + 화면. 라벨 조작 메서드는 matplotlib 이벤트 없이도 호출할 수 있다(code/tests/test_label_gui.py)."""

    def __init__(self, sat, channel, raw_t_ms, raw_v, raw_ifc, agg: pd.DataFrame, catalogue: pd.DataFrame,
                 out_path: Path, window_days: float = WINDOW_DAYS, pan_days: float | None = None):
        self.sat, self.channel = sat, channel
        self.raw_t = np.asarray(raw_t_ms, dtype=np.int64)        # ms, UTC
        self.raw_v = np.asarray(raw_v)                           # #/s
        self.raw_ifc = np.asarray(raw_ifc)                       # rs.ifc_mask 결과 (1 = 교정 중)
        self.agg = agg
        self.bin_minutes = (agg.index[1] - agg.index[0]).total_seconds() / 60 if len(agg) > 1 else float("nan")
        self.catalogue = catalogue
        self.out_path = Path(out_path)
        self.window_days = window_days
        self.pan_days = pan_days                                 # 좌우 이동 폭 [day], None = 보이는 폭
        self.git = gui_git()

        self.events: dict[int, dict] = {}                        # eid -> {onset, peaks[], end, note, unsure, labeled_at}
        self.active = None
        self.selected = None                                     # (eid, kind, peak_index)
        self.pending = None
        self.overlay_on = dict(zip(OVERLAYS, OVERLAY_DEFAULT))
        self._mark_artists, self._cat_artists = [], []
        self._load()

        last = [ev["onset"] for ev in self.events.values() if ev["onset"] is not None]
        start = (max(last) - pd.Timedelta(days=window_days / 2)) if last else self._t(self.raw_t[0])
        self.t0, self.t1 = start, start + pd.Timedelta(days=window_days)

    # ── 시각 도우미 ─────────────────────────────────────────────
    @staticmethod
    def _t(ms) -> pd.Timestamp:
        return pd.Timestamp(int(ms), unit="ms", tz="UTC")

    def nearest_sample(self, t: pd.Timestamp) -> pd.Timestamp:
        """t 에 가장 가까운 원래 표본 시각."""
        ms = pd.Timestamp(t).value // 10**6
        i = int(np.searchsorted(self.raw_t, ms))
        cand = [j for j in (i - 1, i) if 0 <= j < len(self.raw_t)]
        j = min(cand, key=lambda j: abs(int(self.raw_t[j]) - ms))
        return self._t(self.raw_t[j])

    # ── 저장·불러오기 ───────────────────────────────────────────
    def _load(self):
        if not self.out_path.exists():
            return
        df = pd.read_csv(self.out_path, dtype=str, keep_default_na=False)
        for _, r in df.iterrows():
            eid = int(r["event_id"])
            self.events[eid] = {"onset": parse_iso(r["onset"]),
                                "peaks": [parse_iso(x) for x in r["peaks"].split(";") if x],
                                "end": parse_iso(r["end"]), "note": r["note"],
                                "unsure": r["unsure"].strip().lower() == "true",
                                "labeled_at": r["labeled_at_utc"], "git": r["gui_git"]}
        print(f"[label] 기존 이벤트 {len(self.events)}개 로드 <- {self.out_path}")

    def save(self):
        rows = []
        for eid in sorted(self.events):
            ev = self.events[eid]
            rows.append({"sat": self.sat, "channel": self.channel, "event_id": eid,
                         "onset": iso_ms(ev["onset"]) if ev["onset"] is not None else "",
                         "peaks": ";".join(iso_ms(p) for p in sorted(ev["peaks"])),
                         "end": iso_ms(ev["end"]) if ev["end"] is not None else "",
                         "note": ev["note"], "unsure": ev["unsure"],
                         "labeled_at_utc": ev["labeled_at"], "gui_git": ev.get("git", self.git)})
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=CSV_COLS).to_csv(self.out_path, index=False, encoding="utf-8", lineterminator="\n")

    def _touch(self, eid):
        ev = self.events[eid]
        ev["labeled_at"] = iso_ms(pd.Timestamp(datetime.now(timezone.utc)))
        ev["git"] = self.git

    # ── 라벨 조작 ───────────────────────────────────────────────
    def set_pending(self, t):
        self.pending = self.nearest_sample(t)
        self.selected = None

    def add(self, kind: str):
        if self.pending is None:
            print("[label] 먼저 그래프를 클릭해 시각을 지정하세요.")
            return
        if kind == "onset":
            eid = max(self.events, default=0) + 1
            self.events[eid] = {"onset": self.pending, "peaks": [], "end": None, "note": "", "unsure": False}
            self.active = eid
        else:
            if self.active is None:
                print("[label] 활성 이벤트가 없습니다 -- 'o' 로 새 이벤트를 만들거나 기존 표시선을 클릭하세요.")
                return
            eid = self.active
            if kind == "peak":
                self.events[eid]["peaks"].append(self.pending)
            else:
                self.events[eid]["end"] = self.pending
        self._touch(eid)
        self.pending = None
        self._changed()

    def marks(self):
        """(eid, kind, peak_index, time) 목록."""
        out = []
        for eid, ev in self.events.items():
            if ev["onset"] is not None:
                out.append((eid, "onset", None, ev["onset"]))
            for i, p in enumerate(ev["peaks"]):
                out.append((eid, "peak", i, p))
            if ev["end"] is not None:
                out.append((eid, "end", None, ev["end"]))
        return out

    def select_near(self, t) -> bool:
        tol = (self.t1 - self.t0) * SELECT_TOL_FRAC
        best = None
        for eid, kind, i, tm in self.marks():
            d = abs(tm - pd.Timestamp(t))
            if d <= tol and (best is None or d < best[0]):
                best = (d, (eid, kind, i))
        if best is None:
            return False
        self.selected = best[1]
        self.active = best[1][0]
        self.pending = None
        return True

    def _get_mark(self):
        eid, kind, i = self.selected
        ev = self.events[eid]
        return ev["peaks"][i] if kind == "peak" else ev[kind]

    def _set_mark(self, t):
        eid, kind, i = self.selected
        if kind == "peak":
            self.events[eid]["peaks"][i] = t
        else:
            self.events[eid][kind] = t

    def move_selected(self, minutes: float):
        if self.selected is None:
            print("[label] 옮길 선택 표시가 없습니다.")
            return
        self._set_mark(self.nearest_sample(self._get_mark() + pd.Timedelta(minutes=minutes)))
        self._touch(self.selected[0])
        self._changed()

    def delete_selected(self):
        if self.selected is None:
            print("[label] 지울 선택 표시가 없습니다.")
            return
        eid, kind, i = self.selected
        ev = self.events[eid]
        if kind == "peak":
            del ev["peaks"][i]
        else:
            ev[kind] = None
        if ev["onset"] is None and not ev["peaks"] and ev["end"] is None:
            del self.events[eid]
            self.active = None if self.active == eid else self.active
        else:
            self._touch(eid)
        self.selected = None
        self._changed()

    def toggle_unsure(self):
        if self.active is None:
            print("[label] 활성 이벤트가 없습니다.")
            return
        self.events[self.active]["unsure"] = not self.events[self.active]["unsure"]
        self._touch(self.active)
        self._changed()

    def set_note(self, text: str):
        if self.active is None:
            print("[label] 비고를 붙일 활성 이벤트가 없습니다.")
            return
        self.events[self.active]["note"] = text.strip()
        self._touch(self.active)
        self._changed()

    def toggle_precursor(self):
        if self.active is None:
            print("[label] 활성 이벤트가 없습니다.")
            return
        words = [w for w in self.events[self.active]["note"].split() if w != "precursor"]
        if "precursor" not in self.events[self.active]["note"].split():
            words = ["precursor", *words]
        self.set_note(" ".join(words))

    def pan(self, direction: int):
        """왼쪽(−1)·오른쪽(+1)으로 옮기고 바로 다시 그린다(누르고 있어도 키 반복마다 갱신). 폭 = pan_days, 단 보이는 폭보다
        넓으면 보이는 폭(확대 중 건너뛰기 방지). pan_days 가 없으면 보이는 폭."""
        width = self.t1 - self.t0
        if self.pan_days is not None:
            width = min(width, pd.Timedelta(days=self.pan_days))
        self.t0 += direction * width
        self.t1 += direction * width
        if hasattr(self, "ax"):
            self.ax.set_xlim(self.t0, self.t1)
            self.fig.canvas.draw_idle()

    def _pan_label(self) -> str:
        return "one view width" if self.pan_days is None else f"{self.pan_days:g} d (max view width)"

    def figure_path(self) -> Path:
        return FIG_DIR / f"{self.sat}_{self.channel}_{self.t0:%Y%m%dT%H%M}_{self.t1:%Y%m%dT%H%M}.png"

    def _changed(self):
        self.save()
        if hasattr(self, "fig"):
            self._draw_marks()

    # ── 화면 ────────────────────────────────────────────────────
    def build(self):
        release_default_keys()
        # 배치·색·선 굵기·글자 크기는 화면 표시용(라벨 값과 무관)
        self.fig = plt.figure(figsize=(14, 6))
        self.ax = self.fig.add_axes([0.06, 0.12, 0.74, 0.8])
        agg = self.agg["mean"]
        # steps-pre: t_end 의 값을 (앞 t_end, t_end] 에 그림 = bin [t_end - bin, t_end)
        self.ax.plot(agg.index, agg.values, color="black", lw=0.8, zorder=3, drawstyle="steps-pre",
                     label=f"{self.bin_minutes:g}-min mean (onboard_detector.resample), bin end = t_end")
        self.raw_line, = self.ax.plot([], [], ".", ms=1.5, color="0.55", zorder=2, label="2-s samples")
        self.ifc_line, = self.ax.plot([], [], ".", ms=2.5, color="orange", zorder=2,
                                      label="IFC samples (excluded from mean)")
        self.pending_line = self.ax.axvline(self.t0, color="magenta", lw=1, ls=":", visible=False, zorder=6)
        self.ax.set_yscale("log")
        self.ax.set_ylabel(f"{self.channel} count rate [s⁻¹]")
        self.ax.grid(True, alpha=0.3, which="both")
        self.ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
        self.ax.legend(loc="upper left", fontsize=7)
        self.ax.set_xlim(self.t0, self.t1)
        self.ax.callbacks.connect("xlim_changed", lambda ax: self._on_xlim())

        self.checks = CheckButtons(self.fig.add_axes([0.82, 0.70, 0.16, 0.18]), OVERLAYS, OVERLAY_DEFAULT)
        self.checks.on_clicked(self._on_check)
        self.fig.text(0.82, 0.66, "note (Enter to set)", fontsize=8)
        self.note_box = TextBox(self.fig.add_axes([0.82, 0.60, 0.16, 0.05]), "")
        self._syncing_note = False
        self.note_box.on_submit(self._on_note_submit)
        self.prec_btn = Button(self.fig.add_axes([0.82, 0.52, 0.16, 0.05]), "precursor on/off")
        self.prec_btn.on_clicked(lambda _: self.toggle_precursor())
        self.png_btn = Button(self.fig.add_axes([0.82, 0.44, 0.16, 0.05]), "save figure (PNG)")
        self.png_btn.on_clicked(lambda _: self.save_figure())
        self.fig.text(0.82, 0.39, "y axis", fontsize=8)
        self.yscale_radio = RadioButtons(self.fig.add_axes([0.82, 0.29, 0.16, 0.09]), Y_SCALES, active=0)
        self.yscale_radio.on_clicked(self.set_yscale)
        self.fig.text(0.82, 0.12, "click=time  o/p/e=onset/peak/end\nu=unsure  s=save\n"
                      f"left/right=pan {self._pan_label()}\nshift+left/right=move 15 min\ndelete=remove selected",
                      fontsize=8, color="0.3", va="bottom")
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._draw_catalogue()
        self._on_xlim()
        self._draw_marks()

    def _on_xlim(self):
        x0, x1 = self.ax.get_xlim()
        self.t0 = pd.Timestamp(mdates.num2date(x0)).tz_convert("UTC")
        self.t1 = pd.Timestamp(mdates.num2date(x1)).tz_convert("UTC")
        if (self.t1 - self.t0) <= pd.Timedelta(days=RAW_SHOW_DAYS):
            a = np.searchsorted(self.raw_t, self.t0.value // 10**6)
            b = np.searchsorted(self.raw_t, self.t1.value // 10**6)
            t = pd.to_datetime(self.raw_t[a:b], unit="ms", utc=True)
            v = self.raw_v[a:b].astype(float)
            ifc = self.raw_ifc[a:b] == 1
            self.raw_line.set_data(t[~ifc], v[~ifc])
            self.ifc_line.set_data(t[ifc], v[ifc])
        else:
            self.raw_line.set_data([], [])
            self.ifc_line.set_data([], [])
        self._fit_y()                                            # 세로축을 보이는 시각 범위에 맞춤
        self._update_title()

    def _draw_catalogue(self):
        for a in self._cat_artists:
            a.remove()
        self._cat_artists = []
        if self.overlay_on["NOAA catalogue"] and self.catalogue is not None:
            for _, r in self.catalogue.iterrows():
                self._cat_artists.append(self.ax.axvline(r["begin_time"], color="purple", ls="--", lw=1, zorder=4))
                self._cat_artists.append(self.ax.annotate(
                    f"C{r['catalogue_id']}", (r["begin_time"], 0.02), xycoords=("data", "axes fraction"),
                    color="purple", fontsize=7, ha="left"))
                if pd.notna(r["max_time"]):
                    self._cat_artists.append(self.ax.axvline(r["max_time"], color="purple", ls=":", lw=0.8, zorder=4))
        self.fig.canvas.draw_idle()

    def _draw_marks(self):
        for a in self._mark_artists:
            a.remove()
        self._mark_artists = []
        for eid, kind, i, t in self.marks():
            sel = self.selected == (eid, kind, i)
            ev = self.events[eid]
            ln = self.ax.axvline(t, color=MARK_COLORS[kind], lw=2.6 if sel else 1.2, zorder=5,
                                 ls="-" if not ev["unsure"] else "-.")
            self._mark_artists.append(ln)
            if kind == "onset":
                tag = f"{eid}{'?' if ev['unsure'] else ''}{' P' if 'precursor' in ev['note'].split() else ''}"
                self._mark_artists.append(self.ax.annotate(tag, (t, 1.0), xycoords=("data", "axes fraction"),
                                                           fontsize=8, color="green", ha="center", va="bottom"))
        self.pending_line.set_visible(self.pending is not None)
        if self.pending is not None:
            self.pending_line.set_xdata([self.pending, self.pending])
        if self.active is not None and self.active in self.events:
            self._syncing_note = True                            # set_val 은 submit 콜백도 부른다
            self.note_box.set_val(self.events[self.active]["note"])
            self._syncing_note = False
        self._update_title()
        self.fig.canvas.draw_idle()

    def _update_title(self):
        incomplete = sum(1 for ev in self.events.values() if ev["onset"] is None or not ev["peaks"] or ev["end"] is None)
        warn = f"  [incomplete={incomplete}]" if incomplete else ""
        act = f"  active={self.active}" if self.active is not None else ""
        self.ax.set_title(f"{self.sat}/{self.channel}  {self.t0:%Y-%m-%d %H:%M} ~ {self.t1:%Y-%m-%d %H:%M} UTC"
                          f"  events={len(self.events)}{warn}{act}", fontsize=10)

    def save_figure(self):
        p = self.figure_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(p, dpi=FIG_DPI)
        print(f"[label] 그림 저장 -> {p}")

    def _on_note_submit(self, text):
        if not self._syncing_note:
            self.set_note(text)

    def set_yscale(self, scale: str):
        """세로축 log / linear. linear 에서는 log 축에 나타나지 않던 0 인 표본도 보인다."""
        if scale not in Y_SCALES:
            raise ValueError(scale)
        self.ax.set_yscale(scale)
        self._fit_y()
        self.fig.canvas.draw_idle()

    def _fixed_ylim(self):
        """불러온 전체 기간의 값으로 정한 고정 세로축(옮길 때마다 축이 바뀌면 라벨링이 어렵다). 축 종류마다 한 번 계산."""
        scale = self.ax.get_yscale()
        if scale not in self._ylim_cache:
            v = np.concatenate([np.asarray(self.agg["mean"], dtype=float), np.asarray(self.raw_v, dtype=float).ravel()])
            v = v[np.isfinite(v)]
            if scale == "log":
                v = v[v > 0]
            if not len(v):
                return None
            lo, hi = float(np.percentile(v, 0.1)), max(float(np.nanmax(self.agg["mean"])), float(np.percentile(v, 99.99)))
            self._ylim_cache[scale] = (lo / 1.5, hi * 1.5) if scale == "log" else (min(0.0, lo), hi * 1.05)
        return self._ylim_cache[scale]

    def toggle_y_fixed(self):
        self.y_fixed = not self.y_fixed
        print(f"[label] 세로축 {'고정(전체 기간)' if self.y_fixed else '보이는 구간에 맞춤'}")
        self._fit_y()
        self.fig.canvas.draw_idle()

    def _fit_y(self):
        """세로축: 기본은 불러온 전체 기간으로 고정(y 키로 바꿈), 아니면 지금 보이는 시각 범위의 값(15분 평균과 그려진 원래 표본)에 맞춘다."""
        if getattr(self, "y_fixed", True):
            if not hasattr(self, "_ylim_cache"):
                self._ylim_cache = {}
            lim = self._fixed_ylim()
            if lim is not None:
                self.ax.set_ylim(*lim)
                return
        agg = self.agg["mean"]
        vals = [agg[(agg.index > self.t0) & (agg.index <= self.t1)].to_numpy(dtype=float)]
        for ln in (self.raw_line, self.ifc_line):
            vals.append(np.asarray(ln.get_ydata(), dtype=float))
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        if self.ax.get_yscale() == "log":
            v = v[v > 0]
        if not len(v):
            return
        lo, hi = float(v.min()), float(v.max())
        if self.ax.get_yscale() == "log":
            self.ax.set_ylim(lo / 1.5, hi * 1.5)
        else:
            pad = 0.05 * (hi - lo if hi > lo else 1.0)
            self.ax.set_ylim(lo - pad, hi + pad)

    def _on_check(self, name):
        self.overlay_on[name] = not self.overlay_on[name]
        if name == "NOAA catalogue":
            self._draw_catalogue()
        elif self.overlay_on[name]:
            print(f"[label] '{name}' 표시는 아직 없습니다 "
                  f"({'판정 코어 4장' if name == 'rule' else '분류기 7장'} 이후 연결).")

    def _on_click(self, event):
        tb = getattr(self.fig.canvas, "toolbar", None)
        if event.inaxes != self.ax or event.xdata is None or (tb is not None and tb.mode):
            return                                               # 확대·이동 도구 사용 중 클릭은 무시
        t = pd.Timestamp(mdates.num2date(event.xdata)).tz_convert("UTC")
        if not self.select_near(t):
            self.set_pending(t)
        self._draw_marks()

    def _on_key(self, event):
        if self.note_box.capturekeystrokes:                      # 비고 입력 중에는 단축키를 쓰지 않음
            return
        k = event.key
        if k in ("o", "p", "e"):
            self.add({"o": "onset", "p": "peak", "e": "end"}[k])
        elif k == "u":
            self.toggle_unsure()
        elif k == "y":
            self.toggle_y_fixed()
        elif k == "s":
            self.save()
            print("[label] 저장 완료")
        elif k in ("left", "right"):
            self.pan(-1 if k == "left" else 1)
        elif k in ("shift+left", "shift+right"):
            self.move_selected(-MOVE_MINUTES if k == "shift+left" else MOVE_MINUTES)
        elif k in ("delete", "backspace"):
            self.delete_selected()


def load_catalogue(path: Path = CATALOGUE_CSV) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[label] catalogue 없음: {path} (code/0_data/04_build_catalogue.py · code/lib/sampex_apply.py 로 만듦)")
        return None
    return pd.read_csv(path, parse_dates=["begin_time", "max_time"])


# 다른 검출기: 원표본은 각 tick 생성기와 같은 유효 기준의 함수로 읽고, 15분 tick 은 다른 검출기 평가와 같은 parquet.
# 화면·조작·저장은 Metop-C 손라벨과 같은 LabelGUI 그대로. 라벨 파일: other_detectors/data/labels/<폴더>/hand_labels_<sat>_<channel>.csv
MULTI_SATS = {  # sat: (라벨 폴더, 15분 tick parquet, 원표본 설명)
    "reach": ("reach", "data/reach/reach_15min.parquet", "REACH L1c 5초 선량률(build_reach_15min.raw, --channel v136_W 등)"),
    "crater": ("lro_crater", "data/lro_crater/crater_15min.parquet", "LRO CRaTER L2 SEC 1초 계수(build_crater_15min.raw_day, --channel GOOD 등)"),
    "gps": ("gps", "data/gps/ns56_15min.parquet", "GPS ns56 CXD 양성자 계수율 약 240초(build_gps_15min.one, --channel P1–P5)"),
}


def _multi_files(sat, multi, start, end):
    days = pd.date_range(start, end, freq="D")
    if sat == "reach":
        fs = [f for d in days for f in sorted((multi / "data" / "reach" / "prelim" / f"{d:%Y}").glob(f"reach_all_l1c_prelim_{d:%Y%m%d}t*.cdf"))]
    elif sat == "crater":
        fs = [multi / "data" / "lro_crater" / "data-der-sec" / f"{d:%Y}" / f"CRAT_L2_SEC_{d:%Y}{d.dayofyear:03d}_V01.TAB" for d in days]
    else:                                                            # 주 단위 파일(시작 날짜 이름): 앞 주 파일도 읽고 기간으로 자른다
        lo = pd.Timestamp(start) - pd.Timedelta(days=8)
        fs = [f for f in sorted((multi / "data" / "gps" / "ns56").glob("ns56_*_v1.10.ascii"))
              if lo <= pd.Timestamp(datetime.strptime(f.name.split("_")[1], "%y%m%d")) <= pd.Timestamp(end)]
    return [f for f in fs if f.exists()]


def _multi_raw(args):
    sat, path, channel = args
    multi = HERE.parent / "other_detectors"
    if sat == "reach":
        sys.path.insert(0, str((_EW / "other_detectors/code/lib")))
        import build_reach_15min as m
        return m.raw(path, channel)
    if sat == "crater":
        sys.path.insert(0, str((_EW / "other_detectors/code/lib")))
        import build_crater_15min as m
        return m.raw_day(path, channel)
    sys.path.insert(0, str((_EW / "other_detectors/code/lib")))
    import build_gps_15min as m
    _, d, err = m.one(path)
    if d is None:
        return np.empty(0, np.int64), np.empty(0)
    v = d[channel].to_numpy(float)
    ok = np.isfinite(v)
    return d.t_ms.to_numpy(np.int64)[ok], v[ok]


def load_multi(sat, channel, start, end, workers=6):
    """→ (원표본 t [ms], 값, 15분 tick 표, NOAA 목록 표, 라벨 파일)."""
    from multiprocessing import Pool
    multi = HERE.parent / "other_detectors"
    folder, tick_parquet, what = MULTI_SATS[sat]
    files = _multi_files(sat, multi, start, end)
    print(f"[label] {what} {start} ~ {end}: 파일 {len(files)}개 읽는 중", flush=True)
    if not files:
        raise SystemExit("그 기간의 원자료 파일이 없습니다")
    with Pool(workers) as p:
        parts = p.map(_multi_raw, [(sat, f, channel) for f in files])
    t = np.concatenate([a for a, _ in parts])
    v = np.concatenate([b for _, b in parts])
    lo, hi = pd.Timestamp(start).value // 10**6, (pd.Timestamp(end) + pd.Timedelta(days=1)).value // 10**6
    o = np.argsort(t, kind="stable")
    t, v = t[o], v[o]
    keep = np.r_[True, np.diff(t) > 0] & (t > lo) & (t <= hi)
    t, v = t[keep], v[keep]
    q = pd.read_parquet(multi / tick_parquet, columns=["t_end_ms", channel])
    q = q[(q.t_end_ms > lo) & (q.t_end_ms <= hi)]
    agg = pd.DataFrame({"mean": q[channel].to_numpy(float)},
                       index=pd.DatetimeIndex(pd.to_datetime(q.t_end_ms, unit="ms", utc=True), name="t_end"))
    sys.path.insert(0, str((_EW / "other_detectors/code/lib")))
    import apply_tune as at
    cat_csv = Path(tempfile.gettempdir()) / f"noaa_{sat}_{os.getpid()}.csv"
    at.catalogue(lo, hi, cat_csv)
    name = "gps_ns56" if sat == "gps" else sat
    out = multi / "data" / "labels" / folder / f"hand_labels_{name}_{channel}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[label] 원표본 {len(t):,}개, tick {len(q):,}개 → {out}", flush=True)
    return name, t, v, agg, load_catalogue(cat_csv), out


def main():
    # 한국어 Windows 콘솔(cp949)에 없는 글자(설명의 '–' 등)를 찍다 멈추지 않게, 못 찍는 글자만 '?' 로 바꾼다
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="손라벨 GUI (onset / peaks / end)")
    ap.add_argument("--sat", required=True, choices=list(poes_io.SAT_CODE_MAP) + ["sampex", "proba1"] + list(MULTI_SATS),
                    help="sampex 는 PET 6초 계수(--channel PLO·PHI·RNG·PEN 등, other_detectors/data/sampex/pet_parquet). "
                         "proba1 은 SREM 30초 계수율(--channel S14 등, other_detectors/data/srem/PROBA1), --start·--end 필요. "
                         "reach·crater·gps 는 MULTI_SATS(--start·--end 필요)")
    ap.add_argument("--start", default=None, help="proba1·reach·crater·gps: 읽을 첫 날 YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="proba1·reach·crater·gps: 읽을 마지막 날 YYYY-MM-DD(포함)")
    ap.add_argument("--channel", required=True, help="예: omni_p6")
    ap.add_argument("--window-days", type=float, default=WINDOW_DAYS)
    ap.add_argument("--pan-days", type=float, default=None,
                    help="좌우 화살표 한 번의 이동 폭 [day]. 보이는 폭이 이보다 좁으면 보이는 폭만큼. 안 주면 보이는 폭만큼")
    ap.add_argument("--out-dir", default=str(LABEL_DIR))
    ap.add_argument("--backend", default="TkAgg")
    args = ap.parse_args()
    plt.switch_backend(args.backend)

    if args.sat == "sampex":
        # SAMPEX PET: sampex_apply.py 와 같은 결측 규칙(-9999·Live 0·2^20 이상), 6초 표본 → 15분 tick(표본 3/4).
        # 결측 표본은 그리지도 클릭 대상으로도 쓰지 않는다. 카탈로그는 같은 기간의 NOAA 목록(1992–2004).
        sys.path.insert(0, str((_EW / "other_detectors/code/lib")))      # SAMPEX 코드·자료는 other_detectors 에 있다
        import sampex_paths as sxp
        import sampex_apply as sa
        print(f"[label] SAMPEX PET 읽는 중: {args.channel}", flush=True)
        t, vals, _ = sa.load_pet([args.channel])
        v = vals[args.channel]
        te, mean = sa.ticks(t, v)
        ok = np.isfinite(v)
        t, v = t[ok], v[ok]
        agg = pd.DataFrame({"mean": mean}, index=pd.DatetimeIndex(pd.to_datetime(te, unit="ms", utc=True), name="t_end"))
        cat = load_catalogue(sxp.CAT / "noaa_sep_catalogue_1992_2004.csv")
        out_dir = (_EW / "other_detectors/data/labels/sampex") if args.out_dir == str(LABEL_DIR) else Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"hand_labels_sampex_{args.channel}.csv"
        gui = LabelGUI("sampex", args.channel, t, v, np.zeros(len(t), bool), agg, cat, out, args.window_days, args.pan_days)
        gui.build()
        plt.show()
        return

    if args.sat == "proba1":
        # PROBA-1 SREM: build_srem_15min.py 와 같은 원본(하루 하나 CDF, 약 30초)과 같은 유효 기준(유한, 0 이상, VALIDMAX 절반 미만).
        # 15분 tick 은 다른 궤도 적용과 같은 data/srem/proba1_15min.parquet. 카탈로그는 같은 기간의 NOAA 목록(other_detectors apply_tune).
        # 라벨 파일: other_detectors/data/labels/srem/hand_labels_proba1_<channel>.csv
        if not (args.start and args.end):
            ap.error("--sat proba1 은 --start YYYY-MM-DD --end YYYY-MM-DD 가 필요합니다(30초 표본을 그 기간만 읽음)")
        multi = HERE.parent / "other_detectors"
        sys.path.insert(0, str((_EW / "other_detectors/code/lib")))
        sys.path.insert(0, str((_EW / "other_detectors/code/lib")))
        import build_srem_15min as bs
        import apply_tune as at
        days = pd.date_range(args.start, args.end, freq="D")
        files = [multi / "data" / "srem" / "PROBA1" / f"{d:%Y}" / f"SREMPROBA1_PACC_{d:%Y%m%d}.cdf.gz" for d in days]
        files = [f for f in files if f.exists()]
        print(f"[label] PROBA-1 SREM {args.start} ~ {args.end}: 하루 파일 {len(files)}개 읽는 중", flush=True)
        parts = [d for _, d, err in map(bs.one, files) if d is not None]
        if not parts:
            raise SystemExit("그 기간의 PROBA-1 파일이 없습니다")
        d = pd.concat(parts, ignore_index=True).drop_duplicates("t_ms").sort_values("t_ms")
        v = d[args.channel].to_numpy(dtype=float)
        ok = np.isfinite(v) & (v >= 0) & (v < bs.BAD)
        t, v = d.t_ms.to_numpy(np.int64)[ok], v[ok]
        q = pd.read_parquet(multi / "data" / "srem" / "proba1_15min.parquet", columns=["t_end_ms", args.channel])
        lo, hi = pd.Timestamp(args.start).value // 10**6, (pd.Timestamp(args.end) + pd.Timedelta(days=1)).value // 10**6
        q = q[(q.t_end_ms > lo) & (q.t_end_ms <= hi)]
        agg = pd.DataFrame({"mean": q[args.channel].to_numpy(float)},
                           index=pd.DatetimeIndex(pd.to_datetime(q.t_end_ms, unit="ms", utc=True), name="t_end"))
        cat_csv = Path(tempfile.gettempdir()) / f"noaa_proba1_{os.getpid()}.csv"
        at.catalogue(lo, hi, cat_csv)
        out_dir = (_EW / "other_detectors/data/labels/srem") if args.out_dir == str(LABEL_DIR) else Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"hand_labels_proba1_{args.channel}.csv"
        gui = LabelGUI("proba1", args.channel, t, v, np.zeros(len(t), bool), agg, load_catalogue(cat_csv), out, args.window_days,
                       args.pan_days)
        gui.build()
        plt.show()
        return

    if args.sat in MULTI_SATS:
        if not (args.start and args.end):
            ap.error(f"--sat {args.sat} 는 --start YYYY-MM-DD --end YYYY-MM-DD 가 필요합니다")
        name, t, v, agg, cat, out = load_multi(args.sat, args.channel, args.start, args.end)
        gui = LabelGUI(name, args.channel, t, v, np.zeros(len(t), bool), agg, cat, out, args.window_days, args.pan_days)
        gui.build()
        plt.show()
        return

    print(f"[label] L1a parquet 읽는 중: {args.sat}/{args.channel}", flush=True)
    raw = poes_io.load_l1a(args.sat, columns=[args.channel, "mep_IFC_on"])
    t = raw["time"].to_numpy().astype(np.int64)
    v = raw[poes_io.nc_var(args.channel)].to_numpy()
    ifc = rs.ifc_mask(t, raw["mep_IFC_on"].to_numpy())
    del raw
    print(f"[label] 원래 표본 {len(t):,}개. 집계 캐시 준비 중", flush=True)
    agg = poes_io.load_agg(args.sat, args.channel)
    out = Path(args.out_dir) / f"hand_labels_{args.sat}_{args.channel}.csv"
    gui = LabelGUI(args.sat, args.channel, t, v, ifc, agg, load_catalogue(), out, args.window_days, args.pan_days)
    gui.build()
    plt.show()


if __name__ == "__main__":
    main()
