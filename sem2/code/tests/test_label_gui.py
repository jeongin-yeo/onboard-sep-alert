"""Headless (Agg) tests of the hand-labelling GUI: snapping to raw samples, saving, reloading, panning.
code/0_data/05_label_gui.py 의 라벨 조작을 화면 없이(Agg) 확인한다: 원래 표본 시각으로 맞추기, 피크 여러 개,
저장 형식(UTC ISO ms), 다시 불러오기, unsure·precursor, 체크박스 기본값, 그림 저장, 화살표 이동(보이는 폭, 즉시 갱신)."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import importlib

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

gui_mod = importlib.import_module("label_gui")
T0 = 1_546_300_800_000                                     # 2019-01-01T00:00:00Z [ms]


@pytest.fixture
def gui(tmp_path, monkeypatch):
    monkeypatch.setattr(gui_mod, "FIG_DIR", tmp_path / "fig")
    t = T0 + 1_207 + np.arange(0, 3 * 86_400_000, 2_000, dtype=np.int64)   # 3일, 2초 간격
    v = np.ones(len(t), dtype=np.float32)
    ifc = np.zeros(len(t), dtype=np.int8)
    agg = pd.DataFrame({"mean": np.ones(288)},
                      index=pd.date_range("2019-01-01 00:15", periods=288, freq="15min", tz="UTC"))
    cat = pd.DataFrame({"catalogue_id": [1], "begin_time": [pd.Timestamp("2019-01-02 03:00", tz="UTC")],
                        "max_time": [pd.Timestamp("2019-01-02 05:00", tz="UTC")]})
    g = gui_mod.LabelGUI("metop03", "omni_p6", t, v, ifc, agg, cat, tmp_path / "hand_labels.csv", 2.0)
    g.build()
    return g


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_label_times_snap_to_raw_samples_and_save(gui, tmp_path):
    gui.set_pending(ts("2019-01-01 06:00:00.500"))
    gui.add("onset")
    for s in ("2019-01-01 08:00:00", "2019-01-01 10:00:03"):
        gui.set_pending(ts(s)); gui.add("peak")
    gui.set_pending(ts("2019-01-01 20:00:00")); gui.add("end")
    df = pd.read_csv(tmp_path / "hand_labels.csv", dtype=str, keep_default_na=False)
    assert list(df.columns) == gui_mod.CSV_COLS and len(df) == 1
    r = df.iloc[0]
    assert r["onset"] == "2019-01-01T06:00:01.207Z"             # 가장 가까운 2초 표본(…01.207)
    assert r["peaks"].split(";") == ["2019-01-01T07:59:59.207Z", "2019-01-01T10:00:03.207Z"]
    assert r["end"] == "2019-01-01T19:59:59.207Z"
    assert r["sat"] == "metop03" and r["channel"] == "omni_p6" and r["unsure"] == "False"
    assert r["labeled_at_utc"].endswith("Z") and r["gui_git"]


def test_reload_unsure_precursor_delete(gui, tmp_path):
    gui.set_pending(ts("2019-01-01 06:00")); gui.add("onset")
    gui.set_pending(ts("2019-01-01 07:00")); gui.add("peak")
    gui.toggle_unsure(); gui.toggle_precursor(); gui.set_note(gui.events[1]["note"] + " small")
    g2 = gui_mod.LabelGUI("metop03", "omni_p6", gui.raw_t, gui.raw_v, gui.raw_ifc, gui.agg, None,
                          tmp_path / "hand_labels.csv", 2.0)
    ev = g2.events[1]
    assert ev["unsure"] is True and ev["note"] == "precursor small" and len(ev["peaks"]) == 1
    g2.active = 1
    g2.toggle_precursor()
    assert g2.events[1]["note"] == "small"
    assert g2.select_near(ev["peaks"][0]) and g2.selected == (1, "peak", 0)
    g2.delete_selected()
    assert g2.events[1]["peaks"] == []


def test_move_selected_snaps(gui):
    gui.set_pending(ts("2019-01-01 06:00")); gui.add("onset")
    assert gui.select_near(gui.events[1]["onset"])
    gui.move_selected(15)
    assert gui.events[1]["onset"] == ts("2019-01-01 06:14:59.207")   # 06:00 에 가장 가까운 표본(05:59:59.207) + 15분


def test_overlay_defaults_and_figure(gui):
    assert gui.overlay_on == {"NOAA catalogue": True, "rule": False, "model": False}
    assert len(gui._cat_artists) >= 2                           # begin(--) + max(:) + 번호
    gui.save_figure()
    p = gui.figure_path()
    assert p.exists() and "metop03_omni_p6_" in p.name


def test_keys_do_not_trigger_matplotlib_defaults(gui):
    for name, val in matplotlib.rcParams.items():
        if name.startswith("keymap."):
            assert not (set(val) & (gui_mod._KEYS_USED | {"l", "k", "L"})), name


def test_yscale_radio(gui):
    assert gui.ax.get_yscale() == "log" and gui.yscale_radio.value_selected == "log"
    assert list(gui_mod.Y_SCALES) == ["log", "linear"]
    gui.yscale_radio.set_active(1)
    assert gui.ax.get_yscale() == "linear"
    gui.set_yscale("log")
    assert gui.ax.get_yscale() == "log"
    with pytest.raises(ValueError):
        gui.set_yscale("symlog")
    assert gui.bin_minutes == 15


def test_arrow_pans_by_visible_width_and_redraws(gui, monkeypatch):
    """좌우 화살표 = 지금 보이는 폭만큼 이동, 매번 draw_idle 로 바로 갱신(누르고 있어도 키 반복마다)."""
    calls = []
    monkeypatch.setattr(gui.fig.canvas, "draw_idle", lambda: calls.append(1))
    gui.ax.set_xlim(ts("2019-01-01 06:00"), ts("2019-01-01 12:00"))             # 보이는 폭 6시간(확대 상태)
    w = gui.t1 - gui.t0
    gui._on_key(type("E", (), {"key": "right"})())
    assert (gui.t0, gui.t1) == (ts("2019-01-01 12:00"), ts("2019-01-01 18:00")) and gui.t1 - gui.t0 == w
    x0 = gui.ax.get_xlim()[0]
    assert abs(x0 - gui_mod.mdates.date2num(ts("2019-01-01 12:00"))) < 1e-9 and calls == [1]
    for _ in range(3):                                                          # 키 반복
        gui._on_key(type("E", (), {"key": "left"})())
    assert gui.t0 == ts("2018-12-31 18:00") and len(calls) == 4
    gui.set_pending(ts("2019-01-01 06:00")); gui.add("onset")
    gui._on_key(type("E", (), {"key": "shift+right"})())                       # Shift+화살표는 그대로 15분 이동
    assert gui.t0 == ts("2018-12-31 18:00")


def test_pan_days_argument_caps_at_visible_width(tmp_path):
    """--pan-days: 주면 그 폭만큼, 보이는 폭이 더 좁으면 보이는 폭만큼 이동."""
    t = T0 + 1_207 + np.arange(0, 3 * 86_400_000, 2_000, dtype=np.int64)
    agg = pd.DataFrame({"mean": np.ones(288)},
                      index=pd.date_range("2019-01-01 00:15", periods=288, freq="15min", tz="UTC"))
    g = gui_mod.LabelGUI("metop03", "omni_p6", t, np.ones(len(t)), np.zeros(len(t), np.int8), agg, None,
                         tmp_path / "hand_labels.csv", 2.0, pan_days=0.5)
    g.build()
    g.ax.set_xlim(ts("2019-01-01 00:00"), ts("2019-01-02 00:00"))              # 보이는 폭 1일 > 0.5일
    g.pan(1)
    assert (g.t0, g.t1) == (ts("2019-01-01 12:00"), ts("2019-01-02 12:00"))
    g.ax.set_xlim(ts("2019-01-01 06:00"), ts("2019-01-01 08:00"))              # 확대: 보이는 폭 2시간 < 0.5일
    g.pan(-1)
    assert (g.t0, g.t1) == (ts("2019-01-01 04:00"), ts("2019-01-01 06:00"))
    assert "0.5 d" in g._pan_label() and gui_mod.LabelGUI._pan_label(type("X", (), {"pan_days": None})()) == "one view width"


def test_label_files_do_not_make_gui_dirty():
    """gui_git 의 dirty 는 labels/ 밖의 변경만 센다(라벨 파일 자체 변경·새 라벨 파일은 제외)."""
    lab = "sem2/data/labels/"                         # 라벨 폴더(저장소 루트 기준)
    assert not gui_mod.code_dirty("")
    assert not gui_mod.code_dirty(f"?? {lab}hand_labels_metop01_omni_p6.csv\n M {lab}hand_labels_metop02_omni_p6.csv\n")
    assert gui_mod.code_dirty(f" M sem2/code/lib/label_gui.py\n?? {lab}x.csv\n")
    assert gui_mod.code_dirty("R  sem2/data/labels/a.py -> sem2/b.py\n")
    assert gui_mod.gui_git()[:7].isalnum()
