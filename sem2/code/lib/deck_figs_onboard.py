"""Draw two-event case panels (count rate plus alert lanes for Rule / TCN / Rule-gated TCN) from the stored seed-0 onboard-core runs (PNG/SVG out).

대표 사례 두 개씩(Rule / TCN / Rule-gated). 저장된 결과만 다시 그림.
자료: 시드 0 탑재 코어 실행(results/core_runs/source_data/core_ticks_*.parquet: x, thr, state), 라벨 labels_1018.csv,
NOAA 목록 catalogue_1018.csv. 판정 = 경보 시작이 라벨 onset ±24 h 안이면 TP(deck_figs_base.cases 와 같음).
사례마다 세 시드의 판정이 같음을 labels_1018.csv 의 tp_seeds_* 로 확인(3/3 또는 0/3)하므로 그림 안에 시드 0 이라고 적지 않는다.
  세 그림 모두 같은 두 사건(SPEC): #58(2025-11, 피크 3개, NOAA 목록 사건) · #2(2020-11, 피크 1개, Rule 이 놓침).
  case_rule = Rule 줄, case_tcn = Rule·TCN, case_gated = Rule·TCN·Rule-gated.
크기는 실제로 넣을 크기(폭 6.6 in)로 그려 글자가 줄지 않게 함.
Usage (from sem2/): python code/lib/deck_figs_onboard.py [이름 ...]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "sem2/outputs/deck/talk_figs")
sys.path.insert(0, str((_EW / "sem2/outputs/deck/talk_figs")))
import deck_figs_base as F5  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

st = F5.st
OUT = HERE / "figs"
SRC = OUT / "source_data"
TAG = {"rule": "always_on_rule", "tcn": "always_on_classifier", "gated": "gated"}
SEED_COL = {"rule": "tp_seeds_fsm", "tcn": "tp_seeds_ai", "gated": "tp_seeds_gated"}


class S(st.Ctx):
    def __init__(self):
        super().__init__("talk")
        self.title, self.axis, self.tick, self.legend, self.annot = 12, 11.5, 10.5, 10, 11


C = S()


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{f}", dpi=220)
    plt.close(fig)
    print(name, flush=True)


def core(k):
    d = pd.read_parquet(F5.CORE / f"core_ticks_{TAG[k]}.parquet")
    return pd.DataFrame({"t": pd.to_datetime(d.t_end_ms, unit="ms"), "x": d.x, "thr": d.thr, "alert": d.state.eq("ALERT")})


def seeds(eid):
    l = pd.read_csv(F5.RES / "paper" / "labels_1018.csv")
    return l[(l.sat == "metop03") & (l.event_id == eid)].iloc[0]


def pair(spec, lanes, name, show_thr):
    """spec: [(event_id, a, b, title, day_step)] 두 개. lanes: 그릴 방식. show_thr: Rule 임계 계단선."""
    st.apply(C)
    cores = {k: core(k) for k in set(lanes) | {"rule"}}
    nl = len(lanes)
    fig = plt.figure(figsize=(6.6, 2.55 + 0.27 * nl))
    H = fig.get_figheight()
    lane_h = 0.27 * nl / H
    bot = 0.30 / H + 0.30 / H
    top_ax_h = 1.25 / H
    rows = []
    L, W, G = 0.135, 0.36, 0.075
    any_cat = False
    for j, (eid, a, b, title, step) in enumerate(spec):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        e, peaks = F5.label(eid)
        r = seeds(eid)
        x0 = L + j * (W + G)
        axl = fig.add_axes([x0, bot, W, lane_h])
        ax = fig.add_axes([x0, bot + lane_h + 0.06 / H, W, top_ax_h], sharex=axl)
        w = cores["rule"][(cores["rule"].t > a) & (cores["rule"].t <= b)]
        ax.plot(w.t, w.x, color=F5.RAW, lw=0.45)
        if show_thr:
            ax.plot(w.t, w.thr, color=st.EDGE["rule"], lw=1.3, drawstyle="steps-pre")
        ax.set_yscale("log")
        if j == 0:
            ax.set_ylabel("omni P6\n(counts s$^{-1}$)", fontsize=10.5)
        ax.tick_params(axis="y", labelsize=9.5)
        on = e.onset_utc
        for x_ in (ax, axl):
            x_.axvspan(on - pd.Timedelta(hours=24), on + pd.Timedelta(hours=24), color=F5.PINK, lw=0, zorder=0)
        ax.set_xlim(a, b)
        cat = F5.catalogue(a, b)
        any_cat = any_cat or len(cat) > 0
        F5.noaa_marks(ax, cat, txt=False)
        F5.label_marks(ax, e, peaks, txt=False)                     # 라벨 피크를 NOAA 최대 위에(가려지지 않게)
        sub = f"NOAA {int(cat.max_pfu.max()):,} pfu" if len(cat) else "not in NOAA list"
        ax.set_title(f"{title}\n#{eid} · {sub}", fontsize=11, loc="left", pad=12)
        for i, k in enumerate(lanes):
            d = cores[k]
            f = d.alert.to_numpy()
            s_ = np.flatnonzero(f & ~np.r_[False, f[:-1]])
            e_ = np.flatnonzero(f & ~np.r_[f[1:], False])
            keep = (d.t.iloc[e_].to_numpy() > np.datetime64(a)) & (d.t.iloc[s_].to_numpy() <= np.datetime64(b))
            yy = nl - 1 - i
            for p, q in zip(s_[keep], e_[keep]):
                t0, t1 = max(d.t.iat[p], a), min(d.t.iat[q], b)
                axl.add_patch(Rectangle((mdates.date2num(t0), yy - 0.32), mdates.date2num(t1) - mdates.date2num(t0), 0.64,
                                        fc=st.FILL[k], ec=st.EDGE[k], lw=0.8))
            sa = d.t.iloc[s_]
            hit = bool(((sa >= on - pd.Timedelta(hours=24)) & (sa <= on + pd.Timedelta(hours=24))).any())
            n_seed = int(r[SEED_COL[k]])
            assert n_seed in (0, 3) and (n_seed == 3) == hit, (eid, k, n_seed, hit)        # 세 시드 같은 판정, 시드 0 그림과 일치
            rows.append({"event": eid, "mode": k, "seed0_tp": hit, "tp_seeds": n_seed})
            axl.text(1.02, yy, "TP" if hit else "FN", va="center", ha="left", fontsize=11, fontweight="bold",
                     color=F5.TEXT if hit else F5.ACC, transform=axl.get_yaxis_transform())
        axl.set_ylim(-0.6, nl - 0.4)
        axl.set_yticks(range(nl))
        axl.set_yticklabels([{"gated": "Rule-Gated\nTCN"}.get(k, st.SHORT[k]) for k in lanes[::-1]] if j == 0 else [], fontsize=10.5)
        axl.spines["left"].set_visible(False)
        axl.tick_params(axis="y", length=0)
        axl.tick_params(axis="x", labelsize=9.5)
        axl.xaxis.set_major_locator(mdates.DayLocator(interval=step))
        axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axl.set_xlim(a, b)
        plt.setp(ax.get_xticklabels(), visible=False)
    h = [Line2D([], [], color=F5.TEXT, ls="--", lw=1.0, label="label onset / end"),
         Patch(fc=F5.PINK, ec=F5.PINKL, lw=0.8, label="onset ± 24 h")]
    if any_cat:
        h.append(Line2D([], [], color=F5.NOAA, ls="--", lw=1.0, label="NOAA begin"))
    if show_thr:
        h.append(Line2D([], [], color=st.EDGE["rule"], lw=1.3, label="Rule threshold"))
    st.legend(fig, C, handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=len(h), fontsize=9.5, columnspacing=1.0,
              handletextpad=0.4, frameon=False)
    SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SRC / f"{name}.csv", index=False)
    save(fig, name)


SPEC = [(58, "2025-11-08", "2025-11-19", "Multi-peak event", 3), (2, "2020-11-27", "2020-12-05", "Single-peak rise, Rule misses", 2)]


def case_rule():
    pair(SPEC, ["rule"], "case_rule", True)


def case_tcn():
    pair(SPEC, ["rule", "tcn"], "case_tcn", False)


def case_gated():
    pair(SPEC, ["rule", "tcn", "gated"], "case_gated", False)


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["case_rule", "case_tcn", "case_gated"]):
        globals()[n]()
