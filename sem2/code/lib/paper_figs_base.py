"""Base figure functions (system chain, data coverage, event case studies, supplementary plots) drawn from stored results and core runs.

Figure style comes from paper_style.py (Ctx: "paper" = manuscript size, "talk" = large-type variant).
fig1..fig4: fig1_system (chain + TCN receptive field), fig2_data, fig3_small_event (event #11), fig4_freeze (event #36)
figS1..S6:  figS1_persistence, figS2_event_matrix, figS3_delay, figS4_calls, figS5_saa, figS6_channels
Data: result files under sem2/results and the tick-level core runs written by
      code/7_paper/01_core_runs.py (results/core_runs/source_data; deployed seed-0 bundles run through the onboard core).
The manuscript figures are produced by code/7_paper/07_figures.py, which imports these functions; this file can also be run alone.
Usage (from sem2/): python code/lib/paper_figs_base.py [paper|talk|all] [name ...]     (name = fig1..fig4, figS1..figS6)
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
import matplotlib.patheffects as pe

import paper_style as st
from paper_style import EDGE, EVENT_EDGE, EVENT_FILL, FILL, GRID, MARK, NAME, RAW, SHORT, SUBTLE, TEXT, Ctx

HERE = (_EW / "sem2/outputs/paper/tables_figs")
ACTA = (_EW / "sem2")
RES = ACTA / "results"
EV = RES / "eval_1015"
CORE = (_EW / "sem2/results/core_runs/source_data")
OUT = {"paper": (_EW / "sem2/outputs/paper/tables_figs/figs"), "talk": (_EW / "sem2/outputs/deck/talk_figs")}
SRC = (_EW / "sem2/results/paper_figs")
C_FLOOR = 1 / 900
SMALL = (pd.Timestamp("2022-07-07"), pd.Timestamp("2022-07-12"))
FREEZE = (pd.Timestamp("2024-06-05"), pd.Timestamp("2024-06-17"))
W = st.TEXTWIDTH_IN


# ------------------------------------------------------------------ data helpers
def core(tag):
    d = pd.read_parquet(CORE / f"core_ticks_{tag}.parquet")
    d["t"] = pd.to_datetime(d.t_end_ms, unit="ms")
    return d


def labels(sat="metop03"):
    l = pd.read_csv(RES / "paper/labels_1018.csv", parse_dates=["onset_utc", "end_utc"])
    return l if sat is None else l[l.sat == sat].reset_index(drop=True)


def runs(flag, t):
    f = np.asarray(flag, bool)
    if not f.any():
        return []
    e = np.flatnonzero(np.diff(np.r_[0, f.astype(int), 0]))
    return [(t[a], t[b - 1]) for a, b in zip(e[::2], e[1::2])]


def zscore(x, m, s):
    y = np.log10(np.maximum(x, C_FLOOR))
    return np.clip((y - m) / np.maximum(s, 0.05), -10, 10)


def freeze_trace(G):
    """Background actually used for z by the rule-gated TCN (classifier.observe): (m, s) recorded on the gate-opening tick,
    used from the tick after the alert tick until release; daily background otherwise."""
    x, m, s = G.x.values, G.m.values, G.s.values
    mu, su = m.copy(), s.copy()
    frozen = np.zeros(len(G), bool)
    gate, state = G.gate_open.values, G.state.values
    rec = None
    for i in range(len(G)):
        if gate[i] and (i == 0 or not gate[i - 1]):
            rec = (m[i], s[i])
        if i > 0 and state[i - 1] == "ALERT" and rec is not None:
            mu[i], su[i] = rec
            frozen[i] = True
        if not gate[i]:
            rec = None
    return mu, su, frozen


def window(d, a, b):
    return d[(d.t >= a) & (d.t < b)].reset_index(drop=True)


def time_axis(ax, a, b, ctx, step=1):
    ax.set_xlim(a, b)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def logfmt(ax, ticks=(0.1, 10, 1000)):
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(plt.NullLocator())


def method_handles(ctx, keys=("rule", "tcn", "gated"), kind="patch"):
    if kind == "patch":
        return [Patch(fc=FILL[k], ec=EDGE[k], lw=ctx.medge, label=NAME[k]) for k in keys]
    return [Line2D([], [], color=EDGE[k], marker=MARK[k], mfc=FILL[k], mec=EDGE[k], ms=ctx.ms, lw=ctx.lw, label=NAME[k]) for k in keys]


def lane_bar(ax, y, spans, key, h=0.56, hatch=None, alpha=1.0):
    for a, b in spans:
        x0 = mdates.date2num(a)
        x1 = mdates.date2num(b) + 1 / 96
        ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, fc=FILL[key] if hatch is None else "white", ec=EDGE[key], lw=0.6,
                               hatch=hatch, alpha=alpha))


def event_bar(ax, y, ev, h=0.56):
    for _, e in ev.iterrows():
        ax.add_patch(Rectangle((mdates.date2num(e.onset_utc), y - h / 2), mdates.date2num(e.end_utc) - mdates.date2num(e.onset_utc),
                               h, fc=EVENT_FILL, ec=EVENT_EDGE, lw=0.6))


def lane_axis(ax, names):
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


# ------------------------------------------------------------------ Fig. 1 system
def box(ax, x, y, w, h, txt, ctx, fc="white", ec=SUBTLE, fs=None, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=ec, lw=ctx.spine))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs or ctx.annot, fontweight="bold" if bold else None,
            linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, ctx, color=SUBTLE):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=ctx.spine, color=color,
                                                                  shrinkA=0, shrinkB=0, mutation_scale=7 if ctx.kind == "paper" else 14))


def fig1_chain(ax, ctx):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.00, 0.40, 0.12, 0.22, "omni P6\ncounts,\n15-min ticks", ctx)
    box(ax, 0.155, 0.40, 0.14, 0.22, "Daily\nbackground\nm, s", ctx)
    arrow(ax, 0.12, 0.51, 0.155, 0.51, ctx)
    rows = [("rule", 0.80, "x ≥ 10$^{m+0.5s}$\nfor 5 ticks", None),
            ("tcn", 0.47, "z buffer\n(40 ticks)", "score every tick;\n≥ 0.99 for 4 ticks"),
            ("gated", 0.14, "gate: x ≥ 10$^{m}$\nfor 5 ticks", "score only while\ngate open; ≥ 0.97 ×6")]
    for k, y, s1, s2 in rows:
        ax.text(0.345, y + 0.13, NAME[k], fontsize=ctx.annot, fontweight="bold", va="bottom")
        box(ax, 0.345, y - 0.09, 0.19, 0.20, s1, ctx, fc=FILL[k], ec=EDGE[k])
        arrow(ax, 0.295, 0.51, 0.345, y + 0.01, ctx)
        if s2:
            box(ax, 0.585, y - 0.09, 0.24, 0.20, s2, ctx, fc=FILL[k], ec=EDGE[k])
            arrow(ax, 0.535, y + 0.01, 0.585, y + 0.01, ctx)
            arrow(ax, 0.825, y + 0.01, 0.87, y + 0.01, ctx)
        else:
            arrow(ax, 0.535, y + 0.01, 0.87, y + 0.01, ctx)
        box(ax, 0.87, y - 0.06, 0.13, 0.14, "alert /\nrelease", ctx)


def fig1_rf(ax, ctx):
    dil = [1, 1, 2, 2, 4, 4, 8, 8]
    n, L = 61, len(dil)
    act = {L: {n - 1}}
    for l in range(L, 0, -1):
        act[l - 1] = {i - k * dil[l - 1] for i in act[l] for k in range(3) if i - k * dil[l - 1] >= 0}
        for i in act[l]:
            for k in range(3):
                j = i - k * dil[l - 1]
                if j >= 0:
                    ax.plot([i, j], [l, l - 1], color=EDGE["tcn"], lw=0.35 if ctx.kind == "paper" else 0.6, alpha=0.55)
    s_ = (2.0 if ctx.kind == "paper" else 4.5) ** 2
    for l in range(L + 1):
        on = np.array(sorted(act[l]))
        ax.scatter(np.arange(n), np.full(n, l), s=s_, color="white", edgecolor="#D0D3D6", lw=0.4, zorder=2)
        ax.scatter(on, np.full(len(on), l), s=s_, color=FILL["tcn"], edgecolor=EDGE["tcn"], lw=0.4, zorder=3)
    ax.axvspan(-0.5, 20.5, ymin=0, ymax=1, color="#F2F3F4", zorder=0, lw=0)
    ax.text(10, L + 0.75, "receptive field before the\n40-tick input (21 positions)", ha="center", va="bottom", fontsize=ctx.annot, color=SUBTLE)
    ax.text(40.5, L + 0.75, "40-tick input z (10 h)", ha="center", va="bottom", fontsize=ctx.annot)
    ax.set_yticks(range(L + 1))
    ax.set_yticklabels(["input"] + [f"block {b // 2 + 1}, conv {b % 2 + 1} (d={d})" for b, d in enumerate(dil)])
    ax.set_xlim(-1, n)
    ax.set_ylim(-0.6, L + 2.2)
    ax.set_xticks([0, 21, 60])
    ax.set_xticklabels(["t−60", "t−39", "t"])
    ax.set_xlabel("Tick position relative to the current tick t (15-min ticks)")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def fig1(ctx):
    st.apply(ctx)
    if ctx.kind == "paper":
        fig = plt.figure(figsize=(W, 5.3))
        a = fig.add_axes([0.01, 0.57, 0.98, 0.37]); fig1_chain(a, ctx); st.letter(a, "a", ctx, "Processing chain and operating points", x=0.0, y=1.03)
        b = fig.add_axes([0.32, 0.08, 0.66, 0.38]); fig1_rf(b, ctx); st.letter(b, "b", ctx, "TCN receptive field", x=-0.48, y=1.08)
        st.save(fig, OUT["paper"], "fig1_system", ctx)
    else:
        fig = plt.figure(figsize=(12.2, 4.6))
        a = fig.add_axes([0.0, 0.02, 1.0, 0.96]); fig1_chain(a, ctx)
        st.save(fig, OUT["talk"], "fig1a_chain_talk", ctx)
        fig = plt.figure(figsize=(12.2, 4.4))
        b = fig.add_axes([0.25, 0.15, 0.74, 0.80]); fig1_rf(b, ctx)
        st.save(fig, OUT["talk"], "fig1b_rf_talk", ctx)


# ------------------------------------------------------------------ Fig. 2 data
def fig2(ctx):
    st.apply(ctx)
    lab = labels(None)
    cat = pd.read_csv(RES / "paper/catalogue_1018.csv", parse_dates=["begin_utc"])
    sats = [("noaa15", "NOAA-15"), ("noaa18", "NOAA-18"), ("noaa19", "NOAA-19"), ("metop02", "Metop-A"), ("metop01", "Metop-B"), ("metop03", "Metop-C")]
    fig = plt.figure(figsize=(W, 2.3) if ctx.kind == "paper" else (12.2, 4.2))
    ax = fig.add_axes([0.17, 0.12, 0.80, 0.68] if ctx.kind == "paper" else [0.12, 0.10, 0.86, 0.72])
    for i, (s, nm) in enumerate(sats):
        y = len(sats) - i
        a, b = (pd.Timestamp("2019-01-01"), pd.Timestamp("2026-10-01")) if s == "metop03" else (pd.Timestamp("2013-01-01"), pd.Timestamp("2019-01-01"))
        ax.add_patch(Rectangle((mdates.date2num(a), y - 0.32), mdates.date2num(b) - mdates.date2num(a), 0.64,
                               fc="#E6E7E9" if s != "metop03" else "white", ec="#9A9EA3", lw=0.5, hatch=None if s != "metop03" else "////"))
        on = lab[lab.sat == s].onset_utc
        ax.vlines(on, y - 0.32, y + 0.32, color=RAW, lw=0.7 if ctx.kind == "paper" else 1.2)
    ax.plot(cat.begin_utc, np.full(len(cat), len(sats) + 1), "v", color=RAW, ms=3 if ctx.kind == "paper" else 6, mew=0)
    ax.set_yticks(range(1, len(sats) + 2))
    ax.set_yticklabels([n for _, n in sats[::-1]] + ["NOAA SPE list"])
    ax.axvline(pd.Timestamp("2019-01-01"), color=SUBTLE, lw=0.6, ls="--")
    ax.set_ylim(0.4, len(sats) + 1.6)
    ax.set_xlim(pd.Timestamp("2012-10-01"), pd.Timestamp("2027-01-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [Patch(fc="#E6E7E9", ec="#9A9EA3", lw=0.5, label="Development"),
         Patch(fc="white", ec="#9A9EA3", lw=0.5, hatch="////", label="Test"),
         Line2D([], [], color=RAW, lw=1, label="Labeled onset"),
         Line2D([], [], color=RAW, marker="v", ls="none", ms=4, label="NOAA SPE begin")]
    st.legend(ax, ctx, handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=4, borderaxespad=0)
    name = "fig2_data" if ctx.kind == "paper" else "fig2_data_talk"
    st.save(fig, OUT[ctx.kind], name, ctx)


# ------------------------------------------------------------------ Fig. 3 small event
def fig3(ctx):
    st.apply(ctx)
    a, b = SMALL
    R, T, G = (window(core(t), a, b) for t in ("always_on_rule", "always_on_classifier", "gated"))
    ev = labels()
    ev = ev[(ev.onset_utc < b) & (ev.end_utc > a)]
    onset = ev.onset_utc.iloc[0]
    first = {k: (d.t[d.alert].iloc[0] if d.alert.any() else None) for k, d in (("rule", R), ("tcn", T), ("gated", G))}
    pd.DataFrame({"t_utc": R.t, "count_rate": R.x, "background_10m": 10 ** R.m, "rule_threshold": R.thr, "rule_alert": R.alert,
                  "tcn_score": T.score, "tcn_alert": T.alert, "gate_open": G.gate_open, "gated_score": G.score, "gated_alert": G.alert}
                 ).to_csv(SRC / "fig3_small_event_ticks.csv", index=False)
    paper = ctx.kind == "paper"
    fig = plt.figure(figsize=(W, 5.0) if paper else (12.2, 5.8))
    L, Wd = (0.27, 0.53) if paper else (0.20, 0.64)
    tops = [0.71, 0.48, 0.31, 0.08] if paper else [0.69, 0.51, 0.375, 0.115]
    hs = [0.15, 0.13, 0.13, 0.18] if paper else [0.13, 0.10, 0.10, 0.20]
    axA = fig.add_axes([L, tops[0], Wd, hs[0]])
    axB1 = fig.add_axes([L, tops[1], Wd, hs[1]], sharex=axA)
    axB2 = fig.add_axes([L, tops[2], Wd, hs[2]], sharex=axA)
    axC = fig.add_axes([L, tops[3], Wd, hs[3]], sharex=axA)
    # a counts
    axA.plot(R.t, R.x, color=RAW, lw=0.45 if paper else 0.7)
    axA.plot(R.t, 10 ** R.m, color="#8C9096", lw=1.0 if paper else 1.6, ls="--",
             path_effects=[pe.withStroke(linewidth=2.6 if paper else 4, foreground="white")])
    axA.plot(R.t, R.thr, color=EDGE["rule"], lw=1.5 if paper else 2.4,
             path_effects=[pe.withStroke(linewidth=3.0 if paper else 4.5, foreground="white")])
    logfmt(axA)
    axA.set_ylabel("Count rate (s$^{-1}$)" if paper else "Rate (s$^{-1}$)")
    axA.text(1.01, np.log10(R.thr.iloc[-1]), "", transform=axA.get_yaxis_transform())
    axA.annotate("rule threshold", xy=(R.t.iloc[-1], R.thr.iloc[-1]), xytext=(4, 4), textcoords="offset points",
                 fontsize=ctx.annot, color=EDGE["rule"], va="bottom", annotation_clip=False)
    axA.annotate("daily median", xy=(R.t.iloc[-1], 10 ** R.m.iloc[-1]), xytext=(4, -4), textcoords="offset points",
                 fontsize=ctx.annot, color=SUBTLE, va="top", annotation_clip=False)
    # b scores
    for ax, d, k, ent, rel in ((axB1, T, "tcn", 0.99, 0.5), (axB2, G, "gated", 0.97, 0.6)):
        ax.plot(d.t, d.score, color=EDGE[k], lw=0.9 if paper else 1.5, marker="." if k == "gated" else None,
                ms=2 if paper else 4)
        ax.axhline(ent, color="#9A9EA3", lw=0.6, ls="--")
        ax.axhline(rel, color="#9A9EA3", lw=0.6, ls=":")
        ax.set_ylim(-0.05, 1.08)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("Score")
        ax.text(1.01, ent, f"enter {ent}", transform=ax.get_yaxis_transform(), va="center", fontsize=ctx.annot, color=SUBTLE)
        ax.text(1.01, rel, f"release {rel}", transform=ax.get_yaxis_transform(), va="center", fontsize=ctx.annot, color=SUBTLE)
        ax.text(0.005, 0.62, NAME[k], transform=ax.transAxes, va="center", fontsize=ctx.annot)
    axB2.text(0.005, 0.30, "gaps: no TCN call", transform=axB2.transAxes, va="center", fontsize=ctx.annot, color=SUBTLE)
    # c lanes
    names = ["Hand-labeled event", "Gate open", NAME["rule"], NAME["tcn"], NAME["gated"]]
    event_bar(axC, 4, ev)
    lane_bar(axC, 3, runs(G.gate_open.values, G.t.values), "gated", hatch="////")
    for y, (k, d) in zip((2, 1, 0), (("rule", R), ("tcn", T), ("gated", G))):
        lane_bar(axC, y, runs(d.alert.values, d.t.values), k)
    lane_axis(axC, names)
    for y, k in zip((2, 1, 0), ("rule", "tcn", "gated")):
        txt = "no alert" if first[k] is None else first[k].strftime("%d %b %H:%M")
        axC.text(1.01, y, txt, transform=axC.get_yaxis_transform(), va="center", fontsize=ctx.annot)
    axC.text(1.01, 4.6, "First alert (UTC)", transform=axC.get_yaxis_transform(), va="bottom", fontsize=ctx.annot, color=SUBTLE)
    for ax in (axA, axB1, axB2, axC):
        ax.axvline(onset, color="#9A9EA3", lw=0.6, ls="--", zorder=0)
    axA.text(onset, 3000, " labeled onset", fontsize=ctx.annot, color=SUBTLE, va="top")
    for ax in (axA, axB1, axB2):
        plt.setp(ax.get_xticklabels(), visible=False)
    time_axis(axC, a, b, ctx)
    axC.set_xlabel("July 2022 (UTC)")
    lx = -0.47 if paper else 0.0
    st.letter(axA, "a", ctx, "Observed counts", x=lx, y=1.10)
    st.letter(axB1, "b", ctx, "TCN scores", x=lx, y=1.10)
    st.letter(axC, "c", ctx, "Alerts", x=lx, y=1.03)
    h = [Patch(fc=EVENT_FILL, ec=EVENT_EDGE, lw=0.6, label="Hand-labeled event"), Patch(fc="white", ec=EDGE["gated"], hatch="////", lw=0.6, label="Gate open")]
    st.legend(fig, ctx, handles=method_handles(ctx) + h, loc="upper left", ncol=3 if paper else 5,
              bbox_to_anchor=(0.01, 0.995), columnspacing=1.0, handlelength=1.5)
    st.save(fig, OUT[ctx.kind], "fig3_small_event" + ("" if paper else "_talk"), ctx)


# ------------------------------------------------------------------ Fig. 4 freeze
def fig4(ctx):
    st.apply(ctx)
    a, b = FREEZE
    G, N = window(core("gated"), a, b), window(core("gated_nofreeze"), a, b)
    mu, su, frozen = freeze_trace(G)
    ev = labels()
    ev = ev[(ev.onset_utc < b) & (ev.end_utc > a)]
    zd = zscore(G.x.values, G.m.values, G.s.values)
    zu = zscore(G.x.values, mu, su)
    miss = ~np.isfinite(G.x.values) | ~np.isfinite(G.m.values)

    def disp(z):   # causal 4-h running median for display; missing ticks stay missing
        v = pd.Series(z).rolling(16, min_periods=8).median().values
        v[miss] = np.nan
        return v
    pd.DataFrame({"t_utc": G.t, "count_rate": G.x, "m_daily": G.m, "s_daily": G.s, "m_used": mu, "s_used": su, "frozen": frozen,
                  "z_daily": zd, "z_used": zu, "score_freeze": G.score, "score_nofreeze": N.score, "alert_freeze": G.alert,
                  "alert_nofreeze": N.alert, "gate_freeze": G.gate_open, "gate_nofreeze": N.gate_open}).to_csv(SRC / "fig4_freeze_ticks.csv", index=False)
    paper = ctx.kind == "paper"
    fig = plt.figure(figsize=(W, 5.4) if paper else (12.2, 5.8))
    L, Wd = (0.27, 0.67) if paper else (0.20, 0.76)
    rows = [[0.77, 0.15], [0.54, 0.15], [0.31, 0.14], [0.07, 0.15]] if paper else [[0.74, 0.15], [0.52, 0.15], [0.31, 0.13], [0.115, 0.13]]
    axs = [fig.add_axes([L, y, Wd, h]) for y, h in rows]
    for ax in axs[1:]:
        ax.sharex(axs[0])
    ax = axs[0]
    ax.plot(G.t, G.x, color=RAW, lw=0.45 if paper else 0.7)
    ax.plot(G.t, 10 ** G.m, color="#8C9096", lw=1.0, ls="--", label="daily 10$^{m}$")
    ax.plot(G.t, np.where(frozen, 10 ** mu, np.nan), color=EDGE["gated"], lw=1.4 if paper else 2.2, label="10$^{m}$ frozen at gate")
    logfmt(ax)
    ax.set_ylabel("Count rate (s$^{-1}$)" if paper else "Rate (s$^{-1}$)")
    st.legend(ax, ctx, loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, borderaxespad=0)
    ax = axs[1]
    ax.plot(G.t, disp(zd), color="#8C9096", lw=1.0 if paper else 1.6, ls="--", label="daily background")
    ax.plot(G.t, np.where(frozen, disp(zu), np.nan), color=EDGE["gated"], lw=1.3 if paper else 2.0, label="frozen background")
    ax.axhline(0, color=GRID, lw=0.6)
    ax.set_ylabel("z (4-h median)" if paper else "z")
    st.legend(ax, ctx, loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, borderaxespad=0)
    ax = axs[2]
    ax.plot(G.t, G.score, color=EDGE["gated"], lw=1.0 if paper else 1.6, label="with freeze")
    ax.plot(N.t, N.score, color=EDGE["gated"], lw=0.8 if paper else 1.3, ls=":", label="without freeze")
    ax.axhline(0.97, color="#9A9EA3", lw=0.6, ls="--")
    ax.axhline(0.6, color="#9A9EA3", lw=0.6, ls=":")
    ax.set_ylim(-0.05, 1.08)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Score")
    st.legend(ax, ctx, loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, borderaxespad=0)
    ax = axs[3]
    event_bar(ax, 2, ev)
    lane_bar(ax, 1, runs(G.alert.values, G.t.values), "gated")
    lane_bar(ax, 0, runs(N.alert.values, N.t.values), "gated", hatch="////")
    lane_axis(ax, ["Hand-labeled event", "Alert, with freeze", "Alert, without freeze"])
    for ax_ in axs:
        for d in pd.date_range(a.ceil("D"), b, freq="D"):
            ax_.axvline(d, color=GRID, lw=0.4, zorder=0)
    for ax_ in axs[:3]:
        plt.setp(ax_.get_xticklabels(), visible=False)
    time_axis(axs[3], a, b, ctx, step=2)
    axs[3].set_xlabel("June 2024 (UTC)")
    x0 = -0.37 if paper else 0.0
    st.letter(axs[0], "a", ctx, "Counts and background", x=x0, y=1.05)
    st.letter(axs[1], "b", ctx, "TCN input", x=x0, y=1.05)
    st.letter(axs[2], "c", ctx, "Rule-gated TCN score", x=x0, y=1.05)
    st.letter(axs[3], "d", ctx, "Alerts", x=x0, y=1.03)
    st.save(fig, OUT[ctx.kind], "fig4_freeze" + ("" if paper else "_talk"), ctx)


# ------------------------------------------------------------------ supplementary
def figS1(ctx):
    st.apply(ctx)
    g = pd.read_csv(RES / "bg_methods_1016/fsm_grid.csv")
    g = g[(g.method == "madlog") & (g.cfg == "W1") & (g.k == 0.5)]
    fs = sorted((EV / "v_madlog_W1_win40/grid").glob("ai_s*_k1_n*.parquet"))
    t = pd.concat([pd.read_parquet(f) for f in fs])
    t = t[(t.ts == 0.99) & (t.te == 0.5)].groupby(["ms", "me"])[["strict_f1", "delays_median_h"]].mean().reset_index()
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.6))
    fig.subplots_adjust(left=0.1, right=0.90, top=0.93, bottom=0.1, wspace=0.62, hspace=0.6)
    specs = [(g, "ns", "ne", "strict_f1", "F1", (5, 5), "Rule: F1", "N$_{start}$", "N$_{end}$"),
             (g, "ns", "ne", "delays_median_h", "Delay (h)", (5, 5), "Rule: median delay", "N$_{start}$", "N$_{end}$"),
             (t, "ms", "me", "strict_f1", "F1", (4, 6), "Always-on TCN: F1", "M$_{start}$", "M$_{end}$"),
             (t, "ms", "me", "delays_median_h", "Delay (h)", (4, 6), "Always-on TCN: median delay", "M$_{start}$", "M$_{end}$")]
    for ax, (d, r, c, v, lab, sel, title, yl, xl), l in zip(axs.flat, specs, "abcd"):
        piv = d.pivot_table(index=r, columns=c, values=v)
        im = ax.imshow(piv.values, origin="lower", cmap="cividis", aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                frac = (val - np.nanmin(piv.values)) / (np.nanmax(piv.values) - np.nanmin(piv.values) + 1e-12)
                ax.text(j, i, f"{val:.2f}" if lab == "F1" else f"{val:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if frac < 0.55 else TEXT)
        ri, ci_ = list(piv.index).index(sel[0]), list(piv.columns).index(sel[1])
        ax.add_patch(Rectangle((ci_ - 0.5, ri - 0.5), 1, 1, fill=False, ec="#FF9F9B", lw=1.6))
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label(lab); cb.outline.set_linewidth(0.5)
        st.letter(ax, l, ctx, title, x=-0.3, y=1.04)
    st.save(fig, OUT["paper"], "figS1_persistence", ctx)


def figS2(ctx):
    st.apply(ctx)
    lab = labels().sort_values("intensity").reset_index(drop=True)
    # 세 운용점 모두 본문 운용점(창 비율 Rule·상시 TCN, Rule-gated)의 배포 표 v4 결과에서 읽는다(code/4_test/06_gaprule_test.py).
    # labels_1018.csv 에 있는 같은 이름의 열(tp_seeds_fsm·tp_seeds_ai, 연속형 운용점)은 쓰지 않고 덮어쓴다.
    hv = pd.read_csv(RES / "gaprule" / "event_hits_v4.csv")
    hv = hv[hv.variant == "gaprule"]
    assert hv[hv.op == "rule"].seed.nunique() == 1                      # Rule 은 결정적 → 0 또는 3 으로 보임
    lab["tp_seeds_fsm"] = lab.event_id.map(3 * hv[hv.op == "rule"].groupby("ref_id").hit.sum())
    lab["tp_seeds_ai"] = lab.event_id.map(hv[hv.op == "tcn"].groupby("ref_id").hit.sum())
    lab["tp_seeds_gated"] = lab.event_id.map(hv[hv.op == "gated"].groupby("ref_id").hit.sum())
    assert lab[["tp_seeds_fsm", "tp_seeds_ai", "tp_seeds_gated"]].notna().all().all()
    cols = [("rule", "tp_seeds_fsm"), ("tcn", "tp_seeds_ai"), ("gated", "tp_seeds_gated")]
    n = len(lab)
    fig = plt.figure(figsize=(W, 7.6))
    ax = fig.add_axes([0.24, 0.05, 0.30, 0.88])
    ax2 = fig.add_axes([0.58, 0.05, 0.38, 0.88], sharey=ax)
    for j, (k, c) in enumerate(cols):
        for i, v in enumerate(lab[c].values):
            ax.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fc=FILL[k] if v > 0 else "white", alpha=1 if v == 0 else 0.35 + 0.65 * v / 3,
                                   ec=EDGE[k] if v > 0 else "#D0D3D6", lw=0.4))
            if 0 < v < 3:
                ax.text(j, i, f"{int(v)}/3", ha="center", va="center", fontsize=6)
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(-0.7, n - 0.3)
    ax.set_xticks(range(3)); ax.set_xticklabels([SHORT[k] for k, _ in cols]); ax.xaxis.tick_top()
    ax.set_yticks(range(n)); ax.set_yticklabels([f"#{int(e)}  {o:%Y-%m-%d}" for e, o in zip(lab.event_id, lab.onset_utc)], fontsize=6.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cut = lab.small.sum() - 0.5
    ax.axhline(cut, color=SUBTLE, lw=0.7, ls="--")
    ax2.scatter(lab.intensity, range(n), s=9, color=RAW)
    ax2.axvline(1.2, color=SUBTLE, lw=0.7, ls="--")
    ax2.axhline(cut, color=SUBTLE, lw=0.7, ls="--")
    ax2.set_xscale("log"); ax2.set_xticks([1, 1.5, 2, 3]); ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set_xlabel("Intensity (in-event / pre-onset 24-h median)")
    ax2.tick_params(axis="y", left=False, labelleft=False); ax2.spines["left"].set_visible(False)
    st.letter(ax, "a", ctx, "Seeds that detected each event", x=-0.75, y=1.035)
    st.letter(ax2, "b", ctx, "Intensity", x=0.0, y=1.035)
    st.save(fig, OUT["paper"], "figS2_event_matrix", ctx)


def figS3(ctx):
    st.apply(ctx)
    # 세 운용점 모두 본문 운용점의 배포 표 v4 결과, 시드 0 의 맞힌 사건(code/4_test/06_gaprule_test.py).
    hv = pd.read_csv(RES / "gaprule" / "event_hits_v4.csv")
    hv = hv[(hv.variant == "gaprule") & (hv.seed == 0) & (hv.hit == 1)]
    d = pd.DataFrame({"k": hv.op.values, "event": hv.ref_id.values, "delay_h": hv.delay_h.values})
    assert set(d.k) == {"rule", "tcn", "gated"}, set(d.k)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.2, wspace=0.12)
    rng = np.random.default_rng(0)
    for i, k in enumerate(("rule", "tcn", "gated")):
        v = d[d.k == k].delay_h.values
        axs[0].scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=12, marker=MARK[k], fc=FILL[k], ec=EDGE[k], lw=0.5)
        axs[0].plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=TEXT, lw=1.2)
    n_test = int((pd.read_csv(RES / "paper/labels_1018.csv").sat == "metop03").sum())      # 시험 사건 수(시험 라벨 v2)
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels([f"{SHORT[k]}\n({(d.k == k).sum()} of {n_test})" for k in ("rule", "tcn", "gated")])
    axs[0].set_ylabel("Delay after labeled onset (h)")
    piv = d.pivot_table(index="event", columns="k", values="delay_h").dropna()
    for _, r in piv.iterrows():
        axs[1].plot(range(3), [r.rule, r.tcn, r.gated], color="#D5D8DB", lw=0.6, zorder=1)
    for i, k in enumerate(("rule", "tcn", "gated")):
        axs[1].scatter(np.full(len(piv), i), piv[k], s=12, marker=MARK[k], fc=FILL[k], ec=EDGE[k], lw=0.5, zorder=2)
        axs[1].plot([i - 0.25, i + 0.25], [piv[k].median()] * 2, color=TEXT, lw=1.2, zorder=3)
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels([SHORT[k] for k in ("rule", "tcn", "gated")])
    st.letter(axs[0], "a", ctx, "All matched events", x=-0.2, y=1.04)
    st.letter(axs[1], "b", ctx, f"Matched by all three (n = {len(piv)})", x=-0.05, y=1.04)
    piv.to_csv(SRC / "figS3_paired_delay_seed0.csv")
    st.save(fig, OUT["paper"], "figS3_delay", ctx)


def figS4(ctx):
    st.apply(ctx)
    T, G = core("always_on_classifier"), core("gated")
    fig = plt.figure(figsize=(W, 4.0))
    axs = [fig.add_axes([0.12, 0.58, 0.46, 0.34]), fig.add_axes([0.27, 0.12, 0.70, 0.26])]
    for k, d, ls in (("tcn", T, "-"), ("gated", G, "--")):
        day = d.assign(day=(d.t - pd.Timedelta(milliseconds=1)).dt.floor("D")).groupby("day").score.apply(lambda v: np.isfinite(v).mean() * 100)
        v = np.sort(day.values)
        axs[0].step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=EDGE[k], ls=ls, lw=1.2, label=NAME[k])
    axs[0].set_xlabel("TCN calls per UTC day (% of ticks)"); axs[0].set_ylabel("Fraction of days")
    st.legend(axs[0], ctx, loc="center left", bbox_to_anchor=(1.04, 0.5), borderaxespad=0)
    a, b = pd.Timestamp("2022-07-05"), pd.Timestamp("2022-07-12")
    t_, g_ = window(T, a, b), window(G, a, b)
    rows = [("Always-on TCN call", t_.t[np.isfinite(t_.score)], "tcn"), ("Gate open", g_.t[g_.gate_open], None),
            ("Rule-gated TCN call", g_.t[np.isfinite(g_.score)], "gated")]
    for i, (nm, tt, k) in enumerate(rows):
        y = 2 - i
        axs[1].vlines(tt, y - 0.3, y + 0.3, color=EDGE[k] if k else "#9A9EA3", lw=0.4)
    lane_axis(axs[1], [r[0] for r in rows])
    time_axis(axs[1], a, b, ctx)
    axs[1].set_xlabel("July 2022 (UTC)")
    st.letter(axs[0], "a", ctx, "Daily TCN calls over the test period", x=-0.22, y=1.05)
    st.letter(axs[1], "b", ctx, "Calls around event #11", x=-0.36, y=1.08)
    st.save(fig, OUT["paper"], "figS4_calls", ctx)


def figS5(ctx):
    st.apply(ctx)
    d = pd.read_csv(RES / "saa_map_1016/saa_map.csv")
    lat, lon = np.sort(d.lat.unique()), np.sort(d.lon.unique())
    g = d.pivot(index="lat", columns="lon", values="median").reindex(index=lat, columns=lon)
    sa = d.pivot(index="lat", columns="lon", values="saa_3sigma").reindex(index=lat, columns=lon).astype(float)
    f = pd.read_csv(EV / "fp_saa_1017.csv")
    f = f[f.run.str.startswith("final")].groupby("mode")[["fp_saa_share_mean", "baseline_saa_share"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.2, wspace=0.95)
    im = axs[0].pcolormesh(lon, lat, np.log10(g.values), cmap="cividis", shading="nearest", rasterized=True)
    axs[0].contour(lon, lat, sa.values, levels=[0.5], colors=["#FF9F9B"], linewidths=1.0)
    axs[0].set_xlabel("Longitude (°E)"); axs[0].set_ylabel("Latitude (°N)")
    axs[0].set_xticks([-180, -90, 0, 90, 180]); axs[0].set_yticks([-60, 0, 60])
    cb = fig.colorbar(im, ax=axs[0], fraction=0.05, pad=0.02); cb.set_label("log$_{10}$ quiet rate (s$^{-1}$)"); cb.outline.set_linewidth(0.5)
    for i, (k, m) in enumerate((("rule", "fsm"), ("tcn", "ai"), ("gated", "gated"))):
        axs[1].bar(i, f.loc[m, "fp_saa_share_mean"], 0.6, color=FILL[k], ec=EDGE[k], lw=0.6)
    axs[1].axhline(f.baseline_saa_share.mean(), color=SUBTLE, lw=0.8, ls="--", label="whole test period")
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels([SHORT[k] for k in ("rule", "tcn", "gated")])
    axs[1].set_ylabel("SAA share of\nfalse-alarm windows"); axs[1].set_ylim(0, 0.4)
    st.legend(axs[1], ctx, loc="upper right")
    st.letter(axs[0], "a", ctx, "Quiet-time rate and SAA contour", x=-0.17, y=1.04)
    st.letter(axs[1], "b", ctx, "False alarms in the SAA", x=-0.62, y=1.04)
    st.save(fig, OUT["paper"], "figS5_saa", ctx)


def figS6(ctx):
    st.apply(ctx)
    d = pd.read_csv(RES / "paper/fig_channel_rank.csv")

    def nm(ch):
        if ch.startswith("omni"):
            return "omni " + ch.split("_")[1].upper()
        _, tel, c = ch.split("_")
        return f"{c.upper()} {tel[3:]}°"
    fig, ax = plt.subplots(figsize=(W, 2.6))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.95, bottom=0.3)
    ax.bar(range(len(d)), d.f1, 0.7, color=["#FF9F9B" if c == "omni_p6" else "#CFCFCF" for c in d.channel],
           ec=["#B16E74" if c == "omni_p6" else "#6B7077" for c in d.channel], lw=0.5)
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d.channel.map(nm), rotation=60, ha="right")
    ax.set_ylabel("F1, rule only\n(development)"); ax.set_ylim(0, 1)
    st.save(fig, OUT["paper"], "figS6_channels", ctx)


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4}
SUPP = {"figS1": figS1, "figS2": figS2, "figS3": figS3, "figS4": figS4, "figS5": figS5, "figS6": figS6}

if __name__ == "__main__":
    SRC.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    only = set(sys.argv[2:])
    for k, f in FIGS.items():
        if only and k not in only:
            continue
        for kind in (("paper", "talk") if what == "all" else (what,)):
            f(Ctx(kind)); print(k, kind, flush=True)
    if what in ("all", "paper"):
        for k, f in SUPP.items():
            if only and k not in only:
                continue
            f(Ctx("paper")); print(k, flush=True)
