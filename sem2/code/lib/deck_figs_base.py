"""Draw the large-type figure set (event matching, GOES comparison, case panels, data timeline, background and channel bar charts) from stored results (PNG/SVG out).

저장된 결과·자료만 다시 그림(새 학습·재실행 없음). 글자 크기·색은 paper_style 의 "talk" 설정(큰 글자).

  match_intro   Event matching and metrics: 이벤트 #35(2024년 5월)의 omni P6 15분 평균 계수율, 라벨 onset·end·peak, NOAA begin,
                onset ±24 h 매칭 창. 검출기 경보·임계는 그리지 않음(방법 소개 전). 자료: core_ticks_always_on_rule.parquet 의 x(입력 계수율),
                labels_1018.csv, hand_labels_metop03_omni_p6.csv(peaks), catalogue_1018.csv
  goes24        GOES flux and LEO count rates: 라벨 #24 구간 2023-08-04 – 08-12
                위: GOES-Primary(이 구간 GOES-16) >=10 MeV 적분 양성자 플럭스 P10, 5분, pfu(protons cm^-2 s^-1 sr^-1) — CCMC iSWA HAPI
                    goesp_part_flux_P5M(data/goes/iswa_goesp_part_flux_P5M_20230804_20230813.csv). NOAA 목록 begin(10 pfu 3점 연속 첫 점)·
                    maximum 시각·값과 이 자료의 P10 이 맞는지 확인하고 그림(begin 11:15·01:15, max 18.5·47.7 pfu at 17:45·00:25).
                    NOAA begin 은 점선, maximum 은 맨 위 ▼(라벨 onset·peak 과 같은 표시). 사건 끝은 목록에 없어 그리지 않음.
                아래: Metop-C omni P6 15분 평균 계수율(counts s^-1), 라벨 #24 onset·end·peak 2개. 공통 UTC 축, 세로축 따로.
  cases_tp      사례 세 개(#60·#62·#43), 경보 구간과 매칭 결과(TP/FN)만 — 손라벨 기준 지연 숫자 없음
  mcu_cases_tp  MCU(QEMU Cortex-M7) C99 코어 출력으로 같은 형식(#35·#62·#21), TP/FN 만
Usage (from sem2/): python code/lib/deck_figs_base.py [이름 ...]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "sem2/outputs/deck/talk_figs")
ACTA = (_EW / "sem2")
sys.path.insert(0, str(((_EW / "sem2/outputs/paper/tables_figs"))))
sys.path.insert(0, str(ACTA))
import paper_style as st  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

OUT = HERE / "figs"
SRC = OUT / "source_data"
RES = ACTA / "results"
CORE = ((_EW / "sem2/results/core_runs/source_data"))
RAW, TEXT, SUB = st.RAW, st.TEXT, st.SUBTLE
ACC, PINK, PINKL = "#A6414D", "#F8EFF1", "#D9A9AF"
NOAA, NOAAL = "#009E73", "#CDEBE0"          # NOAA SPE 목록·GOES: 초록(Okabe–Ito bluish green, TCN 파랑과 구분)


class S(st.Ctx):
    def __init__(self):
        super().__init__("talk")
        self.title, self.axis, self.tick, self.legend, self.annot = 18, 16, 14, 14, 14


C = S()
EXTS = ("png", "svg")   # 원고용 벡터 그림이 필요할 때 code/7_paper/13_deck_figures.py 의 paper() 가 잠시 ("png", "svg", "pdf") 로 바꿔 부름


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in EXTS:
        fig.savefig(OUT / f"{name}.{f}", dpi=200)
    plt.close(fig)
    print(name, flush=True)


def label(eid):
    l = pd.read_csv(RES / "paper" / "labels_1018.csv", parse_dates=["onset_utc", "end_utc"])
    e = l[(l.sat == "metop03") & (l.event_id == eid)].iloc[0]
    raw = pd.read_csv((_EW / "sem2/data/labels/v2/hand_labels_metop03_omni_p6.csv"))     # 시험 라벨 v2
    pk = raw[raw.event_id == eid].peaks.iloc[0]
    peaks = pd.to_datetime(str(pk).split(";")).tz_localize(None) if isinstance(pk, str) and pk else pd.DatetimeIndex([])
    return e, peaks


def rate(a, b):
    d = pd.read_parquet(CORE / "core_ticks_always_on_rule.parquet", columns=["t_end_ms", "x"])
    d["t"] = pd.to_datetime(d.t_end_ms, unit="ms")
    return d[(d.t > a) & (d.t <= b)]


def catalogue(a, b):
    c = pd.read_csv(RES / "paper" / "catalogue_1018.csv", parse_dates=["begin_utc", "max_utc"])
    return c[(c.begin_utc > a) & (c.begin_utc < b)]


def _top(ax):
    """표시를 놓을 높이: y 범위를 고정하고(이후 표시가 범위를 바꾸지 않게) 글자·세모 높이를 돌려준다."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi)
    if ax.get_yscale() == "log":
        return hi * 1.3, hi * 0.9
    return hi + 0.03 * (hi - lo), hi - 0.06 * (hi - lo)


def label_marks(ax, e, peaks, txt=True):
    ytxt, ymk = _top(ax)
    for t in (e.onset_utc, e.end_utc):
        ax.axvline(t, color=TEXT, lw=1.2, ls="--")
    if txt:
        ax.text(e.onset_utc, ytxt, "onset", fontsize=C.annot, va="bottom", ha="center")
        ax.text(e.end_utc, ytxt, "end", fontsize=C.annot, va="bottom", ha="center")
    for p in peaks:
        ax.plot([p], [ymk], marker="v", color=TEXT, ms=9, ls="none", clip_on=False)


def noaa_marks(ax, cat, txt=True, avoid=()):
    """NOAA SPE 목록 표시: begin 초록 점선(+ 'begin'), maximum 맨 위 초록 ▼(라벨 피크와 같은 크기).
    begin 이 가까이 붙으면(축 폭의 6 % 안) 글자는 한 번만 'begin ×n' 으로."""
    ytxt, ymk = _top(ax)
    x0, x1 = (mdates.num2date(v).replace(tzinfo=None) for v in ax.get_xlim())
    gap = (x1 - x0) * 0.06
    groups = []
    for _, c in cat.sort_values("begin_utc").iterrows():
        ax.axvline(c.begin_utc, color=NOAA, lw=1.2, ls="--")
        if groups and c.begin_utc - groups[-1][-1] < gap:
            groups[-1].append(c.begin_utc)
        else:
            groups.append([c.begin_utc])
        if x0 <= c.max_utc <= x1:
            ax.plot([c.max_utc], [ymk], marker="v", color=NOAA, ms=9, ls="none", clip_on=False)
    if txt:
        for g in groups:
            mid = g[0] + (g[-1] - g[0]) / 2
            lab = "begin" if len(g) == 1 else f"begin ×{len(g)}"
            if any(abs(mid - t) < gap * 1.5 for t in avoid):     # 라벨 'onset' 글자와 겹치면 마지막 begin 오른쪽에 붙임
                ax.text(g[-1] + gap * 0.12, ytxt, lab, fontsize=C.annot, va="bottom", ha="left", color=NOAA)
            else:
                ax.text(mid, ytxt, lab, fontsize=C.annot, va="bottom", ha="center", color=NOAA)


def mark_handles(n_peaks, n_cat, short=False):
    h = [Line2D([], [], color=TEXT, ls="--", lw=1.2, label="label onset / end"),
         Line2D([], [], color=TEXT, marker="v", ls="none", ms=9, label="labeled peaks" + ("" if short else f" ({n_peaks})"))]
    if n_cat:
        h += [Line2D([], [], color=NOAA, ls="--", lw=1.2, label=("NOAA begin" if short else f"NOAA SPE begin ({n_cat})")),
              Line2D([], [], color=NOAA, marker="v", ls="none", ms=9, label=("NOAA maximum" if short else "NOAA SPE maximum"))]
    return h


# ------------------------------------------------------------------ counts, labels, matching window (no detector)
def match_intro():
    st.apply(C)
    eid, a, b = 35, pd.Timestamp("2024-05-07"), pd.Timestamp("2024-05-21")
    e, peaks = label(eid)
    w = rate(a, b)
    cat = catalogue(a, b)
    fig = plt.figure(figsize=(12.2, 4.1))
    ax = fig.add_axes([0.09, 0.18, 0.88, 0.56])
    ax.plot(w.t, w.x, color=RAW, lw=0.7)
    ax.set_yscale("log")
    ax.set_ylabel("Count rate (s$^{-1}$)")
    on = e.onset_utc
    ax.axvspan(on - pd.Timedelta(hours=24), on + pd.Timedelta(hours=24), color=PINK, lw=0, zorder=0)
    for t in (on - pd.Timedelta(hours=24), on + pd.Timedelta(hours=24)):
        ax.axvline(t, color=PINKL, lw=0.9, zorder=0.5)
    label_marks(ax, e, peaks)
    ax.set_xlim(a, b)
    noaa_marks(ax, cat)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel(f"{a:%d %b %Y} – {b:%d %b %Y} (UTC), Metop-C omni P6 15-min means, event #{eid}")
    h = mark_handles(len(peaks), len(cat)) + [Patch(fc=PINK, ec=PINKL, lw=0.9, label="onset ± 24 h (matching window)")]
    st.legend(fig, C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=3, fontsize=13)
    save(fig, "match_intro")


# ------------------------------------------------------------------ GOES >=10 MeV flux and Metop-C counts, event #24
def goes24():
    st.apply(C)
    a, b = pd.Timestamp("2023-08-04"), pd.Timestamp("2023-08-12")
    info = json.loads((ACTA / "data" / "goes" / "iswa_goesp_part_flux_P5M_info.json").read_text(encoding="utf-8"))
    names = [p["name"] for p in info["parameters"]]
    g = pd.read_csv(ACTA / "data" / "goes" / "iswa_goesp_part_flux_P5M_20230804_20230813.csv", comment="#", header=None, names=names)
    g["t"] = pd.to_datetime(g.Time).dt.tz_localize(None)
    g = g[(g.t >= a) & (g.t <= b)].replace(-100000, np.nan)
    assert set(g.satelliteProton.dropna()) == {"GOES-16"}
    cat = catalogue(a, b)
    # 확인: NOAA 목록 begin = 10 pfu 3점 연속의 첫 점, maximum 시각·값 = P10 의 구간 최대
    p10 = g.set_index("t").P10
    chk = []
    for _, c in cat.iterrows():
        above = (p10 >= 10).astype(int)
        run3 = above.rolling(3).sum().shift(-2) == 3
        first = run3[(run3) & (run3.index >= c.begin_utc - pd.Timedelta(hours=6))].index[0]
        seg = p10[c.begin_utc:c.max_utc + pd.Timedelta(hours=1)]
        chk.append({"catalogue_id": int(c.catalogue_id), "begin_list": str(c.begin_utc), "begin_from_P10": str(first),
                    "max_list": str(c.max_utc), "max_pfu_list": float(c.max_pfu), "max_from_P10": str(seg.idxmax()), "max_pfu_P10": round(float(seg.max()), 2)})
        assert first == c.begin_utc and seg.idxmax() == c.max_utc and abs(seg.max() - c.max_pfu) < 1, chk[-1]
    e, peaks = label(24)
    w = rate(a, b)
    fig = plt.figure(figsize=(12.2, 5.0))
    ax1 = fig.add_axes([0.09, 0.50, 0.86, 0.29])
    ax2 = fig.add_axes([0.09, 0.12, 0.86, 0.29], sharex=ax1)
    ax1.plot(g.t, g.P10, color=NOAA, lw=1.0)
    ax1.axhline(10, color=SUB, lw=1.0, ls=":")
    ax1.text(a + pd.Timedelta(hours=2), 11.5, "10 pfu", fontsize=13, color=SUB, va="bottom")
    ax1.set_yscale("log")
    ax1.set_ylim(0.1, 200)
    ax1.set_ylabel("GOES ≥10 MeV\n(pfu)")
    ax1.set_xlim(a, b)
    noaa_marks(ax1, cat)                                          # 라벨 onset·peak 과 같은 표시: begin 점선, maximum 맨 위 ▼(같은 크기)
    ax2.plot(w.t, w.x, color=RAW, lw=0.7)
    ax2.set_yscale("log")
    ax2.set_ylabel("Metop-C omni P6\n(counts s$^{-1}$)")
    label_marks(ax2, e, peaks)
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax2.set_xlim(a, b)
    ax2.set_xlabel("2023 (UTC)")
    plt.setp(ax1.get_xticklabels(), visible=False)
    h = [Line2D([], [], color=NOAA, lw=1.2, label="GOES-16 ≥10 MeV, 5-min"),
         Line2D([], [], color=NOAA, ls="--", lw=1.2, label=f"NOAA begin ({len(cat)})"),
         Line2D([], [], color=NOAA, marker="v", ls="none", ms=9, label=f"NOAA maximum ({len(cat)})"),
         Line2D([], [], color=TEXT, ls="--", lw=1.2, label="label #24 onset / end"),
         Line2D([], [], color=TEXT, marker="v", ls="none", ms=9, label="labeled peaks (2)")]
    st.legend(fig, C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=3, fontsize=13)
    SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(chk).to_csv(SRC / "goes24_catalogue_check.csv", index=False)
    g[["Time", "P10", "satelliteProton"]].to_csv(SRC / "goes24_p10.csv", index=False)
    save(fig, "goes24")


# ------------------------------------------------------------------ case panels with TP/FN only
def cases(spec, source, name):
    st.apply(C)
    if source == "qemu":
        sys.path.insert(0, str((_EW / "sem2/code/mcu/core")))
        import check_core as cc
        core = {}
        for k, tag in (("rule", "always_on_rule"), ("tcn", "always_on_classifier"), ("gated", "gated")):
            c = np.fromfile((_EW / "sem2/code/mcu/core/work") / f"qemu_ticks_out_{tag}.bin", dtype=cc.TICK)
            core[k] = pd.DataFrame({"t": pd.to_datetime(c["t"], unit="ms"), "x": c["x"], "thr": c["thr"], "alert": c["state"] == 2})
    else:
        core = {}
        for k, tag in (("rule", "always_on_rule"), ("tcn", "always_on_classifier"), ("gated", "gated")):
            d = pd.read_parquet(CORE / f"core_ticks_{tag}.parquet")
            core[k] = pd.DataFrame({"t": pd.to_datetime(d.t_end_ms, unit="ms"), "x": d.x, "thr": d.thr, "alert": d.state.eq("ALERT")})
    fig = plt.figure(figsize=(12.2, 5.0))
    L, W, G = 0.065, 0.215, 0.1
    rows = []
    for j, (eid, a, b, title, xstep) in enumerate(spec):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        e, peaks = label(eid)
        x0 = L + j * (W + G)
        ax = fig.add_axes([x0, 0.44, W, 0.36])
        axl = fig.add_axes([x0, 0.115, W, 0.26], sharex=ax)
        w = core["rule"][(core["rule"].t > a) & (core["rule"].t <= b)]
        ax.plot(w.t, w.x, color=RAW, lw=0.6)
        ax.plot(w.t, w.thr, color=st.EDGE["rule"], lw=1.6, drawstyle="steps-pre")
        ax.set_yscale("log")
        if j == 0:
            ax.set_ylabel("Rate (s$^{-1}$)")
        on = e.onset_utc
        for x_ in (ax, axl):
            x_.axvspan(on - pd.Timedelta(hours=24), on + pd.Timedelta(hours=24), color=PINK, lw=0, zorder=0)
        ax.set_xlim(a, b)
        label_marks(ax, e, peaks, txt=False)
        c = catalogue(a, b)
        noaa_marks(ax, c, txt=False)
        sub = f"NOAA SPE {int(c.max_pfu.max()):,} pfu" if len(c) else "not in NOAA SPE list"
        ax.set_title(f"{title}\n#{eid} · {sub}", fontsize=16, loc="left", pad=18)
        for i, k in enumerate(("rule", "tcn", "gated")):
            d = core[k]
            f = d.alert.to_numpy()
            s_ = np.flatnonzero(f & ~np.r_[False, f[:-1]])
            e_ = np.flatnonzero(f & ~np.r_[f[1:], False])
            keep = (d.t.iloc[e_].to_numpy() > np.datetime64(a)) & (d.t.iloc[s_].to_numpy() <= np.datetime64(b))
            yy = 2 - i
            for p, q in zip(s_[keep], e_[keep]):
                t0, t1 = max(d.t.iat[p], a), min(d.t.iat[q], b)
                axl.add_patch(Rectangle((mdates.date2num(t0), yy - 0.3), mdates.date2num(t1) - mdates.date2num(t0), 0.6,
                                        fc=st.FILL[k], ec=st.EDGE[k], lw=0.9))
            sa = d.t.iloc[s_]
            inside = sa[(sa >= on - pd.Timedelta(hours=24)) & (sa <= on + pd.Timedelta(hours=24))]
            rows.append({"event": eid, "mode": k, "matched": bool(len(inside))})
            axl.text(1.02, yy, "TP" if len(inside) else "FN", va="center", ha="left", fontsize=14, color=TEXT if len(inside) else ACC,
                     fontweight="bold", transform=axl.get_yaxis_transform())
        axl.set_ylim(-0.6, 2.6)
        axl.set_yticks([2, 1, 0])
        axl.set_yticklabels([st.SHORT[k] for k in ("rule", "tcn", "gated")] if j == 0 else [])
        axl.spines["left"].set_visible(False)
        axl.tick_params(axis="y", length=0)
        axl.xaxis.set_major_locator(mdates.DayLocator(interval=xstep))
        axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axl.set_xlim(a, b)
        plt.setp(ax.get_xticklabels(), visible=False)
    h = mark_handles(0, 1, short=True) + [Line2D([], [], color=st.EDGE["rule"], lw=1.6, label="Rule threshold"),
                                          Patch(fc=PINK, ec=PINKL, lw=0.9, label="onset ± 24 h")]
    st.legend(fig, C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=6, fontsize=11, columnspacing=1.0, handletextpad=0.5)
    SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SRC / f"{name}.csv", index=False)
    save(fig, name)


def cases_tp():
    cases([(60, "2026-01-16", "2026-01-26", "Large event, Jan 2026", 3), (62, "2026-05-23", "2026-05-29", "Small event, May 2026", 2),
           (43, "2024-10-01", "2024-10-07 12:00", "Gradual (step) rise, Oct 2024", 2)], "core", "cases_tp")


def mcu_cases_tp():
    cases([(35, "2024-05-07", "2024-05-21", "Large event, May 2024", 4), (62, "2026-05-23", "2026-05-29", "Small event, May 2026", 2),
           (21, "2023-07-16", "2023-07-22", "Jul 2023", 2)], "qemu", "mcu_cases_tp")


# ------------------------------------------------------------------ one event with the three detectors
def case_lanes(eid, a, b, name, xstep=2):
    st.apply(C)
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    e, peaks = label(eid)
    cat = catalogue(a, b)
    lanes = [("rule", "always_on_rule"), ("tcn", "always_on_classifier"), ("gated", "gated")]
    core = {}
    for k, tag in lanes:
        d = pd.read_parquet(CORE / f"core_ticks_{tag}.parquet")
        d["t"] = pd.to_datetime(d.t_end_ms, unit="ms")
        core[k] = d
    w = core["rule"][(core["rule"].t > a) & (core["rule"].t <= b)]
    fig = plt.figure(figsize=(12.2, 4.6))
    ax = fig.add_axes([0.09, 0.46, 0.66, 0.28])
    axl = fig.add_axes([0.09, 0.12, 0.66, 0.27], sharex=ax)
    ax.plot(w.t, w.x, color=RAW, lw=0.7)
    ax.plot(w.t, w.thr, color=st.EDGE["rule"], lw=1.8, drawstyle="steps-pre")
    ax.set_yscale("log")
    ax.set_ylabel("Rate (s$^{-1}$)")
    on = e.onset_utc
    lo, hi = on - pd.Timedelta(hours=24), on + pd.Timedelta(hours=24)
    for x_ in (ax, axl):
        x_.axvspan(lo, hi, color=PINK, lw=0, zorder=0)
        x_.axvline(lo, color=PINKL, lw=0.9, zorder=0.5)
        x_.axvline(hi, color=PINKL, lw=0.9, zorder=0.5)
    ax.set_xlim(a, b)
    label_marks(ax, e, peaks)
    noaa_marks(ax, cat)
    rows = []
    for i, (k, tag) in enumerate(lanes):
        d = core[k]
        f = d.state.eq("ALERT").to_numpy()
        s_ = np.flatnonzero(f & ~np.r_[False, f[:-1]])
        e_ = np.flatnonzero(f & ~np.r_[f[1:], False])
        yy = 2 - i
        hit = False
        for p_, q_ in zip(s_, e_):
            t0, t1 = d.t.iat[p_], d.t.iat[q_]
            if t1 <= a or t0 > b:
                continue
            axl.add_patch(Rectangle((mdates.date2num(max(t0, a)), yy - 0.3), mdates.date2num(min(t1, b)) - mdates.date2num(max(t0, a)), 0.6,
                                    fc=st.FILL[k], ec=st.EDGE[k], lw=0.9))
            rows.append({"mode": k, "alert_start": t0, "alert_end": t1})
            hit = hit or (lo <= t0 <= hi)
        overl = any((d.t.iat[p_] <= e.end_utc) and (d.t.iat[q_] >= on) for p_, q_ in zip(s_, e_))
        txt = "matched (TP)" if hit else ("not matched (FN)" if overl else "no alert (FN)")
        axl.text(1.02, yy, txt, va="center", fontsize=C.annot, color=TEXT if hit else ACC, transform=axl.get_yaxis_transform())
    axl.set_ylim(-0.6, 2.6)
    axl.set_yticks([2, 1, 0])
    axl.set_yticklabels([st.SHORT[k] for k, _ in lanes])
    axl.spines["left"].set_visible(False)
    axl.tick_params(axis="y", length=0)
    axl.xaxis.set_major_locator(mdates.DayLocator(interval=xstep))
    axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axl.set_xlim(a, b)
    axl.set_xlabel(f"{a:%d %b %Y} – {b:%d %b %Y} (UTC), seed-0 onboard core run")
    plt.setp(ax.get_xticklabels(), visible=False)
    h = mark_handles(len(peaks), len(cat)) + [Line2D([], [], color=st.EDGE["rule"], lw=1.8, label="rule threshold"),
                                              Patch(fc=PINK, ec=PINKL, lw=0.9, label="onset ± 24 h (matching window)")]
    st.legend(fig, C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=3, fontsize=13)
    pd.DataFrame(rows).to_csv(SRC / f"{name}_alerts.csv", index=False)
    save(fig, name)


def case35():
    case_lanes(35, "2024-05-07", "2024-05-21", "case35")


def case28():
    case_lanes(28, "2023-12-30", "2024-01-09", "case28", xstep=1)


# ------------------------------------------------------------------ linear vs log
def raw_log():
    st.apply(C)
    d = pd.read_parquet(CORE / "core_ticks_always_on_rule.parquet")
    d["t"] = pd.to_datetime(d.t_end_ms, unit="ms")
    a, b = pd.Timestamp("2024-10-23"), pd.Timestamp("2024-10-28")
    w = d[(d.t > a) & (d.t <= b)]
    l = pd.read_csv(RES / "paper" / "labels_1018.csv", parse_dates=["onset_utc", "end_utc"])
    ons = l[(l.sat == "metop03") & (l.onset_utc > a) & (l.onset_utc < b)]
    cat = catalogue(a, b)
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 3.6), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.975, top=0.84, bottom=0.3, wspace=0.28)
    axs[0].plot(w.t, w.x, color=RAW, lw=0.9)
    axs[0].set_ylabel("Count rate (s$^{-1}$)")
    axs[0].set_title("Linear count rate", fontsize=C.title, pad=24)
    axs[1].plot(w.t, w.x, color=RAW, lw=0.9, label="15-min count rate")
    axs[1].fill_between(w.t, 10 ** (w.m - w.s), 10 ** (w.m + w.s), step="pre", color="#E3E5E8", lw=0, label="daily median ± MAD-based s")
    axs[1].plot(w.t, 10 ** w.m, color=st.BG_LINE, lw=1.6, ls="--", drawstyle="steps-pre", label="daily median 10$^m$")
    axs[1].plot(w.t, w.thr, color=st.EDGE["rule"], lw=2.0, drawstyle="steps-pre", label="rule threshold 10$^{m+0.5s}$")
    axs[1].set_yscale("log")
    axs[1].set_title("log scale with the daily background", fontsize=C.title, pad=24)
    for ax in axs:
        ax.set_xlim(a, b)
        ytxt, _ = _top(ax)
        for _, r in ons.iterrows():
            ax.axvline(r.onset_utc, color=TEXT, lw=1.2, ls="--")
            ax.text(r.onset_utc, ytxt, f"onset #{int(r.event_id)}", fontsize=C.annot - 1, va="bottom", ha="center")
        noaa_marks(ax, cat)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    hs = axs[1].get_legend_handles_labels()[0] + [Line2D([], [], color=TEXT, ls="--", lw=1.2, label="label onset")]
    if len(cat):
        hs.append(Line2D([], [], color=NOAA, ls="--", lw=1.2, label="NOAA SPE begin"))
    st.legend(fig, C, handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=6, fontsize=11, columnspacing=1.0)
    save(fig, "raw_log")

# ------------------------------------------------------------------ scoring rule on one real stretch, hand labels and the NOAA list
def noaa_scoring(a, b):
    """NOAA SPE 목록 채점(원고의 'NOAA SPE list' 채점, results/eval_1015/final_rows_1019.csv scoring c 와 같은 규칙):
    목록 begin(같은 begin 은 하나) ±24 h 안에서 경보 시작과 일대일(match.match_onsets), 목록에 end 가 없어 짝 없는 경보는 모두 FP.
    경보 = results/paper/review_1017/review_data.json final_seed0–2(수동 라벨 판정·사유 포함). 시험 기간 전체 TP/FP/FN 이
    final_rows_1019.csv(c) 와 같은지 확인한 뒤 [a, b] 의 경보별·NOAA 사건별 판정을 돌려준다."""
    import match
    from operating import prepare_refs
    rd = json.loads((RES / "paper" / "review_1017" / "review_data.json").read_text(encoding="utf-8"))
    period = (rd["COMMON"]["start"], rd["COMMON"]["end"])
    cat = match.catalogue_refs(pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")), 900_000).copy()
    cat["end_ms"] = np.nan
    cat, exc = prepare_refs(cat, period)
    assert len(cat) == 44 and len(exc) == 0
    on = cat.onset_ms.to_numpy(dtype=np.int64)
    fr = pd.read_csv(RES / "eval_1015" / "final_rows_1019.csv")
    fr = fr[(fr["where"] == "test") & (fr.scoring == "c")]
    ops = {"fsm": ("rule", "always-on rule"), "ai": ("tcn", "always-on TCN"), "gated": ("gated", "rule-gated TCN")}
    am, bm = a.value // 10**6, b.value // 10**6
    alerts, events = [], []
    for seed in (0, 1, 2):
        for m in rd["RUN_DATA"][f"final_seed{seed}_split"]["modes"]:
            k, op = ops[m["key"]]
            st_ = np.array([x["start"] for x in m["alerts"]], dtype=np.int64)
            assert ((st_ > period[0]) & (st_ <= period[1])).all()
            pairs = match.match_onsets(st_, on, int(match.TOL_H * match.H_MS))
            r = fr[(fr.op == op) & fr.seed.isin([seed, -1])].iloc[0]
            assert (len(pairs), len(st_) - len(pairs), len(on) - len(pairs)) == (r.n_tp, r.n_fp, r.n_fn), (seed, k)
            for i, x in enumerate(m["alerts"]):
                if x["end"] > am and x["start"] <= bm:
                    alerts.append({"seed": seed, "mode": k, "start": pd.to_datetime(x["start"], unit="ms"), "end": pd.to_datetime(x["end"], unit="ms"),
                                   "hand": x["verdict"], "hand_reason": x["reason"], "hand_event": x.get("ref"),
                                   "noaa": "TP" if i in pairs else "FP", "noaa_id": int(cat.ref_id[pairs[i]]) if i in pairs else None})
            got = set(pairs.values())
            for jj in np.flatnonzero((on > am) & (on <= bm)):
                events.append({"seed": seed, "mode": k, "noaa_id": int(cat.ref_id[jj]), "begin": pd.to_datetime(on[jj], unit="ms"),
                               "noaa": "TP" if jj in got else "FN"})
    return pd.DataFrame(alerts), pd.DataFrame(events)


def core_scoring(a, b, core):
    """원고 그림 3 의 판정. 경보 = 원고 탑재 코어 사본(results/paper_figs/_core, 시드 0: 창 비율 Rule·상시 TCN, v4 Rule-gated),
    짝짓기 = 경보 시작과 기준 시각을 ±24 h 안에서 일대일(match.match_onsets), 기준 = 시험 라벨 v2(labels_1018.csv metop03 onset)와
    NOAA 목록 begin(같은 begin 은 하나). 시험 기간 전체로 짝지은 뒤, 손라벨 기준 TP/FP 가 배포 표 결과(results/gaprule/rows_v4.csv,
    시드 0, 채점 h)와 같은지 확인하고 [a, b] 의 경보별·NOAA 사건별 판정을 돌려준다.
    review_data.json 에서는 시험 기간만 읽는다(그 안의 판정은 쓰지 않음)."""
    import match
    from operating import prepare_refs
    rd = json.loads((RES / "paper" / "review_1017" / "review_data.json").read_text(encoding="utf-8"))
    period = (rd["COMMON"]["start"], rd["COMMON"]["end"])                          # 시험 기간(ms) — 기간만 씀
    cat = match.catalogue_refs(pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")), 900_000).copy()
    cat["end_ms"] = np.nan
    cat, exc = prepare_refs(cat, period)
    assert len(cat) == 44 and len(exc) == 0
    non = cat.onset_ms.to_numpy(dtype=np.int64)
    lab = pd.read_csv(RES / "paper" / "labels_1018.csv", parse_dates=["onset_utc"])
    lab = lab[lab.sat == "metop03"].sort_values("onset_utc").reset_index(drop=True)
    hon = (lab.onset_utc.astype("int64") // 10**6).to_numpy(dtype=np.int64)
    v4 = pd.read_csv(RES / "gaprule" / "rows_v4.csv")
    v4 = v4[(v4.variant == "gaprule") & (v4.scoring == "h") & (v4.seed == 0)].set_index("op")
    opname = {"rule": "Rule, window", "tcn": "TCN, window", "gated": "rule-gated TCN"}
    tol = int(match.TOL_H * match.H_MS)
    am, bm = a.value // 10**6, b.value // 10**6
    alerts, events = [], []
    for k, d in core.items():
        f = d.state.eq("ALERT").to_numpy()
        tt = d.t_end_ms.to_numpy(dtype=np.int64)
        s_, e_ = np.flatnonzero(f & ~np.r_[False, f[:-1]]), np.flatnonzero(f & ~np.r_[f[1:], False])
        st_ = tt[s_]
        hp = match.match_onsets(st_, hon, tol)
        npairs = match.match_onsets(st_, non, tol)
        r = v4.loc[opname[k]]
        assert (len(hp), len(st_) - len(hp)) == (int(r.n_tp), int(r.n_fp)), (k, len(hp), len(st_) - len(hp), r.n_tp, r.n_fp)
        for i, (p_, q_) in enumerate(zip(s_, e_)):
            if tt[q_] > am and tt[p_] <= bm:
                alerts.append({"seed": 0, "mode": k, "start": pd.to_datetime(tt[p_], unit="ms"), "end": pd.to_datetime(tt[q_], unit="ms"),
                               "hand": "TP" if i in hp else "FP", "hand_reason": "", "hand_event": int(lab.event_id[hp[i]]) if i in hp else None,
                               "noaa": "TP" if i in npairs else "FP", "noaa_id": int(cat.ref_id[npairs[i]]) if i in npairs else None})
        got = set(npairs.values())
        for jj in np.flatnonzero((non > am) & (non <= bm)):
            events.append({"seed": 0, "mode": k, "noaa_id": int(cat.ref_id[jj]), "begin": pd.to_datetime(non[jj], unit="ms"),
                           "noaa": "TP" if jj in got else "FN"})
    return pd.DataFrame(alerts), pd.DataFrame(events)


def match_all():
    """2024-05-07 – 05-24, 수동 라벨 #35 와 NOAA 목록 #47·#48(같은 구간). 막대 = 시드 0 코어 실행(core_ticks_*) 경보 구간,
    글자 = 그 경보의 판정 '수동 라벨 (NOAA 목록)'. 판정은 같은 시드 0 코어 사본에서 계산(core_scoring).
    Rule 05-10 11:30: 라벨 기준은 창이 지난 뒤 시작한 경보(FP, 이벤트 #35 FN), NOAA 기준은 #47 begin 05-10 13:35 의 ±24 h 안(TP)."""
    st.apply(C)
    eid, a, b = 35, pd.Timestamp("2024-05-07"), pd.Timestamp("2024-05-24")
    e, peaks = label(eid)
    cat = catalogue(a, b)
    on = e.onset_utc
    lo, hi = on - pd.Timedelta(hours=24), on + pd.Timedelta(hours=24)
    lanes = [("rule", "always_on_rule"), ("tcn", "always_on_classifier"), ("gated", "gated")]
    core = {}
    for k, tag in lanes:
        d = pd.read_parquet(CORE / f"core_ticks_{tag}.parquet")
        d["t"] = pd.to_datetime(d.t_end_ms, unit="ms")
        core[k] = d
    al, ev = core_scoring(a, b, core)                                               # 판정도 같은 코어 사본에서(라벨 v2)
    a0, e0 = al[al.seed == 0].reset_index(drop=True), ev[ev.seed == 0]
    w = core["rule"][(core["rule"].t > a) & (core["rule"].t <= b)]
    fig = plt.figure(figsize=(12.2, 5.4))
    ax = fig.add_axes([0.09, 0.475, 0.875, 0.305])
    axl = fig.add_axes([0.09, 0.10, 0.875, 0.30], sharex=ax)
    ax.plot(w.t, w.x, color=RAW, lw=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Metop-C omni P6\n(counts s$^{-1}$)")
    nb = cat.sort_values("begin_utc").begin_utc
    nlo, nhi = nb.min() - pd.Timedelta(hours=24), nb.max() + pd.Timedelta(hours=24)     # NOAA begin ±24 h(두 begin 의 창을 합친 범위)
    for x_ in (ax, axl):
        x_.axvspan(nlo, nhi, color=NOAA, alpha=0.08, lw=0, zorder=-1)                   # 맨 뒤, 옅게
        x_.axvline(nlo, color=NOAA, alpha=0.35, lw=0.9, zorder=-0.5)
        x_.axvline(nhi, color=NOAA, alpha=0.35, lw=0.9, zorder=-0.5)
        x_.axvspan(lo, hi, color=PINK, lw=0, zorder=0)
        x_.axvline(lo, color=PINKL, lw=0.9, zorder=0.5)
        x_.axvline(hi, color=PINKL, lw=0.9, zorder=0.5)
    ax.set_xlim(a, b)
    label_marks(ax, e, peaks)
    noaa_marks(ax, cat, avoid=(e.onset_utc, e.end_utc))
    for t in nb:                                                                    # NOAA begin 을 경보 칸까지(경보 시작과 비교)
        axl.axvline(t, color=NOAA, lw=1.2, ls="--", zorder=0.6)
    rows = []
    for i, (k, tag) in enumerate(lanes):
        d = core[k]
        f = d.state.eq("ALERT").to_numpy()
        s_ = np.flatnonzero(f & ~np.r_[False, f[:-1]])
        e_ = np.flatnonzero(f & ~np.r_[f[1:], False])
        yy = 2 - i
        mine = a0[a0["mode"] == k].reset_index(drop=True)
        n = 0
        for p_, q_ in zip(s_, e_):
            t0, t1 = d.t.iat[p_], d.t.iat[q_]
            if t1 <= a or t0 > b:
                continue
            r = mine.iloc[n]
            n += 1
            assert r.start == t0, (k, r.start, t0)                                   # 코어 실행 = 채점에 쓴 시드 0 경보
            axl.add_patch(Rectangle((mdates.date2num(max(t0, a)), yy - 0.28), mdates.date2num(min(t1, b)) - mdates.date2num(max(t0, a)), 0.56,
                                    fc=st.FILL[k], ec=st.EDGE[k], lw=0.9))
            axl.plot([t0, t0], [yy - 0.38, yy + 0.38], color=TEXT, lw=1.6)            # 경보 시작
            x_txt = t0 + pd.Timedelta(hours=5) if (t1 - t0) > pd.Timedelta(days=2) else t1 + pd.Timedelta(hours=4)   # 긴 경보: 막대 안, 짧은 경보: 오른쪽
            tx = axl.text(x_txt, yy, f"{r.hand} ", fontsize=13, color=TEXT, va="center", ha="left", fontweight="bold")
            axl.annotate(f"({r.noaa})", xy=(1, 0.5), xycoords=tx, va="center", ha="left", fontsize=13, color=NOAA, fontweight="bold")
            rows.append({"mode": k, "alert_start": t0, "alert_end": t1, "hand": r.hand, "hand_reason": r.hand_reason, "noaa": r.noaa, "noaa_id": r.noaa_id})
        assert n == len(mine)
    axl.set_ylim(-0.6, 2.6)
    axl.set_yticks([2, 1, 0])
    axl.set_yticklabels([st.SHORT[k] for k, _ in lanes])
    axl.spines["left"].set_visible(False)
    axl.tick_params(axis="y", length=0)
    axl.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axl.set_xlim(a, b)
    axl.set_xlabel("2024 (UTC)")
    plt.setp(ax.get_xticklabels(), visible=False)
    h = mark_handles(len(peaks), len(cat), short=True) + [
        Patch(fc=PINK, ec=PINKL, lw=0.9, label="label onset ± 24 h"),
        Patch(fc=NOAA, alpha=0.08, ec=NOAA, lw=0.9, label="NOAA begin ± 24 h"),
        Line2D([], [], color=TEXT, lw=1.6, label="alert start"),
        Line2D([], [], ls="none", label=" "),
        Line2D([], [], ls="none", label="TP/FP: label verdict"),
        Line2D([], [], ls="none", label="(TP/FP): NOAA verdict")]
    lg = st.legend(fig, C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=5, fontsize=12, columnspacing=1.0, handletextpad=0.5)
    lg.get_texts()[-1].set_color(NOAA)
    SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SRC / "match_all_alerts.csv", index=False)
    al.to_csv(SRC / "match_all_alerts_seeds.csv", index=False)
    ev.to_csv(SRC / "match_all_noaa_events.csv", index=False)
    save(fig, "match_all")


# ------------------------------------------------------------------ development / test timeline
def data_timeline():
    """개발·시험 자료 기간(위성별 라벨 onset, NOAA 목록 begin). x 축은 2013 – 2027(2013 이전 여백 없음)."""
    sys.path.insert(0, str(((_EW / "sem2/outputs/paper/tables_figs"))))
    import numpy as np
    import pandas as pd
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    import paper_style as st

    class C(st.Ctx):
        def __init__(self):
            super().__init__("talk")
            self.title, self.axis, self.tick, self.legend, self.annot = 18, 16, 14, 14, 14
    ctx = C()
    st.apply(ctx)
    RED, PINK, GREY, EDGE, RAW = "#A6414D", "#F8EFF1", "#E6E7E9", "#9A9EA3", "#3C4043"
    lab = pd.read_csv(ACTA / "results" / "paper" / "labels_1018.csv", parse_dates=["onset_utc"])
    cat = pd.read_csv(ACTA / "results" / "paper" / "catalogue_1018.csv", parse_dates=["begin_utc"])
    D0, D1, T1 = pd.Timestamp("2013-01-01"), pd.Timestamp("2019-01-01"), pd.Timestamp("2026-10-01")
    sats = [("noaa15", "NOAA-15"), ("noaa18", "NOAA-18"), ("noaa19", "NOAA-19"), ("metop02", "Metop-A"), ("metop01", "Metop-B"), ("metop03", "Metop-C")]
    fig = plt.figure(figsize=(12.2, 4.3))
    ax = fig.add_axes([0.115, 0.11, 0.835, 0.70])
    n = len(sats)
    counts = {}
    for i, (s, nm) in enumerate(sats):
        y = n - i
        test = s == "metop03"
        a, b = (D1, T1) if test else (D0, D1)
        ax.add_patch(Rectangle((mdates.date2num(a), y - 0.32), mdates.date2num(b) - mdates.date2num(a), 0.64,
                               fc=PINK if test else GREY, ec=RED if test else EDGE, lw=1.0 if test else 0.6, zorder=1))
        on = lab[lab.sat == s].onset_utc
        on = on[(on >= a) & (on < b)]
        counts[s] = len(on)
        ax.vlines(on, y - 0.32, y + 0.32, color=RAW, lw=1.1, zorder=2)
        if test:
            ax.text(mdates.date2num(b) + 40, y, f"{len(on)}", va="center", ha="left", fontsize=15, fontweight="bold", color=RED)
        else:
            ax.text(mdates.date2num(b) + 40, y, f"{len(on)}", va="center", ha="left", fontsize=15, fontweight="bold", color=RAW)
    yl = n + 1
    cd, ct = cat[(cat.begin_utc >= D0) & (cat.begin_utc < D1)], cat[(cat.begin_utc >= D1) & (cat.begin_utc < T1)]
    ax.plot(cd.begin_utc, np.full(len(cd), yl), "v", color=NOAA, ms=7, mew=0)          # NOAA 표시는 다른 그림과 같은 초록
    ax.plot(ct.begin_utc, np.full(len(ct), yl), "v", color=NOAA, ms=7, mew=0)
    ax.text(mdates.date2num(D1) + 40, yl, f"{len(cd)}", va="center", ha="left", fontsize=15, fontweight="bold", color=RAW)
    ax.text(mdates.date2num(T1) + 40, yl, f"{len(ct)}", va="center", ha="left", fontsize=15, fontweight="bold", color=RED)
    ax.set_yticks(range(1, n + 2))
    ax.set_yticklabels([nm for _, nm in sats[::-1]] + ["NOAA SPE list"])
    ax.axvline(D1, color="#9A9EA3", lw=0.8, ls="--", zorder=0)
    ax.set_ylim(0.45, n + 1.55)
    ax.set_xlim(pd.Timestamp("2013-01-01"), pd.Timestamp("2027-03-01"))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2013, 2028, 2)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [Patch(fc=GREY, ec=EDGE, lw=0.6, label="Development"), Patch(fc=PINK, ec=RED, lw=1.0, label="Test (Metop-C)"),
         Line2D([], [], color=RAW, lw=1.2, label="Labeled event onset"),
         Line2D([], [], color=NOAA, marker="v", ls="none", ms=7)]
    from matplotlib.legend_handler import HandlerTuple
    st.legend(ax, ctx, handles=h, labels=["Development", "Test (Metop-C)", "Labeled event onset", "NOAA begin"],
              loc="lower left", bbox_to_anchor=(-0.01, 1.03), ncol=4, borderaxespad=0, fontsize=13,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
    for ext in EXTS:
        fig.savefig(OUT / f"data_timeline.{ext}", dpi=200)
    src = pd.DataFrame([{"row": nm, "count": counts[s], "kind": "labeled events"} for s, nm in sats] +
                       [{"row": "NOAA SPE list 2013–2018", "count": len(cd), "kind": "list entries", "distinct_begin": cd.begin_utc.nunique()},
                        {"row": "NOAA SPE list 2019-01–2026-09", "count": len(ct), "kind": "list entries", "distinct_begin": ct.begin_utc.nunique()}])
    SRC.mkdir(parents=True, exist_ok=True)
    src.to_csv(SRC / "data_timeline_counts.csv", index=False)
    plt.close(fig)
    print(src.to_string(index=False))



# ------------------------------------------------------------------ Rule 판정 원리: 단일 피크 이벤트 하나(배경선·임계·경보 시작/끝)
def rule_single(eid=34, pre=3.0, post=3.0, name="rule_single"):
    """수동 라벨 #eid(Metop-C, 피크 1개, 앞뒤 이벤트와 떨어짐, Rule TP) 구간.
    자료: core_ticks_always_on_rule.parquet(시드 무관 Rule 코어: x, m, s, thr, state). 배경 10^m 과 임계 10^(m+0.5s) 는 전날 하루로 정한
    값이라 하루마다 계단. 경보 구간 = state ALERT, 시작·끝 = 그 구간의 첫·마지막 tick."""
    st.apply(C)
    e, peaks = label(eid)
    a, b = e.onset_utc.normalize() - pd.Timedelta(days=pre), e.end_utc.normalize() + pd.Timedelta(days=post + 1)
    d = pd.read_parquet(CORE / "core_ticks_always_on_rule.parquet")
    d["t"] = pd.to_datetime(d.t_end_ms, unit="ms")
    w = d[(d.t > a) & (d.t <= b)].reset_index(drop=True)
    cat = catalogue(a, b)
    fig = plt.figure(figsize=(12.2, 5.0))
    ax = fig.add_axes([0.11, 0.28, 0.855, 0.47])
    axl = fig.add_axes([0.11, 0.11, 0.855, 0.09], sharex=ax)
    ax.plot(w.t, w.x, color=RAW, lw=0.6, zorder=2)
    ax.plot(w.t, 10 ** w.m, color=st.BG_LINE, lw=2.0, ls="--", drawstyle="steps-pre", zorder=3)
    ax.plot(w.t, w.thr, color=st.EDGE["rule"], lw=2.2, drawstyle="steps-pre", zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("Metop-C omni P6\n(counts s$^{-1}$)")
    ax.set_xlim(a, b)
    label_marks(ax, e, peaks, txt=False)
    noaa_marks(ax, cat, txt=False)
    ytxt, _ = _top(ax)
    ax.text(e.onset_utc, ytxt, "onset ", fontsize=C.annot, va="bottom", ha="right")        # onset·begin 이 가까워 좌우로 나눔
    ax.text(e.end_utc, ytxt, "end", fontsize=C.annot, va="bottom", ha="center")
    for t_ in cat.begin_utc:
        ax.text(t_, ytxt, " begin", fontsize=C.annot, va="bottom", ha="left", color=NOAA)
    f = w.state.eq("ALERT").to_numpy()
    s_ = np.flatnonzero(f & ~np.r_[False, f[:-1]])
    e_ = np.flatnonzero(f & ~np.r_[f[1:], False])
    rows = []
    for p_, q_ in zip(s_, e_):
        t0, t1 = w.t.iat[p_], w.t.iat[q_]
        axl.add_patch(Rectangle((mdates.date2num(t0), -0.3), mdates.date2num(t1) - mdates.date2num(t0), 0.6, fc=st.FILL["rule"], ec=st.EDGE["rule"], lw=0.9))
        ax.axvspan(t0, t1, color=st.FILL["rule"], alpha=0.35, lw=0, zorder=0)
        for t_, tx, ha in ((t0, " alert start", "left"), (t1, "alert end ", "right")):
            axl.axvline(t_, color=TEXT, lw=1.6)
            axl.text(t_, 0.42, tx, fontsize=13, ha=ha, va="bottom")
        rows.append({"event": eid, "alert_start": t0, "alert_end": t1})
    axl.set_ylim(-0.6, 1.2)
    axl.set_yticks([0])
    axl.set_yticklabels(["Rule"])
    axl.spines["left"].set_visible(False)
    axl.tick_params(axis="y", length=0)
    axl.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axl.set_xlabel(f"{e.onset_utc:%Y} (UTC)")
    plt.setp(ax.get_xticklabels(), visible=False)
    h = mark_handles(len(peaks), len(cat), short=True) + [
        Line2D([], [], color=st.BG_LINE, lw=2.0, ls="--", label="background 10$^m$ (previous UTC day)"),
        Line2D([], [], color=st.EDGE["rule"], lw=2.2, label="Rule threshold 10$^{m+0.5s}$"),
        Patch(fc=st.FILL["rule"], alpha=0.35, label="Rule alert")]
    st.legend(fig, C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=4, fontsize=12, columnspacing=1.0, handletextpad=0.5)
    SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SRC / f"{name}_alerts.csv", index=False)
    save(fig, name)


# ------------------------------------------------------------------ Rule / TCN 개념도(모식도 — 관측 자료 아님, 그림 안에 'schematic' 표시)
def concepts():
    st.apply(C)
    rng = np.random.default_rng(3)
    n = 160
    t = np.arange(n)
    bump = 1.3 * np.clip((t - 78) / 14, 0, 1) * np.exp(-np.clip(t - 92, 0, None) / 45)
    y = 0.12 * rng.standard_normal(n) + bump                                      # log 계수(모식)
    m, sd = 0.0, 0.12
    thr = m + 0.5 * 1.4826 * 0.2 + 0.25
    # Rule: 시계열 + 배경선 + 임계 + 연속 tick 조건
    fig = plt.figure(figsize=(6.0, 2.9))
    ax = fig.add_axes([0.05, 0.12, 0.92, 0.80])
    ax.plot(t, y, color=RAW, lw=1.1)
    ax.axhline(m, color=st.BG_LINE, lw=2.0, ls="--")
    ax.axhline(thr, color=st.EDGE["rule"], lw=2.2)
    above = y >= thr
    run = np.convolve(above.astype(int), np.ones(5, int), "full")[:n] == 5     # 5 tick 연속
    on = np.flatnonzero(run)
    a0 = on[0]
    off = a0 + np.flatnonzero(np.convolve((~above[a0:]).astype(int), np.ones(5, int), "full")[:n - a0] == 5)[0]
    ax.axvspan(a0, off, color=st.FILL["rule"], alpha=0.5, lw=0, zorder=0)
    ax.text(3, m - 0.36, "background (previous day)", fontsize=12, color=SUB, va="top",
            bbox=dict(fc="white", ec="none", pad=1.0))
    ax.text(3, thr + 0.07, "threshold", fontsize=12, color=st.EDGE["rule"], va="bottom")
    ax.annotate("above for N ticks\n→ alert", xy=(a0, thr + 0.05), xytext=(a0 - 52, 1.25), fontsize=12, ha="left",
                arrowprops=dict(arrowstyle="->", color=TEXT, lw=1.0))
    ax.text((a0 + off) / 2, -0.55, "alert", fontsize=13, ha="center", fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("time", fontsize=13); ax.set_ylabel("log count rate", fontsize=13)
    ax.set_ylim(-0.7, 1.6); ax.set_xlim(0, n - 1)
    ax.text(0.995, 0.98, "schematic", transform=ax.transAxes, ha="right", va="top", fontsize=11, color=SUB, style="italic")
    save(fig, "concept_rule")
    # TCN: 최근 입력 창 → 1-D temporal convolution(팽창) → 점수
    fig = plt.figure(figsize=(6.0, 2.9))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(-0.2, 12); ax.set_ylim(-0.25, 5.8); ax.axis("off")
    k = 16
    xs = np.linspace(0.4, 4.6, k)
    yy = y[64:64 + k * 2:2]                                                        # 모식 시계열의 상승 직전·초기
    yy = 0.6 + 0.55 * (yy - yy.min()) / (np.ptp(yy) + 1e-9)
    ax.add_patch(Rectangle((0.25, 0.35), 4.5, 1.1, fc=st.FILL["tcn"], ec=st.EDGE["tcn"], lw=1.0, alpha=0.45))
    ax.plot(xs, yy, color=RAW, lw=1.4, marker="o", ms=3)
    ax.text(2.5, 0.05, "recent count-rate window (input)", ha="center", va="center", fontsize=12)
    levels = [1.9, 2.8, 3.7, 4.6]
    node = {0: (xs, np.full(k, 1.5))}
    for li, yl in enumerate(levels):
        dil = 2 ** li
        ax.scatter(xs, np.full(k, yl), s=10, color=st.EDGE["tcn"], zorder=3)
        for j in range(k):
            for src_ in (j, j - dil):
                if src_ >= 0:
                    y0 = 1.5 if li == 0 else levels[li - 1]
                    ax.plot([xs[src_], xs[j]], [y0, yl], color=st.EDGE["tcn"], lw=0.5, alpha=0.5)
    ax.text(2.5, 5.15, "1-D temporal convolution (dilated)", ha="center", fontsize=12)
    ax.annotate("", xy=(7.3, 3.9), xytext=(4.8, 4.6), arrowprops=dict(arrowstyle="->", color=TEXT, lw=1.3))
    bw, bh = 0.8, 3.2
    ax.add_patch(Rectangle((7.4, 1.2), bw, bh, fc="white", ec=TEXT, lw=1.0))
    ax.add_patch(Rectangle((7.4, 1.2), bw, bh * 0.82, fc=st.FILL["tcn"], ec=st.EDGE["tcn"], lw=1.0))
    ax.text(7.8, 0.75, "event score\n(0–1)", ha="center", va="top", fontsize=12)
    ax.annotate("", xy=(9.7, 2.8), xytext=(8.35, 2.8), arrowprops=dict(arrowstyle="->", color=TEXT, lw=1.3))
    ax.text(10.75, 2.8, "high for\nseveral ticks\n→ alert", ha="center", va="center", fontsize=12)
    ax.text(11.9, 5.65, "schematic", ha="right", va="top", fontsize=11, color=SUB, style="italic")
    save(fig, "concept_tcn")


# ------------------------------------------------------------------ 배경 추정법 비교 막대(표 BG_COMPARE 와 같은 값)
BG_SHORT = {"fft": "FFT (1-min input)", "madlog": "log median/MAD", "mad": "median/MAD", "madloglag": "log, 1-day lag", "hilb": "Hilbert", "harm": "orbit harmonic",
            "comb": "orbit comb", "hilbloc": "Hilbert, recent", "gp": "periodic GP"}


def bg_bars():
    """results/bg_methods_1016/fsm_selected_eval.csv(basis hand, split, scoring h): 개발 OOF F1(막대)·평가 F1(점).
    FFT 도 함께 보인다: 1분 입력에서 궤도 주파수를 지운 입력(results/fft_orbit_1030, W3H30 + log median/MAD)을 빗금 막대로."""
    st.apply(C)
    d = pd.read_csv(RES / "bg_methods_1016" / "fsm_selected_eval.csv")
    d = d[(d.basis == "hand") & (d.setting == "split") & (d.scoring == "h")]
    t = d.pivot_table(index="method", columns="where", values="f1")
    o = pd.read_csv(RES / "fft_orbit_1030" / "selected_eval.csv")
    o = o[(o.channel == "op6orb_W3H30") & (o.method == "madlog") & (o.basis == "hand")].iloc[0]
    t.loc["fft", ["src", "test"]] = o.dev_h_f1, o.test_h_f1
    t = t.sort_values("src")
    fig = plt.figure(figsize=(6.6, 3.0))
    ax = fig.add_axes([0.27, 0.17, 0.70, 0.80])
    y = np.arange(len(t))
    sel = t.index == "madlog"
    ax.barh(y, t.src, 0.62, color=np.where(sel, st.FILL["gated"], "#CFCFCF"), ec=np.where(sel, st.EDGE["gated"], st.EDGE["rule"]), lw=0.8,
            label="dev. OOF F1")
    ax.patches[list(t.index).index("fft")].set_hatch("////")
    ax.plot(t.test, y, "o", color=TEXT, ms=6, label="Test F1")
    ax.set_yticks(y)
    ax.set_yticklabels([BG_SHORT[m] for m in t.index], fontsize=13)
    for lab, s_ in zip(ax.get_yticklabels(), sel):
        if s_:
            lab.set_fontweight("bold")
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("F1 (hand labels), Rule", fontsize=13)
    ax.tick_params(axis="x", labelsize=12)
    st.legend(ax, C, loc="lower right", fontsize=11.5)
    t.to_csv(SRC / "bg_bars.csv")
    save(fig, "bg_bars")


# ------------------------------------------------------------------ 채널 22개(개발 5기, 선형 median/MAD 단계), NOAA 목록·수동 라벨 두 기준
def channel_rank2():
    """results/rule_fsm_two_tables/fsm_f1_wide.csv(source all5): 각 기준으로 고르고 같은 기준으로 채점한 Rule F1
    (f1_catalogue_table_catalogue_scoring, f1_hand_table_hand_scoring). 개발 2013–2018 다섯 기 합산, 교차검증 아님."""
    st.apply(C)
    w = pd.read_csv(ACTA / "results" / "rule_fsm_two_tables" / "fsm_f1_wide.csv")
    w = w[w.source == "all5"].sort_values("f1_catalogue_table_catalogue_scoring", ascending=False).reset_index(drop=True)

    def nm(ch):
        if ch.startswith("omni"):
            return "omni " + ch.split("_")[1].upper()
        _, tel, c = ch.split("_")
        return f"{c.upper()} {tel[3:]}°"
    fig = plt.figure(figsize=(7.4, 3.6))
    ax = fig.add_axes([0.10, 0.27, 0.88, 0.62])
    x = np.arange(len(w))
    sel = (w.channel == "omni_p6").to_numpy()
    ax.bar(x - 0.2, w.f1_catalogue_table_catalogue_scoring, 0.4, color=NOAAL, ec=NOAA, lw=0.7, label="NOAA SPE list")
    ax.bar(x + 0.2, w.f1_hand_table_hand_scoring, 0.4, color="#CFCFCF", ec=st.EDGE["rule"], lw=0.7, label="hand labels")
    i6 = int(np.flatnonzero(sel)[0])
    ax.axvspan(i6 - 0.5, i6 + 0.5, color=PINK, ec=PINKL, lw=0.9, zorder=0)                  # 고른 채널
    ax.set_xticks(x)
    ax.set_xticklabels([nm(c) for c in w.channel], rotation=65, ha="right", fontsize=10.5)
    ax.get_xticklabels()[i6].set_fontweight("bold")
    ax.get_xticklabels()[i6].set_color(ACC)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Rule F1, development", fontsize=13)
    ax.tick_params(axis="y", labelsize=12)
    st.legend(fig, C, loc="upper right", bbox_to_anchor=(0.98, 0.99), ncol=2, fontsize=11.5)
    w.to_csv(SRC / "channel_rank2.csv", index=False)
    save(fig, "channel_rank2")


# ------------------------------------------------------------------ 최종 배경(log median/MAD)으로 22채널 Rule(results/bg_channel_1026)
def channel_rank_madlog():
    """results/bg_channel_1026/selected_eval.csv 의 madlog 행: 채널마다 개발 5기에서 그 기준으로 고른 설정(창·k·진입·해제)의 개발 F1.
    초록 = NOAA 목록 기준(basis catalogue, c 채점), 회색 = 수동 라벨 기준(basis hand, h 채점). omni P6 만 강조."""
    st.apply(C)
    d = pd.read_csv(RES / "bg_channel_1026" / "selected_eval.csv")
    d = d[d.method == "madlog"]
    w = d[d.basis == "catalogue"][["channel", "dev_c_f1", "test_c_f1"]].merge(d[d.basis == "hand"][["channel", "dev_h_f1", "test_h_f1"]], on="channel")
    assert len(w) == 22
    w = w.sort_values("dev_c_f1", ascending=False).reset_index(drop=True)

    def nm(ch):
        if ch.startswith("omni"):
            return "omni " + ch.split("_")[1].upper()
        _, tel, c = ch.split("_")
        return f"{c.upper()} {tel[3:]}°"
    fig = plt.figure(figsize=(7.4, 3.6))
    ax = fig.add_axes([0.125, 0.27, 0.86, 0.62])
    x = np.arange(len(w))
    i6 = int(np.flatnonzero(w.channel == "omni_p6")[0])
    ax.axvspan(i6 - 0.5, i6 + 0.5, color=PINK, ec=PINKL, lw=0.9, zorder=0)
    ax.bar(x - 0.2, w.dev_c_f1, 0.4, color=NOAAL, ec=NOAA, lw=0.7, label="NOAA SPE list")
    ax.bar(x + 0.2, w.dev_h_f1, 0.4, color="#CFCFCF", ec=st.EDGE["rule"], lw=0.7, label="hand labels")
    ax.set_xticks(x)
    ax.set_xticklabels([nm(c) for c in w.channel], rotation=65, ha="right", fontsize=10.5)
    ax.get_xticklabels()[i6].set_fontweight("bold")
    ax.get_xticklabels()[i6].set_color(ACC)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Rule F1, development\n(log median/MAD)", fontsize=12.5)
    ax.tick_params(axis="y", labelsize=12)
    st.legend(fig, C, loc="upper right", bbox_to_anchor=(0.98, 0.99), ncol=2, fontsize=11.5)
    w.to_csv(SRC / "channel_rank_madlog.csv", index=False)
    save(fig, "channel_rank_madlog")


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["goes24", "match_all", "data_timeline", "cases_tp", "mcu_cases_tp", "case35", "case28", "raw_log"]):
        globals()[n]()
