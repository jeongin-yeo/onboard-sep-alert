"""Draws case-study figures for the three final operating points (rule principle, example events, false-alarm kinds); with the argument `paper` it makes manuscript figures 2, 3 and 7.

사례 그림: 최종 운용점(창 비율 Rule, 창 비율 상시 TCN, Rule-gated TCN)의 경보로 그린다.
  rule_single_window  Rule 원리(deck_figs_base.rule_single 과 같은 그림, 사건 #34): 경보 구간만 창 비율 Rule 로
  rule_compare        같은 그림에 Rule 경보 줄 둘(코어 실행의 state, 배포 묶음의 기대 경보)
  fa_deck             오경보 세 종류,  match_all  경보·사건 매칭
  case_rule / case_tcn / case_gated  사례 둘을 나란히(pair, #58·#11)
경보 구간 = 배포 묶음의 기대 경보(data/bundles/final/{always_on_rule,always_on_classifier,gated}/expected_alerts.csv;
  시드 0 탑재 코어 출력). 시작 = 첫 ALERT tick, 끝 = 해제 tick(마지막 ALERT + 15분).
계수율·배경·임계 = core_ticks_always_on_rule.parquet(창 비율 Rule 도 같은 배경, k = 0.5 라 임계가 같음).
TP = 경보 시작이 라벨 onset ±24 h 안. Rule-gated 는 묶음의 기대 경보가 탑재 코어 사본의 경보와 같은지 확인한다(check_gated).
출력: outputs/deck/talk_class_1120/figs. `paper` 인자를 주면 원고 그림 2(deck_data)·3(deck_scoring)·7(deck_fa)만 그려
  outputs/paper/tables_figs/figs 로 복사한다.
Usage (from sem2/): python code/7_paper/13_deck_figures.py [paper]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "sem2/outputs/deck/talk_class_1120")
ACTA = (_EW / "sem2")
sys.path.insert(0, str(((_EW / "sem2/outputs/deck/talk_figs"))))
sys.path.insert(0, str(((_EW / "sem2/outputs/deck/talk_figs"))))
import deck_figs_base as F5  # noqa: E402
import deck_figs_onboard as F6  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

st = F5.st
OUT = HERE / "figs"
BUNDLE = {"rule": (_EW / "sem2/data/bundles/final/always_on_rule"), "tcn": (_EW / "sem2/data/bundles/final/always_on_classifier"),
          "gated": (_EW / "sem2/data/bundles/final/gated")}     # 세 운용점 모두 배포 묶음(v4, 통일 결측 규칙)
# 경보 줄·계수율 자료는 원고 그림과 같은 탑재 코어 사본(results/paper_figs/_core: 창 비율 Rule·상시 TCN, v4 Rule-gated)에서 읽는다.
# deck_figs_base.CORE 의 기본값(results/core_runs/source_data)은 Rule·상시 TCN 이 연속형 실행이라, 그대로 두면 연속형 운용점이 그려진다.
import core_copies  # noqa: E402
F5.CORE = core_copies.prepare()
OUT.mkdir(parents=True, exist_ok=True)
PAPER_FIGS = ACTA / "outputs" / "paper" / "tables_figs" / "figs"


def base():
    return pd.read_parquet(F5.CORE / "core_ticks_always_on_rule.parquet")


def alert_mask(t_ms, k):
    ea = pd.read_csv(BUNDLE[k] / "expected_alerts.csv")
    f = np.zeros(len(t_ms), bool)
    for a, b in zip(ea.start_t_end_ms, ea.end_t_end_ms):
        f |= (t_ms >= a) & (t_ms < b)
    return f, len(ea)


def check_gated():
    d = pd.read_parquet(F5.CORE / "core_ticks_gated.parquet")
    f, n = alert_mask(d.t_end_ms.to_numpy(), "gated")
    assert (f == d.state.eq("ALERT").to_numpy()).all(), "묶음 기대 경보와 탑재 코어 사본의 Rule-gated 경보가 다름"
    print("gated alerts", n)


def n_rule():
    """Rule 경보 수(시험 채점 results/gaprule/rows_v4.csv 의 TP + FP) — 묶음의 기대 경보 수와 대조하는 데 쓴다."""
    r = pd.read_csv(ACTA / "results" / "gaprule" / "rows_v4.csv")
    r = r[(r.op == "Rule, window") & (r.scoring == "h")].iloc[0]
    return int(r.n_tp + r.n_fp)


def ops():
    d = base()
    t = d.t_end_ms.to_numpy()
    out = {}
    for k in ("rule", "tcn", "gated"):
        f, n = alert_mask(t, k)
        out[k] = pd.DataFrame({"t": pd.to_datetime(t, unit="ms"), "x": d.x, "thr": d.thr, "alert": f})
        print(k, "alerts", n)
    return out


def rule_single_window():
    d = base()
    f, n = alert_mask(d.t_end_ms.to_numpy(), "rule")
    assert n == n_rule(), (n, n_rule())
    d = d.copy()
    d["state"] = np.where(f, "ALERT", "QUIET")
    with tempfile.TemporaryDirectory() as tmp:
        d.to_parquet(Path(tmp) / "core_ticks_always_on_rule.parquet")
        core0, out0 = F5.CORE, F5.OUT
        F5.CORE, F5.OUT = Path(tmp), OUT
        try:
            F5.rule_single(eid=34, name="rule_single_window")
        finally:
            F5.CORE, F5.OUT = core0, out0


def rule_compare(eid=2, pre=1.0, post=-0.5, name="rule_compare"):
    """rule_single 과 같은 그림에 경보 줄 두 개 — '5 consecutive' 줄 = 코어 실행 파일의 state 열, 'window' 줄 = 배포 묶음의 기대 경보.
    아래 실행부는 사건 #34(2024-03, 큰 사건)로 그린다 — 연속형만 놓치고 창 비율이 잡는 사건들은 모두 작아(세기 1.1–1.5)
    그림에서 잘 안 보인다. 기본값 eid=2 가 그런 사건 하나다."""
    st.apply(F5.C)
    e, peaks = F5.label(eid)
    a, b = e.onset_utc.normalize() - pd.Timedelta(days=pre), e.end_utc.normalize() + pd.Timedelta(days=post + 1)
    d = base()
    d["t"] = pd.to_datetime(d.t_end_ms, unit="ms")
    win, n = alert_mask(d.t_end_ms.to_numpy(), "rule")
    assert n == n_rule(), (n, n_rule())
    d["cons"], d["win"] = d.state.eq("ALERT").to_numpy(), win
    op = json.loads((ACTA / "results" / "operating_points.json").read_text(encoding="utf-8"))["rule"]   # 창·비율은 운용점 파일에서
    nw, pc = int(op["T"]) // 15, round(100 * op["q"])
    d["frac"] = (d.x >= d.thr).astype(float).rolling(nw, min_periods=nw).mean()      # 최근 진입 창 중 임계 위 비율(그림용)
    w = d[(d.t > a) & (d.t <= b)].reset_index(drop=True)
    cat = F5.catalogue(a, b)
    fig = plt.figure(figsize=(12.2, 5.6))
    ax = fig.add_axes([0.15, 0.47, 0.815, 0.32])
    axf = fig.add_axes([0.15, 0.27, 0.815, 0.15], sharex=ax)
    axl = fig.add_axes([0.15, 0.10, 0.815, 0.13], sharex=ax)
    axf.plot(w.t, 100 * w.frac, color=st.EDGE["rule"], lw=1.8, drawstyle="steps-pre")
    axf.axhline(pc, color=F5.ACC, lw=1.2, ls="--")
    axf.text(1.005, pc, f"{pc} %", transform=axf.get_yaxis_transform(), va="center", ha="left", fontsize=12, color=F5.ACC)
    axf.set_ylim(0, 100)
    axf.set_yticks([0, 50, 100])
    axf.set_ylabel(f"last {op['T'] / 60:g} h\nabove (%)", fontsize=12)
    plt.setp(axf.get_xticklabels(), visible=False)
    ax.plot(w.t, w.x, color=F5.RAW, lw=0.6, zorder=2)
    ax.plot(w.t, 10 ** w.m, color=st.BG_LINE, lw=2.0, ls="--", drawstyle="steps-pre", zorder=3)
    ax.plot(w.t, w.thr, color=st.EDGE["rule"], lw=2.2, drawstyle="steps-pre", zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("Metop-C omni P6\n(counts s$^{-1}$)")
    ax.set_xlim(a, b)
    F5.label_marks(ax, e, peaks, txt=False)
    F5.noaa_marks(ax, cat, txt=False)
    ytxt, _ = F5._top(ax)
    ax.text(e.onset_utc, ytxt, "onset ", fontsize=F5.C.annot, va="bottom", ha="right")
    ax.text(e.end_utc, ytxt, "end", fontsize=F5.C.annot, va="bottom", ha="center")
    rows = []
    for yy, col, lab in ((1, "cons", "5 consecutive"), (0, "win", "window (final)")):
        f = w[col].to_numpy()
        s_ = np.flatnonzero(f & ~np.r_[False, f[:-1]])
        e_ = np.flatnonzero(f & ~np.r_[f[1:], False])
        for p_, q_ in zip(s_, e_):
            t0, t1 = w.t.iat[p_], w.t.iat[q_]
            axl.add_patch(Rectangle((mdates.date2num(t0), yy - 0.3), mdates.date2num(t1) - mdates.date2num(t0), 0.6,
                                    fc=st.FILL["rule"], ec=st.EDGE["rule"], lw=0.9))
            if col == "win":
                ax.axvspan(t0, t1, color=st.FILL["rule"], alpha=0.35, lw=0, zorder=0)
            rows.append({"event": eid, "rule": col, "alert_start": t0, "alert_end": t1})
        on = e.onset_utc
        sa = w.t.iloc[s_]
        hit = bool(((sa >= on - pd.Timedelta(hours=24)) & (sa <= on + pd.Timedelta(hours=24))).any())
        axl.text(1.005, yy, "TP" if hit else "FN", va="center", ha="left", fontsize=13, fontweight="bold",
                 color=F5.TEXT if hit else F5.ACC, transform=axl.get_yaxis_transform())
    axl.set_ylim(-0.6, 1.6)
    axl.set_yticks([0, 1])
    axl.set_yticklabels(["Rule, window (final)", "Rule, 5 consecutive"], fontsize=12)
    axl.spines["left"].set_visible(False)
    axl.tick_params(axis="y", length=0)
    axl.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axl.set_xlabel(f"{e.onset_utc:%Y} (UTC)")
    plt.setp(ax.get_xticklabels(), visible=False)
    h = F5.mark_handles(len(peaks), len(cat), short=True) + [
        Line2D([], [], color=st.BG_LINE, lw=2.0, ls="--", label="background 10$^m$ (previous UTC day)"),
        Line2D([], [], color=st.EDGE["rule"], lw=2.2, label="Rule threshold 10$^{m+0.5s}$"),
        Patch(fc=st.FILL["rule"], alpha=0.35, label="Rule alert (window)")]
    st.legend(fig, F5.C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=4, fontsize=12, columnspacing=1.0, handletextpad=0.5)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}_alerts.csv", index=False)
    for fmt in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{fmt}", dpi=200)
    plt.close(fig)
    print(name, rows)


def pair(spec, lanes, name, show_thr, cores):
    """사례 둘을 나란히 그린다(위: 계수율, 아래: 운용점별 경보 줄과 시드 0 의 TP/FN).
    시드 일치 확인(F6.seeds 에서 세 시드 모두 검출 ⇔ 시드 0 TP)은 Rule-gated 줄에만 한다."""
    st.apply(F6.C)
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
        r = F6.seeds(eid)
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
        F5.label_marks(ax, e, peaks, txt=False)
        sub = f"NOAA {int(cat.max_pfu.max()):,} pfu" if len(cat) else "not in NOAA SPE list"   # 패널 제목에는 목록 이름을 쓴다
        hits = {}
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
            if k == "gated":
                assert (int(r[F6.SEED_COL[k]]) == 3) == hit, (eid, k)
            hits[k] = hit
            rows.append({"event": eid, "mode": k, "seed0_tp": hit})
            axl.text(1.02, yy, "TP" if hit else "FN", va="center", ha="left", fontsize=11, fontweight="bold",
                     color=F5.TEXT if hit else F5.ACC, transform=axl.get_yaxis_transform())
        ttl = title(hits) if callable(title) else title
        ax.set_title(f"{ttl}\n#{eid} · {sub}", fontsize=11, loc="left", pad=12)
        axl.set_ylim(-0.6, nl - 0.4)
        axl.set_yticks(range(nl))
        axl.set_yticklabels([{"gated": "Rule-gated\nTCN"}.get(k, st.SHORT[k]) for k in lanes[::-1]] if j == 0 else [], fontsize=10.5)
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
    st.legend(fig, F6.C, handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=len(h), fontsize=9.5, columnspacing=1.0,
              handletextpad=0.4, frameon=False)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    for fmt in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{fmt}", dpi=220)
    plt.close(fig)
    print(name, rows)


def match_all_deck():
    """경보·사건 매칭 그림(deck_figs_base.match_all 그대로 — 같은 자료·같은 막대·같은 판정). 줄 이름만
    'Rule-gated TCN' 으로 바꾼다. 출력 figs/match_all.png, 그림 자료는 figs/source_match_all(F5 의 기본 source_data 는 건드리지 않음)."""
    keep = dict(st.SHORT)
    out0, src0 = F5.OUT, F5.SRC
    st.SHORT["gated"] = "Rule-gated\nTCN"   # 다른 그림과 같은 표기(소문자 g)
    F5.OUT, F5.SRC = OUT, OUT / "source_match_all"
    try:
        F5.match_all()
    finally:
        st.SHORT.clear()
        st.SHORT.update(keep)
        F5.OUT, F5.SRC = out0, src0


def fa_deck(cores, name="fa_deck", fs=1.0, exts=("png", "svg"), legend="bottom", layout="row"):
    """오경보 세 종류를 사례 그림(pair)과 같은 모양으로:
    계수율·Rule 임계, 라벨 onset/end 점선, onset ± 24 h 분홍, NOAA begin, 라벨 peak ▼, 운용점마다 경보 줄 하나에 TP/FP.
    경보 = 배포 묶음 기대 경보(pair 와 같은 목록), 판정 = 06_fp_breakdown.py 의 fp_breakdown.csv(경보 시작이 같은지 확인).
    legend="top": 원고 그림 2·3 처럼 범례를 위쪽 테두리 상자에(▼ 표시 둘도 범례에). 기본값은 아래, 테두리 없음.
    layout = "row"(기본) | "vertical" | "stack" | "row3" — 아래 주석."""
    import copy
    ctx = copy.copy(F6.C)                      # 원고용은 글씨를 fs 배(모양·배치는 그대로)
    for k_ in ("title", "axis", "tick", "legend", "annot"):
        setattr(ctx, k_, getattr(F6.C, k_) * fs)
    st.apply(ctx)
    SRC = ((_EW / "sem2/results/paper_figs"))
    lab = pd.read_csv(F5.RES / "paper" / "labels_1018.csv", parse_dates=["onset_utc", "end_utc"])
    lab = lab[lab.sat == "metop03"]
    OPS = {"rule": "Rule, fraction of window", "tcn": "Always-on TCN", "gated": "Rule-gated TCN"}
    lanes = ["rule", "tcn", "gated"]
    al, fps = {}, {}
    for k in lanes:
        d = cores[k]
        f = d.alert.to_numpy()
        s_, e_ = np.flatnonzero(f & ~np.r_[False, f[:-1]]), np.flatnonzero(f & ~np.r_[f[1:], False])
        al[k] = pd.DataFrame({"start": d.t.to_numpy()[s_], "end": d.t.to_numpy()[e_]})
        fall = pd.read_csv(SRC / "fp_breakdown.csv", parse_dates=["alert_utc"])
        fps[k] = set(fall[fall.op == OPS[k]].alert_utc)
        assert fps[k] <= set(al[k].start), k                       # 원고 판정의 FP 경보 = 이 경보 목록(시드 0)
    print("rule FP", len(fps["rule"]), sorted(fps["rule"]), flush=True)          # 라벨 v2 에서 6개
    d = cores["rule"]
    cases = [("(a) Released and raised again", "2023-05-05", "2023-05-14", 2),
             ("(b) Alert shortly after the event end", "2024-09-13", "2024-09-27", 2),   # 공통 격자 운용점에는 '늦은 첫 경보'가 세 방식 모두 없어 '사건 끝 뒤 경보' 사례를 쓴다. #35 는 그림 3(채점 예시)과 같은 경보라 #42(Rule-gated)를 쓴다
             ("(c) No labeled event", "2026-01-31", "2026-02-05", 1)]   # Rule 의 유일한 라벨 밖 경보를 좁은 창으로(라벨 밖 경보 다섯 중 3 h 중앙값 상승이 가장 큼)
    nl = len(lanes)
    top = legend == "top"
    # layout="row"(기본): 세 사례를 가로로 나란히(폭 12.2 in 의 넓은 판).
    # layout="vertical": 세 사례를 위아래로, 2단 원고의 단 폭(3.54 in)을 인쇄 크기 그대로 그려 fs 가 곧 인쇄 pt 배율.
    #   사례마다 축 이름·경보 줄 이름을 따로 붙인다.
    # layout="stack": 세 사례를 위아래로 쌓되 사례마다 2단 글 폭(7.22 in)을 인쇄 크기로, 판정은 그림 3 처럼 막대 안에,
    #   제목은 한 줄, 경보 줄 이름도 한 줄, 범례는 위 한 줄.
    # layout="row3": 세 사례를 한 줄에 나란히, 2단 글 폭(7.22 in)을 인쇄 크기로 그려 글씨는 stack 과 같은 fs(인쇄 pt 그대로).
    #   경보 줄 이름·y 축 이름·y 눈금은 첫 사례에만(세 사례 y 범위를 같게), 제목은 종류 한 줄 + 사건·연도 한 줄.
    #   높이 약 2.6 in(stack 6.3 in 의 약 40 %).
    stack = layout == "stack"
    row3 = layout == "row3"
    vert = layout in ("vertical", "stack")                                  # 사례마다 축 이름·줄 이름, 글씨는 fs 가 곧 인쇄 pt 배율
    tfs = fs if (vert or row3) else 1.0                                     # 눈금 글씨(row 는 9.5 고정 그대로)
    TICK3 = {"(a)": ["2023-05-06", "2023-05-09", "2023-05-12"], "(b)": ["2024-09-15", "2024-09-19", "2024-09-23"],
             "(c)": ["2026-02-01", "2026-02-02", "2026-02-03", "2026-02-04"]}
    if row3:
        W, L, G, R = 7.22, 1.02, 0.12, 0.06                                 # 그림 폭, 왼쪽(줄 이름·축 이름), 사례 사이, 오른쪽(인치)
        AW = (W - L - 2 * G - R) / 3
        B0, lane_h, GAP, CA, TT, LT = 0.24, 0.16 * nl, 0.03, 0.95, 0.44, 0.30     # TT 0.44: 제목이 모두 한 줄일 때의 높이
        fig = plt.figure(figsize=(W, LT + TT + CA + GAP + lane_h + B0))
        H = fig.get_figheight()
        slots = [((L + j * (AW + G)) / W, B0 / H) for j in range(3)]
    elif vert:
        if stack:
            W, L, AW = 7.22, 1.02, 5.90
            B0, lane_h, GAP, CA, TT, SP, LT = 0.22, 0.17 * nl, 0.03, 0.85, 0.27, 0.10, 0.32
        else:
            W, L, AW = 3.54, 0.66, 2.60                                     # 그림 폭, 왼쪽 여백(줄 이름·축 이름), 축 폭(인치)
            # 2단 원고의 단 하나(그림 + 캡션)에 들어가게 높이 약 7 in 이하: x 축 이름(연도)은 제목 둘째 줄로
            B0, lane_h, GAP, CA, TT, SP, LT = 0.24, 0.21 * nl, 0.04, 0.74, 0.44, 0.06, 0.50   # 눈금, 경보 줄, 틈, 계수율 축, 제목, 사례 사이, 위 범례
        CB = B0 + lane_h + GAP + CA + TT + SP                               # 사례 하나의 높이
        fig = plt.figure(figsize=(W, LT + 3 * CB))
        H = fig.get_figheight()
        slots = [(L / W, (H - LT - (j + 1) * CB + B0) / H) for j in range(3)]
    else:
        B0, LT = (0.62, 0.80) if top else (0.98, 0.0)                     # 아래 여백(눈금·축 이름 + 아래 범례), 위 범례 자리(인치)
        fig = plt.figure(figsize=(12.2, B0 + 0.27 * nl + 0.06 + 1.6 + 0.6 + LT))     # 높이 = 아래 여백 + 경보 줄 + 틈 + 계수율 축 + 제목 + 위 범례
        H = fig.get_figheight()
        lane_h, GAP, CA = 0.27 * nl, 0.06, 1.6
        slots = [(x0, B0 / H) for x0 in (0.085, 0.395, 0.705)]
    aw = AW / W if (vert or row3) else 0.27
    rows, any_cat, cas = [], False, []
    for j, ((title, a, b, step), (x0, y0)) in enumerate(zip(cases, slots)):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        axl = fig.add_axes([x0, y0, aw, lane_h / H])
        ax = fig.add_axes([x0, y0 + lane_h / H + GAP / H, aw, CA / H], sharex=axl)
        w = d[(d.t > a) & (d.t <= b)]
        ax.plot(w.t, w.x, color=F5.RAW, lw=0.45)
        ax.plot(w.t, w.thr, color=st.EDGE["rule"], lw=1.3, drawstyle="steps-pre")
        ax.set_yscale("log")
        ax.tick_params(axis="y", labelsize=9.5 * tfs)
        if j == 0 or vert:
            ax.set_ylabel("omni P6\n(counts s$^{-1}$)", fontsize=10.5 * fs)
        ev = lab[(lab.end_utc > a) & (lab.onset_utc < b)]
        for _, e in ev.iterrows():
            on = e.onset_utc
            for x_ in (ax, axl):
                x_.axvspan(on - pd.Timedelta(hours=24), on + pd.Timedelta(hours=24), color=F5.PINK, lw=0, zorder=0)
            _, peaks = F5.label(int(e.event_id))
            F5.label_marks(ax, e, peaks, txt=False)
        ax.set_xlim(a, b)
        cat = F5.catalogue(a, b)
        any_cat = any_cat or len(cat) > 0
        F5.noaa_marks(ax, cat, txt=False)
        if len(ev):
            e = ev.iloc[0]
            # NOAA 표기는 창이 아니라 사건 구간(onset − 24 h ~ end)으로 정한다 — (b) 처럼 창에 사건 끝만 보이면 'not in NOAA list' 로 잘못 나온다
            catE = F5.catalogue(e.onset_utc - pd.Timedelta(hours=24), e.end_utc)
            sub = f"#{int(e.event_id)} · " + (f"NOAA {int(catE.max_pfu.max()):,} pfu" if len(catE) else "not in NOAA SPE list")
        else:
            sub = "in NOAA SPE list" if len(cat) else "not in NOAA SPE list"   # 패널 제목은 목록 이름(범례만 약어)
        if title.startswith("(c)"):                                       # (c) 는 라벨 사건이 없는 구간이어야 함
            assert len(ev) == 0, "(c) 창 안에 라벨 사건이 있음"
        if row3:                                                          # 종류(긴 것은 두 줄) 위, 사건·연도는 그 아래 눈금 크기 한 줄
            cas.append(ax)
            ax.annotate(f"{sub} · {a.year} (UTC)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 9), textcoords="offset points",
                        fontsize=9.5 * fs, color=F5.TEXT, va="bottom", ha="left")
            ax.set_title(title, fontsize=11 * fs, loc="left", pad=9 + 9.5 * fs * 1.25 + 2)   # 제목은 한 줄: 가장 긴 (b) 제목 폭 1.83 in < 다음 사례까지 2.09 in
        else:
            ax.set_title(f"{title}" + (" · " if stack else "\n") + f"{sub}" + (f" · {a.year} (UTC)" if vert else ""), fontsize=11 * fs,
                         loc="left", pad=9 if vert else 12)
        for i, k in enumerate(lanes):
            yy = nl - 1 - i
            A = al[k]
            V = A[(A.end > a) & (A.start <= b)].reset_index(drop=True)
            for n_, r in V.iterrows():
                assert a <= r.start and r.end <= b, (title, k, r.start, r.end)   # 막대가 창 끝에서 끊기지 않게(창이 경보 전체를 담아야 함)
                t0, t1 = max(r.start, a), min(r.end, b)
                axl.add_patch(Rectangle((mdates.date2num(t0), yy - 0.32), mdates.date2num(t1) - mdates.date2num(t0), 0.64,
                                        fc=st.FILL[k], ec=st.EDGE[k], lw=0.8))
                isfp = r.start in fps[k]
                nxt = V.start.iat[n_ + 1] if n_ + 1 < len(V) else None
                room = (b - a) * 0.085                                         # 글자 폭(축 폭의 약 8.5 %)
                if stack or row3:                                              # 그림 3 처럼 막대 안 왼쪽에, 막대가 짧으면 막대 뒤에
                    inside = (t1 - t0 > (b - a) * 0.045) if stack else ((t1 - t0) / (b - a) * AW > 0.24)   # row3: 막대가 글자(약 0.2 in)보다 길 때
                    xt, ha = (t0 + (b - a) * 0.006, "left") if inside else (t1 + (b - a) * 0.006, "left")
                else:
                    inside = nxt is not None and nxt - t1 < room and t1 - t0 > room
                    xt, ha = (t1 - (b - a) * 0.008, "right") if inside else (t1 + (b - a) * 0.012, "left")
                axl.text(xt, yy, "FP" if isfp else "TP", fontsize=10 * fs, fontweight="bold", ha=ha, va="center",
                         color=F5.ACC if isfp else F5.TEXT, clip_on=False)            # row: 판정은 막대 끝에, 다음 막대와 겹치면 막대 안 끝
                rows.append({"panel": title[:3], "mode": k, "alert_start": r.start, "alert_end": r.end, "verdict": "FP" if isfp else "TP"})
        axl.set_ylim(-0.6, nl - 0.4)
        axl.set_yticks(range(nl))
        axl.set_yticklabels([{"gated": "Rule-gated TCN" if (stack or row3) else "Rule-gated\nTCN"}.get(k, st.SHORT[k]) for k in lanes[::-1]]
                            if j == 0 or vert else [], fontsize=10.5 * fs)
        axl.spines["left"].set_visible(False)
        axl.tick_params(axis="y", length=0)
        axl.tick_params(axis="x", labelsize=9.5 * tfs)
        if row3:
            axl.xaxis.set_major_locator(FixedLocator([mdates.date2num(pd.Timestamp(x_)) for x_ in TICK3[title[:3]]]))
        else:
            axl.xaxis.set_major_locator(mdates.DayLocator(interval=step))
        axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axl.set_xlim(a, b)
        if not (vert or row3):
            axl.set_xlabel(f"{a.year} (UTC)", fontsize=10.5 * fs)
        plt.setp(ax.get_xticklabels(), visible=False)
        if vert or row3:                                                      # ▼ 표시(공용 함수의 ms 9)도 글씨처럼 fs 배
            for ln in ax.get_lines():
                if ln.get_marker() == "v":
                    ln.set_markersize(9 * fs)
    if row3:                                                             # 세 사례 y 범위를 같게, y 눈금 글씨는 첫 사례에만
        lo, hi = min(x_.get_ylim()[0] for x_ in cas), max(x_.get_ylim()[1] for x_ in cas)
        for j_, x_ in enumerate(cas):
            x_.set_ylim(lo, hi)
            if j_:
                x_.tick_params(axis="y", labelleft=False)
    h = [Line2D([], [], color=F5.TEXT, ls="--", lw=1.0, label="label onset / end"),
         Patch(fc=F5.PINK, ec=F5.PINKL, lw=0.8, label="onset ± 24 h")]
    if any_cat:
        h.append(Line2D([], [], color=F5.NOAA, ls="--", lw=1.0, label="NOAA begin"))
    h.append(Line2D([], [], color=st.EDGE["rule"], lw=1.3, label="Rule threshold"))
    if top:                                                              # 그림 3(match_all)과 같은 위쪽 테두리 상자, 열 우선 두 줄
        h = F5.mark_handles(1, any_cat, short=True) + [Patch(fc=F5.PINK, ec=F5.PINKL, lw=0.8, label="label onset ± 24 h"),
                                                        Line2D([], [], color=st.EDGE["rule"], lw=1.3, label="Rule threshold")]
        if vert or row3:
            for hh in h:
                if isinstance(hh, Line2D) and hh.get_marker() == "v":
                    hh.set_markersize(9 * fs)
        st.legend(fig, ctx, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=len(h) if (stack or row3) else 2 if vert else (len(h) + 1) // 2,
                  fontsize=9.5 * fs, columnspacing=0.9 if (vert or row3) else 1.2, handletextpad=0.5)
    else:
        st.legend(fig, ctx, handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=len(h), fontsize=9.5 * fs, columnspacing=1.0,
                  handletextpad=0.4, frameon=False)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    for fmt in exts:
        fig.savefig(OUT / f"{name}.{fmt}", dpi=220)
    plt.close(fig)
    print(name, rows)


def spec():
    """사례 둘의 구간. 첫째 = 여러 첨두 사건 #58. 둘째 = 창 비율 Rule 이 놓치고 TCN·Rule-gated 가 잡는 작은 사건 가운데
    작은 사건 그림(07_figures.py small)과 같은 #11(2022-07)(후보 #11·#14·#19·#35)."""
    e, _ = F5.label(11)
    a = e.onset_utc.normalize() - pd.Timedelta(days=2)
    t = lambda h: "Small rise, Rule misses" if not h["rule"] else "Small rise"
    return [(58, "2025-11-08", "2025-11-19", "Multi-peak event", 3), (11, a, a + pd.Timedelta(days=7), t, 2)]


def paper():
    """원고 그림 2(deck_data = data_timeline)·그림 3(deck_scoring = match_all)·그림 7(deck_fa = fa_deck)을 그려
    outputs/paper/tables_figs/figs 로 복사한다(png, pdf)."""
    import shutil
    check_gated()
    cores = ops()
    exts0 = F5.EXTS
    F5.EXTS = ("png", "svg", "pdf")                 # 투고 규정(선·이미지 섞인 그림 500 dpi 이상) — 원고는 벡터 PDF(글꼴 내장 Type 42)를 쓴다
    try:
        fa_deck(cores, fs=1.35, exts=F5.EXTS)       # 원고 그림 7: 0.95 textwidth 로 줄여 넣어 인쇄 글씨 약 8 pt
        match_all_deck()
        out0, src0 = F5.OUT, F5.SRC                 # 그림 2(deck_data = 개발·시험 자료): 같은 함수로, 출력만 OUT 으로
        F5.OUT, F5.SRC = OUT, OUT / "source_data_timeline"
        try:
            F5.data_timeline()
        finally:
            F5.OUT, F5.SRC = out0, src0
    finally:
        F5.EXTS = exts0
    for src, dst in (("match_all", "deck_scoring"), ("fa_deck", "deck_fa"), ("data_timeline", "deck_data")):
        for ext in ("png", "pdf"):
            shutil.copy2(OUT / f"{src}.{ext}", PAPER_FIGS / f"{dst}.{ext}")
        print("paper fig", dst, "<-", src)


if __name__ == "__main__" and sys.argv[1:] == ["paper"]:
    paper()
elif __name__ == "__main__":
    check_gated()
    rule_single_window()
    rule_compare(eid=34)
    cores = ops()
    fa_deck(cores)
    match_all_deck()
    sp = spec()
    pair(sp, ["rule"], "case_rule", True, cores)
    pair(sp, ["rule", "tcn"], "case_tcn", False, cores)
    pair(sp, ["rule", "tcn", "gated"], "case_gated", False, cores)
