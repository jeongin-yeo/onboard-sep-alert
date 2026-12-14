"""Draws the manuscript and supplement figures (PDF/PNG plus source-data CSV) from the stored seed-0 onboard-core runs; nothing is recomputed.

본문·Supplement 그림. 새 계산 없음: 저장된 탑재 코어 실행과 code/lib 의 그림 함수(paper_figs_base, deck_figs_base,
other_detectors/code/lib/poster_multi.plot7)를 그대로 쓰고, 자료 폴더와 글귀만 바꿔 outputs/paper/tables_figs/figs 에 낸다.
  Rule·상시 TCN = 창 지속 운용점(results/core_window_1107/core_ticks_*_window.parquet), Rule-gated TCN = 배포 묶음
  (results/core_runs/source_data/core_ticks_gated.parquet, 01_core_runs.py), 모두 seed 0 — 사본은 code/lib/core_copies.py 가 results/paper_figs/_core 에 만든다.
  chain      fig1_chain.pdf        처리 사슬(상자 글귀를 창 지속 운용점으로) + figS_rf.pdf(TCN 수용 영역, Supplement)
  pipelines  fig_pipelines.pdf     처리 사슬(1단 크기, 표 2 의 기호만)
  folds      fig_folds.pdf         학습 다섯 겹의 달력 블록
  score      fig2_scoring.pdf      2024-05 사건 #35: 손라벨·NOAA 목록·±24 h·세 방식 경보와 판정(판정은 시드 0 경보를 match.match_onsets 로 다시 매김)
  small      fig3_small_event.pdf  2022-07 작은 사건 #11: 계수율·임계, TCN 점수, 게이트·경보
  orbits     fig4_orbits.pdf       2023-08-05 NOAA 사건을 여섯 검출기에서(레시피 Rule 경보)
  fa         fig5_false_alarms.pdf Rule 오경보의 세 종류를 한 사례씩(06_fp_breakdown.py 의 fp_breakdown.csv 가 먼저 있어야 한다)
  cases      fig_cases.pdf         세 운용점의 판정이 갈리는 시험 사건 전부
  supp       fig2_data, fig4_freeze, figS1–S6(code/lib/paper_figs_base.py)
Usage (from sem2/): python code/7_paper/07_figures.py chain|pipelines|folds|score|small|orbits|fa|cases|supp   (하나만)
                    python code/7_paper/07_figures.py all   (모두를 차례로, style 모듈 이름이 겹치므로 각각 별도 프로세스로 실행)
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import inspect
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "sem2/outputs/paper/tables_figs")
ACTA = (_EW / "sem2")
MULTI = ACTA.parent / "other_detectors"
OUT = (_EW / "sem2/outputs/paper/tables_figs/figs")
CORE = (_EW / "sem2/results/paper_figs/_core")            # 코어 실행 사본(git 제외, core_copies.prepare() 가 만든다)
SRC = (_EW / "sem2/results/paper_figs")


def prep_core():
    import core_copies                       # 06_fp_breakdown 과 같이 쓰는 code/lib/core_copies.py
    core_copies.prepare()


def _mf():
    sys.path.insert(0, str(HERE))
    import paper_figs_base as MF
    MF.CORE, MF.OUT, MF.SRC = CORE, {"paper": OUT, "talk": OUT}, SRC
    return MF


def chain():
    MF = _mf()
    import matplotlib.pyplot as plt
    st = MF.st
    s = inspect.getsource(MF.fig1_chain)
    for a, b in (('"x ≥ 10$^{m+0.5s}$\\nfor 5 ticks"', '"x ≥ 10$^{m+0.5s}$ on\\n≥ 60 % of last 6 h"'),
                 ('"score every tick;\\n≥ 0.99 for 4 ticks"', '"score every tick;\\n≥ 0.99 on ≥ 60 %\\nof last 2 h"')):
        assert a in s, a
        s = s.replace(a, b)
    exec(s, MF.__dict__)
    ctx = MF.Ctx("paper")
    st.apply(ctx)
    fig = plt.figure(figsize=(MF.W, 2.15))
    a = fig.add_axes([0.01, 0.03, 0.98, 0.94])
    MF.fig1_chain(a, ctx)
    st.save(fig, OUT, "fig1_chain", ctx)
    fig = plt.figure(figsize=(MF.W, 2.35))
    b = fig.add_axes([0.32, 0.17, 0.66, 0.78])
    MF.fig1_rf(b, ctx)
    st.save(fig, OUT, "figS_rf", ctx)
    print("fig1_chain, figS_rf")


def small():
    MF = _mf()
    s = inspect.getsource(MF.fig3)
    for a, b in (('(axB1, T, "tcn", 0.99, 0.5)', '(axB1, T, "tcn", 0.99, 0.8)'),
                 ('ax.text(1.01, rel, f"release {rel}"', 'ax.text(1.01, rel - (0.22 if k == "tcn" else 0), f"release {rel}"')):
        assert a in s, a
        s = s.replace(a, b)
    exec(s, MF.__dict__)
    MF.fig3(MF.Ctx("paper"))
    print("fig3_small_event")


def score():
    sys.path.insert(0, str(((_EW / "sem2/outputs/deck/talk_figs"))))
    import deck_figs_base as F5
    import match
    import matplotlib.pyplot as plt
    from operating import prepare_refs
    F5.CORE, F5.OUT, F5.SRC = CORE, OUT, SRC

    def save(fig, name):
        for f in ("pdf", "png"):
            fig.savefig(OUT / f"fig2_scoring.{f}", dpi=300)
        plt.close(fig)
        print("fig2_scoring (from", name + ")")

    def scoring(a, b):
        """시드 0 경보를 시험 기간 전체에서 수동 라벨·NOAA 목록과 일대일 매칭(match.match_onsets, ±24 h) 한 뒤 [a, b] 만 돌려줌."""
        lab = pd.read_csv(F5.RES / "paper" / "labels_1018.csv", parse_dates=["onset_utc"])
        lab = lab[lab.sat == "metop03"].reset_index(drop=True)
        lon = lab.onset_utc.astype("int64").to_numpy() // 10**6
        period = (int(pd.Timestamp("2019-01-01").value // 10**6), int(pd.Timestamp("2026-10-01").value // 10**6))
        cat = match.catalogue_refs(pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")), 900_000).copy()
        cat["end_ms"] = np.nan
        cat, _ = prepare_refs(cat, period)
        con = cat.onset_ms.to_numpy(dtype=np.int64)
        tol = int(match.TOL_H * match.H_MS)
        am, bm = a.value // 10**6, b.value // 10**6
        alerts, events = [], []
        for k, tag in (("rule", "always_on_rule"), ("tcn", "always_on_classifier"), ("gated", "gated")):
            d = pd.read_parquet(CORE / f"core_ticks_{tag}.parquet", columns=["t_end_ms", "state"])
            f = d.state.eq("ALERT").to_numpy()
            s_ = np.flatnonzero(f & ~np.r_[False, f[:-1]])
            e_ = np.flatnonzero(f & ~np.r_[f[1:], False])
            st_ = d.t_end_ms.to_numpy()[s_].astype(np.int64)
            en_ = d.t_end_ms.to_numpy()[e_].astype(np.int64)
            ph = match.match_onsets(st_, lon, tol)
            pn = match.match_onsets(st_, con, tol)
            for i in range(len(st_)):
                if en_[i] > am and st_[i] <= bm:
                    alerts.append({"seed": 0, "mode": k, "start": pd.to_datetime(st_[i], unit="ms"), "end": pd.to_datetime(en_[i], unit="ms"),
                                   "hand": "TP" if i in ph else "FP", "hand_reason": "", "hand_event": int(lab.event_id[ph[i]]) if i in ph else None,
                                   "noaa": "TP" if i in pn else "FP", "noaa_id": int(cat.ref_id[pn[i]]) if i in pn else None})
            got = set(pn.values())
            for jj in np.flatnonzero((con > am) & (con <= bm)):
                events.append({"seed": 0, "mode": k, "noaa_id": int(cat.ref_id[jj]), "begin": pd.to_datetime(con[jj], unit="ms"),
                               "noaa": "TP" if jj in got else "FN"})
        return pd.DataFrame(alerts), pd.DataFrame(events)

    F5.noaa_scoring = scoring
    F5.save = save
    F5.match_all()


def orbits():
    sys.path.insert(0, str((_EW / "other_detectors/code/lib")))
    import poster_multi as PM
    PM.plot7("2023-08-05", str(OUT / "fig4_orbits.pdf"), ["Metop-C", "PROBA-1", "INTEGRAL", "SOHO EPHIN", "CRaTER", "BioSentinel"])
    shutil.move(str(OUT / "fig4_orbits.csv"), str(SRC / "fig4_orbits.csv"))
    print("fig4_orbits")


def fa():
    """fig5_false_alarms.pdf: 오경보 사례. Rule(창 지속) 오경보의 세 종류를 한 사례씩.
    경보 구간 = 탑재 코어 실행(core_ticks_always_on_rule), 판정 = 06_fp_breakdown.py 가 원고와 같은 매칭으로 낸 fp_breakdown.csv."""
    sys.path.insert(0, str(((_EW / "sem2/outputs/deck/talk_figs"))))
    import deck_figs_base as F5
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    st = F5.st
    st.apply(F5.C)
    d = pd.read_parquet(CORE / "core_ticks_always_on_rule.parquet", columns=["t_end_ms", "x", "m", "thr", "state"])
    d["t"] = pd.to_datetime(d.t_end_ms, unit="ms")
    f = d.state.eq("ALERT").to_numpy()
    s_, e_ = np.flatnonzero(f & ~np.r_[False, f[:-1]]), np.flatnonzero(f & ~np.r_[f[1:], False])
    al = pd.DataFrame({"start": d.t.to_numpy()[s_], "end": d.t.to_numpy()[e_]})
    fp = pd.read_csv(SRC / "fp_breakdown.csv", parse_dates=["alert_utc"])
    fp = fp[fp.op == "Rule, fraction of window"].set_index("alert_utc")
    assert fp.index.isin(al.start).all()            # Rule 오경보는 시험 라벨 v2 에서 6개 — 아래 세 사례의 오경보가 그 안에 있다
    lab = pd.read_csv(F5.RES / "paper" / "labels_1018.csv", parse_dates=["onset_utc", "end_utc"])
    lab = lab[lab.sat == "metop03"]
    word = {"late": "late", "realert": "repeated", "quiet": "unrelated", "after": "after end"}      # 그림에는 TP/FP 만, 종류는 csv 와 캡션에
    cases = [("(a) Released and raised again", "2023-05-05", "2023-05-14", 2),
             ("(b) Slow rise: first alert after 24 h", "2025-08-18", "2025-09-06", 4),
             ("(c) No labeled event", "2026-01-29", "2026-02-07", 2)]
    fig = plt.figure(figsize=(12.2, 4.0))
    rows = []
    for (title, a, b, step), x0 in zip(cases, (0.098, 0.408, 0.718)):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax = fig.add_axes([x0, 0.385, 0.255, 0.40])
        axl = fig.add_axes([x0, 0.165, 0.255, 0.16], sharex=ax)
        w = d[(d.t > a) & (d.t <= b)]
        ax.plot(w.t, w.x, color=F5.RAW, lw=0.5)
        ax.plot(w.t, 10 ** w.m, color=F5.TEXT, lw=1.0, ls="--")
        ax.plot(w.t, w.thr, color=F5.ACC, lw=1.4)
        ax.set_yscale("log")
        ax.set_ylim(0.08, 3000)
        ax.set_title(title, fontsize=14, loc="left", pad=5)
        for _, e in lab[(lab.end_utc > a) & (lab.onset_utc < b)].iterrows():
            for x_ in (ax, axl):
                x_.axvspan(e.onset_utc - pd.Timedelta(hours=24), e.onset_utc + pd.Timedelta(hours=24), color=F5.PINK, lw=0, zorder=0)
                x_.axvline(e.onset_utc, color=F5.TEXT, lw=1.2, ls="--")
                x_.axvline(e.end_utc, color=F5.TEXT, lw=1.2, ls="--")
        for _, r in al[(al.end > a) & (al.start <= b)].iterrows():
            t0, t1 = max(r.start, a), min(r.end, b)
            axl.add_patch(Rectangle((mdates.date2num(t0), -0.3), mdates.date2num(t1) - mdates.date2num(t0), 0.6,
                                    fc=st.FILL["rule"], ec=st.EDGE["rule"], lw=0.9))
            axl.plot([r.start, r.start], [-0.42, 0.42], color=F5.TEXT, lw=1.6)
            isfp = r.start in fp.index
            axl.text(t0 + (t1 - t0) / 2, 0.62, "FP" if isfp else "TP", fontsize=13, color=F5.TEXT, ha="center", va="bottom", fontweight="bold")
            rows.append({"panel": title[:3], "alert_start": r.start, "alert_end": r.end, "verdict": "FP" if isfp else "TP",
                         "kind": word[fp.category[r.start]] if isfp else "", "hours_after_onset": fp.hours_after_onset[r.start] if isfp else np.nan})
        axl.set_ylim(-0.6, 1.5)
        axl.set_yticks([])
        for sp in ("left", "top", "right"):
            axl.spines[sp].set_visible(False)
        axl.xaxis.set_major_locator(mdates.DayLocator(interval=step))
        axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axl.tick_params(axis="x", labelsize=12.5)
        axl.set_xlim(a, b)
        axl.set_xlabel(f"{a.year} (UTC)")
        plt.setp(ax.get_xticklabels(), visible=False)
        if x0 < 0.1:
            ax.set_ylabel("Metop-C omni P6\n(counts s$^{-1}$)")
            axl.text(-0.02, 0.0, "Rule\nalert", transform=axl.get_yaxis_transform(), ha="right", va="center", fontsize=13)
    h = [Line2D([], [], color=F5.RAW, lw=0.8, label="15-min count rate"),
         Line2D([], [], color=F5.TEXT, lw=1.0, ls="--", label="daily median $10^{m}$"),
         Line2D([], [], color=F5.ACC, lw=1.4, label="rule threshold $10^{m+0.5s}$"),
         Line2D([], [], color=F5.TEXT, lw=1.2, ls="--", label="label onset / end"),
         Patch(fc=F5.PINK, ec=F5.PINKL, lw=0.9, label="label onset ± 24 h"),
         Line2D([], [], color=F5.TEXT, lw=1.6, label="alert start")]
    st.legend(fig, F5.C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=6, fontsize=12, columnspacing=1.0, handletextpad=0.5)
    pd.DataFrame(rows).to_csv(SRC / "fig5_false_alarms.csv", index=False)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig5_false_alarms.{ext}", dpi=300)
    plt.close(fig)
    print("fig5_false_alarms")


def cases():
    """fig_cases.pdf: 운용점 사이의 차이를 사례로 보인다. 시드 0 탑재 코어 실행에서 세 운용점의 판정이 갈리는
    시험 사건을 모두(골라 넣지 않음) 사건 시작 순으로 그린다. 판정 = 원고와 같은 일대일 매칭(match.match_onsets, 손라벨 시작 ±24 h).
    위: 계수율·하루 중앙값·Rule 임계(Rule 코어 실행), 아래: 세 운용점의 경보 구간. 사건 목록·판정은 results/paper_figs/fig_cases.csv."""
    import deck_figs_base as F5
    import match
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    st = F5.st
    st.apply(F5.C)
    lab = pd.read_csv(F5.RES / "paper" / "labels_1018.csv", parse_dates=["onset_utc", "end_utc"])
    lab = lab[lab.sat == "metop03"].reset_index(drop=True)
    lon = lab.onset_utc.astype("int64").to_numpy() // 10**6
    tol = int(match.TOL_H * match.H_MS)
    ops = [("rule", "always_on_rule", "Rule"), ("tcn", "always_on_classifier", "TCN"), ("gated", "gated", "Gated")]
    al, hit = {}, {}
    for k, tag, _ in ops:
        d = pd.read_parquet(CORE / f"core_ticks_{tag}.parquet", columns=["t_end_ms", "state"])
        f = d.state.eq("ALERT").to_numpy()
        s_, e_ = np.flatnonzero(f & ~np.r_[False, f[:-1]]), np.flatnonzero(f & ~np.r_[f[1:], False])
        t = d.t_end_ms.to_numpy().astype(np.int64)
        al[k] = pd.DataFrame({"start": pd.to_datetime(t[s_], unit="ms"), "end": pd.to_datetime(t[e_], unit="ms")})
        hit[k] = set(match.match_onsets(t[s_], lon, tol).values())
    sel = [j for j in range(len(lab)) if 0 < sum(j in hit[k] for k, _, _ in ops) < len(ops)]
    sel.sort(key=lambda j: lab.onset_utc[j])
    rule = pd.read_parquet(CORE / "core_ticks_always_on_rule.parquet", columns=["t_end_ms", "x", "m", "thr"])
    rule["t"] = pd.to_datetime(rule.t_end_ms, unit="ms")
    ncol = 4
    nrow = -(-len(sel) // ncol)
    spare = nrow * ncol > len(sel)                     # 빈 칸이 있으면 범례를 그 칸에 넣고 위 범례 자리를 없앤다
    TOP = 0.3 if spare else 0.75
    fig = plt.figure(figsize=(12.2, TOP + 2.75 * nrow))
    H = 1.0 / (TOP + 2.75 * nrow)
    rows = []
    for i, j in enumerate(sel):
        e = lab.loc[j]
        r_, c_ = divmod(i, ncol)
        x0 = 0.07 + c_ * 0.235
        y0 = 1 - H * (TOP + 2.75 * (r_ + 1)) + H * 0.55
        ax = fig.add_axes([x0, y0 + H * 1.05, 0.19, H * 1.25])
        axl = fig.add_axes([x0, y0, 0.19, H * 0.9], sharex=ax)
        a, b = e.onset_utc - pd.Timedelta(hours=36), e.onset_utc + pd.Timedelta(hours=84)
        w = rule[(rule.t > a) & (rule.t <= b)]
        ax.plot(w.t, w.x, color=F5.RAW, lw=0.5, zorder=1)      # 옅게 하지 않음 — 첨두의 포락선이 보여야 함
        ax.plot(w.t, 10 ** w.m, color=F5.TEXT, lw=1.3, ls=":", zorder=3)
        ax.plot(w.t, w.thr, color=F5.ACC, lw=1.5, zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.1)        # 위를 자르지 않음(궤도 첨두의 포락선 전체가 보이게)
        ax.set_title(f"#{int(e.event_id)}, {e.onset_utc:%d %b %Y}, {e.intensity:.2f}" + (", small" if e.small else ""),   # 번호, 시작일, 세기
                     fontsize=11, loc="left", pad=4)
        for x_ in (ax, axl):
            x_.axvspan(e.onset_utc - pd.Timedelta(hours=24), e.onset_utc + pd.Timedelta(hours=24), color=F5.PINK, lw=0, zorder=0)
            x_.axvline(e.onset_utc, color=F5.TEXT, lw=1.0, ls="--")
            if e.end_utc < b:
                x_.axvline(e.end_utc, color=F5.TEXT, lw=1.0, ls="--")
        rec = {"event_id": int(e.event_id), "onset_utc": e.onset_utc, "end_utc": e.end_utc, "intensity": e.intensity, "small": bool(e.small)}
        for y, (k, _, name) in zip((2, 1, 0), ops):
            for _, q in al[k][(al[k].end > a) & (al[k].start <= b)].iterrows():
                t0, t1 = max(q.start, a), min(q.end, b)
                axl.add_patch(Rectangle((mdates.date2num(t0), y - 0.3), mdates.date2num(t1) - mdates.date2num(t0), 0.6,
                                        fc=st.FILL[k], ec=st.EDGE[k], lw=0.8))
                if q.start >= a:
                    axl.plot([q.start, q.start], [y - 0.42, y + 0.42], color=F5.TEXT, lw=1.4)
            ok = j in hit[k]
            rec[k] = "TP" if ok else "FN"                                  # 채점 용어(TP/FN)로 적는다
            axl.text(1.015, y, "TP" if ok else "FN", transform=axl.get_yaxis_transform(), ha="left", va="center", fontsize=10.5,
                     fontweight="bold", color=F5.TEXT if ok else "#A6414D")
        rows.append(rec)
        axl.set_ylim(-0.6, 2.6)
        axl.set_yticks([2, 1, 0])
        axl.set_yticklabels([n for _, _, n in ops] if c_ == 0 else [], fontsize=11)
        axl.tick_params(axis="y", length=0)
        for sp in ("left", "top", "right"):
            axl.spines[sp].set_visible(False)
        axl.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axl.tick_params(axis="x", labelsize=10.5)
        axl.set_xlim(a, b)
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.tick_params(axis="y", labelsize=10)
        if c_ == 0:
            ax.set_ylabel("omni P6\n(counts s$^{-1}$)", fontsize=11)
    h = [Line2D([], [], color=F5.RAW, lw=0.8, label="15-min count rate"),
         Line2D([], [], color=F5.TEXT, lw=1.0, ls=":", label="daily median $10^{m}$"),
         Line2D([], [], color=F5.ACC, lw=1.2, label="rule threshold"),
         Line2D([], [], color=F5.TEXT, lw=1.0, ls="--", label="label onset / end"),
         Patch(fc=F5.PINK, ec=F5.PINKL, lw=0.9, label="onset ± 24 h"),
         *[Patch(fc=st.FILL[k], ec=st.EDGE[k], lw=0.8, label=f"{n} alert") for k, _, n in ops]]
    if spare:
        r_, c_ = divmod(len(sel), ncol)
        x0 = 0.07 + c_ * 0.235
        y0 = 1 - H * (TOP + 2.75 * (r_ + 1)) + H * 0.55
        st.legend(fig, F5.C, handles=h, loc="lower left", bbox_to_anchor=(x0 - 0.01, y0 - 0.02), ncol=1, fontsize=10.5, handletextpad=0.5, labelspacing=0.45)
    else:
        st.legend(fig, F5.C, handles=h, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=8, fontsize=10.5, columnspacing=0.9, handletextpad=0.4)
    pd.DataFrame(rows).to_csv(SRC / "fig_cases.csv", index=False)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_cases.{ext}", dpi=300)
    plt.close(fig)
    print("fig_cases:", len(sel), "events")


def pipelines():
    """fig_pipelines.pdf: 처리 사슬(1단 크기). 숫자 대신 표 2 의 기호(k, W, q, τ)만 써서
    운용점이 바뀌어도 그림은 그대로. 상자·화살표·색은 paper_figs_base.fig1_chain 과 같은 함수(box, arrow, FILL, EDGE)."""
    MF = _mf()
    import matplotlib.pyplot as plt
    st = MF.st
    ctx = MF.Ctx("paper")
    st.apply(ctx)
    fs = 7.0
    fig = plt.figure(figsize=(3.45, 3.0))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    MF.box(ax, 0.00, 0.88, 0.44, 0.12, "omni P6 count rate $x$\n(15-min ticks)", ctx, fs=fs)
    MF.box(ax, 0.54, 0.88, 0.46, 0.12, "daily background $m$, $s$\n(previous UTC day)", ctx, fs=fs)
    MF.arrow(ax, 0.44, 0.94, 0.54, 0.94, ctx)
    W, xs = 0.31, (0.0, 0.345, 0.69)
    rows = [("rule", "$x \\geq 10^{m+\\max(ks,D)}$", None, "$\\geq q_\\mathrm{on}$ of $W_\\mathrm{on}$\nat or above threshold"),
            ("tcn", "$z$ buffer\n(last 40 ticks)", "TCN score $p$\nevery tick", "$p \\geq \\tau_\\mathrm{on}$ on\n$\\geq q_\\mathrm{on}$ of $W_\\mathrm{on}$"),
            ("gated", "gate: $x \\geq 10^{m+\\max(ks,D)}$\nfor $W_\\mathrm{gate}$", "TCN score $p$\nonly while open", "$p \\geq \\tau_\\mathrm{on}$\nfor all of $W_\\mathrm{on}$")]
    Y1, Y2, Y3, H = 0.56, 0.36, 0.16, 0.13
    for (k, s1, s2, s3), x0 in zip(rows, xs):
        cx = x0 + W / 2
        ax.text(cx, 0.76, {"rule": "Rule", "tcn": "TCN", "gated": "Rule-gated TCN"}[k], ha="center", va="center", fontsize=fs, fontweight="bold")   # 채점 예시 그림과 같은 이름
        MF.arrow(ax, 0.77, 0.88, cx, 0.80, ctx)
        MF.box(ax, x0, Y1, W, H, s1, ctx, fc=MF.FILL[k], ec=MF.EDGE[k], fs=fs)
        if s2:
            MF.box(ax, x0, Y2, W, H, s2, ctx, fc=MF.FILL[k], ec=MF.EDGE[k], fs=fs)
            MF.arrow(ax, cx, Y1, cx, Y2 + H, ctx)
            MF.arrow(ax, cx, Y2, cx, Y3 + H, ctx)
        else:
            MF.arrow(ax, cx, Y1, cx, Y3 + H, ctx)
        MF.box(ax, x0, Y3, W, H, s3, ctx, fc=MF.FILL[k], ec=MF.EDGE[k], fs=fs)
        MF.arrow(ax, cx, Y3, cx, 0.10, ctx)
    MF.box(ax, 0.0, 0.0, 1.0, 0.10, "alert; release over $W_\\mathrm{off}$ with $q_\\mathrm{off}$ (TCN: $\\tau_\\mathrm{off}$)", ctx, fs=fs)
    st.save(fig, OUT, "fig_pipelines", ctx)
    print("fig_pipelines")


def folds():
    """fig_folds.pdf: 배포 모델을 학습한 다섯 겹의 달력 블록
    (results/training/all5/C1_hand/blocks.csv — 배포 모델 manifest 의 blocks_sha256 과 같은 파일인지 확인)을 그대로 그린다.
    빨강 = 사건 블록(사건 ±10 일), 회색 = 조용한 블록(21 일), 오른쪽 = 겹의 날 수와 독립 사건 수(fold_summary.csv)."""
    import hashlib
    import json
    import deck_figs_base as F5
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    st = F5.st
    st.apply(F5.C)
    run = ACTA / "results" / "training" / "all5" / "C1_hand"
    spec = ACTA / "results" / "training_full_1015" / "all5" / "madlog_W1_win40"
    sha = hashlib.sha256((run / "blocks.csv").read_bytes()).hexdigest()
    for sd in sorted(spec.glob("seed*")):
        assert json.loads((sd / "manifest.json").read_text(encoding="utf-8"))["blocks_sha256"] == sha, sd
    b = pd.read_csv(run / "blocks.csv")
    fs = pd.read_csv(run / "fold_summary.csv")
    b["a"], b["e"] = pd.to_datetime(b.start_ms, unit="ms"), pd.to_datetime(b.end_ms, unit="ms")
    RED, GREY = "#A6414D", "#C9CCD0"
    fig = plt.figure(figsize=(12.2, 2.6))
    ax = fig.add_axes([0.075, 0.15, 0.80, 0.66])
    for _, r in b.iterrows():
        y = 5 - r.fold
        x0, x1 = mdates.date2num(r.a), mdates.date2num(r.e)
        ax.add_patch(Rectangle((x0, y - 0.36), x1 - x0, 0.72, fc=RED if r.kind == "event" else GREY, ec="white", lw=0.5))
    for _, r in fs.iterrows():
        ax.text(1.01, 5 - r.fold, f"{r.days:.0f} d, {int(r.n_independent_events)} events", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=13, color=F5.TEXT)
    ax.set_yticks(range(1, 6))
    ax.set_yticklabels([f"Fold {k}" for k in range(5, 0, -1)])
    ax.set_ylim(0.5, 5.5)
    ax.set_xlim(pd.Timestamp("2013-01-01"), pd.Timestamp("2019-01-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_minor_locator(mdates.MonthLocator((4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    st.legend(ax, F5.C, handles=[Patch(fc=RED, ec="white", label="Event block (hand-labeled and NOAA SPE list events ± 10 d)"), Patch(fc=GREY, ec="white", label="Quiet block (21 d)")],
              loc="lower left", bbox_to_anchor=(-0.01, 1.03), ncol=2, borderaxespad=0, fontsize=13)
    out = b.assign(fold=b.fold + 1, start_utc=b.a.dt.strftime("%Y-%m-%d %H:%M"), end_utc=b.e.dt.strftime("%Y-%m-%d %H:%M"))
    out[["block_id", "fold", "kind", "n_events", "start_utc", "end_utc"]].to_csv(SRC / "fig_folds.csv", index=False, lineterminator="\n")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_folds.{ext}", dpi=300)
    plt.close(fig)
    print("fig_folds:", out.groupby("fold").kind.value_counts().unstack().to_dict())


def supp():
    """Supplement 그림(fig2_data, fig4_freeze, figS1–S6, code/lib/paper_figs_base.py)을 현재 코어 실행 사본으로 다시 그린다."""
    MF = _mf()
    for f in (MF.fig2, MF.fig4):
        f(MF.Ctx("paper"))
    for k, f in MF.SUPP.items():
        f(MF.Ctx("paper"))
        print(k, flush=True)
    print("supp: fig2_data, fig4_freeze, figS1-S6")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)
    prep_core()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "all":
        for k in ("chain", "pipelines", "folds", "score", "small", "orbits", "fa", "cases", "supp"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), k], check=True)
    else:
        {"chain": chain, "pipelines": pipelines, "folds": folds, "score": score, "small": small, "orbits": orbits, "fa": fa, "cases": cases, "supp": supp}[what]()
