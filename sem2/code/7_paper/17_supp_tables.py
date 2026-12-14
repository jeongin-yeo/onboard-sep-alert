"""Builds two Supplement tables (NOAA event list with alert timing, false-alarm kinds on the transfer detectors) and the TCN learning-curve figure from stored results.

Supplement 의 중간 과정 표 둘과 그림 하나(원고 결과를 낸 중간 과정). 새 계산 없음, 저장된 결과를 배치한다. 출력 폴더는 outputs/paper/tables_figs.
  tables/S_noaa.tex         시험 기간의 NOAA 태양 양성자 사건 목록(44개)과 사건마다 실시간 경보 발령 지연, 손라벨 onset, 세 운용점의 첫 경보 시각
                            ← results/noaa_alert_timing_1202/events.csv (code/4_test/12_noaa_alert_timing.py, 원고 4.3절의 1.5--2.0 h·17 min)
  tables/S_transfer_fa.tex  손라벨 전이 검출기 셋에서 무라벨 레시피 Rule 의 오경보 종류별 수
                            ← other_detectors/results/transfer_hand_1202/<레시피 실행>_fa/fa_types.csv(레시피의 오경보 종류),
                              release_grid.csv(해제 민감도) — 저장된 결과 파일; 레시피 실행 폴더 이름은 sources.json 의 "recipe"
  figs/figS_learning.{pdf,png}  배포 TCN(all5/madlog_W1_win40) 학습 곡선: 시드마다 달력 겹 5개의 epoch 별 검증 PR-AUC(창 단위, 임계 없음),
                            겹마다 best epoch(점, 조기 종료 기준 macro-F1·patience 15 로 고른 것)와 배포 epoch(= best epoch 평균의 반올림, training.deploy_epochs, 세로 점선)
                            ← results/training_full_1015/all5/madlog_W1_win40/seed*/fold*/epoch_metrics.csv, fold*.json, deploy.json
Usage (from sem2/): python code/7_paper/17_supp_tables.py
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

_EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
ACTA = _EW / "sem2"
HERE = ACTA / "outputs" / "paper" / "tables_figs"
TIMING = ACTA / "results" / "noaa_alert_timing_1202"
_TH = _EW / "other_detectors" / "results" / "transfer_hand_1202"
FA = _TH / (json.loads((_TH / "sources.json").read_text(encoding="utf-8"))["recipe"] + "_fa")   # 레시피 실행 폴더 이름은 sources.json 에서


def r1(v):
    if pd.isna(v):
        return "--"
    s = str(Decimal(str(float(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return "$-$" + s[1:] if s.startswith("-") else s


def noaa():
    ev = pd.read_csv(TIMING / "events.csv", parse_dates=["begin"])
    summ = json.loads((TIMING / "summary.json").read_text(encoding="utf-8"))
    assert len(ev) == summ["n_noaa_events"] == 44, len(ev)
    rows = []
    for _, r in ev.sort_values("begin").iterrows():
        rows.append(f"{r.begin:%Y-%m-%d %H:%M} & {int(r.max_pfu):,} & {'--' if pd.isna(r.issue_minus_begin_min) else int(r.issue_minus_begin_min)} & "
                    f"{r1(r.onset_minus_begin_h)} & {r1(r.rule_minus_begin_h)} & {r1(r.tcn_minus_begin_h)} & {r1(r.gated_minus_begin_h)} \\\\")
    med = [summ["issue_minus_begin"]["median"], summ["onset_minus_begin"]["median"]] + [summ["ops"][k]["alert_minus_begin"]["median"] for k in ("rule", "tcn", "gated")]
    n = [summ["issue_minus_begin"]["n"], summ["onset_minus_begin"]["n"]] + [summ["ops"][k]["alert_minus_begin"]["n"] for k in ("rule", "tcn", "gated")]
    assert abs(ev.issue_minus_begin_min.median() - med[0]) < 1e-9 and abs(ev.rule_minus_begin_h.median() - med[2]) < 1e-9
    tex = [r"\begin{table}[!tbp]", r"\centering",
           r"\caption{NOAA solar proton event list in the Metop-C test period and the timing of the alerts. Times relative to the begin time of each listed event.}",
           r"\label{tab:s_noaa}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
           r"Begin (UTC) & Max (pfu) & \shortstack[r]{NOAA alert\\(min)} & \shortstack[r]{Label onset\\(h)} & Rule (h) & TCN (h) & Gated (h) \\", r"\midrule",
           *rows, r"\midrule",
           f"Median ($n$) & & {int(med[0])} ({n[0]}) & {r1(med[1])} ({n[1]}) & {r1(med[2])} ({n[2]}) & {r1(med[3])} ({n[3]}) & {r1(med[4])} ({n[4]}) \\\\",
           r"\bottomrule", r"\end{tabular*}",
           r"\par\smallskip\footnotesize\raggedright NOAA alert: issue of the real-time proton alert after its own begin time. Label onset: nearest Metop-C "
           r"hand-labeled onset within $\pm$24\,h. Rule, TCN, Gated: first alert of the seed-0 operating point within $\pm$24\,h (deployed tables). --: none.",
           r"\end{table}", ""]
    (HERE / "tables" / "S_noaa.tex").write_text("\n".join(tex), encoding="utf-8", newline="\n")
    print("S_noaa", len(rows), "rows, medians", med, n)


def transfer_fa():
    """레시피 그대로와 해제만 어렵게 한 것(해제 창 32 tick = 8 h, 위 비율 ≤ 0.1)의 오경보 종류(전이 검출기의 재경보를 어떻게 줄이나).
    ← FA / fa_types.csv(레시피) · release_grid.csv(해제 민감도)"""
    t = pd.read_csv(FA / "fa_types.csv")
    g = pd.read_csv(FA / "release_grid.csv")
    name = {"PROBA-1": "PROBA-1/SREM", "CRaTER": "LRO/CRaTER", "GPS ns56 P2": "GPS/CXD"}
    assert (t[["re-alert", "late", "after", "unrelated"]].sum(axis=1) == t.fp).all()
    assert (g["after"] == 0).all() and (g["unrelated"] == 0).all()
    pct = lambda q: f"$\le${int(round(q * 100))}\\,\\%"
    rows = []
    for _, r in t.iterrows():
        base = g[(g.sensor == r.sensor) & g.recipe_setting].iloc[0]
        alt = g[(g.sensor == r.sensor) & (g.release_ticks == 32) & (g.release_q.round(3) == 0.1)].iloc[0]
        assert (int(base.fp), int(base["re-alert"]), int(base.late), int(base.tp)) == (int(r.fp), int(r["re-alert"]), int(r.late), int(r.tp)), r.sensor
        for k, x in (("recipe", base), ("alt", alt)):
            lab = name[r.sensor] if k == "recipe" else ""
            rel = f"{x.release_h:g}\\,h, {pct(x.release_q)}" + (f" ({r.recipe} recipe)" if k == "recipe" else "")
            rows.append(f"{lab} & {rel} & {int(x.tp)}/{int(x.events)} & {int(x.fp)} & {int(x['re-alert'])} & {int(x.late)} & {f3(x.f1)} \\\\")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    tex = [r"\begin{table}[!tbp]", r"\centering",
           r"\caption{False alarms of the fixed-recipe rule on the three hand-labeled detectors, by kind, and with a longer release (2019 to the end of each record).}",
           r"\label{tab:s_transfer_fa}", r"\footnotesize",   # \small 이면 F1 열이 여백을 9 pt 넘는다
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}", r"\toprule",
           r"Detector & Release & Detected & False alarms & Re-alerts & Late first & F1 \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular*}",
           r"\par\smallskip\footnotesize\raggedright Release: the alert ends when at most the given share of the last window lies above the threshold "
           r"stored at the alert. Re-alert: alert inside an event that already had an alert. Late first: first alert more than 24\,h after the onset. "
           r"No false alarm lay outside every labeled event or within 24\,h after its end. Strict yearly scoring of the main text.",
           r"\end{table}", ""]
    (HERE / "tables" / "S_transfer_fa.tex").write_text("\n".join(tex), encoding="utf-8", newline="\n")
    print("S_transfer_fa", [x for x in rows if "&" in x])


def f3(v):
    s = str(Decimal(str(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
    return s


def learning():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys
    sys.path.insert(0, str(ACTA / "code" / "lib"))
    import paper_style as st
    R = ACTA / "results" / "training_full_1015" / "all5" / "madlog_W1_win40"
    ctx = st.Ctx("paper")
    st.apply(ctx)
    fig, axs = plt.subplots(1, 3, figsize=(160 / 25.4, 2.25), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.2, top=0.86, wspace=0.08)
    cols = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    out = {}
    for s_, ax in enumerate(axs):
        dep = json.loads((R / f"seed{s_}" / "deploy.json").read_text(encoding="utf-8"))
        bes = []
        for k in range(5):
            m = pd.read_csv(R / f"seed{s_}" / f"fold{k}" / "epoch_metrics.csv")
            be = json.loads((R / f"seed{s_}" / f"fold{k}.json").read_text(encoding="utf-8"))["best_epoch"]
            assert be == int(m.macro_f1.idxmax()) + 1, (s_, k)       # best epoch = 검증 macro-F1 최대(처음 것)
            bes.append(be)
            # 곡선은 임계와 무관한 검증 PR-AUC(macro-F1 곡선은 0.5 임계에서 흔들려 읽기 어렵다), 점 = macro-F1 로 고른 best epoch
            ax.plot(m.epoch, m.pr_auc, color=cols[k], lw=0.9, label=f"fold {k + 1}")
            ax.plot(be, m.pr_auc.iat[be - 1], "o", color=cols[k], ms=3.5, mec="white", mew=0.5, zorder=3)
        assert dep["epochs"] == int(np.floor(np.mean(bes) + 0.5)), (s_, bes, dep["epochs"])
        ax.axvline(dep["epochs"], color=st.SUBTLE, lw=0.8, ls="--")
        ax.text(dep["epochs"] + 0.6, 0.702, f"deployed: {dep['epochs']}", fontsize=ctx.annot - 1, color=st.SUBTLE, va="bottom")
        ax.set_title(f"Seed {s_}", fontsize=ctx.annot + 1, loc="left")
        ax.set_xlabel("Epoch", fontsize=ctx.axis - 1)
        ax.set_xlim(0, 46)
        out[s_] = dict(best=bes, deployed=dep["epochs"])
    axs[0].set_ylabel("Validation PR-AUC", fontsize=ctx.axis - 1)
    axs[0].set_ylim(0.7, 0.92)
    st.legend(axs[2], ctx, loc="lower right", fontsize=ctx.legend - 1, ncol=1, handlelength=1.2, labelspacing=0.25)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figs" / f"figS_learning.{ext}", dpi=300)
    plt.close(fig)
    print("figS_learning", out)


if __name__ == "__main__":
    noaa()
    transfer_fa()
    learning()
