"""Builds the Metop-C data and supplementary LaTeX table files (tables/T1, S1, S3, S5, S6; these are file names, not manuscript table numbers) from the stored result files.

Every number is read from result files; the same strings are written to (under outputs/paper/tables_figs/)
  tables/T*.tex, S*.tex  table environments \\input by main.tex / supplement.tex
  tables/parts/*.tex     the same rows split into parts
  tables/tables_spec.json, results/paper_figs/evidence_numbers.csv   the table contents and a list of quoted numbers with sources
tables/T3.tex is written by 08_main_tables_figs.py.
Usage (from sem2/): python code/7_paper/02_tables_metopc.py
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "sem2/outputs/paper/tables_figs")
ACTA = (_EW / "sem2")
RES = ACTA / "results"
EV = RES / "eval_1015"
V2 = (_EW / "sem2/results/core_runs/source_data")
OUT = HERE / "tables"
TECTONIC = ACTA.parent / "tools" / "tectonic" / "tectonic.exe"
OPS = {"rule": "FSM madlog", "tcn": "always-on AI madlog 40", "gated": "gated madlog 40 + 게이트 시점 고정"}
ROWS = {"rule": "always-on rule", "tcn": "always-on TCN", "gated": "rule-gated TCN"}
NAME = {"rule": "Always-on rule", "tcn": "Always-on TCN", "gated": "Rule-gated TCN"}
LEDGER = []          # (claim, value, definition, source)
_TEST = pd.read_csv(RES / "paper" / "labels_1018.csv").query("sat == 'metop03'")     # 시험 사건 수는 라벨 표에서(라벨 v2)
N_ALL, N_SMALL = len(_TEST), int(_TEST.small.sum())
N_OTHER = N_ALL - N_SMALL


def f3(v):
    return f"{v:.3f}".replace("0.", ".", 1) if abs(v) < 1 else f"{v:.3f}"


def ci(lo, hi):
    return f"[{f3(lo)}, {f3(hi)}]"


def sgn(v):
    s = f"{v:+.3f}"
    return s.replace("+0.", "+.").replace("-0.", "$-$.")


def note(claim, value, definition, source):
    LEDGER.append(dict(claim=claim, value=value, definition=definition, source=source))


# ------------------------------------------------------------------ data
def v4_rows(op, scoring="h"):
    """배포 표(v4, 통일 결측 규칙)로 센 시험 줄 — results/gaprule/rows_v4.csv(code/4_test/06_gaprule_test.py, final_rows 와 같은 열).
    op = 'Rule, window' | 'TCN, window' | 'rule-gated TCN'."""
    d = pd.read_csv(RES / "gaprule" / "rows_v4.csv")
    return d[(d.variant == "gaprule") & (d.op == op) & (d.scoring == scoring)].sort_values("seed")


def v4_tp_seeds(op="gated"):
    """사건별로 시드 3 개 중 몇 번 검출(배포 표 v4) — results/gaprule/event_hits_v4.csv(code/4_test/06_gaprule_test.py)."""
    d = pd.read_csv(RES / "gaprule" / "event_hits_v4.csv")
    return d[(d.variant == "gaprule") & (d.op == op)].groupby("ref_id").hit.sum()


def point(d):
    """시드 평균 시험 F1·POD·FAR(손라벨 채점). 점 추정치는 채점 결과 행에서 읽는다(부트스트랩 구간은 쓰지 않음)."""
    return pd.Series({"f1": d.f1.mean(), "pod": d.pod.mean(), "far": d.far.mean()})


def final_rows():
    d = pd.read_csv(EV / "final_rows_1019.csv")
    return d[d["where"] == "test"]


def rows_tag(tag):
    d = pd.read_csv(EV / tag / "rows.csv")
    return d[(d.setting == "split") & (d.variant == "tuned")]


# ------------------------------------------------------------------ tables
def t1():
    lab = pd.read_csv(RES / "paper/labels_1018.csv", parse_dates=["onset_utc"])
    cat = pd.read_csv(RES / "paper/catalogue_1018.csv")
    src = lab[lab.sat != "metop03"].sort_values("onset_utc")
    groups, last = 0, None
    for t in src.onset_utc:
        if last is None or (t - last) > pd.Timedelta(hours=24):
            groups += 1
        last = t
    per = src.sat.value_counts()
    tst = lab[lab.sat == "metop03"]
    ncat = cat.period.value_counts()
    n_dev_cat = int(ncat[[k for k in ncat.index if "2013" in k][0]])
    n_tst_cat = int(ncat[[k for k in ncat.index if "2019" in k][0]])
    note("Development annotations", len(src), "per-satellite hand labels, 5 spacecraft, 2013-2018", "results/paper/labels_1018.csv")
    note("Distinct development events", groups, "onsets merged when within 24 h on any spacecraft", "labels_1018.csv")
    note("Test events", len(tst), "Metop-C hand labels 2019-01-01..2026-09-30, none within 24 h of a boundary", "labels_1018.csv")
    note("Small test events", int(tst.small.sum()), "intensity < 1.2 (full precision), intensity = in-event median / pre-onset 24-h median",
         "eval_tables_1015.with_small, 8_test_run.event_intensity")
    body = [
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{0.27\linewidth}>{\raggedright\arraybackslash}p{0.17\linewidth}>{\raggedright\arraybackslash}p{0.30\linewidth}@{}}",
        r"\toprule",
        r"Role & Spacecraft & Period (UTC) & Events \\",
        r"\midrule",
        rf"Development & NOAA-15, NOAA-18, NOAA-19, Metop-A, Metop-B & 2013-01-01 to 2018-12-31 & {len(src)} annotations$^a$, {groups} distinct events$^b$ \\",
        r"\addlinespace",
        rf"Test & Metop-C & 2019-01-01 to 2026-09-30 & {len(tst)} events ({int(tst.small.sum())} small$^c$) \\",
        r"\addlinespace",
        rf"Reference & NOAA SPE list (GEO $>$10\,MeV) & same periods & {n_dev_cat} (dev.) / {n_tst_cat} (test) events \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip\footnotesize $^a$Per spacecraft: " + ", ".join(
            f"{n} {c}" for n, c in (("NOAA-15", per.get("noaa15")), ("NOAA-18", per.get("noaa18")), ("NOAA-19", per.get("noaa19")),
                                    ("Metop-A", per.get("metop02")), ("Metop-B", per.get("metop01")))) + ". "
        r"$^b$Annotations whose onsets lie within 24\,h of each other on any spacecraft are counted once. "
        r"$^c$Intensity $<1.2$ (Section~\ref{sec:labels}).",
    ]
    return {"T1": ("Spacecraft, periods and event sets. All data are SEM-2 MEPED omni P6 counts averaged to 15-min ticks.",
                   "tab:data", [("", body)])}


# T3.tex 는 08_main_tables_figs.supp_t3 가 쓴다(여기에는 t2·t3 가 없다)


# ------------------------------------------------------------------ supplementary tables
def s_tables():
    out = {}
    d = pd.read_csv(RES / "bg_methods_1016/fsm_selected_eval.csv")
    d = d[(d.basis == "hand") & (d.setting == "split") & (d.scoring == "h")]
    t = d.pivot_table(index="method", columns="where", values="f1").sort_values("src", ascending=False)
    names = {"madlog": "Daily median / MAD of log counts (selected)", "mad": "Daily median / MAD of counts", "madloglag": "Log median / MAD, 1-day lag",
             "hilb": "Hilbert envelope", "comb": "Orbit comb filter", "hilbloc": "Hilbert envelope, recent orbits", "gp": "Quasi-periodic Gaussian process",
             "harm": "Orbit-harmonic regression"}
    body = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r"Background estimator & dev.\ OOF F1 & Test F1 \\", r"\midrule",
            *(f"{names[i]} & {f3(r.src)} & {f3(r.test)} \\\\" for i, r in t.iterrows()), r"\bottomrule", r"\end{tabular}",
            r"\par\smallskip\footnotesize Always-on rule with each estimator's own dev.-OOF-selected window, $k$ and persistence."]
    out["S1"] = ("Background estimators.", "tab:s_bg", [("", body)])
    tags = {14: "v_madlog_W1", 27: "v_madlog_W1_win27", 40: "v_madlog_W1_win40", 54: "v_madlog_W1_win54", 96: "v_madlog_W1_win96"}
    rows = []
    for L, tg in tags.items():
        x = rows_tag(tg)
        x = x[(x["mode"] == "ai") & (x.scoring == "h")]
        s_ = x[x["where"] == "src"].groupby("seed").f1.first()
        t_ = x[x["where"] == "test"].groupby("seed").f1.first()
        rows.append(f"{L}{'$^a$' if L == 54 else ''} & {L * 0.25:.1f} & {f3(s_.mean())} ({s_.std(ddof=1):.3f}) & {f3(t_.mean())} ({t_.std(ddof=1):.3f}) \\\\")
    body = [r"\begin{tabular}{@{}rrcc@{}}", r"\toprule", r"Input (ticks) & (h) & dev.\ OOF F1 (s.d.) & Test F1 (s.d.) \\", r"\midrule", *rows,
            r"\bottomrule", r"\end{tabular}", r"\par\smallskip\footnotesize Always-on TCN. Candidates 14, 27, 40 and 96 were fixed before the runs; "
            r"$^a$54 was run after 40 had been chosen."]
    out["S3"] = ("TCN input length.", "tab:s_len", [("", body)])
    return out


def event_lists():
    """Longtables of every hand label (test events with detection counts; development annotations). Written directly (no table float)."""
    lab = pd.read_csv(RES / "paper/labels_1018.csv")
    t = lab[lab.sat == "metop03"].sort_values("onset_utc").copy()
    t["tp_seeds_gated"] = t.event_id.map(v4_tp_seeds("gated"))      # Rule-gated = 배포 표(v4)
    # Rule·상시 TCN 도 배포 표(v4, 창 비율)로 센다 — 열 합 / 3 이 본문 표의 TP 와 같아야 한다(아래 assert)
    t["tp_seeds_fsm"] = t.event_id.map(3 * v4_tp_seeds("rule"))      # Rule 은 결정적(시드 하나) → 0 또는 3
    t["tp_seeds_ai"] = t.event_id.map(v4_tp_seeds("tcn"))
    for op, col in (("Rule, window", "tp_seeds_fsm"), ("TCN, window", "tp_seeds_ai"), ("rule-gated TCN", "tp_seeds_gated")):
        assert t[col].notna().all() and abs(t[col].sum() / 3 - v4_rows(op).tp.mean()) < 1e-9, (op, t[col].sum() / 3, v4_rows(op).tp.mean())
    rows = []
    for r in t.itertuples():
        pfu = "--" if pd.isna(r.catalogue_max_pfu) else str(r.catalogue_max_pfu)
        det = "/".join(str(int(v)) if pd.notna(v) else "--" for v in (r.tp_seeds_fsm, r.tp_seeds_ai, r.tp_seeds_gated))
        rows.append(f"{int(r.event_id)} & {r.onset_utc} & {r.end_utc} & {r.duration_h:.1f} & {int(r.n_peaks)} & {r.intensity:.2f}"
                    f"{'$^*$' if r.small else ''} & {pfu} & {det} \\\\")
    S5 = [r"{\small\setlength{\tabcolsep}{4pt}", r"\begin{longtable}{@{}rllrrrrc@{}}",
          r"\caption{Metop-C test events (hand labels).}\label{tab:s_test_events}\\",
          r"\toprule", r"\# & Onset (UTC) & End (UTC) & Dur.\ (h) & Peaks & Intensity & NOAA pfu & Detected \\", r"\midrule", r"\endfirsthead",
          r"\toprule", r"\# & Onset (UTC) & End (UTC) & Dur.\ (h) & Peaks & Intensity & NOAA pfu & Detected \\", r"\midrule", r"\endhead",
          r"\bottomrule", r"\endfoot", *rows, r"\end{longtable}}",
          r"{\footnotesize Intensity: median count rate inside the labeled interval / median over the 24\,h before onset; $^*$small ($<1.2$). "
          r"NOAA pfu: peak $>$10\,MeV flux of the matched NOAA SPE list event (-- none). "
          r"Detected: number of seeds (of 3; the deterministic rule scores 0 or 3) that matched the event, rule / always-on TCN / rule-gated TCN, "
          r"deployed tables of Table~2 of the main text (column sums divided by 3 give its TP).\par}"]
    d = lab[lab.sat != "metop03"].sort_values(["sat", "onset_utc"])
    sname = {"noaa15": "NOAA-15", "noaa18": "NOAA-18", "noaa19": "NOAA-19", "metop02": "Metop-A", "metop01": "Metop-B"}
    items = [f"{sname[r.sat]} & {r.onset_utc} & {r.end_utc} & {r.intensity:.2f}" for r in d.itertuples()]
    half = (len(items) + 1) // 2
    rows6 = [items[i] + " & " + (items[i + half] if i + half < len(items) else "& & &") + r" \\" for i in range(half)]
    S6 = [r"{\footnotesize\setlength{\tabcolsep}{3pt}",
          r"\begin{longtable}{@{}lllr@{\hspace{10pt}}lllr@{}}",
          r"\caption{Development annotations (hand labels, 2013--2018).}\label{tab:s_dev_events}\\",
          r"\toprule", r"Spacecraft & Onset & End & Int. & Spacecraft & Onset & End & Int. \\", r"\midrule", r"\endfirsthead",
          r"\toprule", r"Spacecraft & Onset & End & Int. & Spacecraft & Onset & End & Int. \\", r"\midrule", r"\endhead",
          r"\bottomrule", r"\endfoot", *rows6, r"\end{longtable}}"]
    (OUT / "S5_events.tex").write_text("\n".join(S5) + "\n", encoding="utf-8")
    (OUT / "S6_dev_events.tex").write_text("\n".join(S6) + "\n", encoding="utf-8")
    t.drop(columns=["set"]).to_csv(OUT / "S5_test_events.csv", index=False)
    d.drop(columns=["set"]).to_csv(OUT / "S6_dev_annotations.csv", index=False)


# ------------------------------------------------------------------ writers
def full_width(p):
    """Column-only tabulars (no p-columns) are stretched to the text width so stacked sub-tables share one width."""
    out, wide = [], False
    for l in p:
        if l.startswith(r"\begin{tabular}{@{}") and "p{" not in l:
            l, wide = l.replace(r"\begin{tabular}{@{}", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}", 1), True
        elif l == r"\end{tabular}" and wide:
            l, wide = r"\end{tabular*}", False
        out.append(l)
    return out


SIZE = {"T3": r"\footnotesize"}          # 표 글자 크기(기본 \small, 키 "T3" 만 작게)


def write(tables, fname_prefix=""):
    OUT.mkdir(exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    for key, (cap, lab, parts) in tables.items():
        lines = [r"\begin{table}[!tbp]", r"\centering", rf"\caption{{{cap}}}", rf"\label{{{lab}}}", SIZE.get(key, r"\small")]
        for _, p in parts:
            lines += full_width(p)
        lines += [r"\end{table}"]
        (OUT / f"{key}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for pid, p in parts:
            (OUT / "parts" / f"{key}{pid}.tex").write_text("\n".join(l for l in full_width(p) if l != r"\par\medskip") + "\n", encoding="utf-8")


if __name__ == "__main__":
    import sys
    NUM = {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5, "S1": "S1", "S2": "S2", "S3": "S3"}
    if True:
        # T3.tex(배포 표 → 탑재 코어)는 08_main_tables_figs.supp_t3 가 쓴다.
        main_t = t1()
        sup_t = s_tables()
        event_lists()
        write(main_t)
        write(sup_t)
        (OUT / "tables_spec.json").write_text(json.dumps({**main_t, **sup_t}, ensure_ascii=False, indent=0), encoding="utf-8")
        pd.DataFrame(LEDGER).to_csv((_EW / "sem2/results/paper_figs/evidence_numbers.csv"), index=False)
