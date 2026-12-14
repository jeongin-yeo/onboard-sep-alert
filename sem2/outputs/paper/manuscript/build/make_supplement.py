"""Generate the English Supplement LaTeX (manuscript/supplement_en.tex) and the four event-list CSV files (Data_S1-S4).
본문과 같은 elsarticle preprint 12pt. 절 구성(body()):

  S1 입력 채널(omni P6)            그림 figS6_channels (code/7_paper/31_channel_figure.py 가 manuscript/figs 에 바로 씀)
  S2 TCN 학습                      시드별 학습 곡선 그림 figS_learning (outputs/paper/tables_figs/figs 에서 복사), 입력 길이별 개발 F1
  S3 운용점 선택(공통 격자 + D, 개발 F1 1순위)  표 op_table(results/operating_points.json 의 격자 폴더, 방식별 상위 5 + D 값별 최고)
  S4 하드웨어 측정 방법·재생 사례   표 S_methods(줄 이름은 본문 표 4·5 와 같게), 사례 표(results/jetson_cases_1018.json + S5_test_events.csv 사건),
                                   전체 분포 표(평균·중앙값·p99·최대) = results/hw_distribution.json(code/7_paper/26_hw_distribution.py),
                                   그림 figS_jetson_cases·figS_pixhawk_cases (build/make_supplement_figures.py)
  S5 자료 26개                     표(other_detectors weak_sets.csv), 그림 figS_records (build/make_supplement_figures.py records)
  S6 사건 목록                     요약 표 하나 + CSV 4개(manuscript/Data_S1–S4: Metop-C 시험 62 · 개발 168 ·
                                   세 검출기 손라벨 136 · NOAA SPE list 1992-07-08 이후 184)
  시험 이름과 본문 절 번호는 문서를 다 만든 뒤 본문과 같게 바꾼다(TERMS, TERMS_1211).
  bg_tables()(배경 추정기 비교 표)는 body() 에서 쓰지 않는다.

Usage (from sem2/): python outputs/paper/manuscript/build/make_supplement.py   → manuscript/supplement_en.tex (+ figs 복사, Data_S1–S4 CSV)
  먼저 build/make_supplement_figures.py records|jetson|pixhawk 로 그림 셋을 만들어 둔다.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P1205 = HERE.parent
ACTA = next(q for q in HERE.parents if q.name == "sem2")
EW = ACTA.parent
REV7 = ACTA / "outputs/paper/tables_figs"
MULTI = EW / "other_detectors"
sys.path.insert(0, str(ACTA / "code/lib"))
import catalogue_build as CB  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import hardware_values as HW  # noqa: E402  본문 표 4 와 같은 대기 전력 범위

OUT = P1205 / "supplement_en.tex"
_DOI = HERE / "repo_doi.txt"                 # DOI of the public repository, if the file is there; otherwise a red placeholder in S6
REPO_S6 = (r"(Zenodo/GitHub, \url{https://doi.org/" + _DOI.read_text(encoding="utf-8").split()[0].strip() + "})" if _DOI.exists()
           else r"(Zenodo/GitHub)~\textcolor{red}{[Zenodo/GitHub repository DOI]}")
FIGS = ["figS_learning.pdf"]   # tables_figs 에서 복사하는 그림. 채널 그림은 code/7_paper/31_channel_figure.py(log 배경)가 manuscript/figs 에 바로 쓴다
CSV = ("Data_S1_metopc_test_events.csv", "Data_S2_development_events.csv", "Data_S3_other_detector_events.csv", "Data_S4_noaa_spe_list.csv",
       "Data_S5_swpc_alert_delays.csv")                                       # per-event table of the delays in Section 3.1


def tex(s):
    s = "" if s is None or (isinstance(s, float) and s != s) else str(s)
    return s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def dec3(m):                                   # .764 → 0.764 (원고 규칙)
    return m.group(1) + "0." + m.group(2)


def floatH(t):                                 # 생성 표: 본문과 같은 떠다니는 위치(빈 쪽을 줄임)
    t = re.sub(r"\\begin\{table\*?\}\[[^\]]*\]", r"\\begin{table}[!htbp]", t)
    return t.replace(r"\end{table*}", r"\end{table}")


# ------------------------------------------------------------------ 표: 배경 추정기
def bg_tables():
    a2 = floatH((REV7 / "tables/A2_bg.tex").read_text(encoding="utf-8"))
    a2 = a2.replace("Background estimators compared on the development data.", "Definitions of the background estimators compared on the development data.")
    assert "\\footnotesize\n\\begin{tabular}" in a2
    a2 = a2.replace("\\footnotesize\n\\begin{tabular}", "\\scriptsize\n\\begin{tabular}")
    r1 = floatH((REV7 / "tables/R1_bg.tex").read_text(encoding="utf-8"))
    r1 = re.sub(r"(& |\{)\.(\d{3})", dec3, r1)
    r1 = r1.replace("full definitions and settings are in Supplementary Table~S2", "definitions and settings in Table~\\ref{tab:bgdef}")
    assert r1.count("always-on rule") == 1
    r1 = r1.replace("always-on rule", "always-on Rule")                      # 방법 이름은 대문자 Rule
    assert ".7" not in re.sub(r"0\.\d{3}", "", r1.split("\\midrule")[1].split("\\bottomrule")[0]), "R1 값 형식"
    return a2, r1


# ------------------------------------------------------------------ 표: 운용점 선택(공통 격자 + D, 개발 F1 1순위)
def op_table(top=5):
    """운용점 파일(results/operating_points.json)의 방식별 격자 폴더 grid_<방식>.csv 를 고르는 코드와 같은 순서(opselect._order)로 —
    방식마다 상위 top 개와, D 가 있는 격자는 D 값마다 최고 줄. 1순위 = 운용점(opselect.op_from_grid 와 같은지 확인)."""
    import opselect as OS
    ops = json.loads((ACTA / "results/operating_points.json").read_text(encoding="utf-8"))
    src = ops["source"]
    assert isinstance(src, dict) and OS.PICK == "best", (src, OS.PICK)
    pct = lambda v: f"{round(100 * float(v))}\\,\\%"

    def setting(md, r):
        if md == "rule":
            return (f"$k$ {r.k:g}, $D$ {r.D:g}; {pct(r.q)} of {int(r['T'])}\\,min; release $\\le${pct(r.qe)} of {int(r.Te)}\\,min")
        if md == "ai":
            return (f"$\\tau_\\mathrm{{on}}$ {r.ts:g}, {pct(r.q)} of {int(r['T'])}\\,min; $\\tau_\\mathrm{{off}}$ {r.te:g}, "
                    f"$\\le${pct(r.qe)} of {int(r.Te)}\\,min")
        return (f"$k$ {r.k:g}, $D$ {r.D:g}; gate {int(r.Tg)}\\,min; $\\tau_\\mathrm{{on}}$ {r.ts:g} for {int(r['T'])}\\,min; "
                f"$\\tau_\\mathrm{{off}}$ {r.te:g} for {int(r.Te)}\\,min")
    NAME = {"rule": "Rule", "ai": "TCN", "gated": r"Rule-gated\newline TCN"}   # 12-14: 좁은 칸에서 두 줄
    rows, n_cand = [], {}
    for md in ("rule", "ai", "gated"):
        g = OS._order(pd.read_csv(ACTA / src[md] / f"grid_{md}.csv"))
        assert OS.op_from_grid(md, g) == ops[md], md                    # 1순위 = 발행된 운용점
        n_cand[md] = len(g)
        g["rank"] = range(1, len(g) + 1)
        sel = [(r, "") for _, r in g.head(top).iterrows()]
        if "D" in g:
            sel += [(gd.iloc[0], f"best with $D$ {D_:g}") for D_, gd in g.groupby("D", sort=True) if gd.iloc[0]["rank"] > top]
        for i, (r, note) in enumerate(sel):
            calls = f"{100 * r.calls:.2f}" if "calls" in g else "--"
            rows.append(f"{NAME[md] if i == 0 else ''} & {int(r['rank']):,} & {setting(md, r)} & {r.f1:.3f} & {r.fp:.1f} & {calls} \\\\")   # 12-14: note 칸 → 각주
        rows.append(r"\addlinespace")
    body = "\n".join(rows[:-1])
    cap = (r"Highest-ranked candidates of the common grid (Table~2 of the main text) for each algorithm; rank~1 is the operating point. "
           f"Candidates: Rule {n_cand['rule']:,}, TCN {n_cand['ai']:,}, Rule-gated TCN {n_cand['gated']:,}.")
    note = (r"FP: false alarms. Calls: share of ticks with the gate open. $D$: minimum rise in the threshold "
            r"$10^{m+\max(ks,\,D)}$ (dex). " f"Rows with rank greater than {top}: the best candidate with that $D$.")                                # 12-14: 순위 규칙·채점 방법은 S3 본문으로
    return (r"\begin{table}[!htbp]" + "\n\\centering\n\\caption{" + cap + "}\n\\label{tab:s_ops}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
            r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.4cm}r>{\raggedright\arraybackslash}p{0.6\linewidth}rrr@{}}" + "\n\\toprule\n"
            r"Algorithm & Rank & Setting & F1 & FP & Calls\,(\%) \\" + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n"
            r"\par\smallskip\footnotesize\raggedright " + note + "\n\\end{table}\n")


def methods_table():
    t = floatH((REV7 / "tables/en/S_methods.tex").read_text(encoding="utf-8"))
    # 줄 이름은 본문 표 4·5 와 같게, CPU·전력 집계는 두 플랫폼 같은 기준(26_hw_distribution)
    for a, b in METHODS:
        assert t.count(a) == 1, (t.count(a), a)
        t = t.replace(a, b)
    assert t.count("\\footnotesize\n") == 1
    w = r"p{0.17\linewidth}", r"p{0.39\linewidth}>{\raggedright\arraybackslash}p{0.39\linewidth}"
    assert t.count(w[0]) == 1 and t.count(w[1]) == 1
    t = t.replace(w[0], r"p{0.175\linewidth}").replace(w[1], r"p{0.375\linewidth}>{\raggedright\arraybackslash}p{0.42\linewidth}")
    return t.replace("\\footnotesize\n", "\\footnotesize\\linespread{1}\\selectfont\\setlength{\\tabcolsep}{3pt}\n")         # 한 쪽에 들어가게


JUDGE = "judgment included, median 4--5\\,\\textmu s"
NINE = "nine-interval replay test"
SPEED_PX = f"{HW.PX_SPEED_TXT[0]}--{HW.PX_SPEED_TXT[1]}"
METHODS = [
    ("Instruments and functions behind the resource values of Tables~3 and 4 of the main text.",
     r"Measurement instruments, functions, and test conditions for the hardware metrics in Tables~4 and 5 of the main text and Table~\ref{tab:hwdist}."),
    (r"$t_\mathrm{tick}$, $t_\mathrm{TCN}$ &", "Time per tick, TCN inference (full-period test) &"),
    ("summed per tick by the 15-min tick time &", "summed per tick by the 15-min tick time; TCN inference: the call in the AI node; input at 12,000$\\times$ real time (75\\,ms per tick) &"),
    ("full test period from the SD card", "synchronous unthrottled SD-card read, " + SPEED_PX + "$\\times$ real time; TCN inference: ticks with a network call in a second run "
     "with 15-min input (" + JUDGE + ")"),
    ("Storage & size", "Storage size & size"),
    (r"RSS, $\Delta$RAM & VmRSS", f"Resident memory, memory growth ({NINE}) & VmRSS"),
    ("before input and increase in a run &", "sum of the nodes before input and its increase during the replay &"),
    ("Stack peak &", f"Peak stack use ({NINE}) &"),
    (r"$\Delta$CPU & \texttt{utime + stime} of the node processes from \texttt{/proc/<pid>/stat}, minus idle nodes &",
     rf"CPU load increase ({NINE}) & \texttt{{utime + stime}} of the node processes from \texttt{{/proc/<pid>/stat}}, 1\,Hz; minus the mean of the same nodes without input &"),
    (r"(share of time outside the idle task), minus the adjacent idle phases", r"(share of time outside the idle task), 2\,Hz; minus the mean of the adjacent idle phases"),
    (r"$P_\mathrm{board}$, $\Delta P$ & \texttt{tegrastats} VDD\_IN (board input), 1\,Hz, mean; minus idle nodes &",
     rf"Board power increase ({NINE}) & \texttt{{tegrastats}} VDD\_IN (board input), 1\,Hz; statistic of the replay samples minus the same statistic of the same nodes without input &"),
    (r"(\texttt{battery\_status}, 5\,Hz), median; minus idle phases", r"(\texttt{battery\_status}, 5\,Hz); statistic of the replay samples minus the same statistic "
     r"of the adjacent idle phases"),
    (r"$t_\mathrm{alert\to arm}$ &", f"Alert to armed state ({NINE} with arming enabled) &"),
    (r"FC CPU, rate delay, missed samples & flight log of the flight computer & \texttt{cpuload}; \texttt{vehicle\_angular\_velocity} timestamp $-$ timestamp\_sample; "
     r"logged intervals over 1.5 times the nominal \\",
     r"CPU load, rate delay, missed rate samples, board power (20-ms load test) & flight computer: flight log, as in the right column; board power of the AI co-processor: "
     r"\texttt{tegrastats} VDD\_IN, 1\,Hz, mean & \texttt{cpuload}, mean; \texttt{vehicle\_angular\_velocity} timestamp $-$ timestamp\_sample; logged intervals "
     r"over 1.5 times the nominal; battery voltage $\times$ current, 5\,Hz, mean \\"),
]


# ------------------------------------------------------------------ 표: 하드웨어 실측값의 전체 분포
def dist_table():
    H = json.loads((ACTA / "results/hw_distribution.json").read_text(encoding="utf-8"))
    JJ, PP, AA = H["jetson"], H["pixhawk"], H["alert_to_armed"]
    ALG = ("rule", "tcn", "gated")
    v3 = {k for k, v in H["jetson_e2e_runs"].items() if v["core_v3"]}

    def num(v, n):
        t = f"{v:,.{n}f}"
        return t.lstrip("-") if float(t.replace(",", "")) == 0 else t.replace("-", "$-$")
    rows = []

    def block(key, lab, n):
        for i, (st, nm) in enumerate((("mean", "Mean"), ("median", "Median"), ("p99", "p99"), ("max", "Maximum"))):
            c = []
            for p, Q in (("j", JJ), ("p", PP)):
                for a in ALG:
                    ok = key in Q and a in Q[key]
                    c.append(num(Q[key][a][st], n) + (r"$^{\dagger}$" if p == "j" and key in ("tick", "tcn") and a in v3 else "") if ok else "--")
            rows.append(f"{lab if i == 0 else ''} & {nm} & " + " & ".join(c) + r" \\")
        rows.append(r"\addlinespace")
    head = lambda t: rows.append(r"\multicolumn{8}{@{}l}{\textit{" + t + r"}} \\")
    head("Full-period test (271,680 ticks)")
    block("tick", "Time per tick (ms)", 2)
    block("tcn", "TCN inference (ms)", 2)
    rows[-1] = r"\midrule"
    head(r"Nine-interval replay test (9 intervals $\times$ 3 runs, 9,000$\times$ real time)")
    block("rss", "Resident memory (MB)", 1)
    block("growth", "Memory growth (MB)", 2)
    block("cpu", r"CPU load increase (\% of a core)", 1)
    block("power", "Board power increase (W)", 2)
    rows[-1] = r"\midrule"
    head("Nine-interval replay test with arming enabled (39 alerts, Rule-gated TCN)")
    for i, (st, nm) in enumerate((("min", "Minimum"), ("median", "Median"), ("mean", "Mean"), ("p95", "p95"), ("max", "Maximum"))):
        rows.append(f"{'Alert to armed state (ms)' if i == 0 else ''} & {nm} & " + r"\multicolumn{3}{c}{" + num(AA["jetson"][st], 2) + r"} & \multicolumn{3}{c}{"
                    + num(AA["pixhawk"][st], 2) + r"} \\")
    rng = lambda Q, k: (min(Q[k][a]["n"] for a in ALG), max(Q[k][a]["n"] for a in ALG))
    nj, nc, npw, nr = rng(JJ, "cpu"), rng(PP, "cpu"), rng(PP, "power"), rng(JJ, "rss")
    f5 = [x for a in ALG for x in (PP["power"][a]["fraction_above_5w"]["replay"], *PP["power"][a]["fraction_above_5w"]["idle"])]
    assert max(abs(PP["growth"][a][s]) for a in ALG for s in ("mean", "median", "p99", "max")) < 0.005
    prose = (r"In the full-period test, ticks closed together after a data gap share their time equally. "
             r"In the nine-interval replay test, the statistics are those of the pooled raw samples of the 27 runs of each algorithm recorded while data were replayed, "
             f"on both testbeds without averaging per interval or run (Jetson 1\\,Hz, about {round(np.mean(nj), -2):,.0f} samples; Pixhawk CPU load and heap 2\\,Hz, about "
             f"{round(np.mean(nc), -2):,.0f}, power 5\\,Hz, about {round(np.mean(npw), -2):,.0f}). "
             f"Resident memory was taken before input ({nr[0]}--{nr[1]} samples), and memory growth relative to the median before input of the same run (Jetson) or to the "
             r"idle phases (Pixhawk heap). The idle values come from four 10-min phases on the Jetson and from the 10-min phases before and after the replays on the Pixhawk. "
             r"Pixhawk samples within 6\,s of a console query of the test script were left out. "
             f"The p99 and maximum of the Pixhawk power reflect short current pulses above 5\\,W in {100 * min(f5):.0f}--{100 * max(f5):.0f}\\,\\% of the idle and replay samples alike, likely periodic "
             f"status pulses from the idle motor controllers (ESCs); in the 20-ms load test (Table~5 of the main text) their share was {HW.FC_PULSE[0]}--{HW.FC_PULSE[1]}\\,\\%, so its "
             r"phase means are not directly comparable with the idle power of Table~4 of the main text.")
    note = (r"Quantities as defined in Table~\ref{tab:s_methods}; aggregation in Section~\ref{sec:dist}. Gated: Rule-gated TCN."
            + (r" $^{\dagger}$Measured with the previous core (v3)." if v3 else ""))   # how the values are aggregated is explained in the text of S4.4
    return (prose + "\n\n" + r"\begin{table}[!htbp]" + "\n\\centering\n" + r"\caption{Full statistical distributions of the processing time, resource use, and alert-to-action delay measured on the two testbeds "
            r"(Tables~4 and 5 of the main text).}" + "\n\\label{tab:hwdist}\n"
            r"\footnotesize\linespread{1}\selectfont\setlength{\tabcolsep}{3pt}\setlength{\defaultaddspace}{0.25em}\renewcommand{\arraystretch}{0.86}" + "\n"
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll*{6}{>{\raggedleft\arraybackslash}p{0.95cm}}@{}}" + "\n\\toprule\n"
            r" & & \multicolumn{3}{c}{\shortstack{Jetson Orin Nano\\ROS~2 (Python)}} & \multicolumn{3}{c}{\shortstack{Pixhawk 6X\\PX4 (C99)}} \\" + "\n"
            r"\cmidrule(lr){3-5}\cmidrule(l){6-8}" + "\n" + r"Quantity & Statistic & Rule & TCN & Gated & Rule & TCN & Gated \\" + "\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular*}\n" + r"\par\smallskip\scriptsize\raggedright " + note + "\n\\end{table}\n")


# ------------------------------------------------------------------ 표: 재생 사례 9개
CASE_TXT = {   # 사례 이름은 그림(make_supplement_figures.CASE_NAME)과 같게, 고른 까닭은 results/jetson_cases_1018.json "why" 의 영문
    "quiet": ("Quiet", "no labeled event; 2.3\\,\\% of ticks missing"),
    "small": ("Small event", "small event (intensity below 1.2)"),
    "large": ("Large event", "intensity above 3.5, 232-h event"),
    "double": ("Two peaks", "one event with two peaks"),
    "triple": ("Three peaks", "one event with three peaks"),
    "cluster": ("Four events", "four events within three weeks"),
    "missed": ("Missed event", "missed by the Rule-gated TCN at the operating point used when the intervals were chosen (18 October 2026)"),
    "false_alarm": ("False alarm", "Rule-gated TCN false alarm at 2022-02-16 19:45 UTC (seed 0) at the same operating point"),
    "gap": ("Data gap", "43 missing ticks inside the interval"),
}


def cases_table():
    cs = json.loads((ACTA / "results/jetson_cases_1018.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(REV7 / "tables/S5_test_events.csv").set_index("event_id")
    rows = []
    for c in cs["cases"]:
        name, why = CASE_TXT[c["case"]]
        e = (f"\\#{c['events'][0]}--\\#{c['events'][-1]}" if len(c["events"]) > 2 else ", ".join(f"\\#{i}" for i in c["events"])) or "--"
        iv = [ev.loc[i, "intensity"] for i in c["events"]]
        ints = (f"{min(iv):.2f}--{max(iv):.2f}" if len(iv) > 2 else ", ".join(f"{v:.2f}" for v in iv)) or "--"
        rows.append(f"{name} & {c['measure_from']} & {c['end']} & {c['days']:.0f} & {e} & {ints} & {why} \\\\")
    tot = sum(c["days"] for c in cs["cases"])                              # 12-14: days = measure_from–end(앞 하루 준비는 따로)
    assert round(tot) == 115, tot                                            # S4.1 본문 '(115 days)'
    return r"""\begin{table}[!htbp]
\centering
\caption{Nine Metop-C intervals used in the nine-interval replay test (Tables~4 and 5 of the main text). Each interval is preceded by one day of data that initializes the background; this day is replayed with the interval and included in the measured statistics.}
\label{tab:cases}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lllrll>{\raggedright\arraybackslash}p{0.28\linewidth}@{}}
\toprule
Interval & From (UTC) & To (UTC) & Days & Events & Intensity & Chosen as \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize\raggedright Events: event numbers in \texttt{""" + tex(CSV[0]) + r"""} (Table~\ref{tab:files}); intensity as defined in Section~2.2 of the main text.
\end{table}
"""


# ------------------------------------------------------------------ 표: 자료 26개
SRC = {  # 자료 → (검출기·채널, 인용, 받은 곳). 받은 곳은 other_detectors/data/inventory·각 폴더 manifest 기준
    "SEM-2": ("SEM-2 MEPED, omni P6", r"\cite{ncei_sem2}", "NCEI"),
    "PROBA-1": ("SREM, S14", r"\cite{mohammadzadeh2003}", "PSI"),
    "REACH-136 W": ("REACH dosimeter, W", r"\cite{guild2022reach}", "CDAWeb"),   # 12-14: 본문 Data availability 처럼 NASA SPDF/CDAWeb 하나로
    "GPS ns56 P2": ("CXD, P2", r"\cite{morley2017}", "NCEI"),
    "INTEGRAL": ("IREM, S14", r"\cite{mohammadzadeh2003}", "PSI"),
    "SOHO EPHIN": ("EPHIN, B detector", r"\cite{heber2026ephin}", "Zenodo"),
    "Herschel": ("SREM, S14", r"\cite{sandberg2012}", "PSI"),
    "Planck": ("SREM, S14", r"\cite{sandberg2012}", "PSI"),
    "CRaTER": ("CRaTER, good events", r"\cite{spence2010}", "PDS"),
    "BioSentinel": ("LET spectrometer, dose", r"\cite{lingam2025}", "CDAWeb"),
    "SAMPEX": ("PET, PLO", "", "Caltech"),
    "CIRBE |λm|≥45°": ("REPTile-2, PEN", r"\cite{cirbe_l1v3}", "LASP"),
    "CSSWE |λm|≥45°": ("REPTile, P1", "", "CDAWeb"),
    "AeroCube-6 A": ("dosimeter, dos3", "", "CDAWeb"),
    "AeroCube-6 B": ("dosimeter, dos3", "", "CDAWeb"),
    "STEREO-A": ("IMPACT HET, P sum", r"\cite{stereo_het_l1}", "CDAWeb"),
    "STEREO-B": ("IMPACT HET, P sum", r"\cite{stereo_het_l1}", "CDAWeb"),
    "Rosetta": ("SREM, S14", "", "PSI"),
    "Parker Solar Probe": ("EPI-Hi HET, H15", "", "CDAWeb"),
}
ORBIT = {"LEO": "LEO", "MEO (GNSS)": "MEO", "HEO": "HEO", "L1": "L1", "L2": "L2", "Moon": "Lunar",
         "helio (trailing)": "Helio.", "helio (near Earth)": "Helio.", "helio (deep space)": "Helio.", "helio (inner)": "Helio."}
WHY = {"SAMPEX": "b", "CIRBE |λm|≥45°": "a", "CSSWE |λm|≥45°": "a", "AeroCube-6 A": "b", "AeroCube-6 B": "a",
       "STEREO-A": "c", "STEREO-B": "d", "Rosetta": "a", "Parker Solar Probe": "e"}         # 선택에서 뺀 주된 까닭 a–e(표 각주)


def records_table():
    """Portrait table: one header line per group, From and To in one Period column, reason for exclusion as a superscript on the record name."""
    rec = json.loads((P1205 / "figs/figS_records.json").read_text(encoding="utf-8"))["sets"]
    w = pd.read_csv(MULTI / "results/uni_1031/recipe_grid_46d967ad/weak_sets.csv").set_index("set")
    head = {1: "Used for the settings: inside the magnetosphere (LEO, MEO)",
            12: "Used for the settings: outside the magnetosphere (HEO, L1, L2, lunar, heliocentric)",
            18: "Scored but excluded from the selection (superscript: main reason)"}
    rows, by_src = [], {}
    for r in rec:
        nm, x = r["set"], w.loc[r["set"]]
        ins, ci, src = SRC.get(nm, SRC["SEM-2"])
        want = 1 if r["n"] <= 11 else 12 if r["n"] <= 17 else 18
        assert (r["group"] == "inside") == (want == 1) or r["excluded"], nm
        assert r["excluded"] == (want == 18), nm
        if r["n"] in head:
            if r["n"] != 1:
                rows.append(r"\addlinespace")
            rows.append(r"\multicolumn{9}{@{}l}{\textit{" + head[r["n"]] + r"}} \\")
        shown = nm.replace(" |λm|≥45°", "$^{\\dagger}$") + (f"$^{{{WHY[nm]}}}$" if r["excluded"] else "")   # 12-14: 그림 S6 의 ∗(뺀 기록)와 겹치지 않게 †
        last = (pd.Timestamp(x.end) - pd.Timedelta(days=1)).strftime("%Y-%m")                              # 12-14: end 는 끝점 제외 → 마지막 달
        rows.append(f"{r['n']} & {shown} & {ins}~{ci} & {ORBIT[x.orbit]} & {x.start[:7]}--{last} & {100 * x.valid_frac:.1f} & "
                    f"{int(x.n_events)} & {int(x.events_covered)} & {x.own_f1:.3f} \\\\")
        by_src.setdefault(src, []).append(r["n"])
    def runs(ns):                                # 1, 2, 3, 5 → 1--3, 5
        out, a = [], ns[0]
        for i, n in enumerate(ns):
            if i + 1 == len(ns) or ns[i + 1] != n + 1:
                out.append(f"{a}--{n}" if n - a > 1 else f"{a}, {n}" if n > a else f"{a}")
                if i + 1 < len(ns):
                    a = ns[i + 1]
        return ", ".join(out)
    SRC_NAME = [("NCEI", "NOAA National Centers for Environmental Information"), ("PSI", "ESA SREM archive at the Paul Scherrer Institute"),
                ("CDAWeb", "NASA SPDF/CDAWeb"),("PDS", "Planetary Data System PPI node"),
                ("Zenodo", "Zenodo"), ("Caltech", "Caltech SAMPEX Data Center"), ("LASP", "LASP CIRBE data products")]
    assert set(by_src) == {k for k, _ in SRC_NAME} and sum(map(len, by_src.values())) == 26, by_src
    srcs = "; ".join(f"{nm_}: {runs(sorted(by_src[k]))}" for k, nm_ in SRC_NAME)   # 12-14: Source 칸 대신 기록 번호로
    return r"""\begin{table}[!htbp]
\centering
\caption{The 26 detector records examined for the default Rule settings (Section~5 of the main text). Records 1--17 were used to select the settings; records 18--26 were scored but excluded from the selection.}
\label{tab:records}
\scriptsize\setlength{\tabcolsep}{2.4pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rl>{\raggedright\arraybackslash}p{3.3cm}llrrrr@{}}
\toprule
No. & Record & Instrument, channel & Orbit & Period & Valid (\%) & NOAA & Covered & Own F1 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\par\smallskip\scriptsize\raggedright
Valid: share of valid 15-min ticks in the period. NOAA: events of the NOAA SPE list~\cite{noaa_spe} in the period; Covered: those with valid data in at least half of the 24\,h after the begin time. Own F1: best F1 of the record's own Rule on the common grid of Table~2 of the main text, scored against the NOAA list. $^{\dagger}$Magnetic latitude $|\lambda_m|\ge45^\circ$ only. $^{a\text{--}e}$Main reason for exclusion (Section~\ref{sec:records}).
Sources (record numbers): """ + srcs + r""".
\end{table}
"""


# ------------------------------------------------------------------ 사건 목록
def input_length():
    """TCN 입력 길이별 개발 OOF F1(시드 3개 평균) — 02_tables_metopc S3 과 같은 줄(채택한 설정, 손라벨)"""
    out = {}
    for n, tag in ((14, ""), (27, "_win27"), (40, "_win40"), (54, "_win54"), (96, "_win96")):
        x = pd.read_csv(ACTA / f"results/eval_1015/v_madlog_W1{tag}/rows.csv")
        x = x[(x.setting == "split") & (x.variant == "tuned") & (x["mode"] == "ai") & (x.scoring == "h") & (x["where"] == "src")].groupby("seed").f1.first()
        assert len(x) == 3, tag
        out[n] = (x.mean(), x.std(ddof=1))
    assert max((14, 27, 40, 96), key=lambda n: out[n][0]) == 40 and out[54][0] - out[40][0] < out[40][1]
    return {n: f"{v[0]:.3f}" for n, v in out.items()}, f"{out[40][1]:.3f}"


def noaa_list():
    full, skipped = CB.parse_html((ACTA / "data/catalogue/sep_page_20260930.html").read_text(encoding="utf-8"))
    assert skipped == 0
    f = full[full.begin_time >= pd.Timestamp("1992-07-08", tz="UTC")].reset_index(drop=True)
    f.insert(0, "no", range(1, len(f) + 1))
    cat = pd.read_csv(ACTA / "data/catalogue/noaa_sep_catalogue.csv")               # 본문 손라벨 표의 catalogue_id(2013– 번호)
    m = {}
    for r in cat.itertuples():                                                       # 127·128 은 시작 시각이 같아(2014-01-06 09:15) 최대 시각도 맞춤
        hit = f.loc[(f.begin_time == pd.Timestamp(r.begin_time)) & (f.max_time == pd.Timestamp(r.max_time)), "no"]
        assert len(hit) == 1, (r.catalogue_id, len(hit))
        m[int(r.catalogue_id)] = int(hit.iloc[0])
    assert len(set(m.values())) == len(m)
    dev = (f.begin_time >= pd.Timestamp("2013-01-01", tz="UTC")) & (f.begin_time < pd.Timestamp("2019-01-01", tz="UTC"))
    test = f.begin_time >= pd.Timestamp("2019-01-01", tz="UTC")
    assert dev.sum() == 21 and test.sum() == 44, (dev.sum(), test.sum())
    f["per"] = ""
    f.loc[dev, "per"] = "D"
    f.loc[test, "per"] = "T"
    return f, m


NOTE_FIX = {"waverings": "wavering"}                                        # 메모 철자(라벨 원본은 동결이라 여기서만 고침)


def event_files():
    """사건 목록 CSV 4개(manuscript/Data_S*.csv)를 쓰고 요약 표에 쓸 자료틀을 돌려준다. 시각은 UTC, noaa_no = Data S4 의 번호."""
    noaa, idmap = noaa_list()
    nid = lambda c: ";".join(str(idmap[int(float(x))]) for x in str(c).split(";")) if pd.notna(c) and str(c) != "" else ""
    yn = lambda b: "yes" if str(b) == "True" else ""
    fix = lambda n: "" if pd.isna(n) else NOTE_FIX.get(n, n)
    ts = lambda x: pd.Timestamp(x).strftime("%Y-%m-%d %H:%M")

    def hand(f, n):
        d = pd.read_csv(REV7 / "tables" / f)
        assert len(d) == n, (f, len(d))
        return d, pd.DataFrame(dict(no=d.event_id, onset_utc=d.onset_utc, end_utc=d.end_utc, duration_h=d.duration_h.map("{:.1f}".format), n_peaks=d.n_peaks,
                                    intensity=d.intensity.map("{:.2f}".format), small=d.small.map(yn), unsure=d.unsure.map(yn), noaa_no=d.catalogue_id.map(nid),
                                    note=d.note.map(fix)))
    _, te = hand("S5_test_events.csv", 62)
    d, dv = hand("S6_dev_annotations.csv", 168)
    dv.insert(0, "spacecraft", d.sat.map({"noaa15": "NOAA-15", "noaa18": "NOAA-18", "noaa19": "NOAA-19", "metop01": "Metop-B", "metop02": "Metop-A"}))
    lab = []
    for det, q in (("PROBA-1 SREM S14", "srem/hand_labels_proba1_S14.csv"), ("LRO CRaTER", "lro_crater/hand_labels_crater_GOOD.csv"),
                   ("GPS CXD P2", "gps/hand_labels_gps_ns56_P2.csv")):
        x = pd.read_csv(MULTI / "data/labels" / q)
        on, en = pd.to_datetime(x.onset), pd.to_datetime(x.end)
        assert (en > on).all(), det
        lab.append(pd.DataFrame(dict(detector=det, no=x.event_id, onset_utc=on.map(ts), end_utc=en.map(ts), duration_h=((en - on).dt.total_seconds() / 3600).map("{:.1f}".format),
                                     n_peaks=x.peaks.str.split(";").str.len(), use=np.where(on.dt.year == 2024, "selection", "test"), unsure=x.unsure.map(yn),
                                     note=x.note.map(fix))).sort_values("onset_utc", kind="stable"))
    h3 = pd.concat(lab, ignore_index=True)
    ev = json.loads((HERE / "transfer_results.json").read_text(encoding="utf-8"))["events"]               # 본문 표 6 의 사건 수
    for det, k in (("PROBA-1 SREM S14", "PROBA-1"), ("LRO CRaTER", "CRaTER"), ("GPS CXD P2", "GPS")):
        n = h3[h3.detector == det].use.value_counts()
        assert (n["selection"], n["test"]) == (ev[k]["tune"], ev[k]["test"]), (det, dict(n))
    no = pd.DataFrame(dict(no=noaa.no, begin_utc=noaa.begin_time.map(ts), max_utc=noaa.max_time.map(ts), max_pfu=noaa.max_pfu.map("{:.0f}".format),
                           period=noaa.per.map({"D": "development", "T": "test", "": ""})))
    al = alert_delays(idmap, ts)
    out = dict(zip(CSV, (te, dv, h3, no, al)))
    for f, x in out.items():
        x.to_csv(P1205 / f, index=False, encoding="utf-8", lineterminator="\n")
    return out


def alert_delays(idmap, ts):
    """Data S5: for the 44 NOAA SPE list events of the test period, the issue time of the SWPC real-time proton alert and the first onboard alert of each algorithm (within +-24 h of the issue time, of the begin time for the two events without an alert; from results/noaa_alert_timing_1202)."""
    acta = ACTA
    e = pd.read_csv(acta / "results/noaa_alert_timing_1202/events.csv")
    S = json.loads((acta / "results/noaa_alert_timing_1202/summary.json").read_text(encoding="utf-8"))
    assert len(e) == S["n_noaa_events"] == 44 and e.issue.notna().sum() == 42
    t = lambda c: e[c].map(lambda v: "" if pd.isna(v) else ts(v))
    out = pd.DataFrame(dict(noaa_no=e.catalogue_id.map(lambda c: idmap[int(c)]), begin_utc=t("begin"), issue_utc=t("issue"), hand_onset_utc=t("onset"),
                            alert_rule_utc=t("alert_rule"), alert_tcn_utc=t("alert_tcn"), alert_gated_utc=t("alert_gated")))
    for k in ("rule", "tcn", "gated"):
        d = e[f"{k}_minus_issue_h"]
        q = S["ops"][k]["alert_minus_issue"]
        assert d.notna().sum() == q["n"] and abs(d.median() - q["median"]) < 1e-9, k         # 본문 3.1 의 건수·중앙값과 같음
        out[f"delay_{k}_h"] = d.map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    return out


def files_table():
    F = event_files()
    te, dv, h3, no, al = F.values()
    assert (len(te), len(dv), len(h3), len(no), len(al)) == (62, 168, 136, 184, 44)
    per_sc = dv.spacecraft.value_counts()
    n3 = h3.detector.value_counts()
    sc = ", ".join(f"{k}: {per_sc[k]}" for k in ("NOAA-15", "NOAA-18", "NOAA-19", "Metop-A", "Metop-B"))
    files = [
        ("S1", CSV[0], "Hand-labeled events of the test spacecraft Metop-C, the reference of Table~3 of the main text", "Jan 2019--Sep 2026", len(te)),
        ("S2", CSV[1], f"Hand-labeled events of the five development spacecraft, used for training and operating point selection ({sc})", "2013--2018", len(dv)),
        ("S3", CSV[2], f"Hand-labeled events of the three other detectors of Fig.~8 of the main text (PROBA-1 SREM: {n3['PROBA-1 SREM S14']}, LRO CRaTER: {n3['LRO CRaTER']}, "
         f"GPS CXD: {n3['GPS CXD P2']})", "2019--2026", len(h3)),
        ("S4", CSV[3], r"Events of the NOAA SPE list~\cite{noaa_spe} since July 1992, the period of the detector records in Table~\ref{tab:records} "
         f"(development period: {(no.period == 'development').sum()}, test period: {(no.period == 'test').sum()})", "Jul 1992--Sep 2026", len(no)),
        ("S5", CSV[4], "NOAA SWPC real-time proton alerts~\\cite{swpc_alerts} for the NOAA SPE list events of the test period, with the first onboard alert "
         "of each algorithm, the basis of the alert delay in Section~3.1 of the main text", "Jan 2019--Sep 2026", len(al)),
    ]
    cols = [
        (["spacecraft", "detector"], "S2, S3", "Spacecraft (S2) or detector and channel (S3)"),
        (["no"], "S1--S4", "Event number (S1: as in the figures and Table~\\ref{tab:cases}, not consecutive)"),
        (["onset_utc", "end_utc"], "S1--S3", "Labeled onset and end of the event (UTC)"),
        (["duration_h"], "S1--S3", "Time from onset to end (h)"),
        (["n_peaks"], "S1--S3", "Number of marked peaks"),
        (["intensity"], "S1, S2", "Median 15-min count rate during the event divided by the median over the 24\\,h before onset"),
        (["small"], "S1, S2", "``yes'': small event, intensity below 1.2"),
        (["unsure"], "S1--S3", "``yes'': onset or end marked as uncertain by the annotator"),
        (["noaa_no"], "S1, S2, S5", "Matching events in S4 (numbers separated by semicolons)"),
        (["use"], "S3", "``selection'': 2024 events, for operating point selection and fine-tuning; ``test'': events of the other years, for scoring"),
        (["note"], "S1--S3", "Free-text remark of the annotator on the shape of the event (not used in the analysis)"),
        (["begin_utc"], "S4, S5", "First time the GOES $>$10\\,MeV integral proton flux reached 10\\,pfu (UTC), as listed$^{a}$"),
        (["max_utc"], "S4", "Time of the maximum flux (UTC), as listed$^{a}$"),
        (["max_pfu"], "S4", "Maximum flux (pfu, particles\\,cm$^{-2}$\\,s$^{-1}$\\,sr$^{-1}$)"),
        (["period"], "S4", "``development'' (2013--2018), ``test'' (from 2019) or empty (earlier)"),
        (["issue_utc"], "S5", "Issue time of the SWPC real-time proton alert ($>$10\\,MeV, 10\\,pfu) (UTC); empty: no alert issued. "
                                 "It precedes \\texttt{begin\\_utc} once (No.~153: alert issued at 23:22 with a begin time of 23:22; the begin time was revised to 23:35 in the later SWPC summary and in the list)"),
        (["hand_onset_utc"], "S5", "Onset of the nearest Metop-C hand-labeled event (S1) within $\\pm$24\\,h of \\texttt{begin\\_utc}; empty: none"),
        (["alert_rule_utc", "alert_tcn_utc", "alert_gated_utc"], "S5", "First onboard alert of the Rule, TCN and Rule-gated TCN (seed 0) within $\\pm$24\\,h of \\texttt{begin\\_utc} (UTC); empty: none"),
        (["delay_rule_h", "delay_tcn_h", "delay_gated_h"], "S5", "Onboard alert minus SWPC issue time (h); negative: onboard alert earlier; empty: no alert issued or no onboard alert"),
    ]
    for i, x in enumerate(F.values(), 1):                                    # 열 정의의 파일 칸 = 실제 CSV 열
        span = {"S1--S4": (1, 2, 3, 4), "S1--S3": (1, 2, 3), "S1, S2": (1, 2), "S2, S3": (2, 3), "S3": (3,), "S4": (4,),
                "S1, S2, S5": (1, 2, 5), "S4, S5": (4, 5), "S5": (5,)}
        want = {c for cs, f, _ in cols for c in cs if i in span[f]} - ({"detector"} if i == 2 else {"spacecraft"} if i == 3 else set())
        assert want == set(x.columns), (i, want ^ set(x.columns))
    tt = lambda c: r"\texttt{" + tex(c) + "}"
    P = r">{\raggedright\arraybackslash}p"
    assert list(no.loc[no.max_utc < no.begin_utc, "no"]) in ([], [130], [175], [130, 175]), no[no.max_utc < no.begin_utc]
    # two tables: the file list is Table S6, the column definitions are Table S7
    return (r"\begin{table}[!htbp]" + "\n\\centering\n" + r"\caption{Event lists provided as CSV files: content, period and number of events.}" + "\n\\label{tab:files}\n"
            r"\footnotesize\linespread{1}\selectfont\setlength{\tabcolsep}{3pt}" + "\n"
            r"\begin{tabular}{@{}l" + P + r"{0.6\linewidth}lr@{}}" + "\n\\toprule\nData & File name and content & Period & Events \\\\\n\\midrule\n"
            + "\n\\addlinespace[2pt]\n".join(f"{k} & {tt(f)}\\newline {c} & {q} & {n} \\\\" for k, f, c, q, n in files) + "\n\\bottomrule\n\\end{tabular}\n"
            r"\par\smallskip\footnotesize\raggedright UTF-8 text with one header row; an empty field means no entry. NOAA SPE list retrieved on 30 September 2026."
            + "\n\\end{table}\n\n"
            r"\begin{table}[!htbp]" + "\n\\centering\n" + r"\caption{Columns of the CSV files of Table~\ref{tab:files}.}" + "\n\\label{tab:cols}\n"
            r"\footnotesize\linespread{1}\selectfont\setlength{\tabcolsep}{3pt}" + "\n"
            r"\begin{tabular}{@{}" + P + r"{0.235\linewidth}l" + P + r"{0.63\linewidth}@{}}" + "\n\\toprule\nColumn & Data & Definition \\\\\n\\midrule\n"
            + "\n".join(f"{', '.join(tt(c) for c in cs)} & {f} & {d_} \\\\" for cs, f, d_ in cols) + "\n\\bottomrule\n\\end{tabular}\n"
            r"\par\smallskip\footnotesize\raggedright $^{a}$The maximum times of events 130 and 175 are probably typographical errors in the source." + "\n\\end{table}\n")


# ------------------------------------------------------------------ 문서
PRE = r"""\documentclass[preprint,12pt]{elsarticle}
% manuscript/supplement_en.tex — 생성: build/make_supplement.py (12-08). 손으로 고치지 말 것, 생성기를 고칠 것.
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{float}
\usepackage{rotating}
\usepackage{xcolor}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}
\usepackage[labelsep=period,font=small]{caption}
\journal{Acta Astronautica}
\graphicspath{{figs/}}
\linespread{1.15}
\usepackage{microtype}
\setlength{\emergencystretch}{3em}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\begin{frontmatter}
\title{Supplementary material for ``Detection performance and computing cost of onboard solar energetic particle alert models''}
\author[khu]{Jeongin Yeo}
\author[khu]{Woncheol Joo}
\author[khu,ast]{Seonho Lee}
\author[khu,ast]{Yong-Jae Moon\corref{cor1}}
\cortext[cor1]{Corresponding author}
\affiliation[khu]{organization={G-LAMP NEXUS Institute / School of Space Research, Kyung Hee University},
            addressline={1732 Deogyeong-daero, Giheung-gu}, city={Yongin-si}, postcode={17104}, state={Gyeonggi-do},
            country={Republic of Korea}}
\affiliation[ast]{organization={Department of Astronomy and Space Science, Kyung Hee University},
            city={Yongin-si}, postcode={17104}, country={Republic of Korea}}
\end{frontmatter}

\noindent This supplement gives the comparison of input channels (Section~S1), the training settings and curves of the TCN (S2), the selection of the operating points (S3), the hardware measurement methods, the distributions of the measured values and the resource curves of the replayed intervals (S4), the 26 detector records of the transfer study (S5) and the event lists (S6). The event lists are provided as five CSV files (Data~S1--S5, Section~S6).

"""


def body():
    L, sd = input_length()
    return rf"""
\section{{Input channel}}
The input channel was chosen on the development data before the hand labels were drawn.
For each of the 22 SEM-2 MEPED channels, the always-on Rule with the background (log median/MAD over the previous UTC day) and the entry and release conditions of the main text was tuned separately on a grid used only for this comparison (count margin $k$, entry window and fraction, release window and fraction) and scored against the NOAA SPE list (Fig.~\ref{{fig:channels}}), so the F1 values differ from those of Table~\ref{{tab:s_ops}}; this selection is in-sample, as the Rule has no trained part.
Omni P6 gave the highest F1 (0.835, against 0.712 for the 0$^\circ$ P6 telescope and 0.678 for omni P7).
Scored against the hand labels, which were later drawn on omni P6, omni P6 was also first (0.835, against 0.694 for omni P7).

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.85\textwidth]{{figS6_channels}}
\caption{{Event F1 of the always-on Rule for each SEM-2 MEPED channel (omnidirectional channels and the 0$^\circ$ and 90$^\circ$ proton and electron telescopes) on the pooled development data against the NOAA SPE list, with the settings tuned for each channel. Omni P6 (highlighted) is used throughout.}}
\label{{fig:channels}}
\end{{figure}}

\section{{Training of the TCN}}
Each training sample was a window of 40 consecutive valid ticks, labeled by whether its last tick lies inside a hand-labeled event.
The network was trained with a cross-entropy loss with balanced class weights (inversely proportional to the class frequencies of the training windows), the Adam optimizer (learning rate $10^{{-3}}$, batch size 256), dropout of 0.2 after each dilated convolution and at most 100 epochs.
Training windows ending within 40 ticks (10\,h) of a boundary with a validation block were excluded, so that training and validation windows share no input tick.
Each of the five calendar folds of Fig.~4 of the main text was trained with early stopping on the validation macro F1 (patience 15 epochs).
The deployed model of each seed was retrained on all development data for the rounded mean of the selected epochs of its five folds (13, 14 and 5 epochs for seeds 0, 1 and 2).
The validation score rises over the first epochs and then levels off (Fig.~\ref{{fig:learning}}).
The deployed network has 5,618 parameters once the weight normalization of each convolution is folded into its weights (5,746 trainable parameters during training); stored as float32 they take 22,472\,B, and one inference takes 217,632 multiply--accumulate operations (MACs).

For the other detectors of Section~3.4 of the main text, a copy of the deployed model of each seed was fine-tuned on the windows within $\pm$10 days of the 2024 hand-labeled events of each detector: all layers were trained with the Adam optimizer (learning rate $10^{{-4}}$, batch size 256), the same balanced class weights and the same number of epochs as the deployed model, without early stopping.

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=\textwidth]{{figS_learning}}
\caption{{Validation PR-AUC (window level, independent of the alert threshold) per epoch for the five calendar folds of each training seed. Dots: the epoch that early stopping selected on the validation macro F1 and whose weights it restored; dashed: number of epochs of the deployed model, the rounded mean of the five selected epochs. Curves end 15 epochs after the selected epoch.}}
\label{{fig:learning}}
\end{{figure}}

The input length was selected by the development OOF F1 of the TCN with the persistence settings of an earlier configuration (means of three seeds).
Among the four lengths fixed in advance, 40 ticks (10\,h, about six orbits) scored highest: {L[14]}, {L[27]}, {L[40]} and {L[96]} for 14, 27, 40 and 96 ticks.
A length of 54 ticks, tried after this choice, gave {L[54]}, a difference within the scatter between seeds (s.d.\ {sd}), and 40 ticks was kept.


\section{{Operating point selection}}
Every operating point was the candidate with the highest pooled development F1 on the common grid of Table~2 of the main text, which includes the minimum rise $D$ for the Rule and for the gate of the Rule-gated TCN (Table~\ref{{tab:s_ops}}).
The candidates were ranked by pooled development F1, then by fewer false alarms, shorter gate, entry and release windows and higher probability thresholds.
F1 and false alarms were scored one-to-one against the hand-labeled onsets within $\pm$24\,h on the five development spacecraft (2013--2018); for the TCN they are out-of-fold scores, means of three training seeds.
For the Rule and the Rule-gated TCN the best candidate had $D=0$; the best candidates with $D>0$ are listed for comparison.
The same procedure selected the operating points on the 2024 events of the three detectors of Fig.~8 of the main text and the default Rule settings of Section~5.

{op_table()}

\section{{Hardware measurements}}
\subsection{{Tests and measurement methods}}
The hardware values of Tables~4 and 5 of the main text were measured in three tests.
In the full-period test, the whole test period of Metop-C (271,680 ticks) was input as 2-s samples to measure the processing time.
In the nine-interval replay test, the nine intervals of Table~\ref{{tab:cases}} (115 days) were replayed at 9,000 times real time, three times for each algorithm, to measure CPU load, board power and memory, and another three times with the Rule-gated TCN and arming enabled to measure the alert-to-action delay.
In the 20-ms load test, a worst case, the TCN was called every 20\,ms for 10\,min and compared with 10\,min without the algorithm to measure the interference with flight control.
Table~\ref{{tab:s_methods}} lists the instruments and functions of each quantity.
On the flight computer, CPU load and power were read from the default flight log of PX4 (\texttt{{cpuload}} at 2\,Hz, \texttt{{battery\_status}} at 5\,Hz), so that no measurement code was added to the flight computer; on the AI co-processor, the CPU time and resident memory of the algorithm processes (from \texttt{{/proc}}) and the board power (\texttt{{tegrastats}}) were recorded at 1\,Hz.
Before the board tests, the PX4 firmware was debugged in software-in-the-loop (SITL) simulation on a PC with the same test sequences.

{cases_table()}
{methods_table()}

On both testbeds, the alert decisions were compared with those of the offline evaluation code in four checks.
First and second, the whole test period of Metop-C was input as 2-s samples and as 15-min ticks for each algorithm.
Third, for restart recovery, the Rule-gated TCN processed the whole test period while saving its full state once a day (every 96 ticks), was stopped partway without any shutdown procedure, and was restarted from the last saved state, with the input resumed from the tick after that state.
On the Pixhawk, 15-min ticks were input, the state was saved to the SD card, the board power (USB and battery) was removed halfway through and restored, and dropped, duplicated and out-of-order input batches were also injected during the run; on the Jetson, 2-s samples were input at 12,000 times real time and all ROS~2 nodes were killed (\texttt{{SIGKILL}}) after 10,200\,s.
Fourth, for the update of the parameter and weight tables, the TCN weight table and the operating-point table of the Rule-gated TCN were replaced, without rebuilding the firmware, with those fine-tuned and selected on the 2024 labels of LRO CRaTER (Section~3.4 and Fig.~8 of the main text), and the CRaTER data (596,257 ticks) were input as 15-min ticks.
On the Pixhawk, the weight table was loaded from the SD card and the operating-point table sent by command, and the built-in weights were restored afterwards; on the Jetson, the nodes loaded the two tables from files at start-up.
In all four checks the alerts were identical to those of the offline evaluation code (Rule-gated TCN: 67 alerts in the restart check and 188 with the replaced tables).

\subsection{{Input speed of the full-period replay test}}
The input speed of the full-period test differed between the two testbeds.
On the Pixhawk 6X, a single task reads and processes the samples through synchronous function calls, so the next samples are read only after the previous ones have been processed; this natural flow control (backpressure) allowed unthrottled reading from the SD card ({SPEED_PX} times real time) without loss of samples.
On the Jetson Orin Nano, independent ROS~2 nodes communicate by asynchronous publish/subscribe, and unthrottled input could overflow the receive queues of the DDS middleware and drop samples; the input was therefore limited to 12,000 times real time, one 15-min tick every 75\,ms. The mean time per tick was {HW.JE_GAP_PCT[0]}--{HW.JE_GAP_PCT[1]}\% and the longest measured time per tick ({HW.JE_TICK_MAX:.1f}\,ms) {HW.JE_GAP_PCT[2]}\% of this interval, so the input did not back up, and all 271,680 ticks were logged with alerts identical to those of the host.
On both testbeds the timers (\texttt{{time.perf\_counter()}} and the 480-MHz DWT cycle counter) enclose only the computation of each node or function and exclude waiting for input and I/O, so this difference in input speed does not distort the reported time per tick.

\subsection{{Instruction counts}}
The instructions per tick of Section~4.2 of the main text were counted in an emulator. The same C99 core, built for the Cortex-M7 of the Pixhawk 6X (Arm GNU Toolchain 15.2, \texttt{{-O2}}, double-precision FPU), was run in QEMU (Cortex-M7 machine \texttt{{mps2-an500}}) with \texttt{{-icount shift=0}}, so that the virtual clock advances by one step per executed instruction. The whole test period of Metop-C (271,680 ticks) was input once for each algorithm as 15-min ticks, and the binning of the 2-s samples into ticks was counted in a separate run with the 2-s samples; the instructions counted at the processing stages (binning, background, Rule, TCN input and state machine), minus the cost of the counting points, were divided by the number of ticks. The decisions matched the host output tick by tick. An instruction count is neither a cycle count nor a time; it is a cost independent of the clock and memory system of a particular board.

\subsection{{Distributions and time courses of the measured values}}
Table~\ref{{tab:hwdist}} gives the mean, median, 99th percentile (p99) and maximum of the measured values, aggregated in the same way on both testbeds.
\label{{sec:dist}}
Figures~\ref{{fig:jetson}} and \ref{{fig:px4}} show the course of CPU load, board power and resident memory in the first of the three runs of the nine-interval replay test.
The lines are 10-s rolling medians plotted against the data time of the interval; on the Pixhawk the run time is mapped linearly to the data time.
On the Jetson, CPU load is the sum over the algorithm nodes in percent of one core, and power peaks right after the start of a run are clipped; the Rule-gated TCN follows the Rule in quiet times and rises toward the TCN while its gate is open.
On the Pixhawk, CPU load is the PX4 \texttt{{cpuload}} and power the battery voltage $\times$ current of the power module; the algorithms ran one after another (Rule first), so the level differences between them include the drift of the idle power of the board (10-min idle means {HW.PX_IDLE[0]}--{HW.PX_IDLE[1]}\,W, Table~4 of the main text).

{dist_table()}
\begin{{figure}}[!htbp]
\centering
\includegraphics[width=\textwidth]{{figS_jetson_cases}}
\caption{{Resource use of the three algorithms on the AI co-processor (Jetson Orin Nano, ROS~2 nodes) in the nine-interval replay test (intervals of Table~\ref{{tab:cases}}). Left to right: CPU load of the detector nodes, board input power (tegrastats VDD\_IN) and resident memory of the detector nodes (Rule on the left axis; TCN and Rule-gated TCN on the right axis). Shading: hand-labeled events.}}
\label{{fig:jetson}}
\end{{figure}}

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=\textwidth]{{figS_pixhawk_cases}}
\caption{{CPU load and board power of the flight computer (Pixhawk 6X, PX4) in the nine-interval replay test, with the intervals replayed in the detector module. Shading: hand-labeled events.}}
\label{{fig:px4}}
\end{{figure}}

\section{{Detector records of the transfer study}}
\label{{sec:records}}
Table~\ref{{tab:records}} lists the 26 detector records that were collected for the default Rule settings of Section~5 of the main text, and Fig.~\ref{{fig:records}} shows ten days of each of the 17 records used for the settings around one event of the NOAA SPE list, grouped by event.
The channels are $\ge$16\,MeV protons for SEM-2 omni P6, $>$10.5\,MeV protons for REACH W, 10--50\,MeV protons for CXD P2, the 13.6--40.5\,MeV proton sum for STEREO HET, $>$11--12\,MeV protons for AeroCube-6 dos3 and $\ge$14.7\,MeV protons for EPI-Hi H15.
The records were obtained from the archives listed in Table~\ref{{tab:records}}: the ESA SREM archive (\url{{https://srem.psi.ch}}), CDAWeb (\url{{https://cdaweb.gsfc.nasa.gov}}), the SAMPEX Data Center (\url{{https://izw1.caltech.edu/sampex}}), Zenodo (\url{{https://doi.org/10.5281/zenodo.20526528}}), NCEI, the PDS PPI node and LASP.

{records_table()}
\begin{{figure}}[!htbp]
\centering
\includegraphics[width=\textwidth]{{figS_records}}
\caption{{Ten days of each of the 17 records used for the default Rule settings around one event of the NOAA SPE list (dashed: begin time), grouped by event. 15-min values on a logarithmic scale in the units of each record; time in UTC. Numbers as in Table~\ref{{tab:records}}; valid: share of valid ticks in the window.}}
\label{{fig:records}}
\end{{figure}}

Nine records were scored but excluded from the selection of the settings, because their own best F1 against the NOAA list was below 0.5 or they had fewer than five NOAA events (Fig.~\ref{{fig:records_excl}}).
The main reasons, marked in Table~\ref{{tab:records}}, were
($a$)~data that cover few events (high-latitude passes only, limited downloads or hibernation: CIRBE, CSSWE, AeroCube-6\,B, Rosetta),
($b$)~an orbital spread of the 15-min background larger than the event rise (SAMPEX, AeroCube-6\,A),
($c$)~zero counts in 32\,\% of the valid ticks, which pin the background to the floor (STEREO-A),
($d$)~only two NOAA events (STEREO-B) and
($e$)~many events seen near the Sun that are not in the Earth-based list (Parker Solar Probe).

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=\textwidth]{{figS_records_excluded}}
\caption{{As Fig.~\ref{{fig:records}} for the nine records excluded from the selection ($\ast$), in order of the event date and each within its period in Table~\ref{{tab:records}}; titles also give the NOAA event and its maximum flux.}}
\label{{fig:records_excl}}
\end{{figure}}

\section{{Event lists}}
The event lists of this study are provided as five CSV files with this supplement (Table~\ref{{tab:files}}; columns in Table~\ref{{tab:cols}}): the hand-labeled events of the test spacecraft Metop-C, of the five development spacecraft and of the three other detectors, the events of the NOAA SPE list that were used as a reference, and the NOAA SWPC real-time proton alerts of the test period with the first onboard alert of each algorithm.
All hand labels were made by one annotator with the criteria of Section~2.2 of the main text.
The same files are available with the code in a public repository {REPO_S6}.

{files_table()}
"""


# 본문과 같은 용어 — 소프트웨어를 가리키는 detector → algorithm, 'NOAA list' → 'NOAA SPE list'.
#   tables_figs 의 표(S_methods, 08_main_tables_figs)·이 파일의 캡션 글 모두에 걸리게 마지막에 바꾼다(tables_figs 쪽 원본은 그대로).
TERMS = [("the detector task", "the algorithm task"), ("of the detector nodes", "of the algorithm nodes"),
         ("in the detector module", "in the algorithm module"), ("the NOAA list", "the NOAA SPE list")]
# 본문 절 번호와 시험 이름: 본문 전이 = 3.4절, 세 시험 = 전체 기간 재생·대표 구간 재생·최악 조건 부하 시험
TERMS_1211 = [("In the 20-ms load test, a worst case, the TCN", "In the worst-case load test, the TCN"),
              ("20-ms load test", "worst-case load test"), ("nine-interval replay test", "representative-interval replay test"),
              ("Nine-interval replay test", "Representative-interval replay test"), ("Full-period test", "Full-period replay test"),   # 12-12 제미나이: 대문자 꼴도
              ("full-period test", "full-period replay test"), ("Section~5 of the main text", "Section~3.4 of the main text"),
              ("default Rule settings of Section~5.", "default Rule settings of Section~3.4 of the main text."),
              ("instructions per tick of Section~4.2 of the main text", "instructions per tick of Section~3.2 of the main text")]   # 처리 시간 절 = 본문 3.2


PAPER_TITLE = "Onboard solar energetic particle alerts: detection performance and computing cost on a flight computer and an AI co-processor"

# Late corrections of the Supplement text (facts and layout), applied after TERMS_1211.
TERMS_1214 = [
    ("before the hand labels were drawn.", "before the hand labels were created."),
    ("ticks closed together after a data gap share their time equally.", "ticks finalized together after a data gap share the measured time equally."),
    ("Scored against the hand labels, which were later drawn on omni P6, omni P6 was also first (0.835, against 0.694 for omni P7).",
     "When the settings were instead tuned and scored against the hand labels, which were later created on omni P6, omni P6 was again first "
     "(0.835, against 0.694 for omni P7; the equal value of 0.835 is a coincidence)."),
    ("The same procedure selected the operating points on the 2024 events of the three detectors of Fig.~8 of the main text and the default Rule settings of Section~3.4 of the main text.",
     "The same procedure, with the 2024 hand-labeled events of each detector, selected the operating points of the three detectors of Fig.~8 of the main text; "
     "the default Rule settings of Section~3.4 of the main text were selected against the NOAA SPE list (Section~\\ref{sec:records})."),
    ("of Section~3.4 of the main text, and Fig.~\\ref{fig:records} shows ten days",
     "of Section~3.4 of the main text. For each orbit group, the default Rule setting is the "
     "candidate of the common grid of Table~2 of the main text with the highest mean F1 over the records of the group, scored one-to-one against the NOAA SPE list "
     "(begin time $\\pm$24\\,h): 0.723 inside and 0.731 outside the magnetosphere. Fig.~\\ref{fig:records} shows ten days"),
    ("the NOAA SWPC real-time proton alerts of the test period with the first onboard alert of each algorithm.\n",
     "the NOAA SWPC real-time proton alerts of the test period with the first onboard alert of each algorithm.\n"
     "In Section~3.1 of the main text, an SWPC alert without a one-to-one match counts as issued during a hand-labeled event when its issue time lies between the onset "
     "and the end of an event of Data~S1 (8, 9 and 9 of the 9, 10 and 10 unmatched alerts for the Rule, TCN and Rule-gated TCN).\n"),
    ("\\label{tab:s_methods}\n\\footnotesize\\linespread{1}\\selectfont", "\\label{tab:s_methods}\n\\scriptsize\\linespread{1}\\selectfont"),
    ("built for the STM32H753 with \\texttt{-O2}", "built for the STM32H753 with~\\mbox{\\texttt{-O2}}"),
    ("NOAA: events of the NOAA SPE list~\\cite{noaa_spe} in the period;", "NOAA: events of the NOAA SPE list~\\cite{noaa_spe} in the period (two entries with the same begin time, 6 January 2014, counted once);"),
    ("Matching events in S4 (numbers separated by semicolons)",
     "Events in S4 whose begin time is within $\\pm$24\\,h of the onset (S1, S2) or the same event (S5), numbers separated by semicolons; list events that begin later "
     "inside a hand-labeled event are not listed"),
    ("(seed 0) within $\\pm$24\\,h of \\texttt{begin\\_utc} (UTC); empty: none",
     "(seed 0) within $\\pm$24\\,h of \\texttt{issue\\_utc} (of \\texttt{begin\\_utc} for the two events without an alert) (UTC); empty: none"),
]


def main():
    for f in FIGS:
        shutil.copy2(REV7 / "figs" / f, P1205 / "figs" / f)
    for f in ("figS_records.pdf", "figS_records_excluded.pdf", "figS_jetson_cases.pdf", "figS_pixhawk_cases.pdf"):
        assert (P1205 / "figs" / f).exists(), f"먼저 build/make_supplement_figures.py 로 {f}"
    doc = PRE + body() + "\n\\clearpage\n\\bibliographystyle{elsarticle-num}\n\\bibliography{refs}\n\\end{document}\n"
    for a, b in TERMS:                                           # 본문과 같은 용어
        assert a in doc, a
        doc = doc.replace(a, b)
    for a, b in TERMS_1211:                                      # 본문 절 번호·시험 이름
        assert a in doc, a
        doc = doc.replace(a, b)
    for a, b in TERMS_1214:                                      # late corrections of the Supplement text
        assert doc.count(a) == 1, a[:80]
        doc = doc.replace(a, b)
    left = [w for w in ("rule recipe", "group recipe", "nine cases", "stress test", "two platforms", "both platforms", "always-on rule", "ccelerated replay", "recipe", "hardware platform", "Section~5.2", "Section~4.2", "20-ms", "nine-interval", "Nine-interval", "full-period test", "Section~5") if w in doc]
    assert not left, left                                        # 바꾸기 전 용어(시험 이름·Rule 표기·절 번호)가 남아 있으면 멈춘다
    doc = doc.replace(r"\begin{table}[!htbp]", r"\begin{table}[H]").replace(r"\begin{figure}[!htbp]", r"\begin{figure}[H]")   # floats right after the paragraph that names them
    assert "[!htbp]" not in doc
    title = PAPER_TITLE                                          # same title as the main text (the main text is not stored here)
    doc, n = re.subn(r"\\title\{Supplementary material for ``.+?''\}", lambda m: "\\title{Supplementary material for ``" + title + "''}", doc)
    assert n == 1, n
    OUT.write_text(doc, encoding="utf-8", newline="\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
