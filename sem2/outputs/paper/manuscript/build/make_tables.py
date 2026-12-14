"""Build the LaTeX source of manuscript Tables 1-7 (booktabs, no vertical rules or shading); table(n, cap) returns one table.
숫자 근거는 각 표 아래 주석. 표 4·5 의 실측값은 hardware_values.py,
표 6 숫자는 transfer_results.json(make_transfer_results.py 가 전이 결과 파일에서 뽑음)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import hardware_values as HW  # noqa: E402  표 4 의 실측값(표 S6 과 같은 원본)


def wrap(n, cap, body, note, star=False):
    size = r"\footnotesize\setlength{\tabcolsep}{3pt}" if n in (2, 4, 5, 7) else r"\small"
    tail = f"\\par\\smallskip\\footnotesize\\raggedright {note}\n" if note else ""          # note 가 비면 각주 없는 표
    return f"\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{cap}}}\n\\label{{tab:{n}}}\n{size}\n{body}\n{tail}\\end{{table}}"


def t1():
    body = r"""\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllc@{}}
\toprule
Detector & Channel & Nominal energy & Int.\,(s) \\
\midrule
Proton telescopes & P1--P5 & 30\,keV--6.9\,MeV & 1 \\
 & P6 & $>$6.9\,MeV & 1 \\
Electron telescopes & E1--E3 & $>$30, $>$100, $>$300\,keV & 1 \\
\textbf{Omnidirectional} & \textbf{P6} & \textbf{$\boldsymbol{\ge}$16\,MeV protons} & \textbf{2} \\
Omnidirectional & P7--P9 & $\ge$35, $\ge$70, $\ge$140\,MeV & 2, 4, 4 \\
\bottomrule
\end{tabular*}"""
    note = (r"Channels and integration times (Int.) from the instrument documentation \cite{evans2000,green2013}; the omni channels also respond "
            r"to MeV electrons \cite{rodriguez2024}. Telescopes: one looking at 0$^\circ$ and one at 90$^\circ$, each with its own channels; "
            r"P1--P5 are five differential bands.")
    return body, note


def t2():
    body = r"""\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llp{0.25\textwidth}lll@{}}
\toprule
Setting & Symbol & Common grid & Rule & TCN & Rule-gated TCN \\
\midrule
Count threshold margin & $k$ & 0, 0.5, 1, 2 & 0.5 & -- & 0 \\
Minimum rise (dex) & $D$ & 0, 0.1, 0.3, 0.6 & 0 & -- & 0 \\
Entry probability & $\tau_\mathrm{on}$ & 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99 & -- & 0.99 & 0.97 \\
Release probability & $\tau_\mathrm{off}$ & as $\tau_\mathrm{on}$, $\le\tau_\mathrm{on}$ & -- & 0.4 & 0.5 \\
Gate length (min) & $W_\mathrm{gate}$ & 15, 30, 60, 75, 90, 120, 180 & -- & -- & 75 \\
Entry length (min) & $W_\mathrm{on}$ & as $W_\mathrm{gate}$ & 180 & 120 & 90 \\
Entry fraction & $q_\mathrm{on}$ & 0.5, 0.6, 0.7, 0.8, 0.9, 1 & 0.7 & 0.6 & 1 (consecutive) \\
Release length (min) & $W_\mathrm{off}$ & as $W_\mathrm{gate}$ & 180 & 180 & 15 \\
Release fraction & $q_\mathrm{off}$ & 0, 0.1, 0.2, 0.3, 0.4 & 0.3 & 0.4 & 0 (consecutive) \\
\bottomrule
\end{tabular*}"""
    note = (r"Selection: one-to-one F1 against the hand-labeled onsets within $\pm$24\,h, pooled over the five development spacecraft (2013--2018); "
            r"the two TCN operating points use the development out-of-fold scores, averaged over three training seeds. Among candidates within 0.005 "
            r"of the best F1, the one with the fewest TCN calls (gate-open ticks) is kept; remaining ties go to fewer false alarms and shorter windows. "
            r"Threshold $10^{m+ks}$ with $m$ and $s$ the previous-day median and 1.4826\,MAD of the log count rate. The rule releases against the "
            r"threshold stored at the alert tick. The TCN has no count threshold; the background only normalizes its input. The rule-gated TCN counts "
            r"consecutive ticks ($q_\mathrm{on}=1$, $q_\mathrm{off}=0$) over $W_\mathrm{gate}$, $W_\mathrm{on}$ and $W_\mathrm{off}$.")
    return body, note


# 지표별로 가장 우수한 값에 굵게·밑줄: 강조는 숫자에서 계산 — 재측정으로 숫자가 바뀌어도 따라감.
#   표 3: 행마다 가장 우수한 값 하나만 굵게(밑줄 없음).
#   표 4: 굵게 = 플랫폼(Jetson / Pixhawk) 안에서 세 알고리즘 중 가장 작은 값, 밑줄 = 같은 알고리즘에서 두 플랫폼 중 작은 값(10 % 넘게 다를 때,
#         08_main_tables_figs.py 와 같은 min * 1.1 < max).
#   표 5: 두 플랫폼 중 낮은 값 굵게(밑줄 없음) — 지연 세 줄, 부하 시험은 TCN 호출(With) 열끼리(Without 은 탐지기를 끈 기준선이라 비교 안 함).
#         표 4 밑줄과 같이 10 % 넘게 다를 때만(부하 시험 rate delay p99 처럼 거의 같은 값은 굵게 안 함) = best_set10.
#   같은 값이 여럿이면 모두 굵게, 비교할 값이 모두 같으면(또는 하나뿐이면) 굵게 안 함.
def best_set(vals, better):
    """vals: 글 또는 None. better: min/max. 가장 우수한 값의 자리들(모두 같거나 값이 하나뿐이면 빈 집합)."""
    xs = {i: float(v) for i, v in enumerate(vals) if v is not None}
    if len(set(xs.values())) < 2:
        return set()
    b = better(xs.values())
    return {i for i, x in xs.items() if x == b}


def best_set10(vals):
    """표 5: 두 값 중 낮은 쪽, 단 10 % 넘게 다를 때만(표 4 밑줄과 같은 min * 1.1 < max)."""
    xs = [float(v) for v in vals if v is not None]
    return best_set(vals, min) if len(xs) == 2 and min(xs) * 1.1 < max(xs) else set()


def mark(txt, bold=False, under=False):
    if under:
        txt = r"\underline{" + txt + "}"
    return r"\textbf{" + txt + "}" if bold else txt


def t3():
    rows = [("Matched events (TP)", ("50", "60.3", "62.0"), max), ("False alarms (FP)", ("5", "6.0", "5.3"), min),
            ("Missed events (FN)", ("12", "1.7", "0.0"), min), None,
            ("F1", ("0.855", "0.940", "0.959"), max), ("POD", ("0.806", "0.973", "1.000"), max), ("FAR", ("0.091", "0.090", "0.079"), min), None,
            ("POD, 7 small events", ("0.571", "0.952", "1.000"), max), ("F1, repeated alerts not counted$^{a}$", ("0.885", "0.953", "0.969"), max), None,
            (r"TCN calls (\% of ticks)", (None, "89.5", "6.9"), min)]          # Rule 칸은 --(TCN 을 부르지 않음)
    lines = []
    for r in rows:
        if r is None:
            lines.append(r"\addlinespace")
            continue
        lab, vals, better = r
        bs = best_set(vals, better)
        lines.append(lab + " & " + " & ".join("--" if v is None else mark(v, i in bs) for i, v in enumerate(vals)) + r" \\")
    body = "\n".join([r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccc@{}}", r"\toprule", r" & Rule & TCN & Rule-gated TCN \\", r"\midrule",
                      *lines, r"\bottomrule", r"\end{tabular*}"])
    note = (r"Bold: best value in each row. Alerts matched one to one to labeled onsets within $\pm$24\,h; TCN columns: means of three training seeds; "
            r"small: intensity below 1.2. $^{a}$Second alerts inside an already detected event not counted as false alarms.")
    return body, note


D = "$^{\\dagger}$"
# 줄 이름 = "측정 항목, 통계값 (단위)".
# 동적 항목은 모두 Supplement 표 S6 과 같은 기준(hardware_values = results/hw_distribution.json), Time per tick 만 mean·p99, 나머지는 mean.
#   크기·정적 RAM 은 빌드 값. † (이전 코어 v3) 는 hardware_values 가 Jetson 실행 기록에서 정함.
# 표 4: (줄 이름, Jetson 세 칸, Pixhawk 세 칸) — 칸 = (값, † 여부) 또는 None, 문자열이면 세 칸을 합친 한 값(강조 없음). 모두 작을수록 좋음.
_heap = HW.row("growth", "mean", 1, 2)
assert all(float(c[0]) == 0 for c in _heap[1])                              # Pixhawk 힙은 늘지 않음 → 0
T4 = [("Time per tick, mean (ms)", *HW.row("tick", "mean", 1, 2)),
      ("Time per tick, p99 (ms)", *HW.row("tick", "p99", 1, 2)),
      ("TCN inference, mean (ms)", *HW.row("tcn", "mean", 2, 2)),
      None,
      ("Storage size (kB)", [("86.5", 0), ("122.0", 0), ("121.3", 0)], [("22.0", 0), ("46.9", 0), ("46.9", 0)]),
      ("Static RAM (kB)", [None, None, None], [("16.2", 0), ("23.9", 0), ("23.9", 0)]),
      ("Resident memory, mean (MB)", *HW.row("rss", "mean", 0, 0)),
      ("Memory growth, mean (MB)", _heap[0], [("0", 0)] * 3),
      # 스택 줄은 표에 넣지 않는다(본문 4.2절에서 서술)
      None,
      (r"CPU load increase, mean (\% of a core)", *HW.row("cpu", "mean", 1, 1)),
      ("Board power increase, mean (W)", *HW.row("power", "mean", 2, 2))]


def t4():
    lines = []
    for r in T4:
        if r is None:
            lines.append(r"\addlinespace")
            continue
        lab, J, P = r
        plat = [J] if isinstance(P, str) else [J, P]
        bold = [best_set([c[0] if c else None for c in cs], min) for cs in plat]
        under = [set(), set()]
        if not isinstance(P, str):
            for k in range(3):
                if J[k] and P[k]:
                    a, b = float(J[k][0]), float(P[k][0])
                    if min(a, b) * 1.1 < max(a, b):
                        under[0 if a < b else 1].add(k)
        cells = []
        for p, cs in enumerate(plat):
            for k, c in enumerate(cs):
                cells.append("--" if c is None else mark(c[0], k in bold[p], k in under[p]) + (D if c[1] else ""))
        if isinstance(P, str):
            cells.append(r"\multicolumn{3}{c}{" + P + "}")
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    body = "\n".join([r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{6}{>{\raggedleft\arraybackslash}p{0.95cm}}@{}}", r"\toprule",
                      r" & \multicolumn{3}{c}{\shortstack{Jetson Orin Nano\\ROS~2 (Python)}} & \multicolumn{3}{c}{\shortstack{Pixhawk 6X\\PX4 (C99)}} \\",
                      r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r" & Rule & TCN & Gated & Rule & TCN & Gated \\", r"\midrule",
                      *lines, r"\bottomrule", r"\end{tabular*}"])
    note = (r"Bold: best value within each platform; underline: better of the two platforms for the same algorithm (difference above 10\,\%); Gated: Rule-gated TCN; p99: 99th percentile. "
            r"Time: full test period from 2-s samples; CPU and power: "
            r"nine replayed cases at 9000 times real time; idle Jetson 3.08\,W; Pixhawk power within its idle scatter (s.d.\ 0.02$^{\dagger}$\,W). "
            r"$^{\dagger}$Measured with the previous core version (v3); all other values: final core (v4). "
            r"\textcolor{red}{\pend Gated columns: measured with the rule-gated operating point deployed before the common-grid re-selection "
            r"($W_\mathrm{gate}$ 75, $W_\mathrm{on}$ 90, $W_\mathrm{off}$ 15\,min); not yet re-measured with the operating point of Table~2.}")
    return body, note


# 표 5: 지연(AI 보조 프로세서, 비행 컴퓨터) 과 부하 시험(AI 쪽 Without·With, 비행 컴퓨터 쪽 Without·With). 낮을수록 좋음.
# AI co-processor side = the 2026-12-13 runs (alert to armed: results/hw_distribution.json alert_to_armed.jetson;
# load test: results/px4_board_1209/analysis/jetson_px4_op1208.json, phases A1 and C)
T5_LAT = [("Median (ms)", "13.1", "6.23"), ("Minimum (ms)", "2.8", "1.06"), ("Maximum (ms)", "351", "11.27")]
T5_LOAD = [(r"Flight computer CPU load (\%)", "44.2", "45.8", "46.4", "73.0"), ("Rate delay, p99 (ms)", "0.70", "0.70", "0.70", "0.71"),
           (r"Missed rate samples (\%)", "0.35", "0.35", "0.55", "1.06"),
           ("Flight computer power (W)", *HW.FC_POWER),                      # hardware_values 에서 읽은 네 값
           ("AI co-processor power (W)", "3.18", "4.15", None, None)]
assert (f"{HW.ARM['jetson']['median']:.1f}", f"{HW.ARM['jetson']['min']:.1f}", f"{HW.ARM['jetson']['max']:.0f}") == tuple(r[1] for r in T5_LAT)


def t5():
    mc = lambda t: r"\multicolumn{2}{c}{" + t + "}"
    # 표 안 소제목은 본문·각주의 시험 이름(대표 구간 재생 시험 / 최악 조건 부하 시험)과 같게 쓴다
    lines = [r"\multicolumn{5}{@{}l}{\textit{Representative-interval replay test:}} \\",
             r"\multicolumn{5}{@{}l}{\textit{alert to armed state (Rule-gated TCN)}} \\"]
    for lab, a, f in T5_LAT:
        bs = best_set10([a, f])
        lines.append(f"{lab} & {mc(mark(a, 0 in bs))} & {mc(mark(f, 1 in bs))} \\\\")
    lines += [r"Alerts & \multicolumn{2}{c}{39} & \multicolumn{2}{c}{39} \\", r"\midrule",
              r"\textit{Worst-case load test} & Without & With & Without & With \\"]
    for lab, aw, ai, fw, fi in T5_LOAD:
        bs = best_set10([ai, fi])
        cells = [aw, mark(ai, 0 in bs), "--" if fw is None else fw, "--" if fi is None else mark(fi, 1 in bs)]
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    body = "\n".join([r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}", r"\toprule",
                      r" & \multicolumn{2}{c}{\shortstack{Algorithm on the\\AI co-processor}} & \multicolumn{2}{c}{\shortstack{Algorithm in the\\flight computer}} \\",
                      r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", *lines, r"\bottomrule", r"\end{tabular*}"])
    note = (r"Bold: better value of the two platforms (difference above 10\,\%; load test: with TCN calls). "
            r"Alert to armed state: the three operating points share the alert state machine and the command path, so it was measured with the "
            r"rule-gated TCN. Load test: 10-min phases without the algorithm and with a TCN call every 20\,ms; rate: published angular rate (delay from sensor sample).")
    return body, note


def t6():
    V = json.loads((HERE / "transfer_results.json").read_text(encoding="utf-8"))
    rows, ev, rc = V["rows"], V["events"], V["recipe"]           # 손라벨 두 열과 NOAA 레시피 열을 따로

    def cell(v):
        if v is None:
            return "--"
        txt = f"{v['f1']:.3f}"
        return r"\textbf{" + txt + "}" if v.get("best") else txt

    DET = (("PROBA-1", "PROBA-1 SREM"), ("CRaTER", "LRO CRaTER"), ("GPS", "GPS CXD"))
    MET = (("rule", "Rule"), ("tcn", "TCN"), ("gated", "Rule-gated TCN"))
    lines = []
    for i, (s, lab) in enumerate(DET):
        if i:
            lines.append(r"\addlinespace")
        for j, (m, mlab) in enumerate(MET):
            v = rows[s][m]
            lines.append(f"{lab if j == 0 else ''} & {mlab} & {cell(v['asis'])} & {cell(v['tuned'])} & {cell(v.get('recipe'))} \\\\")
    body = "\n".join([
        r"\setlength{\tabcolsep}{4pt}",                             # 머리 'NOAA SPE list' 가 넘치지 않게 열 사이만 좁힘(폭은 \textwidth 그대로)
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccc@{}}", r"\toprule",
        r" & & \multicolumn{2}{c}{Hand labels} & NOAA SPE list \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-5}",
        r"Detector & Method & Metop-C as is & Selected on 2024 & \shortstack[c]{Universal\\Rule recipe} \\", r"\midrule", *lines, r"\bottomrule", r"\end{tabular*}"])

    def rtxt(c):
        r = rc[c]
        rel = r"0\,\%" if r["qe"] == 0 else f"$\\le${round(100 * r['qe'])}\\,\\%"
        return (f"$k$ {r['k']:g}, $D$ {r['D']:g}\\,dex, {round(100 * r['q'])}\\,\\% of {r['T']}\\,min, "
                f"release {rel} of {r['Te']}\\,min")
    note = (r"Bold: highest of the two hand-label columns per detector. Hand labels: strict scoring as in Table~3 on the years other than 2024 "
            f"(test events PROBA-1 {ev['PROBA-1']['test']}, CRaTER {ev['CRaTER']['test']}, GPS {ev['GPS']['test']}). "
            r"Metop-C as is: the Metop-C model and operating points of Table~2 unchanged. Selected on 2024: operating points from the grids and "
            r"procedure of Section~3.2 (Rule without a minimum margin, as in Table~2), chosen on the labeled events of 2024 "
            f"(PROBA-1 {ev['PROBA-1']['tune']}, CRaTER {ev['CRaTER']['tune']}, GPS {ev['GPS']['tune']}), each with $\\pm$10 days of data within 2024, "
            r"and the TCN rows fine-tuned from the Metop weights on the same data; TCN rows: means of three seeds; alerts from the onboard cores. "
            r"Universal Rule recipe: one Rule operating point per orbit group with a minimum rise $D$ in the threshold $10^{m+\max(ks,\,D)}$, chosen against "
            f"the NOAA SPE list ($\\pm$24\\,h) on the {V['n_select']} records of Section~5.2 and scored on the whole record of each detector "
            f"(NOAA events PROBA-1 {ev['PROBA-1']['noaa']}, CRaTER {ev['CRaTER']['noaa']}, GPS {ev['GPS']['noaa']}); "
            f"inside the magnetosphere (LEO and MEO, {rc['LEO']['n_sets']} records): {rtxt('LEO')}; outside the magnetosphere "
            f"(HEO, L1, L2, lunar and heliocentric orbits, {rc['smooth']['n_sets']} records): {rtxt('smooth')}. "
            r"The three detectors were among the records used to choose the recipe; the scores of all records are in Supplement~S6.")
    return body, note


def t7():
    """세 알고리즘의 장단점과 권장 운용을 요약한 표(table(7, ...)). 용어는 본문에 맞춘다:
    detection performance(F1 은 정확도가 아니므로 accuracy 라 쓰지 않음), small-event POD(본문 3.3절 용어).
    숫자 = 표 3."""
    rows = [
        ("Rule", r"No training/labels; minimal compute \& memory; stable under frequent data gaps",
         r"Low small-event POD (0.571); conservative entry window",
         r"Initial deployment without detector-specific tuning; ultra-low-power MCU; flat-background or gappy detectors"),   # wording as in the main text
        ("TCN", r"High detection performance (F1 0.940); learns orbital modulation",
         r"Continuous inference (89.5\% of ticks); requires labels \& fine-tuning",
         r"AI co-processor with spare power and compute running a single neural pipeline"),   # 12-14: 본문 용어 AI co-processor
        ("Rule-gated TCN", r"Highest detection performance (F1 0.959, small-event POD 1.000); $\sim$13$\times$ fewer TCN calls (6.9\%)",
         r"Requires gate/weight management; sensitive to frequent gaps on new detectors",
         r"Primary onboard operation on MCU or co-processor balancing detection performance and efficiency"),
    ]
    col = r">{\raggedright\arraybackslash}p{0.255\textwidth}"
    lines = []
    for i, r in enumerate(rows):
        if i:
            lines.append(r"\addlinespace")
        lines.append(" & ".join(r) + r" \\")
    body = "\n".join([r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + col * 3 + "@{}}", r"\toprule",
                      r"Algorithm & Key strengths & Key drawbacks & Recommended use \\", r"\midrule", *lines, r"\bottomrule",
                      r"\end{tabular*}"])
    return body, "Values from the Metop-C test (Table~3)."


def table(n, cap, note=False):
    """note: False = 이 파일의 영문 각주, None = 각주 없음, 글 = 그 각주."""
    assert cap, n
    body, own = {1: t1, 2: t2, 3: t3, 4: t4, 5: t5, 6: t6, 7: t7}[n]()
    return wrap(n, cap, body, own if note is False else note)
