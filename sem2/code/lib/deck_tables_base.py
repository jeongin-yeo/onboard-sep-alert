"""Render selected rows and columns of the paper tables as standalone LaTeX table images (PNG / cropped PDF / body .tex out); also the shared helpers for the other deck_tables modules.

논문 표와 같은 standalone LaTeX(같은 글꼴·booktabs 가로선)로 필요한 행·열만 다시 렌더한다.
캡션·각주·"Table Sx" 없음. 강조 행(채택한 설정)은 붉은 글씨·굵게·옅은 음영(xcolor, 강조색 A6414D / F8EFF1).
값은 원고 표 본체(outputs/paper/tables_figs/tables/parts)와 저장된 결과 파일에서 읽는다. 궤도 수치는 공식 문서(아래 sats()).
Usage (from sem2/, pymupdf 필요): python code/lib/deck_tables_base.py
출력: outputs/deck/talk_figs/tables/<이름>.png(400 dpi), <이름>_crop.pdf, <이름>_body.tex
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import csv
import re
import sys
from pathlib import Path

HERE = (_EW / "sem2/outputs/deck/talk_figs")
ACTA = (_EW / "sem2")
REV = ((_EW / "sem2/outputs/paper/tables_figs"))
sys.path.insert(0, str(REV))
import paper_render as rt  # noqa: E402

PARTS = REV / "tables" / "parts"
OUT = HERE / "tables"
RES = ACTA / "results"
HL_TEXT, HL_FILL = "A6414D", "F8EFF1"
rt.STANDALONE = rt.STANDALONE.replace(r"\usepackage{amsmath,amssymb,booktabs,array}",
                                      r"\usepackage{amsmath,amssymb,booktabs,array}\usepackage[table]{xcolor}")


def body(name, root=PARTS):
    return [l for l in (root / f"{name}.tex").read_text(encoding="utf-8").splitlines() if l and not l.startswith(r"\par")]


def render(name, lines, width_pt=390):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}_body.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    keep = rt.STANDALONE
    if width_pt != 390:
        rt.STANDALONE = keep.replace("{minipage}{390pt}", f"{{minipage}}{{{width_pt}pt}}").replace("paperwidth=430pt", f"paperwidth={width_pt + 40}pt")
    try:
        rt.compile_crop(name, "", "\n".join(lines), OUT)
    finally:
        rt.STANDALONE = keep


def hl(row):
    """표 한 행(끝의 \\\\ 제외)을 강조: 셀마다 붉은 굵은 글씨, 행 음영."""
    cells = [c.strip() for c in row.split(" & ")]
    return rf"\rowcolor[HTML]{{{HL_FILL}}}" + " & ".join(rf"\textcolor[HTML]{{{HL_TEXT}}}{{\textbf{{{c}}}}}" if c else "" for c in cells)


def rows_of(lines):
    i0, i1 = lines.index(r"\midrule") + 1, lines.index(r"\bottomrule")
    return [l[:-3].rstrip() if l.endswith(r" \\") else l for l in lines[i0:i1]]


def tab(spec, header, rows, star=True, sep=None):
    """sep(pt): 강조 행이 있는 표는 tabular* 의 extracolsep 대신 열 간격을 고정해(음영이 열 사이에서 끊기지 않게) 쓴다."""
    if sep:
        return [rf"\setlength{{\tabcolsep}}{{{sep}pt}}\begin{{tabular}}{{" + spec + "}", r"\toprule", header + r" \\", r"\midrule",
                *[r + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}"]
    if star:
        return [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + "@{}}", r"\toprule", header + r" \\", r"\midrule",
                *[r + r" \\" for r in rows], r"\bottomrule", r"\end{tabular*}"]
    return [r"\begin{tabular}{@{}" + spec + "@{}}", r"\toprule", header + r" \\", r"\midrule", *[r + r" \\" for r in rows],
            r"\bottomrule", r"\end{tabular}"]


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 1 spacecraft (official orbit values)
def sats():
    """NOAA-15/18/19: NOAA OSPO POES status page(https://www.ospo.noaa.gov/operations/poes/status.html, 2025-08-19 판).
    Metop: ESA MetOp orbit page(817 km, 98.7°, about 100 min) — 세 기 공통 명목값."""
    rows = [r"NOAA-15 & NOAA & 807 & 98.50 & 101.1",
            r"NOAA-18 & NOAA & 854 & 98.74 & 102.1",
            r"NOAA-19 & NOAA & 870 & 98.70 & 102.1",
            r"Metop-A, -B, -C & EUMETSAT & 817 & 98.7 & $\approx$100"]
    return tab("lllll", r"Spacecraft & Operator & Altitude (km) & Inclination ($^\circ$) & Period (min)", rows)


# ---------------------------------------------------------------- 2 background estimators: what each computes
def bg_methods():
    L = r"\log_{10}\max(x,c)"
    rows = [
        (r"Linear median / MAD", r"$m=\mathrm{med}(x)$, $s=1.4826\,\mathrm{MAD}(x)$; threshold $\max(m+ks,\,c)$", r"previous day; daily"),
        (r"\textcolor[HTML]{A6414D}{\textbf{Log median / MAD}}", rf"\textcolor[HTML]{{A6414D}}{{$y={L}$, $m=\mathrm{{med}}(y)$, $s=1.4826\,\mathrm{{MAD}}(y)$; threshold $10^{{m+ks}}$}}",
         r"\textcolor[HTML]{A6414D}{previous day; daily}"),
        (r"Log median / MAD, lag", r"same as above on the day before the previous day", r"1 day, 1-day lag; daily"),
        (r"Hilbert envelope", r"$e=|\mathcal{H}(y-\mathrm{med}\,y)|$; $m,s$ = medians of $y$ and $e$ in the same UTC time-of-day bin ($\pm$2 bins)", r"3 days; daily"),
        (r"Orbit-harmonic regression", r"least squares of $y$ on $\cos,\sin(2\pi f t)$, $f\in\{h f_\mathrm{orb},\, f_\mathrm{day},\, h f_\mathrm{orb}\pm f_\mathrm{day}\}$, $h\le3$, 3$\sigma$ clipping; fit extrapolated", r"3 days; daily"),
        (r"Orbit comb filter", r"$m(t)=\mathrm{med}_{j=1,2}\,y(t-jP)$, $P$ = lag minimising $\mathrm{MAD}(y-y(t-P))$; $s=1.4826\,\mathrm{MAD}(y-m)$", r"$m$ every tick; $P,s$ daily from 3 days"),
        (r"Hilbert, recent orbits", r"$m=\mathrm{med}(y)$ over the last 28 ticks; $s=\overline{|\mathcal{H}(y-m)|}$", r"28 ticks (7 h); every tick"),
        (r"Quasi-periodic GP", r"kernel $C\cdot\mathrm{ExpSineSquared}(1/f_\mathrm{orb})\cdot\mathrm{RBF}(3\,\mathrm{d})+\mathrm{White}$; $m,s$ = predictive mean and s.d.", r"3 days; refit daily"),
    ]
    spec = r">{\raggedright\arraybackslash}p{0.18\linewidth}>{\raggedright\arraybackslash}p{0.57\linewidth}>{\raggedright\arraybackslash}p{0.16\linewidth}"
    out = [r"\begin{tabular}{" + spec + "}", r"\toprule", r"Estimator & Computation in this study & Window; update \\", r"\midrule"]
    for i, (a, b, c) in enumerate(rows):
        out.append((rf"\rowcolor[HTML]{{{HL_FILL}}}" if i == 1 else "") + f"{a} & {b} & {c} " + r"\\")
        if i < len(rows) - 1:
            out.append(r"\addlinespace[2pt]")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


# ---------------------------------------------------------------- 3 background performance (S1), log median/MAD highlighted
def s1_hl():
    L = body("S1")
    rows = rows_of(L)
    rows = [hl(r.replace(" (selected)", "")) if r.startswith("Daily median / MAD of log counts") else r for r in rows]
    return tab("lcc", r"Background estimator & dev.\ OOF F1 & Test F1", rows, sep=22)


# ---------------------------------------------------------------- 4 input length (S3 without the 54-tick row), 40 highlighted
def s3_hl():
    rows = [r for r in rows_of(body("S3")) if not r.startswith("54")]
    rows = [hl(r) if r.startswith("40 ") else r for r in rows]
    return tab("rrcc", r"Input (ticks) & (h) & dev.\ OOF F1 (s.d.) & Test F1 (s.d.)", rows, sep=20)


# ---------------------------------------------------------------- 5 training source: performance and operating points
PARTS6 = ((_EW / "sem2/outputs/paper/tables_figs/tables/parts"))       # 표 생성기가 쓰는 조각 폴더(PARTS 와 같은 곳)


# 학습 소스 표와 Jetson 표는 여기서 만들지 않는다.


# ---------------------------------------------------------------- 6 performance with small events and TCN calls
def perf():
    a = {r.split(" & ")[0]: [c.strip().split(" [")[0] for c in r.split(" & ")] for r in rows_of(body("T3a"))}
    b = {r.split(" & ")[0]: [c.strip() for c in r.split(" & ")] for r in rows_of(body("T3b"))}
    c = {r.split(" & ")[0]: [c.strip() for c in r.split(" & ")] for r in rows_of(body("T4c"))}
    small = c[r"Intensity $<1.2$ (21 events)"]
    f = [r for r in read_csv(RES / "eval_1015" / "fp_saa_1017.csv") if r["run"].startswith("final")]
    saa = {m: sum(float(r["fp_saa_share_mean"]) for r in f if r["mode"] == m) / 3 for m in ("fsm", "ai", "gated")}
    rows = []
    for i, (k, nm, m) in enumerate((("Always-on rule", "Rule", "fsm"), ("Always-on TCN", "TCN", "ai"), ("Rule-gated TCN", "Gated", "gated"))):
        rows.append(f"{nm} & {a[k][1]} & {a[k][2]} & {a[k][3]} & {b[k][4]} & {small[i + 1]} & {100 * saa[m]:.1f} & {b[k][5]}")
    head = (r" & \multicolumn{4}{c}{All 67 events} & Small events (21) & False alarms & Load \\ "
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}\cmidrule(l){8-8}"
            r"Mode & F1 & POD & FAR & FP yr$^{-1}$ & POD & SAA time (\%) & TCN calls (\%)")
    return tab("lccccccc", head, rows)


def variant():
    rows = [r for r in rows_of(body("T4d", PARTS6)) if r.startswith("All windows") or r.startswith("Small events excluded")]
    rows = [re.sub(r"\\multicolumn\{3\}\{c\}\{(.+?)\}", r"\1", r).replace(" (main)", "") for r in rows]
    return tab("lc", r"Always-on TCN training data & Test F1, Metop-C event labels", rows)


# ---------------------------------------------------------------- 7 verification (no result column)
def verify():
    rows = [r"Evaluation engine vs.\ onboard core & alert ticks, TCN scores & Metop-C 2019--2026, 271,680 ticks; 3 modes $\times$ 3 seeds; Windows",
            r"Onboard core vs.\ ROS~2 nodes & alert ticks, TCN scores & 9 replay cases (6--21 days) $\times$ 3 modes $\times$ 3 runs; seed-0 bundle; Jetson Orin Nano; 9000$\times$ replay",
            r"Python vs.\ C99 port & TCN scores, daily background & 19,332 test windows, 400 daily backgrounds; host gcc, float32"]
    spec = r">{\raggedright\arraybackslash}p{0.27\linewidth}>{\raggedright\arraybackslash}p{0.22\linewidth}>{\raggedright\arraybackslash}p{0.45\linewidth}"
    rows = [rows[0], r"\addlinespace[5pt]" + rows[1], r"\addlinespace[5pt]" + rows[2]]
    return tab(spec, r"Check & Compared & Data and run condition", rows, star=False)


# ---------------------------------------------------------------- 9 SAMPEX (same format as the spacecraft table)
def sampex():
    rows = [r"Spacecraft & SAMPEX (NASA SMEX), launched 1992-07-03",
            r"Orbit & 512 $\times$ 687\,km, 81.7$^\circ$ (NSSDCA)",
            r"Detector & PET (Proton/Electron Telescope)",
            r"Proton channels & PLO 19--28, PHI 28--60, RNG $>$60, PEN $>$85\,MeV",
            r"Quantity & 6-s counts $\rightarrow$ count rate (s$^{-1}$)",
            r"Data used & 1992-07-08 to 2004-06-29 (RSSet)"]
    spec = r"l>{\raggedright\arraybackslash}p{0.66\linewidth}"
    return tab(spec, r"Item & SAMPEX PET", rows, star=False)


def train():
    """tcn.py(LR, BATCH, MAX_EPOCHS, PATIENCE, DROPOUT, class weight), training.py(OOF·배포 모델), folds.py(K, 경계 제외)."""
    rows = [r"Loss & cross-entropy, class weights balanced on each training set",
            r"Optimizer & Adam, learning rate $10^{-3}$, batch 256",
            r"Regularisation & dropout 0.2, weight normalisation",
            r"Fold training & $\le$100 epochs; early stop after 15 epochs without gain in held-out fold macro-F1; best epoch kept",
            r"Fold boundary & training ticks within 40 ticks of the held-out fold removed",
            r"Final model & all development data, epochs = mean best epoch of the 5 folds",
            r"Seeds & 0, 1, 2 (one final model each)"]
    spec = r"l>{\raggedright\arraybackslash}p{0.7\linewidth}"
    return tab(spec, r"Setting & Value", rows, star=False)


def main():
    render("TRAIN", train())
    render("SATS", sats())
    render("BG_METHODS", bg_methods(), 640)
    render("S1_HL", s1_hl())
    render("S3_HL", s3_hl())
    render("PERF", perf(), 520)
    render("VARIANT", variant())
    render("VERIFY", verify(), 470)
    render("SAMPEX", sampex())


if __name__ == "__main__":
    main()
