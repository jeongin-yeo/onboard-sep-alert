"""Build the main-text tables (background estimators, detection performance, transfer, platform cost) from stored results and the detailed tables.
본문 표. 새 계산 없음: 저장된 결과 파일과 상세 표(tables/T*.tex·S*.tex, Supplement 에 실리는 표)에서 값을 읽어 다시 배치한다.
(tables/ = outputs/paper/tables_figs/tables/, results/ = sem2/results/)
  tables/R1_bg.tex    배경 추정 8종: 정의 한 줄 + 개발 OOF F1 + 평가 F1          ← results/bg_methods_1016/fsm_selected_eval.csv
  tables/R2_perf.tex  운용점 4개의 검출 성능(TP/FP/FN, 작은 사건, 지연, 호출) ← results/kofn_tcn_1107/{rule_paper,selected}.csv,
                                                                                     results/gaprule/rows_v4.csv, tables/T3.tex·T4.tex(Rule-gated TCN 열)
  tables/R3_transfer.tex  전이 표                                                  ← other_detectors/results/uni_1031/recipe_core_v4.json(C 코어 v4 실행)
  tables/R5_cost.tex  세 운용점의 플랫폼별 비용                                    ← tables/T7.tex·T7b.tex, tables/px4_numbers.json,
                                                                                     results/rtos/sizes.json·qemu_sx_prof.json
읽은 값이 상세 표에 인쇄된 값과 같은지 확인한다(다르면 멈춤). 표는 심사용 1단(폭 390 pt)에도 들어가도록 운용점을 열로 둔다.
Usage (from sem2/): python code/lib/paper_tables.py
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "sem2/outputs/paper/tables_figs")
ACTA = (_EW / "sem2")
RES = ACTA / "results"
T = HERE / "tables"
PENDING = r"\textbf{[PX4 measurement pending]}"
RR = r">{\raggedright\arraybackslash}"
AB, AE = r"\begin{adjustbox}{max width=\linewidth}", r"\end{adjustbox}"     # 표가 쪽 폭보다 넓을 때만 그만큼 줄인다
_TEST = pd.read_csv(RES / "paper" / "labels_1018.csv").query("sat == 'metop03'")     # 시험 사건 수는 라벨 표에서(라벨 v2)
N_ALL, N_SMALL = len(_TEST), int(_TEST.small.sum())
N_OTHER = N_ALL - N_SMALL


def r3(v):
    """0.8217 -> '.822' (상세 표와 같은 표기)."""
    s = str(Decimal(str(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
    return s[1:] if s.startswith("0.") else s


def r1(v):
    return str(Decimal(str(float(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def tex_rows(name):
    """표 파일의 자료 행을 {첫 칸: [나머지 칸]} 으로(같은 첫 칸이 여러 번 나오면 차례대로 목록)."""
    out = {}
    for line in (T / name).read_text(encoding="utf-8").splitlines():
        if "&" not in line or not line.rstrip().endswith("\\\\"):
            continue
        cells = [c.strip() for c in line.rstrip()[:-2].split("&")]
        out.setdefault(cells[0].replace("\\addlinespace ", ""), []).append(cells[1:])
    return out


def bg():
    d = pd.read_csv(RES / "bg_methods_1016" / "fsm_selected_eval.csv")
    d = d[(d.basis == "hand") & (d.setting == "split") & (d.scoring == "h")]
    t = d.pivot_table(index="method", columns="where", values="f1").sort_values("src", ascending=False)
    defs = {   # 정의는 Supplement 의 전체 표(tables/A2_bg.tex)를 한 줄로 줄인 것
        "madlog": (r"\textbf{Log median/MAD (adopted)}", r"$m=\operatorname{median}(y)$, $s=1.4826\,\mathrm{MAD}(y)$ over the previous UTC day"),
        "mad": ("Linear median/MAD", r"the same on the counts $x$; threshold $m+ks$"),
        "madloglag": ("Log median/MAD, lagged", r"the same on $y$ over a window ending one day earlier"),
        "hilb": ("Hilbert envelope, time of day", r"medians of $y$ and of its Hilbert envelope in the same UTC time-of-day bin of the previous days"),
        "harm": ("Orbit-harmonic regression", r"least-squares fit of $y$ on harmonics of the orbital and daily frequencies, extended over the day"),
        "comb": ("Orbit comb filter", r"median of $y$ at the same phase of the previous orbits (period from the data)"),
        "hilbloc": ("Hilbert envelope, recent orbits", r"median of $y$ and mean Hilbert envelope over the last 3.5\,h--2\,d, at every tick"),
        "gp": ("Quasi-periodic Gaussian process", r"predictive mean and s.d.\ of a periodic$\times$RBF kernel fitted to the previous days"),
    }
    assert set(t.index) == set(defs), t.index
    s1 = tex_rows("S1.tex")
    printed = sorted((c[0], c[1]) for rows in s1.values() for c in rows if len(c) == 2 and c[0].startswith("."))
    assert printed == sorted((r3(a), r3(b)) for a, b in zip(t.src, t.test)), "background F1 differ from the detailed table tables/S1.tex"
    L = [r"\begin{table*}[!tbp]", r"\centering",
         r"\caption{Background estimators compared with the always-on rule. Each estimator kept its own window, threshold factor and persistence, "
         r"selected on the development out-of-fold (OOF) score; the test column was not used for selection. $y=\log_{10}\max(x,c)$; full definitions "
         r"and settings are in Supplementary Table~S2.}",
         r"\label{tab:bg}", r"\footnotesize", rf"\begin{{tabular}}{{@{{}}{RR}p{{0.27\linewidth}}{RR}p{{0.45\linewidth}}cc@{{}}}}", r"\toprule",
         r"Estimator & Level $m$ and width $s$ & \shortstack{Dev.\\OOF F1} & \shortstack{Test\\F1} \\", r"\midrule"]
    for k in t.index:
        L.append(f"{defs[k][0]} & {defs[k][1]} & {r3(t.src[k])} & {r3(t.test[k])} \\\\")
    # 각주에는 부트스트랩 구간을 넣지 않는다(점 추정치만)
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\footnotesize\raggedright Rule with five consecutive ticks above $10^{m+ks}$ (log estimators) or $m+ks$ (linear), hand-label scoring.",
          r"\end{table*}"]
    (T / "R1_bg.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def perf():
    rp = pd.read_csv(RES / "kofn_tcn_1107" / "rule_paper.csv").set_index("setting")
    sel = pd.read_csv(RES / "kofn_tcn_1107" / "selected.csv")
    ai = sel[(sel["mode"] == "ai") & sel.setting.str.startswith("k-of-N")].iloc[0]
    dl = pd.read_csv(RES / "eval_1015" / "delay_summary_1018.csv")
    t3, t4 = tex_rows("T3.tex"), tex_rows("T4.tex")
    g_counts = t3["Rule-gated TCN"][1]                      # (b): TP FP FN FP/yr calls gate-open
    a_counts = t3["TCN, window"][1]
    small, large = t4[f"Intensity $<1.2$ ({N_SMALL} events)"][0], t4[rf"Intensity $\ge1.2$ ({N_OTHER} events)"][0]   # Rule cons., Rule window, TCN, Gated
    g_oof = t4["With gate-time freeze"][0][0]
    v4 = pd.read_csv(RES / "gaprule" / "rows_v4.csv")       # Rule-gated = 배포 표(v4, code/4_test/06_gaprule_test.py) — 시드별 지연 중앙값의 평균
    g_delay = v4[(v4.variant == "gaprule") & (v4.op == "rule-gated TCN") & (v4.scoring == "h")].d1.mean()
    rw, rc = rp.loc["k-of-N rule (dev-selected)"], rp.loc["consecutive rule (paper)"]
    # 점 추정치는 선택·채점 결과(창 비율)와 T3(a)(연속형·Rule-gated, final_rows_1019)에서
    tst = lambda r: {"f1": r.test_strict_f1, "pod": r.test_strict_pod, "far": r.test_strict_far}
    t3a = lambda k: dict(zip(("f1", "pod", "far"), t3[k][0][:3]))
    # 저장 결과와 표 T3·T4 가 같은지
    assert [r3(v) for v in tst(rw).values()] == t3["Rule, window"][0][:3] and [r3(v) for v in tst(ai).values()] == t3["TCN, window"][0][:3]
    assert [r3(v) for v in tst(rc).values()] == t3["Rule, consecutive"][0][:3]
    assert [r1(rw.test_tp), r1(rw.test_fp), r1(rw.test_fn)] == t3["Rule, window"][1][:3]
    assert [r1(ai.test_tp), r1(ai.test_fp), r1(ai.test_fn)] == a_counts[:3]
    assert r3(rc.test_small_pod) == small[0] and r3(rw.test_small_pod) == small[1] and r3(rw.test_large_pod) == large[1]
    cols = [   # 이름, 개발 OOF, 시험 F1·POD·FAR, TP/FP/FN, 작은 사건 POD, 그 밖 POD, 지연, 호출
        (r"\shortstack{Rule, five\\consecutive ticks}", r3(rc.dev_strict_f1), {k: r3(v) for k, v in tst(rc).items()},
         f"{rc.test_tp:.0f} / {rc.test_fp:.0f} / {rc.test_fn:.0f}", r3(rc.test_small_pod), r3(rc.test_large_pod), r1(rc.test_delays_median_h), "0"),
        (r"\shortstack{Rule, fraction\\of window}", r3(rw.dev_strict_f1), {k: r3(v) for k, v in tst(rw).items()},
         f"{rw.test_tp:.0f} / {rw.test_fp:.0f} / {rw.test_fn:.0f}", r3(rw.test_small_pod), r3(rw.test_large_pod), r1(rw.test_delays_median_h), "0"),
        (r"\shortstack{Always-on\\TCN}", r3(ai.dev_strict_f1), {k: r3(v) for k, v in tst(ai).items()}, " / ".join(a_counts[:3]),
         r3(ai.test_small_pod), r3(ai.test_large_pod), r1(ai.test_delays_median_h), a_counts[4]),
        (r"\shortstack{Rule-gated\\TCN}", g_oof, t3a("Rule-gated TCN"), " / ".join(g_counts[:3]), small[3], large[3], r1(g_delay), g_counts[4]),
    ]
    row = lambda name, f: name + " & " + " & ".join(f(c) for c in cols) + r" \\"
    L = [r"\begin{table*}[!tbp]", r"\centering",
         rf"\caption{{Detection on the test spacecraft Metop-C (2019--2026, {N_ALL} hand-labeled events, of which {N_SMALL} are small). No operating point was "
         r"trained on Metop-C data.}",
         r"\label{tab:main}", r"\footnotesize", AB + r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         row("", lambda c: c[0]), r"\midrule",
         row(r"Development OOF F1", lambda c: c[1]), r"\addlinespace",
         row("Test F1", lambda c: c[2]["f1"]), row("Test POD", lambda c: c[2]["pod"]), row("Test FAR", lambda c: c[2]["far"]), r"\addlinespace",
         row("TP / FP / FN", lambda c: c[3]),
         row(f"POD, {N_SMALL} small events", lambda c: c[4]), row(f"POD, {N_OTHER} other events", lambda c: c[5]),
         row("Median delay (h)", lambda c: c[6]), row(r"TCN calls (\% of ticks)", lambda c: c[7]),
         r"\bottomrule", r"\end{tabular}" + AE,
         r"\par\smallskip\footnotesize\raggedright One-to-one matching of alerts to labeled onsets within $\pm$24\,h. TCN columns are means of three training "
         r"seeds evaluated on the same events (the rule is deterministic). "
         r"Small: intensity below 1.2 (Section~\ref{sec:labels}). Delay: from the hand-labeled onset to the alert. TCN calls: share of the 271,680 test "
         r"ticks on which the network was run. Development OOF F1: the quantity used for selection. "
         r"The always-on TCN uses the fraction-of-window persistence and the rule-gated TCN window conditions with the share at 100\,\% "
         r"(Supplementary Table~S5); the always-on TCN with consecutive-tick persistence is in Supplementary Table~S6. "
         r"All three columns use the deployed tables, including the unified handling of missing data, which changes only the rule-gated column.",
         r"\end{table*}"]
    (T / "R2_perf.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    return cols


TCN_ASIS = (_EW / "other_detectors/results/uni_1031/recipe_core_v4.json")   # 통일 결측 규칙(코어 v4)으로 돌린 NOAA 목록 전이 결과
REC_NAME = {"Metop-C": ("Metop-C SEM-2", "LEO"), "PROBA-1": ("PROBA-1 SREM", "LEO"), "CIRBE": ("CIRBE", "LEO (high lat.)"),
            "INTEGRAL": ("INTEGRAL SREM", "HEO"), "SOHO": ("SOHO EPHIN (B)", "L1"), "Herschel": ("Herschel SREM", "L2"),
            "Planck": ("Planck SREM", "L2"), "CRaTER": ("LRO CRaTER", "lunar"), "STEREO-A": ("STEREO-A HET", "heliocentric"),
            "STEREO-B": ("STEREO-B HET", "heliocentric"), "BioSentinel": ("BioSentinel LET", "heliocentric")}


def transfer():
    """NOAA 목록 전이 표(tab:transfer): 열한 자료에 고정 레시피 두 개와 Metop 운용점 그대로를, NOAA 목록으로 채점.
    값은 모두 C 코어 실행(recipe_core_v4.json, 결측 규칙 = 배포 표)에서 읽는다. '자료마다 고른 최적값' 열은 두지 않는다
    (같은 질문은 손라벨 전이의 레시피 대 조정, 연도별 OOF 가 답한다)."""
    rows = json.loads(TCN_ASIS.read_text(encoding="utf-8"))
    f2 = lambda v: "--" if v is None or (isinstance(v, float) and np.isnan(v)) else str(Decimal(str(float(v))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    f1_ = lambda v: "--" if v is None or (isinstance(v, float) and np.isnan(v)) else str(Decimal(str(float(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    key = lambda s: next(k for k in REC_NAME if s.startswith(k))
    rows = sorted(rows, key=lambda r: (-(r["f1_core"] or 0), r["set"]))
    L = [r"\begin{table*}[!tbp]", r"\centering",
         r"\caption{Application of the daily background with two fixed threshold recipes to eleven detectors, without tuning, scored against the NOAA SPE list "
         r"(F1 unless stated; missing-data rule of the deployed core).}",
         r"\label{tab:transfer}", r"\footnotesize", AB + r"\begin{tabular}{@{}llrcrrrrrrr@{}}", r"\toprule",
         r" & & & & \multicolumn{3}{c}{Metop operating points as is} & \multicolumn{4}{c}{Recipe} \\ \cmidrule(lr){5-7}\cmidrule(l){8-11}",
         r"Record & Orbit & Events & Recipe & Rule & TCN & \shortstack{Gated\\calls (\%)} & F1 & POD & FAR & \shortstack{Delay\\(h)} \\", r"\midrule"]
    for r in rows:
        nm, orb = REC_NAME[key(r["set"])]
        rec = r["recipe"] + (r"$^a$" if nm == "CIRBE" else "")
        L.append(" & ".join([nm, orb, str(r["n_cat"]), rec, f2(r["asis_rule_f1"]), f2(r["asis_tcn_f1"]), f1_(100 * r["gated_call_frac"]),
                             f2(r["f1_core"]), f2(r["pod_core"]), f2(r["far_core"]), f1_(r.get("delay_h_core"))]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}" + AE,
          r"\par\smallskip\footnotesize\raggedright Background: Eq.~\eqref{eq:bg} on each record with the missing-data rule of the deployed core "
          r"(except that a day needs a quarter of its ticks for a background instead of the three quarters on Metop-C; "   # 코어 표 bg_min_frac=0.25(uni_recipe·recipe_core), Metop-C 는 72/96
          r"a day with fewer keeps the last background for one more day, an alert ends after one day without data, "
          r"the rule-gated freeze lasts at most three days). LEO recipe: threshold $10^{m+\max(1.0s,\,0.1)}$, entry when $\ge$60\,\% of the last 6\,h are above it, "
          r"release when $\le$20\,\% of the last 2\,h are. Smooth recipe: threshold $10^{m+0.6}$, entry when $\ge$80\,\% of the last 6\,h are above it, release when "
          r"$\le$20\,\% of the last 4\,h are. Both require 75\,\% of the window observed. Recipe chosen from the first seven days by the orbit-period spectral peak "
          r"ratio. Metop operating points as is: the three operating points of the main text with their Metop-C tables (floor of each record), run by the same C core; "
          r"gated calls: share of ticks with a network call. Events: NOAA SPE list entries in the record's period, matching $\pm$24\,h; delay: median from the NOAA "
          r"begin time to the recipe alert. STEREO-A: 53\,\% of its unlisted alerts were tenfold rises within 24\,h that the geostationary list does not contain. "
          r"CIRBE: 22\,\% of ticks valid; $^a$misclassified by the selector because its high-latitude-only record has no orbital flicker (the LEO recipe also gives 0.00). "
          r"STEREO-B: two listed events in its near-Earth period.",
          r"\end{table*}"]
    (T / "R3_transfer.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def sci(v):
    v = float(str(v).replace(",", ""))
    e = len(str(int(v))) - 1
    return f"${v / 10 ** e:.2f}\\times10^{{{e}}}$"


def cost():
    t7, t7b = tex_rows("T7.tex"), tex_rows("T7b.tex")
    rt = json.loads((((_EW / "sem2/results/rtos/sizes.json"))).read_text(encoding="utf-8"))
    kb = lambda v: f"{v / 1000:.1f}"
    ops = [(r"\shortstack{Rule, fraction\\of window}", "Rule, window", "rule_window"), (r"\shortstack{Always-on\\TCN}", "TCN, window", "classifier_window"),
           (r"\shortstack{Rule-gated\\TCN}", "Rule-gated TCN", "gated")]
    A = [t7[k][0] for _, k, _ in ops]                          # ms/tick, RAM MB, W, CPU %, flash, RAM, stack, instr/tick, F1
    US = [f"{float(t7b[k][0][3]) * 1000:.0f}" for _, k, _ in ops]   # C99 core, no waiting (ms/tick → us)
    R = [rt[rk] for _, _, rk in ops]
    # 실시간 OS 작업 구성의 tick 당 명령어(OS·작업 전환·큐 포함, QEMU -icount shift=0, 평가 기간 2초 표본) — results/rtos/qemu_sx_prof.json
    rp = json.loads((((_EW / "sem2/results/rtos/qemu_sx_prof.json"))).read_text(encoding="utf-8"))["prof_E"]
    RI = [sci(rp[m]["insn_per_tick_mean"]) for m in ("3", "4", "2")]
    px = json.loads((T / "px4_numbers.json").read_text(encoding="utf-8"))   # 보드 실측값
    assert t7["Daily bg.\\ update"][0][7] == "+53,391"           # 각주의 5.3e4 와 맞는지(배경 이월 칸이 있는 코어의 측정값)
    row = lambda name, v: name + " & " + " & ".join(v) + r" \\"
    head = lambda s: rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{s}}}}} \\"
    L = [r"\begin{table*}[!tbp]", r"\centering",
         r"\caption{Cost of the three operating points on each platform, end to end from 2-s samples to the alert state. On every platform the alert "
         r"state was the same at each of the 271,680 test ticks.}",
         r"\label{tab:cost}", r"\footnotesize", AB + r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
         row("", [o[0] for o in ops]), r"\midrule",
         head("Jetson Orin Nano, ROS~2 nodes (Python core)"),
         row(r"\quad Time per tick (ms)", [a[0] for a in A]), row(r"\quad Added RAM (MB)", [a[1] for a in A]),
         row(r"\quad Added board power (W)", [a[2] for a in A]), row(r"\quad Added CPU load (\% of one core)", [a[3] for a in A]),
         head("Same CPU, C99 core"), row(r"\quad Time per tick (\textmu s)", US),
         head("Emulated Cortex-M7 (STM32H753 target, QEMU), C99 core"),
         row(r"\quad Flash (kB)", [a[4] for a in A]), row(r"\quad Static RAM (kB)", [a[5] for a in A]),
         row(r"\quad Instructions per tick", [sci(a[7]) for a in A]),
         head("Emulated Cortex-M7 (QEMU), FreeRTOS tasks with CSP"),
         row(r"\quad Flash (kB)", [kb(r["flash_bytes"]) for r in R]), row(r"\quad Static RAM (kB)", [kb(r["ram_static_bytes"]) for r in R]),
         row(r"\quad Instructions per tick", RI),
         head("Physical Cortex-M7 (STM32H753, Pixhawk 6X), NuttX, beside the running PX4 tasks"),
         row(r"\quad Time per tick (ms)", [f"{px['per_tick_ms'][k]:.2f}" for k in ("rule", "ai", "gated")]),
         row(r"\quad Added CPU load (\% of the core)", [f"{px['final']['cpu_added_pp'][k]:.1f}" for k in ("rule", "ai", "gated")]),
         r"\bottomrule", r"\end{tabular}" + AE,
         r"\par\smallskip\footnotesize\raggedright Jetson: time spent in the detector nodes per 15-min tick over the full test period; RAM, board input "
         r"power and CPU load are increases over the state in which the nodes are started but receive no data, means of nine test-period "
         r"cases $\times$ three runs replayed 9000 times faster than real time. They are system-level values under accelerated replay, not flight values. "
         r"Same CPU, C99 core: the C core compiled on the Jetson and run without pauses. Emulated Cortex-M7: build with the double-precision "
         r"floating-point unit; flash and static RAM from the linker map, instructions counted in the QEMU emulator and averaged over the test period "
         r"(the daily background update adds $5.3\times10^{4}$ once a day). FreeRTOS: kernel, protocol stack and hardware abstraction layer "
         r"included; its instructions per tick include the operating system, the queues and the task switches. Physical Cortex-M7 (final firmware): "
         r"cycle-counter time per tick on the board with the PX4 tasks running, over the full test period with the 2-s samples read from the board's "
         r"SD card, binning included; CPU load added in the nine cases $\times$ three runs at 9000$\times$ against the idle module; the added board "
         r"power was within the scatter of the idle baseline and is not resolved. "
         r"Details and reduced-precision variants: Supplementary Tables~S9--S13 and S16.", r"\end{table*}"]
    (T / "R5_cost.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    bg()
    cols = perf()
    transfer()
    cost()
    for c in cols:
        print(c[0].replace(r"\shortstack{", "").replace(r"\\", " ").replace("}", ""), c[1], c[2]["f1"], c[3], c[4], c[5], c[6], c[7])
    print("tables written: R1_bg, R2_perf, R3_transfer, R5_cost")
