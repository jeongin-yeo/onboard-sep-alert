"""Render summary tables (performance, cost, other orbits, other configurations, selection grid) as standalone LaTeX images from the generated paper tables and stored results.

표 그림: deck_tables_base 의 standalone LaTeX 표(같은 글꼴·booktabs, 해당 방식 행 굵게).
값은 원고의 생성된 표(outputs/paper/tables_figs/tables/*.tex)와 results/ 의 결과 파일에서 그대로 읽는다.
  PERF_{RULE,TCN,GATED}  성능: R2_perf.tex — F1·POD·FAR·TP/FP/FN, 작은 사건 POD, 그 밖 POD, 지연 중앙값, TCN 호출
  COST_{RULE,TCN,GATED}  자원: R5_cost.tex — 주 비교 Jetson Orin Nano ROS 2 노드(Python) 대 Pixhawk 6X PX4 모듈(C99 코어)
  ORBITS                 다른 궤도·검출기: R3_transfer.tex
  OTHERS                 나머지 구성(Jetson C, PX4 SITL, QEMU 실시간 OS 작업 구성, QEMU M7)의 같은 실험: hw_results 가 가리키는 결과 파일
  GRID                   운용점 선택 격자: T2.tex 의 둘째 표 + 고른 값(config_table.values())
Usage (from sem2/, pymupdf 필요): python code/lib/deck_tables.py
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import hw_results as HW  # noqa: E402  하드웨어 결과 폴더는 한 곳(code/lib/hw_results.py)
import json
import re
import sys
from pathlib import Path

HERE = (_EW / "sem2/outputs/deck/talk_class_1120")
ACTA = (_EW / "sem2")
T6 = ((_EW / "sem2/outputs/paper/tables_figs/tables"))
sys.path.insert(0, str(((_EW / "sem2/outputs/deck/talk_figs"))))
import deck_tables_base as r3  # noqa: E402

r3.OUT = HERE / "tables"


def tex_rows(name):
    """표 본체의 '이름 & 값 & …' 행 → {이름: [값…]}"""
    out = {}
    for l in (T6 / name).read_text(encoding="utf-8").splitlines():
        if " & " in l and l.rstrip().endswith(r"\\") and not l.startswith(r"\multicolumn"):
            c = [x.strip() for x in l.rstrip().rstrip("\\").strip().split(" & ")]
            out.setdefault(c[0], []).append(c[1:])
    return out


def sections(name):
    """R5_cost: \\multicolumn 소제목마다 {행 이름: 값}"""
    sec, out = None, {}
    for l in (T6 / name).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\multicolumn\{\d+\}\{@\{\}l\}\{\\textit\{(.+?)\}\}", l)
        if m:
            sec = m.group(1)
            out[sec] = {}
        elif sec and " & " in l:
            c = [x.strip() for x in l.rstrip().rstrip("\\").strip().split(" & ")]
            out[sec][c[0].replace(r"\quad ", "")] = c[1:]
    return out


B = lambda c: r"\textbf{" + c + "}" if c else c


# ---------------------------------------------------------------- 성능
def _key(r, pat):
    ks = [k for k in r if re.fullmatch(pat, k)]
    assert len(ks) == 1, (pat, ks)
    return ks[0]


def counts():
    """R2_perf 의 행 이름에서 시험 사건 수: (전체, 작은 사건, 나머지). 사건 수는 표 생성기가 라벨 표에서 센 값이다."""
    r = tex_rows("R2_perf.tex")
    s, o = (int(re.search(r"\d+", _key(r, p)).group()) for p in (r"POD, \d+ small events", r"POD, \d+ other events"))
    return s + o, s, o


def perf_values():
    r = tex_rows("R2_perf.tex")
    col = {"cons": 0, "rule": 1, "tcn": 2, "gated": 3}
    g = lambda k, name, i=0: r[name][i][col[k]]
    ks, ko = _key(r, r"POD, \d+ small events"), _key(r, r"POD, \d+ other events")
    return {k: dict(f1=g(k, "Test F1"), pod=g(k, "Test POD"), far=g(k, "Test FAR"), tpfpfn=g(k, "TP / FP / FN"),
                    small=g(k, ks), other=g(k, ko), delay=g(k, "Median delay (h)"),
                    calls=g(k, r"TCN calls (\% of ticks)")) for k in col}


def perf(upto):
    v = perf_values()
    keys = {"rule": ["cons", "rule"], "tcn": ["rule", "tcn"], "gated": ["rule", "tcn", "gated"]}[upto]
    nm = {"cons": "Rule, 5 consecutive", "rule": "Rule, window" if upto == "rule" else "Rule", "tcn": "TCN", "gated": "Rule-Gated TCN"}
    rows = []
    for k in keys:
        d = v[k]
        cells = [nm[k], d["f1"], d["pod"], d["far"], d["tpfpfn"], d["small"], d["other"], d["delay"], d["calls"]]
        if k == upto:
            cells = [B(c) for c in cells]
        rows.append(" & ".join(cells))
    na, ns, no = counts()
    head = (rf" & \multicolumn{{4}}{{c}}{{All {na} events}} & Small events ({ns}) & Other events ({no}) & Delay & Load \\ "
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}\cmidrule(lr){8-8}\cmidrule(l){9-9}"
            r"Mode & F1 & POD & FAR & TP / FP / FN & POD & POD & median (h) & TCN calls (\%)")
    return r3.tab("lcccccccc", head, rows, sep=7)


# ---------------------------------------------------------------- 자원: Jetson ROS 2 Python 대 Pixhawk 6X
def cost_values():
    s = sections("R5_cost.tex")
    J = s["Jetson Orin Nano, ROS~2 nodes (Python core)"]
    M = s["Emulated Cortex-M7 (STM32H753 target, QEMU), C99 core"]
    P = s["Physical Cortex-M7 (STM32H753, Pixhawk 6X), NuttX, beside the running PX4 tasks"]
    out = {}
    for i, k in enumerate(("rule", "tcn", "gated")):
        out[k] = dict(j_rt=J["Time per tick (ms)"][i], j_ram=J["Added RAM (MB)"][i], j_pw=J["Added board power (W)"][i],
                      j_cpu=J[r"Added CPU load (\% of one core)"][i], p_rt=P["Time per tick (ms)"][i], p_fl=M["Flash (kB)"][i],
                      p_ram=M["Static RAM (kB)"][i])
    return out


PX4_C = HW.PX4_C   # code/mcu/px4_sep_core_bench/c_resources.py 출력(c 단계)
PX4_RT = HW.PX4_FULL   # code/mcu/px4_sep_core_bench/analyze_board.py 출력(e6: 전체 기간 2초 표본 입력)


def px4_runtime():
    """Pixhawk tick 당 시간 [ms] = e6(보드가 SD 의 2초 표본을 읽어 평가 기간 전체) tick 평균. Jetson 열(전체 기간 E2E)과 같은 입력 조건"""
    a = json.loads(PX4_RT.read_text(encoding="utf-8"))
    return {k: a[f"e6_mode{m}"]["timing"]["all"]["mean_us"] / 1000 for k, m in (("rule", 3), ("tcn", 4), ("gated", 2))}



def px4_power_cpu():
    """Pixhawk 보드 c 단계: CPU 증가 %p(cpuload, 앞뒤 대기 대비), 전력 증가 W(battery_status 중앙값). 전력이 기준선 흔들림보다
    작으면(power_resolved 거짓) 값 뒤에 † — 각주 '분해 안 됨'."""
    if not PX4_C.exists():                                   # 결과 파일이 없으면 빈칸으로 채우지 않고 멈춘다
        raise FileNotFoundError(f"{PX4_C} 없음: code/mcu/px4_sep_core_bench/c_resources.py 로 만든다")
    d = json.loads(PX4_C.read_text(encoding="utf-8"))
    mark = "" if d["power_resolved"] else r"$^\dagger$"
    return {k: (f"{r['power_added_w']:.2f}{mark}", f"{r['cpu_added_pp']:.1f}") for k, r in d["modes"].items()}


def cost(upto):
    v = cost_values()
    pc = px4_power_cpu()
    rt = px4_runtime()
    keys = ["rule", "tcn", "gated"][: ["rule", "tcn", "gated"].index(upto) + 1]
    nm = {"rule": "Rule", "tcn": "TCN", "gated": "Rule-Gated TCN"}
    rows = []
    for k in keys:
        d = v[k]
        cells = [nm[k], d["j_rt"], d["j_ram"], d["j_pw"], d["j_cpu"], f"{rt[k]:.2f}", d["p_fl"], d["p_ram"], pc[k][0], pc[k][1]]
        if k == upto and upto != "rule":
            cells = [B(c) if c != "--" else c for c in cells]
        rows.append(" & ".join(cells))
    sk = lambda t: r"\shortstack{" + t + "}"
    head = (r" & \multicolumn{4}{c}{Jetson Orin Nano, ROS~2 nodes (Python)} & \multicolumn{5}{c}{Pixhawk 6X, PX4 module (C99 core)} \\ "
            r"\cmidrule(lr){2-5}\cmidrule(l){6-10}"
            "Mode & " + " & ".join(sk(t) for t in (r"Runtime\\(ms/tick)", r"RAM\\(MB)", r"Power\\(W)", r"CPU\\(\%)",
                                                   r"Runtime\\(ms/tick)", r"Flash\\(kB)", r"Static\\RAM (kB)", r"Power\\(W)", r"CPU\\(\%)")))
    return r3.tab("l" + "c" * 9, head, rows, sep=6)


# ---------------------------------------------------------------- 다른 궤도·검출기
TCN_ASIS = ACTA.parent / "other_detectors" / "results" / "uni_1031" / "recipe_core_1118.json"   # 원고 한계 (ii) 의 출처(asis_tcn_f1)


def tcn_asis():
    """Metop 으로 학습한 TCN 과 운용점을 그대로 다른 검출기에(NOAA 목록 ±24 h 채점). 키 = 기록 이름의 첫 낱말"""
    d = json.loads(TCN_ASIS.read_text(encoding="utf-8"))
    return {r["set"].split()[0].lower(): r["asis_tcn_f1"] for r in d}


def orbits():
    r = tex_rows("R3_transfer.tex")
    t = tcn_asis()
    rows = []
    for name, vals in r.items():
        if name == "Record":
            continue
        v = vals[0]                     # Orbit, Events, Recipe, Metop setting, TCN as is, Recipe F1, POD, FAR, Own best
        key = name.split()[0].lower().replace("lro", "crater")
        if key == "crater" or name.startswith("LRO"):
            key = "crater"
        f = t[key]
        rows.append(" & ".join([name, v[0], v[2].replace("$^a$", ""), v[5], v[3], f"{f:.2f}".lstrip("0") if f > 0 else ".00"]))
    head = r"Record & Orbit & Recipe & \shortstack{Rule\\recipe} & \shortstack{Rule, Metop\\setting} & \shortstack{TCN, Metop\\as is}"
    return r3.tab("llcccc", head, rows, star=False)


# ---------------------------------------------------------------- 나머지 구성의 같은 실험
def others():
    # Jetson (C) 비용 = 최종 코어의 층별 측정 L4(HW.JETSON_LAYERS). 판정 일치는 Jetson 에서 따로 돌리지 않음(같은 C 소스를
    # 아래 PX4 SITL·QEMU 두 구성과 원고의 Pixhawk 6X 에서 확인) → '--'
    ly = json.loads(HW.JETSON_LAYERS.read_text(encoding="utf-8"))
    jc = " / ".join(f"{ly[k]['L4_us_per_tick']:.0f}" for k in ("rule_w", "tcn_w", "gated"))
    # 아래 세 구성의 칸(다른 상태 tick 수, 경보 수, 명령어)은 모두 결과 파일에서 읽는다(손으로 적은 값 없음)
    L = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    cmp_ = lambda v: v.get("compare", v)
    W3 = ("always_on_rule_window", "always_on_classifier_window", "gated")           # 창 지속 Rule, 상시 TCN, Rule-gated(모드 3, 4, 2)
    sci = lambda v: (lambda e: rf"${v / 10 ** e:.2f}{{\times}}10^{{{e}}}$")(len(str(int(v))) - 1)
    st = L(HW.PX4_SITL)
    six = [cmp_(st[f"{e}_mode{m}"]) for e in ("e6", "e1") for m in (3, 4, 2)]
    sitl_cases = st["c"] + st["a"]
    e4, e5 = cmp_(st["e4"]), cmp_(st["e5"])
    assert all(c["alerts_identical"] for c in six + [e4, e5])
    sitl = (f"{sum(c['state_ticks_different'] for c in six[:3])} ({'/'.join(str(c['alerts_c']) for c in six[:3])})",
            str(sum(c["state_ticks_different"] for c in six[3:])),
            f"{sum(r['state_ticks_different'] for r in sitl_cases)} ({len(sitl_cases)} runs)",
            f"{e4['state_ticks_different']} ({e4['alerts_c']})", f"{e5['state_ticks_different']} ({e5['alerts_c']})")

    def qemu(check, sx, cases_diff, instr):
        runs = L(check)["runs"]
        S_, X = sx["S"], sx["X"]
        assert all(r["alerts_identical"] for r in runs.values()) and all(s["compare"]["alerts_identical"] for s in S_)
        assert len({s["compare"]["alerts_c"] for s in S_}) == 1
        return (str(sum(runs[f"samples_{m}"]["state_ticks_different"] for m in W3)), str(sum(runs[f"ticks_{m}"]["state_ticks_different"] for m in W3)),
                str(cases_diff), f"{sum(s['compare']['state_ticks_different'] for s in S_)} ({S_[0]['compare']['alerts_c']})",
                f"{X['state_ticks_different']} ({X['alerts']})", " / ".join(sci(v) for v in instr) + " instr./tick")
    rsx = L(HW.RTOS_SX_PROF)
    rtos = qemu(HW.RTOS_CHECK, rsx, sum(r["state_ticks_different"] for r in rsx["prof_C"]["runs"]),
                [rsx["prof_E"][m]["insn_per_tick_mean"] for m in ("3", "4", "2")])
    import paper_tables as PT                                                      # tables/T7.tex 의 맨 C99 코어 명령어/tick(같은 값)
    PT.T = T6
    t7 = PT.tex_rows("T7.tex")
    bare = qemu(HW.QEMU_BARE_CHECK, L(HW.QEMU_BARE_SX), sum(v["state_ticks_different"] for v in L(HW.QEMU_BARE_CASES)["summary"].values()),
                [float(t7[k][0][7].replace(",", "")) for k in ("Rule, window", "TCN, window", "Rule-gated TCN")])
    rows = [
        r"\multicolumn{7}{@{}l}{\textit{Co-processor}} \\ \quad Jetson (C), C99 core & -- & -- & -- & -- & -- & " + jc + r"\,\textmu s per tick",
        r"\multicolumn{7}{@{}l}{\textit{Flight-software application}} \\ \quad PX4 SITL, same module & " + " & ".join(sitl) + " & simulated clock: no cost",
        r"\multicolumn{7}{@{}l}{\textit{Emulated spacecraft computer (QEMU Cortex-M7)}} \\ \quad FreeRTOS + CSP & " + " & ".join(rtos),
        r"\quad Bare C99 core & " + " & ".join(bare),
    ]
    sk = lambda t: r"\shortstack{" + t + "}"
    head = ("Configuration & " + " & ".join(sk(t) for t in (r"Full period\\2-s samples", r"Full period\\15-min ticks", r"9 cases\\$\times$ 3",
                                                             r"Stop and\\restore", r"CRaTER\\table", r"Cost\\Rule / TCN / Gated")))
    return r3.tab("lcccccl", head, rows, star=False)


# ---------------------------------------------------------------- 운용점 선택 격자: tables/T2.tex 의 둘째 표 그대로 + 고른 값
def selected():
    """tables/T2.tex 첫째 표의 최종 설정(config_table.values() 에서 — 배포 묶음·운용점 파일)."""
    import config_table as CT
    v = CT.values()
    t = lambda k: CT.dur(v["bin_min"] * k)
    g = CT.g
    return {
        f"Background ({v['n_est']} estimators)": rf"log median/MAD, previous day; $k={g(v['rule_k'])}$; {v['rule_n']} / {v['rule_rn']} ticks",
        "Always-on rule, fraction of window": rf"$k={g(v['rw_k'])}$; $\ge${CT.pct(v['rw_ef'])} of {t(v['rw_ew'])}; release $\le${CT.pct(v['rw_rf'])} of {t(v['rw_rw'])}",
        "Always-on TCN, fraction of window": rf"$\ge${g(v['tw_ts'])} on $\ge${CT.pct(v['tw_ef'])} of {t(v['tw_ew'])}; "
                                             rf"release $\le${CT.pct(v['tw_rf'])} of {t(v['tw_rw'])} above {g(v['tw_te'])}",
        "Always-on TCN, consecutive": rf"$\ge${g(v['tc_ts'])} for {v['tc_m']}; release $\le${g(v['tc_te'])} for {v['tc_me']}",
        "Rule-gated TCN": rf"gate $k={g(v['gate_k'])}$ for {v['gate_n']}; $\ge${g(v['g_ts'])} for {v['g_m']}; release $\le${g(v['g_te'])} for {v['g_me']}",
    }, v


def grid():
    s = (T6 / "T2.tex").read_text(encoding="utf-8")
    blk = s[s.index("Element & Candidates searched"):].splitlines()
    sel, v = selected()
    rows = []
    for l in blk[2:]:
        if l.startswith(r"\bottomrule"):
            break
        a, b, c = [x.strip() for x in l.rstrip().rstrip("\\").strip().split(" & ")]
        rows.append(f"{a} & {b} & {c} & {sel[a]}")
    rows.append(rf"TCN input length & pre-set \{{{', '.join(map(str, v['lengths']))}\}} ticks & {len(v['lengths'])} & {v['win']} ticks")
    P = lambda w: r">{\raggedright\arraybackslash}p{" + w + r"\linewidth}"
    lines = r3.tab(P("0.15") + P("0.50") + P("0.09") + P("0.20"), "Element & Candidates searched & Settings & Selected", rows, star=False)
    note = s[s.index(r"$^b$Levels from"):].split("\n")[0]
    lines += [r"\par\smallskip\footnotesize Every element was selected on the development OOF of five spacecraft with the same rule: highest F1, "
              r"then fewer false alarms per observed day, then the shorter window or smaller count. " + note]
    return lines


def main():
    for k in ("rule", "tcn", "gated"):
        r3.render("PERF_" + k.upper(), perf(k), 760)
        r3.render("COST_" + k.upper(), cost(k), 640)
    r3.render("ORBITS", orbits(), 440)
    r3.render("OTHERS", others(), 820)
    r3.render("GRID", grid(), 820)


if __name__ == "__main__":
    main()
