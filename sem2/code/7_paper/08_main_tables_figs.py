"""Builds the detection table, the files T3.tex and S_methods.tex from stored results; the resource and interference tables and the hardware-number macros only where the hardware result files are present.

표·그림. 새 계산 없음: 결과 파일과 tables/ 폴더의 표(R2_perf·R5_cost·T7·T7b)·px4_numbers.json·onboard_numbers_rev4.json,
Jetson tick 입력·저장 복구·CRaTER 실행의 결과 파일에서 값을 읽어 배치한다. 출력 폴더는 outputs/paper/tables_figs/.
  tables/{en,ko}/R1_perfcost.tex      탐지 성능 표 = 세 운용점(Rule·상시 TCN·Rule-gated TCN)의 시험 성능 — results/gaprule/rows_v4.csv (perfcost)
  tables/{en,ko}/R2_resources.tex     두 컴퓨터의 자원(tab:res), R3_interference.tex 경보 → 무장 지연과 비행 제어 간섭(tab:int) (restable; not run by the main block)
  tables/en/S_methods.tex             양마다 잰 도구·함수(Supplement 의 측정 방법 표)
  tables/T3.tex                       세 배포 운용점의 시험 성능, 셈 포함 (supp_t3)
  tables/hw_numbers.tex               본문이 쓰는 하드웨어 숫자 매크로 (hw_macros; not run by the main block)
Usage (from sem2/): python code/7_paper/08_main_tables_figs.py
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import hw_results as HW  # noqa: E402  하드웨어 결과 폴더는 code/lib/hw_results.py 한 곳에 적는다
import json
import re
import sys
from pathlib import Path

HERE = (_EW / "sem2/outputs/paper/tables_figs")
REV6 = (_EW / "sem2/outputs/paper/tables_figs")
ACTA = (_EW / "sem2")
REPO = ACTA.parent
sys.path.insert(0, str(REV6))
import paper_tables as M  # noqa: E402  (code/lib/paper_tables.py 의 읽기 함수만 씀)
import paper_style as S  # noqa: E402

AB, AE = M.AB, M.AE


def rows_of(tex):
    """표 본문 행 → [(첫 칸, [나머지])]."""
    out = []
    for line in tex.splitlines():
        line = line.strip()
        if "&" in line and line.endswith("\\\\") and not line.startswith("\\multicolumn"):
            cells = [c.strip() for c in line[:-2].split("&")]
            out.append((cells[0], cells[1:]))
    return out


# ------------------------------------------------------------------ 탐지 성능 표 = 세 운용점의 시험 성능
# 표 작성 규칙: 표 하나에 질문 하나, 열 6–7·행 8–10 이하, 셀에 값 하나(TP/FP/FN 을 칸마다), 소수는 0.903, 각주 3줄 이하
# → 운용점을 열로(4열, 한 단 폭). 재경보 보조 지표는 작은 사건 POD 처럼 한 행(results/gaprule/rows_v4.csv 채점 r).
PC_TXT = {
    "en": dict(
        cap=rf"Detection on the test spacecraft Metop-C (2019--2026, {M.N_ALL} hand-labeled events, {M.N_SMALL} of them small). "
            r"No operating point was trained on Metop-C data.",
        head=["Rule", "TCN", r"\shortstack{Rule-gated\\TCN}"],
        rows=["Matched events (TP)", "False alarms (FP)", "Missed events (FN)", "F1", "POD", "FAR",
              f"POD, {M.N_SMALL} small events", r"F1, re-alerts not counted$^{a}$", r"TCN calls (\% of ticks)"],   # 손라벨 기준 지연은 이 표에 넣지 않는다
        note=r"Alerts matched one to one to labeled onsets within $\pm$24\,h; TCN columns: means of three training seeds; small: intensity below 1.2. "
             r"$^{a}$Second alerts inside an already detected event not counted as false alarms."),
    "ko": dict(
        cap=rf"시험 위성 Metop-C 에서의 탐지(2019--2026, 손라벨 사건 {M.N_ALL}개, 그중 작은 사건 {M.N_SMALL}개). 어떤 운용점도 Metop-C 자료로 학습하지 않았다.",
        head=["Rule", "TCN", r"\shortstack{Rule-gated\\TCN}"],
        rows=["잡은 사건 (TP)", "오경보 (FP)", "놓친 사건 (FN)", "F1", "POD", "FAR",
              f"POD, 작은 사건 {M.N_SMALL}개", r"F1, 재경보 뺌$^{a}$", r"TCN 호출 (tick 의 \%)"],
        note=r"경보와 라벨 시작을 $\pm$24\,h 안에서 일대일로 짝지음. TCN 열은 학습 시드 3개 평균. 작은 사건: 세기 1.2 미만. "
             r"$^{a}$이미 잡은 사건 안의 두 번째 경보를 오경보로 세지 않음."),
}


def z(s):
    """'.903' -> '0.903'(소수점 앞에 0 을 적는다)."""
    s = str(s)
    return "0" + s if s.startswith(".") else s


def perf_v4():
    """세 운용점의 시험 성능 — 세 운용점 모두 배포 표(data/bundles/final, 운용점 = results/operating_points.json)를 탑재 파이썬 코어로
    Metop-C 전체에 돌린 결과(code/4_test/06_gaprule_test.py → results/gaprule/{rows_v4, event_hits_v4}.csv)에서만 읽는다.
    채점 h = 엄격, r = 사건 안 재경보 뺌. TCN 은 시드 세 개 평균."""
    import pandas as pd
    v4 = pd.read_csv(ACTA / "results" / "gaprule" / "rows_v4.csv")
    v4 = v4[v4.variant == "gaprule"]
    hits = pd.read_csv(ACTA / "results" / "gaprule" / "event_hits_v4.csv")
    hits = hits[hits.variant == "gaprule"]
    small_ids = set(M._TEST[M._TEST.small.astype(bool)].event_id.astype(int))
    ops = {"rule": ("Rule, window", "rule"), "tcn": ("TCN, window", "tcn"), "gated": ("rule-gated TCN", "gated")}
    cnt = lambda s: f"{s.mean():.0f}" if len(s) == 1 else M.r1(s.mean())   # Rule(결정적) 은 정수, TCN 두 열은 시드 평균이라 소수 한 자리
    out = {}
    for k, (op, hk) in ops.items():
        h, r = v4[(v4.op == op) & (v4.scoring == "h")], v4[(v4.op == op) & (v4.scoring == "r")]
        assert len(h) == len(r) == (1 if k == "rule" else 3), (op, len(h), len(r))
        e = hits[(hits.op == hk) & hits.ref_id.isin(small_ids)]
        assert e.ref_id.nunique() == M.N_SMALL, (op, e.ref_id.nunique())
        out[k] = dict(tp=cnt(h.n_tp), fp=cnt(h.n_fp), fn=cnt(h.n_fn), f1=z(M.r3(h.f1.mean())), pod=z(M.r3(h.pod.mean())), far=z(M.r3(h.far.mean())),
                      small=z(M.r3(e.hit.mean())), f1_re=z(M.r3(r.f1.mean())), realert=r.realert.mean(), delay=M.r1(h.d1.mean()),
                      calls="0" if k == "rule" else M.r1(h.infer.mean() * 100))
    return out


def supp_t3():
    """tables/T3.tex(세 배포 운용점의 시험 성능, 셈) — 탐지 성능 표와 같은 원천(배포 표 → 탑재 코어, rows_v4)에서.
    연속 대 창 비율 비교는 여기 넣지 않는다(본문의 공통 격자 개발 F1)."""
    import pandas as pd
    v4 = pd.read_csv(ACTA / "results" / "gaprule" / "rows_v4.csv")
    v4 = v4[(v4.variant == "gaprule") & (v4.scoring == "h")]
    names = [("Rule, window", "Rule"), ("TCN, window", "TCN"), ("rule-gated TCN", "Rule-gated TCN")]
    fmt3 = lambda v: z(M.r3(v))
    A = [rf"{lab} & {fmt3(h.f1.mean())} & {fmt3(h.pod.mean())} & {fmt3(h.far.mean())} \\" for op, lab in names for h in [v4[v4.op == op]]]
    B = []
    for op, lab in names:
        h = v4[v4.op == op]
        gated = op == "rule-gated TCN"
        B.append(rf"{lab} & {M.r1(h.n_tp.mean())} & {M.r1(h.n_fp.mean())} & {M.r1(h.n_fn.mean())} & {M.r1(h.fpd.mean() * 365.25)} & "
                 rf"{M.r1(h.infer.mean() * 100)} & {M.r1(h.call.mean() * 100) if gated else '--'} \\")
    L = [r"\begin{table}[!tbp]", r"\centering", r"\caption{The three deployed operating points on the test period, from the onboard Python core run over all Metop-C ticks.}",
         r"\label{tab:s_test}", r"\footnotesize", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}", r"\toprule",
         r"(a) Operating point & F1 & POD & FAR \\", r"\midrule", *A, r"\bottomrule", r"\end{tabular*}", r"\par\medskip",
         r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}", r"\toprule",
         r"(b) & TP & FP & FN & FP yr$^{-1}$ & TCN calls (\%) & Gate open (\%) \\", r"\midrule", *B, r"\bottomrule", r"\end{tabular*}",
         r"\par\smallskip\footnotesize Metop-C, 2019-01-01 to 2026-09-30, " + str(M.N_ALL) + r" hand-labeled events, $\pm$24\,h one-to-one onset matching. "
         r"TCN columns: means of three training seeds evaluated on the same events (the rule is deterministic). FP\,yr$^{-1}$ per observed year; "
         r"TCN calls and gate-open time as a percentage of all 15-min ticks. Operating points: Table~\ref{tab:config}.", r"\end{table}"]
    (HERE / "tables" / "T3.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def perfcost():
    P = perf_v4()
    keys = ["rule", "tcn", "gated"]
    fields = ["tp", "fp", "fn", "f1", "pod", "far", "small", "f1_re", "calls"]
    for lang, D in PC_TXT.items():
        L = [r"\begin{table}[!tbp]", r"\centering", r"\caption{" + D["cap"] + "}", r"\label{tab:main}", r"\footnotesize",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}", r"\toprule",
             " & " + " & ".join(D["head"]) + r" \\", r"\midrule"]
        for i, (lab, f) in enumerate(zip(D["rows"], fields)):
            if f in ("f1", "small", "calls"):
                L.append(r"\addlinespace")
            L.append(lab + " & " + " & ".join(P[k][f] for k in keys) + r" \\")
        L += [r"\bottomrule", r"\end{tabular*}", r"\par\smallskip\footnotesize\raggedright " + D["note"], r"\end{table}"]
        (HERE / "tables" / lang / "R1_perfcost.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    return P


# ------------------------------------------------------------------ 자원 표·간섭 표 = 두 컴퓨터의 자원(표 하나에 질문 하나, 도구 열 없음, 열 7·행 10 이하)
# 자원 표 = 정적 자원과 tick 시간(tab:res), 간섭 표 = 경보 → 무장 지연과 비행 제어 간섭(tab:int). 도구·함수는 Supplement 표 S_methods.
# 코어 v3 로 잰 묶음(hw_results.CORE)은 열 머리에 † — 재측정 결과로 hw_results 의 경로·판을 바꾸면 사라진다.
RES_TXT = {
    "en": dict(
        cap=r"Resources of the detector on the two computers (rule, TCN and rule-gated TCN).",   # 굵은 글씨 설명은 표 아래 주석(note)에
        jet=r"Jetson Orin Nano, ROS~2 (Python)", px=r"Pixhawk 6X, PX4 (C99)", ops=["Rule", "TCN", "Gated"],
        rows=dict(t_mean=r"Time per tick, mean (ms)", t_p99=r"Time per tick, p99 (ms)", tcn=r"Network call, median (ms)",
                  store=r"Storage (kB)", sram=r"Static RAM (kB)", rss=r"Resident memory (MB)", radd=r"Memory growth in run (MB)",
                  stack=r"Stack peak (kB)", cpu=r"Added CPU load (\% of a core)", padd=r"Added board power (W)"),
        note=r"Bold: the lower value of the two computers where they differ by more than 10\,\%. "
             r"Time: full test period from 2-s samples; CPU and power: nine replayed cases at 9000 times real time; "
             r"idle Jetson {jidle}\,W; Pixhawk power within its idle scatter (s.d.\ {psd}\,W).{old}",
        old=r" $^{\dagger}$Measured with the previous core version (v3); all other values: final core (v4).",
        cap3=r"Alert to arm command, and interference of the detector with flight control on the flight computer.",
        h3=[r"Detector on the\\AI co-processor", r"Detector in the\\flight computer"],
        g3a=r"Alert to armed state (rule-gated TCN)", g3b=r"Flight computer, load test", wo="Without", wi="With",
        rows3=dict(med=r"Median (ms)", mn=r"Minimum (ms)", mx=r"Maximum (ms)", n=r"Alerts",
                   icpu=r"CPU load (\%)", ilat=r"Rate delay, p99 (ms)", imiss=r"Missed rate samples (\%)", ipow=r"AI co-processor power (W)"),
        note3=r"Alert to armed state: the three operating points share the alert state machine and the command path, so it was measured with the rule-gated TCN. "
              r"Load test: 10-min phases without the detector and with a TCN call every 20\,ms; rate: published angular rate "
              r"(delay from sensor sample).{old}",
        old3=r" $^{\dagger}$Measured with the previous core version (v3)."),
    "ko": dict(
        cap=r"두 컴퓨터에서 탐지기의 자원(Rule, TCN, Rule-gated TCN).",
        jet=r"Jetson Orin Nano, ROS~2 (Python)", px=r"Pixhawk 6X, PX4 (C99)", ops=["Rule", "TCN", "Gated"],
        rows=dict(t_mean=r"tick 당 시간, 평균 (ms)", t_p99=r"tick 당 시간, p99 (ms)", tcn=r"신경망 1회, 중앙값 (ms)",
                  store=r"저장 크기 (kB)", sram=r"정적 RAM (kB)", rss=r"상주 메모리 (MB)", radd=r"실행 중 메모리 증가 (MB)",
                  stack=r"스택 최대 (kB)", cpu=r"더한 CPU 부하 (코어의 \%)", padd=r"더한 보드 전력 (W)"),
        note=r"굵은 글씨: 두 컴퓨터의 값이 10\,\% 넘게 다를 때 낮은 쪽. 시간: 시험 기간 전체, 2초 표본 입력. CPU·전력: 시험 사례 9개를 실시간의 9000배로 재생. 대기 Jetson {jidle}\,W, "
             r"Pixhawk 전력은 대기 흩어짐 안(표준편차 {psd}\,W).{old}",
        old=r" $^{\dagger}$이전 코어 판(v3)으로 잰 값, 나머지는 최종 코어(v4).",
        cap3=r"경보에서 무장 명령까지의 시간과, 비행 컴퓨터에서 탐지기가 비행 제어에 주는 간섭.",
        h3=[r"탐지기가\\AI 보조 프로세서에", r"탐지기가\\비행 컴퓨터 안에"],
        g3a=r"경보에서 무장 상태까지 (Rule-gated TCN)", g3b=r"비행 컴퓨터, 부하 시험", wo="없음", wi="부하",
        rows3=dict(med=r"중앙값 (ms)", mn=r"최소 (ms)", mx=r"최대 (ms)", n=r"경보 수",
                   icpu=r"CPU 부하 (\%)", ilat=r"각속도 지연, p99 (ms)", imiss=r"빠진 각속도 표본 (\%)", ipow=r"AI 보조 프로세서 전력 (W)"),
        note3=r"경보에서 무장 상태까지: 세 운용점이 경보 상태 기계와 명령 경로를 함께 쓰므로 Rule-gated TCN 으로 쟀다. 부하 시험: 탐지기 없는 구간과 20\,ms 마다 TCN 을 부르는 구간, 각 10분. 각속도 지연: 센서 표본에서 발행까지.{old}",
        old3=r" $^{\dagger}$이전 코어 판(v3)으로 잰 값."),
}
OLD = r"$^{\dagger}$"
# Supplement 의 측정 방법 표(S_methods): 양마다 잰 도구·함수(영어)
RES_METHODS = [
    (r"$t_\mathrm{tick}$, $t_\mathrm{TCN}$", r"\texttt{time.perf\_counter()} around the work of each node (binning, judgment, network), summed per tick by the 15-min tick time",
     r"DWT cycle counter (480\,MHz) around sample input, tick and network call, with PX4 running; full test period from the SD card"),
    (r"Storage", r"size of the core, table and model files (interpreter, ROS~2 and PyTorch not counted)",
     r"\texttt{arm-none-eabi-size}: text + data of the core built for the STM32H753 with \texttt{-O2}"),
    (r"Static RAM", r"not defined for Python", r"\texttt{arm-none-eabi-size}: data + bss of the same build"),
    (r"RSS, $\Delta$RAM", r"VmRSS of each node process from \texttt{/proc/<pid>/status}, 1\,Hz (\texttt{proc\_sampler.py}); before input and increase in a run",
     r"no allocation after start; NuttX heap use (\texttt{cpuload.ram\_usage}) in the runs compared with the idle phases"),
    (r"Stack peak", r"not defined for Python", r"high-water mark of the detector task from the NuttX stack fill pattern, read with PX4 \texttt{top}"),
    (r"$\Delta$CPU", r"\texttt{utime + stime} of the node processes from \texttt{/proc/<pid>/stat}, minus idle nodes",
     r"PX4 \texttt{cpuload} (share of time outside the idle task), minus the adjacent idle phases"),
    (r"$P_\mathrm{board}$, $\Delta P$", r"\texttt{tegrastats} VDD\_IN (board input), 1\,Hz, mean; minus idle nodes",
     r"battery voltage $\times$ current from the PM02D digital power module (\texttt{battery\_status}, 5\,Hz), median; minus idle phases"),
    (r"$t_\mathrm{alert\to arm}$", r"decision time in the AP node (\texttt{time.time()}) to the arming state in \texttt{vehicle\_status}, PX4 time from uXRCE-DDS time sync",
     r"timestamps of the decision and of \texttt{vehicle\_status} in the flight log"),
    (r"FC CPU, rate delay, missed samples", r"flight log of the flight computer",
     r"\texttt{cpuload}; \texttt{vehicle\_angular\_velocity} timestamp $-$ timestamp\_sample; logged intervals over 1.5 times the nominal"),
]


def res_values():
    """자원 표·간섭 표의 값(모두 결과 파일에서). 키 순서 = Rule, 상시 TCN, Rule-gated TCN."""
    R = ACTA / "results"
    ld = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    rt, co = ld(HW.JETSON_RUNTIME), ld(HW.JETSON_COST)["window_and_gated"]
    a2 = ld(HW.PX4_FULL)
    px = ld(REV6 / "tables" / "px4_numbers.json")["final"]
    cr = ld(HW.PX4_C)["modes"]
    cph = ld(HW.PX4_C_PHASES)["phases"]
    ja = ld(HW.JETSON_ARM)["arm_stages"]["decision_to_status_us"]
    ji = {p["phase"]: p for p in ld(HW.PX4_JI)["ji_phases"]}
    J, P, PM = ["rule_w", "tcn_w", "gated"], ["fsm", "ai", "gated"], [3, 4, 2]
    # Pixhawk 스택: c 단계 기록(session.log)에 찍힌 PX4 top(검출기 작업 sep_svc) USED 최대
    log = (HW.PX4_SESSION_C / "session.log").read_text(encoding="utf-8")      # c 단계를 잰 코어 판은 hw_results.CORE 의 board_c
    used = [(int(a), int(b)) for a, b in re.findall(r"sep_svc\s+\d+\s+[\d.]+\s+(\d+)/\s*(\d+)", log)]
    stack, alloc = max(u for u, _ in used), {b for _, b in used}
    assert alloc == {5960}, alloc
    # Jetson 저장 크기: 코어(onboard_detector) + 표 + 모델(배포 묶음 data/bundles/final)
    # 글 파일은 LF 줄 끝으로 센다(Jetson·git 에 있는 크기) — Windows 작업 사본의 CRLF 를 그대로 세면 1 kB 쯤 크게 나온다
    def lf_size(f):
        return len(f.read_bytes().replace(b"\r\n", b"\n"))
    core = sum(lf_size((_EW / "sem2/code/lib/onboard_detector") / f) for f in
               ("__init__.py", "actionpoint.py", "background.py", "classifier.py", "gap.py", "resample.py", "rule.py", "step.py", "table_load.py", "tables.py"))
    B7 = (_EW / "sem2/data/bundles/final")
    store_j = [(core + sum(lf_size(f) for f in (B7 / b).glob("*.yaml")) + sum(f.stat().st_size for f in (B7 / b).glob("deploy.pt"))) / 1000
               for b in ("always_on_rule", "always_on_classifier", "gated")]
    # Pixhawk 힙 사용(cpuload.ram_usage): 운용점 구간 평균과 앞뒤 대기 평균
    heap = {}
    for i, p in enumerate(cph):
        if p["phase"].startswith("svc-file-m"):
            heap[int(p["phase"][-1])] = (p["ram_usage_mean"], (cph[i - 1]["ram_usage_mean"] + cph[i + 1]["ram_usage_mean"]) / 2)
    T = REV6 / "tables"
    M.T = T
    t7 = M.tex_rows("T7.tex")
    fl = [t7[k][0][4] for k in ("Rule, window", "TCN, window", "Rule-gated TCN")]
    sr = [t7[k][0][5] for k in ("Rule, window", "TCN, window", "Rule-gated TCN")]
    tm = lambda m, k: a2[f"e6_mode{m}"]["timing"]["all"][k] / 1000
    v = dict(
        t_mean=([rt[k]["runtime_mean"] for k in J], [tm(m, "mean_us") for m in PM]),
        t_p99=([rt[k]["runtime_p99"] for k in J], [tm(m, "p99_us") for m in PM]),
        t_max=([rt[k]["runtime_max"] for k in J], [tm(m, "max_us") for m in PM]),
        tcn=([None, rt["tcn_w"]["tcn_infer_median"], rt["gated"]["tcn_infer_median"]],
             [None] + [a2[f"e6_mode{m}"]["timing"]["tcn"]["median_us"] / 1000 for m in (4, 2)]),
        store=(store_j, [float(x) for x in fl]), sram=(None, [float(x) for x in sr]),
        rss=([co[k]["rss_pre_MB"] for k in P], None),
        radd=([co[k]["ram_MB"] for k in P], [0.0, 0.0, 0.0]),
        stack=(None, stack),
        cpu=([co[k]["cpu_pct"] for k in P], [px["cpu_added_pp"][k] for k in ("rule", "ai", "gated")]),
        pabs=([co[k]["board_W"] for k in P], [cr[k]["power_median_mode_w"] for k in ("rule", "tcn", "gated")]),
        padd=([co[k]["power_W"] for k in P], [px["power_added_w"][k] for k in ("rule", "ai", "gated")]),
        arm=((ja["median"] / 1000, ja["min"] / 1000, ja["max"] / 1000, ja["n"]),
             (px["arm_a_ms_median"], min(px["arm_a_ms"]), max(px["arm_a_ms"]), len(px["arm_a_ms"]))),   # a 단계 39번(J-a 와 같은 사례·횟수)
        icpu=((100 * ji["A1"]["cpu_load_mean"], 100 * ji["C"]["cpu_load_mean"]), (px["e2_cpu_pct"]["A1"], px["e2_cpu_pct"]["C"])),
        ilat=((ji["A1"]["vehicle_angular_velocity"]["lat_p99_us"] / 1000, ji["C"]["vehicle_angular_velocity"]["lat_p99_us"] / 1000),
              (px["e2_av_lat_p99_ms"]["A1"], px["e2_av_lat_p99_ms"]["C"])),
        imiss=((100 * ji["A1"]["vehicle_angular_velocity"]["missed_frac"], 100 * ji["C"]["vehicle_angular_velocity"]["missed_frac"]),
               (px["e2_missed_pct"]["A1"], px["e2_missed_pct"]["C"])),
        ipow=((ji["A1"]["jetson"]["vdd_in_w_mean"], ji["C"]["jetson"]["vdd_in_w_mean"]), None),
        jidle=co["_baseline"]["idle"]["power_mean"] / 1000, heap=heap, stack_alloc=5960,
        psd=px["power_baseline_sd_w"])                 # 표 주석에 적는 대기 흩어짐
    assert not px["power_resolved"], "Pixhawk 추가 전력이 대기 흩어짐 밖 — 주석 문장(within the idle scatter)을 고칠 것"
    assert all(abs(h[0] - h[1]) < 0.005 for h in heap.values()), heap      # 운용점 구간의 힙 사용이 대기와 같음(0.5 %p 안)
    return v


def rh(v, d):
    """반 올림(문자열 기준): 0.695 -> '0.70'(이진 부동소수 0.6949.. 때문에 f'{:.2f}' 는 '0.69'). 천 단위 쉼표."""
    from decimal import ROUND_HALF_UP, Decimal
    return f"{Decimal(str(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP):,}"


def s_methods():
    """tables/en/S_methods.tex: the tool or function behind each quantity (fixed text, no result file)."""
    S = [r"\begin{table*}[!tbp]", r"\centering",
         r"\caption{Instruments and functions behind the resource values of Tables~3 and 4 of the main text.}", r"\label{tab:s_methods}", r"\footnotesize",
         r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.17\linewidth}>{\raggedright\arraybackslash}p{0.39\linewidth}"
         r">{\raggedright\arraybackslash}p{0.39\linewidth}@{}}",
         r"\toprule", r"Quantity & Jetson Orin Nano, ROS~2 nodes & Pixhawk 6X, PX4 application \\", r"\midrule"]
    S += [" & ".join(m) + r" \\" for m in RES_METHODS]
    S += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (HERE / "tables" / "en" / "S_methods.tex").write_text("\n".join(S) + "\n", encoding="utf-8")


def restable():
    v = res_values()
    f = lambda x, d: "--" if x is None else f"{x:,.{d}f}"
    bf = lambda s: r"\textbf{" + s + "}"
    better = lambda a, b: (a is not None and b is not None and min(a, b) * 1.1 < max(a, b))     # 10 % 넘게 다르면 낮은 쪽 굵게
    old_l, old_p = HW.stale("link"), HW.stale("board")                 # 간섭 표 열 머리(J-a·J-i 링크, 보드 e2·e3)
    # 자원 표는 칸마다 코어 판 묶음(hw_results.CORE)을 본다 — 같은 열 안에 v4 로 잰 값과 v3 로 잰 값이 섞일 수 있다
    JT = ["jetson", "jetson_tcn", "jetson"]                            # Jetson 시간: 상시 TCN 전체 기간 실행은 묶음이 따로(jetson_tcn)
    CELL = dict(t_mean=(JT, "board"), t_p99=(JT, "board"), tcn=(JT, "board"), store=("host", "host"), sram=(None, "host"),
                rss=("jetson", None), radd=("jetson", "board_c"), stack=(None, "board_c"), cpu=("jetson", "board_c"), padd=("jetson", "board_c"))
    gof = lambda g, i: (g[i] if isinstance(g, list) else g)
    stale_cell = lambda key, side, i: bool(gof(CELL[key][side], i)) and HW.stale(gof(CELL[key][side], i))
    any_old = any(stale_cell(k, sd, i) and v[k][sd] is not None for k in CELL for sd in (0, 1) for i in range(3))
    span = lambda s, n=3: r"\multicolumn{" + str(n) + "}{c}{" + s + "}"
    vt = dict(v)
    vt["stack"] = (None, v["stack"][1] / 1000)             # 자원 표는 kB
    for lang, D in RES_TXT.items():
        Rw = D["rows"]

        def row(key, dj, dp, mark=True):
            j, p = vt[key]
            jl = j if isinstance(j, list) else [None] * 3
            pl = p if isinstance(p, list) else [None] * 3
            jc, pc = [], []
            for a, b in zip(jl, pl):
                sa = f(a, dj) if isinstance(j, list) else "--"
                sb = f(b, dp) if isinstance(p, list) else "--"
                if mark and better(a, b):
                    sa, sb = (bf(sa), sb) if a < b else (sa, bf(sb))
                i = len(jc)
                jc.append(sa + (OLD if a is not None and stale_cell(key, 0, i) else ""))
                pc.append(sb + (OLD if b is not None and stale_cell(key, 1, i) else ""))
            if isinstance(p, float):                       # 셋에 공통인 값 하나(스택)
                pc = [span(f"{p:,.{dp}f}" + (OLD if stale_cell(key, 1, 0) else ""))]
            return " & ".join([Rw[key]] + jc + pc) + r" \\"

        body = [row("t_mean", 1, 2), row("t_p99", 1, 2), row("tcn", 2, 2), r"\addlinespace",
                row("store", 1, 1), row("sram", 1, 1), row("rss", 0, 0), row("radd", 1, 0), row("stack", 0, 1), r"\addlinespace",
                row("cpu", 0, 1), row("padd", 2, 2)]
        note = (D["note"].replace("{jidle}", f"{v['jidle']:.2f}").replace("{psd}", f"{v['psd']:.2f}" + (OLD if HW.stale("board_c") else ""))
                .replace("{old}", D["old"] if any_old else ""))
        L = [r"\begin{table*}[!tbp]", r"\centering", r"\caption{" + D["cap"] + "}", r"\label{tab:res}", r"\footnotesize",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
             r" & " + span(D["jet"]) + " & " + span(D["px"]) + r" \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             " & " + " & ".join(D["ops"] * 2) + r" \\", r"\midrule", *body,
             r"\bottomrule", r"\end{tabular*}", r"\par\smallskip\footnotesize\raggedright " + note, r"\end{table*}"]
        (HERE / "tables" / lang / "R2_resources.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

        # 간섭 표: 경보 → 무장(Jetson 링크 J-a, Pixhawk a 단계), 부하 시험 간섭(J-i, e2)
        R3 = D["rows3"]
        a = v["arm"]                                       # ((중앙값, 최소, 최대, n) Jetson, (…) Pixhawk)
        fx = lambda t, x: f"{x:.1f}" if t[2] >= 100 else f"{x:.2f}"
        fmx = lambda t: f"{t[2]:.0f}" if t[2] >= 100 else f"{t[2]:.2f}"
        sp2 = lambda s: span(s, 2)
        arm = [" & ".join([R3["med"], sp2(fx(a[0], a[0][0])), sp2(fx(a[1], a[1][0]))]) + r" \\",
               " & ".join([R3["mn"], sp2(fx(a[0], a[0][1])), sp2(fx(a[1], a[1][1]))]) + r" \\",
               " & ".join([R3["mx"], sp2(fmx(a[0])), sp2(fmx(a[1]))]) + r" \\",
               " & ".join([R3["n"], sp2(str(a[0][3])), sp2(str(a[1][3]))]) + r" \\"]

        def irow(key, d):
            (ja, jb), pv = v[key]
            pa, pb = pv if pv is not None else (None, None)
            g = lambda x: "--" if x is None else rh(x, d)
            return " & ".join([R3[key], g(ja), g(jb), g(pa), g(pb)]) + r" \\"
        note3 = D["note3"].replace("{old}", D["old3"] if (old_l or old_p) else "")
        hd = lambda t, o: r"\multicolumn{2}{c}{\shortstack{" + t + (OLD if o else "") + "}}"
        L3 = [r"\begin{table}[!tbp]", r"\centering", r"\caption{" + D["cap3"] + "}", r"\label{tab:int}", r"\footnotesize",
              r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
              " & " + hd(D["h3"][0], old_l) + " & " + hd(D["h3"][1], old_p) + r" \\",
              r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
              r"\multicolumn{5}{@{}l}{\textit{" + D["g3a"] + r"}} \\", *arm, r"\midrule",
              r"\textit{" + D["g3b"] + "} & " + " & ".join([D["wo"], D["wi"]] * 2) + r" \\",
              irow("icpu", 1), irow("ilat", 2), irow("imiss", 2), irow("ipow", 2),
              r"\bottomrule", r"\end{tabular*}", r"\par\smallskip\footnotesize\raggedright " + note3, r"\end{table}"]
        (HERE / "tables" / lang / "R3_interference.tex").write_text("\n".join(L3) + "\n", encoding="utf-8")
    s_methods()
    return v


# ------------------------------------------------------------------ 본문 하드웨어 숫자 매크로: tables/hw_numbers.tex
# 본문(main.tex·main_ko.tex)은 하드웨어 숫자를 손으로 쓰지 않고 이 매크로를 쓴다. 재측정 결과로 hw_results 의 경로·판(CORE)을 바꾸고
# 생성기를 다시 돌리면 본문 숫자와 위첨자(\oldhw = †, 코어 v3 값)가 함께 바뀐다.
def gate_open_pct():
    """Rule-gated 게이트가 열린 tick 의 비율[%] — 배포 표를 탑재 코어로 Metop-C 전체에 돌린 결과(rows_v4, 시드 평균, 채점 h)."""
    import pandas as pd
    v4 = pd.read_csv(ACTA / "results" / "gaprule" / "rows_v4.csv")
    h = v4[(v4.variant == "gaprule") & (v4.scoring == "h") & (v4.op == "rule-gated TCN")]
    return float(h.call.mean() * 100)


def hw_macros():
    v = res_values()
    ld = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    px = ld(REV6 / "tables" / "px4_numbers.json")["final"]
    ja = ld(HW.JETSON_ARM)["arm_stages"]
    jl = ld(HW.PX4_JI)["ja_arm"]
    ly = ld(HW.JETSON_LAYERS)
    fw = ld(HW.FW_SIZES)
    ob = ld(REV6 / "tables" / "onboard_numbers_rev4.json")
    assert fw["detector_state_bytes"] == ob["sizeof_det"], (fw["detector_state_bytes"], ob["sizeof_det"])   # 보드 펌웨어와 호스트 빌드의 상태 구조체가 같은 크기
    rng = lambda xs, d: f"{rh(min(xs), d)}--{rh(max(xs), d)}"
    one_or_rng = lambda xs, d: rh(xs[0], d) if rh(min(xs), d) == rh(max(xs), d) else rng(xs, d)
    J = lambda k: v[k][0]
    P = lambda k: v[k][1]
    d2s = ja["decision_to_status_us"]
    slow = jl["slow"]
    assert len(slow) == 2 and all(s["arrival_ms"] > 300 for s in slow), slow      # 본문: 0.3 s 넘은 두 번
    late = sum(s["arrival_ms"] for s in slow) / len(slow)
    m = {   # 이름: (값, 묶음)
        # Jetson
        "hwJtTickG": (rh(J("t_mean")[2], 1), "jetson"), "hwJtTickPG": (rh(J("t_p99")[2], 1), "jetson"),
        "hwJtTcn": (one_or_rng(J("tcn")[1:], 1), "jetson_tcn"),          # 상시 TCN 과 Rule-gated 의 범위
        "hwJtC": (f"{ly['rule_w']['L4_us_per_tick']:.0f}--{ly['tcn_w']['L4_us_per_tick']:.0f}", "jetson_layers"),
        # 보조 프로세서의 비용은 주로 미들웨어임을 보이는 값: 같은 CPU 의 C99 코어(Rule-gated, ms/tick), ROS 2 노드 대 한 프로세스의 보드 전력 증가(W)
        "hwJtCG": (f"{ly['gated']['L4_us_per_tick'] / 1000:.3f}", "jetson_layers"),
        # 같은 CPU 의 C99 코어로 TCN 한 번(ms) — T7b.tex 주석과 같은 정의: 두 창 모드의 tick 당 시간 차 × tick 수 ÷ 호출 수
        "hwJtCTcn": (rh((ly["tcn_w"]["L4_us_per_tick"] - ly["rule_w"]["L4_us_per_tick"]) * ly["tcn_w"]["L4_ticks"] / ly["tcn_w"]["L4_tcn_calls"] / 1000, 2), "jetson_layers"),
        "hwJtPyG": (rh(ly["gated"]["L3u_ms_per_tick"], 1), "jetson_layers"),
        "hwJtPowRosG": (rh(ly["gated"]["L2_power"]["above_idle_W"], 2), "jetson_layers"),
        "hwJtPowOneG": (rh(ly["gated"]["L3_power"]["above_idle_W"], 2), "jetson_layers"),
        "hwJtRssR": (rh(J("rss")[0], 0), "jetson"), "hwJtRssT": (one_or_rng(J("rss")[1:], 0), "jetson"), "hwJtRssG": (rh(J("rss")[2], 0), "jetson"),
        "hwJtRamAdd": (rng(J("radd"), 1), "jetson"), "hwJtCpu": (rng(J("cpu"), 0), "jetson"),
        "hwJtIdle": (rh(v["jidle"], 2), "jetson"), "hwJtDP": (rng(J("padd"), 2), "jetson"),
        # 게이트로 보조 컴퓨터를 켜는 구성(Discussion) — 게이트 열림 비율은 배포 표 → 탑재 코어(rows_v4), 평균 대기 전력 = 대기 전력 × 열림 비율
        "hwGateOpen": (rh(gate_open_pct(), 1), "jetson"),
        "hwGateIdleAvg": (rh(v["jidle"] * gate_open_pct() / 100, 1), "jetson"),
        # Pixhawk 보드
        "hwPxTickG": (rh(P("t_mean")[2], 2), "board"), "hwPxTickPG": (rh(P("t_p99")[2], 1), "board"), "hwPxTcn": (rh(P("tcn")[2], 1), "board"),
        "hwPxStack": (f"{v['stack'][1]:,}", "board_c"), "hwPxStackKB": (rh(v["stack"][1] / 1000, 1), "board_c"),
        "hwPxStackAlloc": (f"{v['stack_alloc']:,}", "board"),
        "hwPxCpu": (rng(P("cpu"), 1), "board_c"), "hwPxPow": (rng(P("pabs"), 1), "board_c"), "hwPxDP": (rng(P("padd"), 2), "board_c"),
        "hwPxPsd": (rh(v["psd"], 2), "board_c"), "hwPxArmReplay": (rh(px["arm_b_ms"], 2), "board"),
        "hwPxArmRange": (rng(px["arm_a_ms"], 2), "board"), "hwPxArmN": (str(len(px["arm_a_ms"])), "board"),
        "hwPxArmMed": (rh(px["arm_a_ms_median"], 2), "board"), "hwPxArmMedS": (rh(px["arm_a_ms_median"], 1), "board"),
        "hwPxArmAck": (rh(px["arm_a_ack_ms_median"], 2), "board"),
        "hwPxArmLinkMed": (rh(px["arm_link_ms_median"], 2), "board"), "hwPxArmLinkRange": (rng(px["arm_link_ms"], 2), "board"),
        "hwPxLoadA": (rh(px["e2_cpu_pct"]["A1"], 1), "board"), "hwPxLoadC": (rh(px["e2_cpu_pct"]["C"], 1), "board"),
        "hwPxLoadAr": (rh(px["e2_cpu_pct"]["A1"], 0), "board"), "hwPxLoadCr": (rh(px["e2_cpu_pct"]["C"], 0), "board"),
        "hwPxLoadRise": (rh(px["e2_cpu_pct"]["C"] - px["e2_cpu_pct"]["A1"], 0), "board"),
        "hwPxRateLat": (rh(px["e2_av_lat_p99_ms"]["A1"], 2), "board"), "hwPxLogHz": (rh(px["e2_log_rate_hz"], 0), "board"),
        "hwPxMissA": (rh(px["e2_missed_pct"]["A1"], 2), "board"), "hwPxMissC": (rh(px["e2_missed_pct"]["C"], 2), "board"),
        # Jetson → Pixhawk 링크(J-a 시동, J-i 간섭)
        "hwLkArm": (rh(d2s["median"] / 1000, 1), "link"), "hwLkArmR": (rh(d2s["median"] / 1000, 0), "link"),
        "hwLkArmN": (str(d2s["n"]), "link"),
        "hwLkArmRange": (f"{rh(d2s['min'] / 1000, 1)}--{rh(d2s['max'] / 1000, 0)}", "link"),
        "hwLkArmMaxS": (rh(d2s["max"] / 1e6, 2), "link"),
        "hwLkCmd": (rh(ja["decision_to_command_us"]["median"] / 1000, 1), "link"),
        "hwLkLate": (str(int(round(late, -1))), "link"),          # 두 번의 늦은 도착 평균, 10 ms 단위
        "hwLkAccept": (str(int(-(-max(s["commander_ms"] for s in slow) // 1))), "link"),
        "hwLkLoadA": (rh(v["icpu"][0][0], 1), "link"), "hwLkLoadC": (rh(v["icpu"][0][1], 1), "link"),
        "hwLkLoadCr": (rh(v["icpu"][0][1], 0), "link"),
        "hwLkRate": (one_or_rng(v["ilat"][0], 2), "link"), "hwLkMiss": (one_or_rng(v["imiss"][0], 2), "link"),
        "hwLkPow": (rh(v["ipow"][0][1] - v["ipow"][0][0], 2), "link"),
        # 크기(최종 코어 v4): 호스트 빌드(T7.tex)·Jetson 파일과 보드 펌웨어 ELF
        "hwFlashG": (rh(P("store")[2], 1), "host"), "hwRamG": (rh(P("sram")[2], 1), "host"), "hwRamGr": (rh(P("sram")[2], 0), "host"),
        "hwFlashR": (rh(P("store")[0], 1), "host"), "hwRamR": (rh(P("sram")[0], 1), "host"),
        "hwJtStore": (rng(J("store"), 1), "host"),
        "hwFwFlash": (rh(fw["added_flash"] / 1000, 1), "firmware"), "hwFwVec": (rh(fw["vectors_total"] / 1000, 1), "firmware"),
        "hwFwRam": (rh(fw["added_static_ram"] / 1000, 1), "firmware"), "hwDetBytes": (f"{fw['detector_state_bytes']:,}", "firmware"),
        # 펌웨어 세부(바이트): 기본 multicopter 빌드 → mc-sep 빌드, 모듈이 더한 RAM 기호
        "hwFwImgBase": (f"{fw['baseline_multicopter']['flash']:,}", "firmware"), "hwFwImg": (f"{fw['flash']:,}", "firmware"),
        "hwFwVecB": (f"{fw['vectors_total']:,}", "firmware"),
        "hwFwRamBase": (f"{fw['baseline_multicopter']['static_ram']:,}", "firmware"), "hwFwRamTot": (f"{fw['static_ram']:,}", "firmware"),
        "hwFwRamAddB": (f"{fw['added_static_ram']:,}", "firmware"),
        "hwFwCopies": (f"{fw['ram_breakdown']['detector_state_copies']:,}", "firmware"),
        "hwFwBuf": (f"{fw['ram_breakdown']['service_buffers']:,}", "firmware"),
        "hwFwWork": (f"{fw['ram_breakdown']['work_buffers']:,}", "firmware"),
    }
    old = {g for g in HW.CORE if HW.stale(g)}
    L = ["% 생성 파일 - code/7_paper/08_main_tables_figs.py hw_macros(). 손으로 고치지 말 것.",
         f"% 코어 판: {HW.CORE} (최종 {HW.CORE_NOW}); \\oldhw 가 붙는 묶음: {sorted(old)}",
         r"\providecommand{\oldhw}{}\renewcommand{\oldhw}{\textsuperscript{\dag}}"]
    for k, (val, g) in m.items():
        L.append("\\newcommand{\\" + k + "}{" + val + ("\\oldhw" if g in old else "") + "}   % " + g)
    note_en = (r"\footnote{Values marked $^{\dagger}$ were measured with the previous version of the core (v3), which differs from the final core "
               r"only in the handling of missing data.}") if old else ""
    note_ko = (r"\footnote{$^{\dagger}$ 표시 값은 이전 코어 판(v3)으로 잰 값이다. 최종 코어와는 결측 처리만 다르다.}") if old else ""
    L += ["\\newcommand{\\hwnote}{" + note_en + "}", "\\newcommand{\\hwnoteko}{" + note_ko + "}",
          # 경보 일치 주장(보드·Jetson 전체 기간)도 그 결과가 v3 이면 표시
          "\\newcommand{\\hwverify}{" + ("\\oldhw" if (HW.stale("board") or HW.stale("jetson_sx") or HW.stale("jetson_tcn")) else "") + "}"]   # 보드 전체 기간, Jetson tick 입력·재시작·다른 검출기, 상시 TCN 전체 기간 묶음을 본다
    (HERE / "tables" / "hw_numbers.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return m


if __name__ == "__main__":
    (HERE / "figs").mkdir(exist_ok=True)
    print("perfcost", perfcost())
    supp_t3()                                              # tables/T3.tex(탐지 성능 표와 같은 원천)
    s_methods()                                            # restable() and hw_macros() read hardware result files that are not in the repository
