"""Build the LaTeX rows of the configuration table (final operating points, how each was chosen, candidate grids) from the deployed bundles and the search-code constants.

설정 열: 배포 묶음 data/bundles/{consecutive,final}/<모드>/ 의 actionpoint·watchpoint 표와 deploy.json(보드·Jetson 이 읽는 것과 같은 파일).
  final 묶음 값이 results/operating_points.json(code/3_tcn/09_select_operating_points.py 가 고른 운용점)과 같은지 assert 한다.
후보 격자 열: 탐색 코드의 상수(bg_methods.CONFIGS·K_LOG·K_LIN, sweep_full.COUNTS·PAIRS, kofn_rule·kofn_tcn 의 격자, opselect.GATED_K).
쓰는 곳: code/7_paper/02_tables_metopc.py t2(), code/lib/deck_tables.py(격자 표의 Selected 열).
"""
from __future__ import annotations

import ast
import itertools
import json
import math
from pathlib import Path

import pandas as pd
import yaml

ACTA = Path(__file__).resolve().parents[2]
B = ACTA / "data" / "bundles"
RES = ACTA / "results"
LENGTH_MODELS = ["madlog_W1", "madlog_W1_win27", "madlog_W1_win40", "madlog_W1_win96"]   # 입력 길이 후보(4단계에서 평가하는 넷)
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def _vals(d: dict) -> dict:
    return {k: (v["value"] if isinstance(v, dict) and "value" in v else v) for k, v in d.items()}


def ap(kind: str, mode: str) -> dict:
    return _vals(yaml.safe_load((B / kind / mode / f"actionpoint_table_{mode}.yaml").read_text(encoding="utf-8")))


def wp(kind: str, mode: str) -> dict:
    d = yaml.safe_load((B / kind / mode / "watchpoint_table.yaml").read_text(encoding="utf-8"))
    return _vals(d["watchpoints"]["omni_p6"])


def module_const(path: Path, name: str):
    """스크립트를 실행하지 않고 최상위 상수 하나를 읽는다(무거운 import 가 있는 파일용)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not in {path}")


def g(v: float) -> str:
    return f"{v:g}"


def fmt_list(xs) -> str:
    return ", ".join(g(x) for x in xs)


def fmt_range(xs) -> str:
    xs = list(xs)
    assert xs == list(range(xs[0], xs[-1] + 1)), xs
    return rf"\{{{xs[0]},\dots,{xs[-1]}\}}"


def fmt_levels(xs) -> str:
    """점수 단계: 등간격 구간(4개 이상)은 '처음, 둘째, \\dots, 끝'으로. 소수 자리는 최소 둘."""
    def f(v):
        s = f"{v:.3f}".rstrip("0")
        return s + "0" * max(0, 4 - len(s))
    xs, out, i = list(xs), [], 0
    while i < len(xs):
        j = i + 1
        while j + 1 < len(xs) and abs((xs[j + 1] - xs[j]) - (xs[i + 1] - xs[i])) < 1e-9:
            j += 1
        if j - i + 1 >= 4:
            out += [f(xs[i]), f(xs[i + 1]), r"\dots", f(xs[j])]
            i = j + 1
        else:
            out.append(f(xs[i]))
            i += 1
    return ", ".join(out)


def values() -> dict:
    import bg_methods as BM
    import kofn_rule as KR
    import kofn_tcn as KT
    import sweep_full as S
    from onboard_detector import background as BG
    from onboard_detector import classifier as CL

    bin_min = ap("final", "gated")["bin_minutes"]
    tick = lambda n: n * bin_min                                     # 분
    rc, rcw = ap("consecutive", "always_on_rule"), wp("consecutive", "always_on_rule")
    rw, rww = ap("final", "always_on_rule"), wp("final", "always_on_rule")
    tc, tw = ap("consecutive", "always_on_classifier"), ap("final", "always_on_classifier")
    gt, gtw = ap("final", "gated"), wp("final", "gated")
    dep = json.loads((B / "final" / "always_on_classifier" / "deploy.json").read_text(encoding="utf-8"))
    assert json.loads((B / "final" / "gated" / "deploy.json").read_text(encoding="utf-8"))["window_len"] == dep["window_len"]

    # 묶음 값 = 운용점 파일(세 운용점은 공통 격자에서 고른 것: code/3_tcn/09_select_operating_points.py)
    import opselect as _OS
    _ops = json.loads((RES / "operating_points.json").read_text(encoding="utf-8"))
    for _md, _m in _OS.MODE_TABLE.items():
        _w, _a = wp("final", _m), ap("final", _m)
        _got = _OS.op_from_tables({"watchpoints": {"omni_p6": {"k": {"value": _w["k"]}}}}, {k: {"value": v} for k, v in _a.items()}, _md)
        assert _got == {k: _ops[_md][k] for k in _got}, (_md, _got, _ops[_md])
    assert gt["gate_close"] == "classifier" and gt["ai_background_freeze"] == "gate_open"
    for w in (rcw, rww, gtw):
        assert w["background_space"] == "log10" and w["bg_window_days"] == 1

    n_lin = sum(len(v) for m, v in BM.CONFIGS.items() if not BM.LOG[m])
    n_log = sum(len(v) for m, v in BM.CONFIGS.items() if BM.LOG[m])
    assert len(BM.K_LIN) == len(BM.K_LOG)
    counts = list(S.COUNTS)
    import opselect as _OS                     # 연속형 Rule-gated 탐색의 게이트 k 격자(공통 격자는 opselect.GRID)
    ks_gate = list(_OS.GATED_K)
    rel = lambda base, *axes: sum(1 for c in itertools.product(*axes) if c != base)     # 해제 격자(진입 하나당, 기본 해제 제외)
    assert KR.K == BM.K_LOG and KT.TS == KR.TS and KT.QS == KR.QS
    return dict(
        bin_min=bin_min, floor_inv=round(1 / gtw["floor"]), nom=1440 // bin_min,
        min_valid=BG.min_valid_bins(gtw["bg_window_days"], bin_min * 60_000), n_est=len(BM.CONFIGS),
        z_eps=CL.Z_EPS_LOG, z_clip=CL.Z_CLIP, win=dep["window_len"],
        lengths=sorted(json.loads((RES / "training_full_1015" / "all5" / m / "seed0" / "deploy.json").read_text(encoding="utf-8"))
                       .get("window_len", CL.WINDOW_LEN) for m in LENGTH_MODELS),
        rule_k=rcw["k"], rule_n=rc["gate_n"], rule_rn=rc["release_n"],
        rw_k=rww["k"], rw_ew=rw["entry_window"], rw_ef=rw["entry_fraction"], rw_obs=math.ceil(rw["observed_fraction"] * rw["entry_window"] - 1e-9),
        rw_rw=rw["release_window"], rw_rf=rw["release_fraction"],
        tc_ts=tc["tau_start"], tc_m=tc["alert_m"], tc_te=tc["tau_end"], tc_me=tc["release_m"],
        tw_ts=tw["tau"], tw_ew=tw["entry_window"], tw_ef=tw["entry_fraction"], tw_rw=tw["release_window"], tw_rf=tw["release_fraction"], tw_te=tw["tau_end"],
        gate_n=gt["gate_n"], gate_k=gtw["k"], g_m=gt["alert_m"], g_ts=gt["tau_start"], g_me=gt["release_m"], g_te=gt["tau_end"], g_share=1.0,
        freeze_days=gt["ai_background_freeze_max"] * bin_min / 1440,
        carry_days=gtw["bg_carry_days"], expire_days=gt["alert_expire_missing"] * bin_min / 1440,   # 통일 결측 규칙(배포 표 v4)
        n_src=len(S.sel.TRAIN_SOURCES["all5"]), n_seeds=len(KT.SEEDS),
        # 후보 격자
        bg_set=(min(len(v) for v in BM.CONFIGS.values()), max(len(v) for v in BM.CONFIGS.values())), k_log=BM.K_LOG, k_lin=BM.K_LIN, counts=counts,
        bg_total=(n_lin + n_log) * len(BM.K_LOG) * len(counts) ** 2,
        kr_ts=KR.TS, kr_qs=KR.QS, kr_tes=KR.TES, kr_qes=KR.QES, kr_top=KR.TOP,
        kr_n=(len(KR.K) * len(KR.TS) * len(KR.QS), KR.TOP * rel((KR.TE0, KR.QE0), KR.TES, KR.QES)),
        kt_tss=KT.TSS, kt_tes=KT.TES, kt_tels=KT.TELS, kt_qes=KT.QES, kt_top=KT.TOP,
        kt_n=(len(KT.TSS) * len(KT.TS) * len(KT.QS), KT.TOP * rel((KT.TE0, KT.TEL0, KT.QE0), KT.TES, KT.TELS, KT.QES)),
        pairs=len(S.PAIRS), tau=list(S.TAU), ks_gate=ks_gate,
        tc_total=len(counts) ** 2 * len(S.PAIRS), g_total=len(ks_gate) * len(counts) ** 3 * len(S.PAIRS),
    )


def dur(minutes: float) -> str:
    if minutes % 60 == 0:
        return rf"{int(minutes // 60)}\,h"
    if minutes > 60 and minutes % 30 == 0:
        return rf"{minutes / 60:g}\,h"
    return rf"{int(minutes)}\,min"


def thr(k: float) -> str:
    return "10^{m}" if k == 0 else ("10^{m+s}" if k == 1 else f"10^{{m+{g(k)}s}}")


def pct(f: float) -> str:
    return rf"{round(f * 100):d}\,\%"


def n(v: int) -> str:
    return f"{v:,}"


def t2_lines(v: dict | None = None) -> list[str]:
    v = v or values()
    t = lambda k: v["bin_min"] * k
    P = lambda w: r">{\raggedright\arraybackslash}p{" + w + r"\linewidth}"
    days = v["freeze_days"]
    assert days == int(days)
    rows = [
        ("Background", rf"daily median and $1.4826\,$MAD of $\log_{{10}}\max(x,c)$ over the previous UTC day ($\ge${v['min_valid']} of {v['nom']} ticks)",
         rf"dev.\ OOF ({v['n_est']} estimators)"),
        ("Always-on rule, consecutive", rf"alert: $x \ge {thr(v['rule_k'])}$ for {v['rule_n']} ticks; release: {v['rule_rn']} ticks below the threshold stored at the alert",
         r"dev.\ OOF"),
        ("Always-on rule, fraction of window",
         rf"alert: $x \ge {thr(v['rw_k'])}$ on $\ge${pct(v['rw_ef'])} of the last {dur(t(v['rw_ew']))} ($\ge${v['rw_obs']} of {v['rw_ew']} ticks observed); "
         rf"release: $\le${pct(v['rw_rf'])} of the last {dur(t(v['rw_rw']))} above the stored threshold", r"dev.\ OOF"),
        ("TCN input", rf"$z=\mathrm{{clip}}((\log_{{10}}\max(x,c)-m)/\max(s,{g(v['z_eps'])}),\pm{g(v['z_clip'])})$, last {v['win']} ticks",
         rf"dev.\ OOF; length from pre-set \{{{', '.join(map(str, v['lengths']))}\}}"),
        ("Always-on TCN, consecutive", rf"alert: score $\ge {g(v['tc_ts'])}$ for {v['tc_m']} ticks; release: score $\le {g(v['tc_te'])}$ for {v['tc_me']} ticks", r"dev.\ OOF"),
        ("Always-on TCN, fraction of window",
         rf"alert: score $\ge {g(v['tw_ts'])}$ on $\ge${pct(v['tw_ef'])} of the last {dur(t(v['tw_ew']))}; "
         rf"release: $\le${pct(v['tw_rf'])} of the last {dur(t(v['tw_rw']))} above {g(v['tw_te'])}", r"dev.\ OOF"),
        ("Gate", rf"all ticks of the last {dur(t(v['gate_n']))} ({v['gate_n']} ticks) have $x \ge {thr(v['gate_k'])}$; closed only by the TCN release (latched)", r"dev.\ OOF"),
        ("Rule-gated TCN", rf"alert: all scores of the last {dur(t(v['g_m']))} ({v['g_m']} ticks) $\ge {g(v['g_ts'])}$; "
                           rf"release: all scores of the last {dur(t(v['g_me']))} ({v['g_me']} ticks) $\le {g(v['g_te'])}$ (window shares of {pct(v['g_share'])})",
         r"dev.\ OOF$^a$"),
        ("Gate-time freeze", rf"$(m,s)$ of the gate-opening tick used for $z$ from the tick after the alert until release, for at most {WORD[int(days)]} days after the alert",
         r"Table~\ref{tab:ablation}a"),
        ("Missing data", rf"background of the last valid day kept for at most {WORD[int(v['carry_days'])]} more day; an active alert ends after "
                         rf"{WORD[int(v['expire_days'])]} day without data", r"deployed tables, all operating points"),
        ("Training", rf"all {WORD[v['n_src']]} development spacecraft; small events labeled", r"dev.\ OOF; Table~\ref{tab:s_source}"),   # 학습 자료 선택의 근거 = Supplement 의 학습 자료 구성 표(tab:s_source)
    ]
    L = [r"\begin{tabular}{@{}" + P("0.17") + P("0.49") + P("0.27") + "@{}}", r"\toprule", r"Element & Setting & Chosen by \\", r"\midrule"]
    L += [f"{a} & {b} & {c} \\\\" for a, b, c in rows]
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\par\smallskip\footnotesize $x$: {v['bin_min']}-min mean count rate (s$^{{-1}}$); $c=1/{v['floor_inv']}$\,s$^{{-1}}$ (one count per tick); "
          rf"$m$, $s$ in dex. dev.\ OOF: out-of-fold scores on the {WORD[v['n_src']]} development spacecraft, F1-maximizing setting common to "
          rf"{WORD[v['n_seeds']]} training seeds. $^a$Persistence and score thresholds were re-selected on dev.\ OOF with the freeze in place.",
          "", r"\par\bigskip"]
    cnt = fmt_range(v["counts"])
    lo, hi = v["bg_set"]
    grid = [
        (f"Background ({v['n_est']} estimators)",
         rf"{WORD[lo]} to {WORD[hi]} settings per estimator $\times$ $k\in\{{{fmt_list(v['k_log'])}\}}$ (linear MAD: \{{{fmt_list(v['k_lin'])}\}}) "
         rf"$\times$ alert count {cnt} $\times$ release count {cnt}", n(v["bg_total"])),
        ("Always-on rule, fraction of window",
         rf"alert: the same $k$ $\times$ window \{{{fmt_list(v['kr_ts'])}\}}\,min $\times$ fraction \{{{fmt_list(v['kr_qs'])}\}}; "
         rf"release, for the {WORD[v['kr_top']]} best: window \{{{fmt_list(v['kr_tes'])}\}}\,min $\times$ fraction \{{{fmt_list(v['kr_qes'])}\}}",
         f"{n(v['kr_n'][0])} + {n(v['kr_n'][1])}"),
        ("Always-on TCN, fraction of window",
         rf"alert: score level \{{{fmt_list(v['kt_tss'])}\}} $\times$ the same windows and fractions; release, for the {WORD[v['kt_top']]} best: "
         rf"window \{{{fmt_list(v['kt_tes'])}\}}\,min $\times$ level \{{{fmt_list(v['kt_tels'])}\}} $\times$ fraction \{{{fmt_list(v['kt_qes'])}\}}",
         f"{n(v['kt_n'][0])} + {n(v['kt_n'][1])}"),
        ("Always-on TCN, consecutive", rf"alert count {cnt} $\times$ release count {cnt} $\times$ {v['pairs']} pairs of alert and release levels$^b$", n(v["tc_total"])),
        ("Rule-gated TCN", rf"gate $k\in\{{{fmt_list(v['ks_gate'])}\}}$ $\times$ gate count {cnt} $\times$ alert count {cnt} $\times$ release count {cnt} "
                           rf"$\times$ {v['pairs']} level pairs$^b$", f"{n(v['g_total'])} per seed"),
    ]
    L += [r"\begin{tabular}{@{}" + P("0.17") + P("0.62") + P("0.15") + "@{}}", r"\toprule", r"Element & Candidates searched & Settings \\", r"\midrule"]
    L += [f"{a} & {b} & {c} \\\\" for a, b, c in grid]
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\footnotesize Every element was selected on dev.\ OOF with the same rule: highest F1, then fewer false alarms per observed day, "
          rf"then the shorter window or smaller count. $^b$Levels from \{{{fmt_levels(v['tau'])}\}}; each pair has a release level below the alert level, "
          r"or releases when the score falls below the alert level."]
    return L
