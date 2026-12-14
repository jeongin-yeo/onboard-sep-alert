"""Re-tune the rule (W, k, N) on Metop-C fine-tuning periods and write candidate parameter tables for the second (fine-tuning) scenario.
code/lib/rule_retune.py -- 2차 시나리오의 규칙(FSM) 재튜닝: metop03 파인튜닝 구간으로 W·k·N 을 다시 고른다.

조건: 파인튜닝 구간 2019, 2020, 2021, 2019–2021(finetune.CONDITIONS). 시험은 모두 2022-01-01 ~ 시험 종료일이다.
실행: metop03 을 2019-01-01 부터 2021-12-31 끝까지 끊지 않고 코어로 돌리고(배경·임계·판정은 (채널, W, k) 마다 한 번,
  N 은 코어 actionpoint 만 다시 돌림, step.rerun_ap), 채점만 조건 구간으로 자른다(시험 경계와 같은 처리: match.score_period,
  replay.Recorder(period)). 2022-01-01 이후 자료는 읽지 않는다.
선택: 소스 선택과 같은 규칙(rule_sweep.select: F1 → FP/유효 관측일 → N → W → k), 격자도 같음(W 7 × k 8 × N 6).
  채널은 표의 5채널(C1/C3/C5). 정답은 metop03 손라벨(--reference, 카탈로그는 비교용).
이벤트가 없는 구간(경계 ±24 h 이벤트를 뺀 뒤 주 채점 이벤트 0개)은 F1 이 정의되지 않으므로 재튜닝하지 않는다.
출력 표는 params/ 를 바꾸지 않는 재튜닝 표 후보다. code/lib/metopc_run.py 의 rule_retune 조건이 2022-01-01 에 TC 에 의한 table load 로 넣는다.

출력: results/rule_retune/  conditions.csv, grid.csv, selection.csv, <조건>/watchpoint_table.yaml,
      <조건>/actionpoint_table_always_on_rule.yaml, _retune_manifest.json
사용법(sem2/ 에서): python code/lib/rule_retune.py --jobs 16 [--reference hand_labels] [--label-commit HEAD]
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import copy
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import dataset as dsm
import match
import poes_io
import replay
import training as trm
from onboard_detector import step as stm
from onboard_detector import tables as tbm
from onboard_detector.actionpoint import APConfig
from onboard_detector.step import ChannelParams

sw = importlib.import_module("rule_sweep")
sel = importlib.import_module("rule_select")
ft = importlib.import_module("finetune")
OUT = poes_io.HERE / "results" / "rule_retune"
SAT = ft.TEST_SAT
RUN_START = ft.START                                   # 2019-01-01: 검출기 시작
RUN_END = ft.CONDITIONS["2019-2021"][1]                # 2022-01-01: 재튜닝 자료 끝(시험 자료는 읽지 않음)
SKIPPED = "재튜닝 안 함(이벤트 없음)"


def condition_periods(conditions=ft.CONDITIONS) -> dict:
    """조건 → (a_ms, b_ms], 채점 구간."""
    return {c: (ft.ms(a), ft.ms(b)) for c, (a, b) in conditions.items()}


def condition_status(refs: pd.DataFrame, periods: dict) -> pd.DataFrame:
    """조건마다 주 채점 이벤트 수(경계 ±tol 이벤트 제외)와 재튜닝 여부."""
    rows = []
    on = refs["onset_ms"].to_numpy(dtype=np.int64)
    for c, (a, b) in periods.items():
        bnd = match.boundary_events(refs, a, b)
        n_main = int((((on > a) & (on <= b)) & ~bnd).sum())
        rows.append({"condition": c, "period_start_ms": a, "period_end_ms": b, "n_events_main": n_main,
                     "n_boundary_excluded": int(bnd.sum()), "status": "재튜닝" if n_main else SKIPPED})
    return pd.DataFrame(rows)


def wk_rows(t_end_ms, x, ch: str, p: ChannelParams, bin_ms: int, nominal: int, refs: pd.DataFrame, periods: dict,
            reference: str, n_grid=sw.N_GRID) -> list:
    """(채널, W, k) 하나: WP 를 한 번 돌리고 N 마다 actionpoint 만 다시 돌려 조건별로 채점한 행."""
    ticks = trm.wp_ticks(t_end_ms, {ch: x}, {ch: p}, bin_ms, nominal, watchpoints=[ch])
    rows = []
    for n in n_grid:
        recs = {c: replay.Recorder(bin_ms, period=ab) for c, ab in periods.items()}
        for tick, r in zip(ticks, stm.rerun_ap(ticks, APConfig(sw.MODE, n, 1), None, [ch])):
            tick.ap = r
            for rec in recs.values():
                rec.add(tick)
        for c, (a, b) in periods.items():
            rec = recs[c]
            _, _, s, _ = match.score_period(rec.alerts(), refs, reference, rec.summary(), a, b)
            rows.append({"condition": c, "channel": ch, "bg_window_days": p.bg_window_days, "k": p.k, "gate_n": n,
                         **{key: s[key] for key in ("n_events", "tp", "fp", "fn", "fp_duplicate", "fp_during_event",
                                                    "fp_no_event", "pod", "precision", "far", "f1", "csi",
                                                    "fp_per_obs_day", "onset_offset_h_median", "obs_days",
                                                    "alert_occupancy_frac", "n_boundary_excluded")}})
    return rows


def cell(args):
    ch, w, k, refs, periods, reference = args
    tables = poes_io.load_tables()
    bin_ms, nominal = poes_io.aggregation_params(tables)
    e = tables["watchpoint"]["watchpoints"][ch]
    p = ChannelParams(w, k, e["floor"]["value"], poes_io.sample_ratio(ch, tables))
    agg = poes_io.load_agg(SAT, ch, tables)
    t = agg.index.asi8 // 10**6
    m = (t > ft.ms(RUN_START)) & (t <= ft.ms(RUN_END))
    return wk_rows(t[m], agg["mean"].to_numpy()[m], ch, p, bin_ms, nominal, refs, periods, reference)


def retune_tables(base: dict, best: pd.DataFrame, condition: str, basis: dict) -> tuple[dict, dict]:
    """재튜닝 표 후보: params/ 기본 표에 5채널 W·k 와 C1 N 을 넣는다(status UNDECIDED = 후보, note 에 점수)."""
    w, a = copy.deepcopy(base["watchpoint"]), copy.deepcopy(base["actionpoint"])
    for ch in sel.C5:
        r = best.loc[ch]
        note = (f"재튜닝 후보(metop03 {condition}, 소스 선택과 같은 규칙): W{int(r.bg_window_days)}·k{int(r.k)}·N{int(r.gate_n)}, "
                f"F1 {r.f1:.3f}, FP/유효 관측일 {r.fp_per_obs_day:.4f}")
        w["watchpoints"][ch]["bg_window_days"] = {"value": int(r.bg_window_days), "unit": "day", "status": "UNDECIDED", "note": note}
        w["watchpoints"][ch]["k"] = {"value": int(r.k), "unit": "dimensionless", "status": "UNDECIDED", "note": note}
    r = best.loc["omni_p6"]
    a["watchpoints"] = {"value": ["omni_p6"], "unit": None, "status": "decided", "note": "C1(규칙은 omni_p6 단일 채널)"}
    a["gate_n"] = {"value": int(r.gate_n), "unit": "tick", "status": "UNDECIDED",
                   "note": f"재튜닝 후보(metop03 {condition}): 규칙 단독 C1 의 N"}
    for t in (w, a):
        t["basis"] = {**basis, "condition": condition}
    tbm.from_tables(w, a, sw.MODE)
    return w, a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--reference", choices=["hand_labels", "catalogue"], default="hand_labels")
    ap.add_argument("--label-commit", default=dsm.LABEL_COMMIT, help="손라벨을 읽을 git 커밋(기본 HEAD)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    t0 = time.time()
    tables = poes_io.load_tables()
    bin_ms, _ = poes_io.aggregation_params(tables)
    if args.reference == "hand_labels":
        lab = dsm.load_hand_labels(SAT, commit=args.label_commit)
        if lab is None:
            sys.exit(f"[retune] {SAT} 손라벨 없음(임시 라벨은 쓰지 않는다)")
        refs = dsm.event_refs(lab, bin_ms)
        label_sha = dsm.label_record([SAT], args.label_commit)
    else:
        refs = match.catalogue_refs(pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")), bin_ms)
        label_sha = None
    periods = condition_periods()
    status = condition_status(refs, periods)
    todo = {c: periods[c] for c in status.loc[status["status"] == "재튜닝", "condition"]}
    out.mkdir(parents=True, exist_ok=True)
    status.to_csv(out / "conditions.csv", index=False, lineterminator="\n")
    print(status.to_string(index=False), flush=True)
    rows = []
    if todo:
        cells = [(ch, w, k, refs, todo, args.reference) for ch in sel.C5 for w in sw.W_GRID for k in sw.K_GRID]
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = [r for rs in ex.map(cell, cells) for r in rs]
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "grid.csv", index=False, lineterminator="\n")
    basis = {"sat": SAT, "run": [RUN_START, RUN_END], "reference_set": args.reference, "label_file_sha256": label_sha,
             "grid": {"W": sw.W_GRID, "k": sw.K_GRID, "N": sw.N_GRID},
             "selection_rule": "F1 최고 → FP/유효 관측일 낮음 → N 작음 → W 짧음 → k 작음(소스 선택과 같음)",
             "git": poes_io.git_info(), "core_sha256": poes_io.core_sha256(), "base_params_sha256": tables["sha256"]}
    best = sw.select(grid, ["condition", "channel"]).reset_index() if len(grid) else pd.DataFrame()
    best.to_csv(out / "selection.csv", index=False, lineterminator="\n")
    for c in todo:
        w2, a2 = retune_tables(tables, best[best["condition"] == c].set_index("channel"), c, basis)
        head = f"# 재튜닝 표 후보(metop03 {c}, code/lib/rule_retune.py). params/ 에는 넣지 않는다.\n"
        sel.write_yaml(out / c / "watchpoint_table.yaml", w2, head)
        sel.write_yaml(out / c / "actionpoint_table_always_on_rule.yaml", a2, head)
    (out / "_retune_manifest.json").write_text(json.dumps({
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "created_utc": datetime.now(timezone.utc).isoformat(), **basis,
        "conditions": status.to_dict("records"), "runtime_s": round(time.time() - t0, 1)},
        indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")
    if len(best):
        print(best[["condition", "channel"] + sw.KEYS + ["f1", "fp_per_obs_day"]].to_string(index=False))
    print(f"[retune] 재튜닝 {list(todo)}, 건너뜀 {sorted(set(periods) - set(todo))} ({time.time() - t0:.0f} s) -> {out}")


if __name__ == "__main__":
    main()
