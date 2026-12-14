"""Run the Python onboard core with the deployment tables over the Metop-C test period, compare its alerts with the evaluation engine, and write reference files.

파이썬 탑재 코어(onboard_detector)를 배포 표(data/bundles/final)로 Metop-C 평가 기간 전체에 돌려
  1) 운용점을 고른 평가 엔진(engine_v4: Rule run_kofn_v4, 상시 TCN run_ai_v4, Rule-gated EngineGateV4; 운용점은
     results/operating_points.json)의 경보와 tick 단위로 비교하고(Rule·상시 TCN 은 시작·해제, Rule-gated 는 시작)
  2) C 코어 대조용 기준(results/core_window_1107/core_ticks_<mode>_window.parquet, code/mcu/core/check_core.py 와 같은 열)과
  3) Jetson E2E 대조용 expected_alerts.csv(묶음 폴더)를 쓴다.
통일 결측 규칙(묶음 표의 배경 이월 1 일·결측 만료 24 h·gated 고정 상한 3 일)은 코어와 engine_v4 양쪽에 들어 있다.
  경보가 다르면 verify.json 의 first_differences 에 남긴다. gated 도 같은 묶음으로 돌려 C 코어 기준(core_ticks_gated.parquet)과
  expected_alerts.csv 를 쓴다.
Usage (from sem2/): python code/5_deploy/05_verify_window.py [rule|classifier|gated|all]
Output: results/core_window_1107/{core_ticks_always_on_rule_window.parquet, core_ticks_always_on_classifier_window.parquet, core_ticks_gated.parquet, verify.json},
        data/bundles/final/<모드>/expected_alerts.csv
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA)); sys.path.insert(0, str((_EW / "sem2/code/lib")))
import poes_io  # noqa: E402
from onboard_detector import classifier as clm, tables as tbm  # noqa: E402
from onboard_detector.actionpoint import ALERT  # noqa: E402
from onboard_detector.step import Detector  # noqa: E402
import sweep_full as S  # noqa: E402
import eval_model as EM  # noqa: E402
import kofn_rule as K10  # noqa: E402
import kofn_tcn as KT  # noqa: E402

BUNDLE = (_EW / "sem2/data/bundles/final")
OUT = ACTA / "results" / "core_window_1107"
SLOT = "omni_p6"
# 운용점은 배포 표가 읽는 results/operating_points.json 에서 읽는다(숫자를 여기 적지 않음). 평가 엔진은 운용점을 고른 것과 같은 engine_v4
# (통일 결측 규칙: 배경 = 탑재 C 코어 배경, 결측 만료, Rule-gated 고정 상한)
OPS = json.loads((ACTA / "results" / "operating_points.json").read_text(encoding="utf-8"))
RULE_CFG, AI_CFG, GATED_CFG = OPS["rule"], OPS["ai"], OPS["gated"]


def engine_inputs(t, x):
    """평가 엔진 입력: 탑재 C 코어 배경 m·s 와 TCN 입력 z, 배포 모델(시드 0) 점수 — 운용점을 고른 09_select_operating_points 와 같은 함수."""
    import opselect as OS
    import tcn
    import torch
    floor = EM.floor()
    (OUT / "c_work").mkdir(parents=True, exist_ok=True)
    z, o = OS.zseries(dict(te=t, x=x, floor=floor), OUT / "c_work")
    ends = np.flatnonzero(np.convolve(np.isfinite(z).astype(np.int64), np.ones(40, np.int64), mode="valid") == 40) + 39
    X = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 40)[ends - 39], dtype=np.float32)[:, None, :]
    net, _ = tcn.load(BUNDLE / "always_on_classifier" / "deploy.pt")
    net.eval()
    p = np.full(len(t), np.nan)
    with torch.inference_mode():
        for i in range(0, len(X), 8192):
            p[ends[i:i + 8192]] = torch.softmax(net(torch.as_tensor(X[i:i + 8192])), dim=1)[:, 1].numpy()
    return o["m"], o["s"], p, floor


def run_core(mode, t, x):
    w = poes_io.load_tables(BUNDLE / mode / "watchpoint_table.yaml", BUNDLE / mode / f"actionpoint_table_{mode}.yaml")
    tb = tbm.from_tables(w["watchpoint"], w["actionpoint"], mode)
    assert tb.ap.persistence == ("consecutive" if mode == "gated" else "window"), tb.ap
    clf = None
    if mode != "always_on_rule":
        import tcn
        import torch
        torch.set_num_threads(4)
        net, meta = tcn.load(BUNDLE / mode / "deploy.pt")
        clf = clm.from_tables(tcn.TorchModel(net), tb, meta)
    det = Detector(tb.channels, tb.ap, tb.bin_ms, tb.nominal, classifier=clf, watchpoints=tb.watchpoints, classifier_inputs=tb.classifier_inputs)
    n = len(t)
    rec = {k: np.full(n, np.nan) for k in ("m", "s", "thr")}
    state = np.empty(n, dtype=object)
    gate = np.zeros(n, bool)
    for i in range(n):
        tk = det.step_tick(int(t[i]), {SLOT: float(x[i])})
        c = tk.channels[SLOT]
        rec["m"][i], rec["s"][i], rec["thr"][i] = c.m, c.s, c.threshold
        state[i] = tk.ap.state
        gate[i] = tk.ap.gate_open
    p = np.full(n, np.nan)
    if clf is not None:
        idx = np.searchsorted(t, np.fromiter(clf.probs.keys(), np.int64))
        p[idx] = np.fromiter(clf.probs.values(), float)
    d = pd.DataFrame({"t_end_ms": t, "x": x, **rec, "state": state.astype(str), "score": p})
    d["alert"] = d.state == ALERT
    d["gate_open"] = (mode == "always_on_classifier") if mode != "gated" else gate
    return d


def episodes(alert):
    a = np.asarray(alert, bool)
    s = np.flatnonzero(a & ~np.r_[False, a[:-1]]); e = np.flatnonzero(a & ~np.r_[a[1:], False])
    return [(int(i), int(j) + 1) for i, j in zip(s, e)]          # [start, end) tick index, end = 해제 tick


def engine_rule(x, m, s, floor):
    import opselect as OS
    a, b = OS.rule_engine_episodes(x, m, s, floor, RULE_CFG)
    return [(int(i), int(j)) for i, j in zip(a, b)]


def engine_ai(p, x):
    import opselect as OS
    a, b = OS.ai_engine_episodes(p, AI_CFG, x)
    return [(int(i), int(j)) for i, j in zip(a, b)]


def engine_gated_starts(t, x, m, s, floor, p):
    """Rule-gated: 09_select_operating_points · 전이와 같은 EngineGateV4(게이트 시점 배경 고정, 고정 상한, 결측 만료), 배포 모델 하나(fold 없음)."""
    import opselect as OS
    op = GATED_CFG
    return [int(i) for i in OS.gated_engine_starts(0, op["kg"], op, t, x, m, s, floor, {0: p}, {0: {-1: BUNDLE / "gated" / "deploy.pt"}}, None)]


def write_expected(mode, d):
    ep = episodes(d.alert)
    t = d.t_end_ms.to_numpy(np.int64)
    rows = [{"start_t_end_ms": int(t[a]), "end_t_end_ms": int(t[b]) if b < len(t) else None,
             "start_utc": pd.to_datetime(t[a], unit="ms").strftime("%Y-%m-%d %H:%M"),
             "end_utc": pd.to_datetime(t[b], unit="ms").strftime("%Y-%m-%d %H:%M") if b < len(t) else None} for a, b in ep]
    pd.DataFrame(rows, columns=["start_t_end_ms", "end_t_end_ms", "start_utc", "end_utc"]).to_csv(BUNDLE / mode / "expected_alerts.csv", index=False)
    return len(rows)


def main(which):
    OUT.mkdir(parents=True, exist_ok=True)
    rep = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    t, x = np.asarray(rep.t, np.int64), np.asarray(rep.x, float)
    vj = OUT / "verify.json"                                   # 한 모드만 다시 돌려도 다른 모드의 결과는 남긴다
    res = json.loads(vj.read_text(encoding="utf-8")) if vj.exists() else {}
    modes = [("always_on_rule", "rule"), ("always_on_classifier", "classifier"), ("gated", "gated")]
    m_e, s_e, p_eng, floor = engine_inputs(t, x)
    for mode, short in modes:
        if which not in ("all", short):
            continue
        t0 = time.time()
        d = run_core(mode, t, x)
        d.to_parquet(OUT / (f"core_ticks_{mode}_window.parquet" if mode != "gated" else "core_ticks_gated.parquet"), index=False)
        core_ep = episodes(d.alert)
        if mode == "gated":
            n_exp = write_expected(mode, d)
            eng_st = engine_gated_starts(t, x, m_e, s_e, floor, p_eng)
            core_st = [a for a, _ in core_ep]
            res[mode] = {"ticks": int(len(d)), "alerts_core": len(core_ep), "alerts_engine": len(eng_st), "starts_identical": eng_st == core_st,
                         "first_differences": [{"core": c, "engine": e} for c, e in zip(core_st, eng_st) if c != e][:5],
                         "operating_point": GATED_CFG, "engine": "engine_v4.EngineGateV4", "expected_alerts_rows": n_exp,
                         "max_alert_days": round(max((b - a) for a, b in core_ep) / 96, 2) if core_ep else 0,
                         "inference_ticks": int(np.isfinite(d.score).sum()), "seconds": round(time.time() - t0, 1)}
            print(mode, json.dumps(res[mode], indent=1), flush=True)
            continue
        if mode == "always_on_rule":
            eng_ep = engine_rule(x, m_e, s_e, floor)
            score_note = None
        else:
            p_core = d.score.to_numpy(float)
            both = np.isfinite(p_core) & np.isfinite(p_eng)
            score_note = {"ticks_with_score_core": int(np.isfinite(p_core).sum()), "ticks_with_score_engine": int(np.isfinite(p_eng).sum()),
                          "max_abs_diff": float(np.abs(p_core[both] - p_eng[both]).max()),
                          "engine_from": "deploy model (seed 0) on z from the onboard C-core background (opselect.zseries)",
                          "episodes_engine_on_core_scores": None}
            eng_ep = engine_ai(p_eng, x)
            eng_ep_core_scores = engine_ai(p_core, x)
            score_note["episodes_engine_on_core_scores"] = {"identical_to_core": eng_ep_core_scores == core_ep, "n": len(eng_ep_core_scores)}
        n_exp = write_expected(mode, d)
        same = core_ep == eng_ep
        diff = [(c, e) for c, e in zip(core_ep, eng_ep) if c != e][:5] if not same else []
        res[mode] = {"ticks": int(len(d)), "alerts_core": len(core_ep), "alerts_engine": len(eng_ep), "episodes_identical": same,
                     "operating_point": RULE_CFG if mode == "always_on_rule" else AI_CFG, "engine": "engine_v4",
                     "first_differences": [{"core": c, "engine": e} for c, e in diff], "expected_alerts_rows": n_exp,
                     "seconds": round(time.time() - t0, 1), "score": score_note}
        print(mode, json.dumps(res[mode], indent=1), flush=True)
    (OUT / "verify.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
