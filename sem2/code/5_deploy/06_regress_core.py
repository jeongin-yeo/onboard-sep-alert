"""Regression check of the Python onboard core: rerun five operating points and compare every tick with stored reference parquet files.

파이썬 탑재 코어(onboard_detector) 회귀 확인: 최소 여유 D·배경 최소 비율·이월 칸이 있는 코어가 다섯 운용점에서
기준 출력(기준 parquet)과 tick 마다 같은지. 표에 그 칸이 없으면 기본값(0, 0.75, 0)이라 같아야 한다.
통과 조건: m·s·임계·상태는 값이 정확히 같고, TCN 점수는 최대 절대 차 ≤ 1e-6.
기준: 연속형 3 모드 results/core_runs/source_data/core_ticks_<mode>.parquet, 창 2 모드 results/core_window_1107/core_ticks_<mode>_window.parquet
      (뒤의 것은 code/5_deploy/05_verify_window.py 가 쓴다).
Usage (from sem2/): python code/5_deploy/06_regress_core.py [mode ...]   → results/core_regress_1118/<mode>.json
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
from onboard_detector.step import Detector  # noqa: E402

OUT = ACTA / "results" / "core_regress_1118"
SLOT = "omni_p6"
REF = ((_EW / "sem2/results/core_runs/source_data"))
REF_W = ACTA / "results" / "core_window_1107"
MODES = {  # 이름: (묶음 폴더, 묶음 안 모드, 기준 parquet)
    "always_on_rule": ((_EW / "sem2/data/bundles/consecutive"), "always_on_rule", REF / "core_ticks_always_on_rule.parquet"),
    "always_on_classifier": ((_EW / "sem2/data/bundles/consecutive"), "always_on_classifier", REF / "core_ticks_always_on_classifier.parquet"),
    "gated": ((_EW / "sem2/data/bundles/consecutive"), "gated", REF / "core_ticks_gated.parquet"),
    "always_on_rule_window": ((_EW / "sem2/data/bundles/final"), "always_on_rule", REF_W / "core_ticks_always_on_rule_window.parquet"),
    "always_on_classifier_window": ((_EW / "sem2/data/bundles/final"), "always_on_classifier", REF_W / "core_ticks_always_on_classifier_window.parquet"),
}


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))


def run(name):
    bundle, mode, ref = MODES[name]
    r = pd.read_parquet(ref)
    t, x = r.t_end_ms.to_numpy(np.int64), r.x.to_numpy(float)
    w = poes_io.load_tables(bundle / mode / "watchpoint_table.yaml", bundle / mode / f"actionpoint_table_{mode}.yaml")
    tb = tbm.from_tables(w["watchpoint"], w["actionpoint"], mode)
    clf = None
    if mode != "always_on_rule":
        import tcn
        import torch
        torch.set_num_threads(4)
        net, meta = tcn.load(bundle / mode / "deploy.pt")
        clf = clm.from_tables(tcn.TorchModel(net), tb, meta)
    det = Detector(tb.channels, tb.ap, tb.bin_ms, tb.nominal, classifier=clf, watchpoints=tb.watchpoints, classifier_inputs=tb.classifier_inputs)
    n = len(t)
    m, s, thr = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    state = np.empty(n, dtype=object)
    t0 = time.time()
    for i in range(n):
        tk = det.step_tick(int(t[i]), {SLOT: float(x[i])})
        c = tk.channels[SLOT]
        m[i], s[i], thr[i] = c.m, c.s, c.threshold
        state[i] = tk.ap.state
    p = np.full(n, np.nan)
    if clf is not None:
        idx = np.searchsorted(t, np.fromiter(clf.probs.keys(), np.int64))
        p[idx] = np.fromiter(clf.probs.values(), float)
    res = {"mode": name, "ticks": n, "minutes": round((time.time() - t0) / 60, 1),
           "m_diff": same(m, r.m), "s_diff": same(s, r.s), "thr_diff": same(thr, r.thr),
           "state_diff": int(np.sum(state.astype(str) != r.state.astype(str).to_numpy())),
           "score_diff": same(p, r.score), "score_maxabs": float(np.nanmax(np.abs(p - r.score.to_numpy(float)))) if clf is not None else 0.0,
           "tcn_calls": int(np.isfinite(p).sum())}
    res["pass"] = all(res[k] == 0 for k in ("m_diff", "s_diff", "thr_diff", "state_diff")) and res["score_maxabs"] <= 1e-6
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res, flush=True)
    return res


if __name__ == "__main__":
    for nm in (sys.argv[1:] or list(MODES)):
        run(nm)
