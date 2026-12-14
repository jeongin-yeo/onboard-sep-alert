"""Runs the seed-0 bundles through the Python onboard core over the Metop-C test ticks and stores the per-tick states used by the figures.

Runs the bundles (data/bundles/consecutive/<mode> and data/bundles/final/gated, seed-0 deploy.pt) through onboard_detector.Detector on the
Metop-C test ticks (2019-01-01 .. 2026-09-30, the same 15-min series as the evaluation) and stores, per tick:
  x (count rate, s^-1), m, s (daily log background, dex), rule threshold of the mode, AP state, TCN score where the
  model was actually called (NaN = not evaluated), and for the rule-gated mode the gate state and the z actually fed
  to the network (daily or frozen background).
A fourth run ("gated_nofreeze") uses the same gated tables with the background freeze switched off (counterfactual for
the freeze figure only). Nothing here changes the core or the evaluation.
The rule-gated runs use the deployed v4 bundle (data/bundles/final/gated: unified gap rule, background carry 1 d,
alert expiry 96 ticks, freeze cap 288 ticks), the same tables as the onboard-core checks and the hardware; the two
consecutive always-on runs use data/bundles/consecutive (figure context only, not deployed).
Output: results/core_runs/source_data/core_ticks_<mode>.parquet, results/core_runs/source_data/core_runs_manifest.json
Usage (from sem2/): python code/7_paper/01_core_runs.py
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

HERE = (_EW / "sem2/results/core_runs")
ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))

import poes_io  # noqa: E402
from onboard_detector import classifier as clm, tables as tbm  # noqa: E402
from onboard_detector.actionpoint import ALERT  # noqa: E402
from onboard_detector.step import Detector  # noqa: E402

BUNDLE = (_EW / "sem2/data/bundles/consecutive")
BUNDLES = {"always_on_rule": BUNDLE, "always_on_classifier": BUNDLE, "gated": (_EW / "sem2/data/bundles/final")}   # gated = 배포 묶음(v4)
OUT = HERE / "source_data"
SLOT = "omni_p6"


def series():
    import sweep_full as S
    rep = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    return np.asarray(rep.t, np.int64), np.asarray(rep.x, float)


def run(mode, t, x, freeze=True):
    B = BUNDLES[mode]
    w = poes_io.load_tables(B / mode / "watchpoint_table.yaml", B / mode / f"actionpoint_table_{mode}.yaml")
    tb = tbm.from_tables(w["watchpoint"], w["actionpoint"], mode)
    if not freeze:
        tb.ai_freeze = None
        tb.ai_freeze_max = None                    # v4 표의 고정 상한은 freeze 와 함께만 쓸 수 있음
    clf = None
    if mode != "always_on_rule":
        import tcn
        import torch
        torch.set_num_threads(1)
        net, meta = tcn.load(B / mode / "deploy.pt")
        clf = clm.from_tables(tcn.TorchModel(net), tb, meta)
    det = Detector(tb.channels, tb.ap, tb.bin_ms, tb.nominal, classifier=clf, watchpoints=tb.watchpoints,
                   classifier_inputs=tb.classifier_inputs)
    n = len(t)
    rec = {k: np.full(n, np.nan) for k in ("m", "s", "thr")}
    state = np.empty(n, dtype=object)
    for i in range(n):
        tk = det.step_tick(int(t[i]), {SLOT: float(x[i])})
        c = tk.channels[SLOT]
        rec["m"][i], rec["s"][i], rec["thr"][i] = c.m, c.s, c.threshold
        state[i] = tk.ap.state
    p = np.full(n, np.nan)
    if clf is not None:
        idx = np.searchsorted(t, np.fromiter(clf.probs.keys(), np.int64))
        p[idx] = np.fromiter(clf.probs.values(), float)
    d = pd.DataFrame({"t_end_ms": t, "x": x, **rec, "state": state.astype(str), "score": p})
    d["alert"] = d.state == ALERT
    d["gate_open"] = d.state.isin(["PRE_ALERT", "ALERT"]) if mode == "gated" else False
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t, x = series()
    man = {"ticks": int(len(t)), "period": [str(pd.Timestamp(t[0], unit="ms")), str(pd.Timestamp(t[-1], unit="ms"))],
           "bundles": {}, "core_sha256": poes_io.core_sha256(), "git": poes_io.git_info()}
    for mode, tag, fz in (("always_on_rule", "always_on_rule", True), ("always_on_classifier", "always_on_classifier", True),
                          ("gated", "gated", True), ("gated", "gated_nofreeze", False)):
        t0 = time.time()
        d = run(mode, t, x, fz)
        d.to_parquet(OUT / f"core_ticks_{tag}.parquet", index=False)
        starts = int((d.alert & ~d.alert.shift(fill_value=False)).sum())
        man["bundles"][tag] = {"mode": mode, "freeze": fz, "alerts": starts, "inferred_frac": float(np.isfinite(d.score).mean()),
                               "gate_open_frac": float(d.gate_open.mean()), "seconds": round(time.time() - t0, 1),
                               "bundle": str(BUNDLES[mode].relative_to(ACTA)).replace("\\", "/"),
                               "bundle_manifest_sha256": poes_io.sha256_text(BUNDLES[mode] / mode / "bundle_manifest.json")}
        print(tag, man["bundles"][tag], flush=True)
    (OUT / "core_runs_manifest.json").write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
