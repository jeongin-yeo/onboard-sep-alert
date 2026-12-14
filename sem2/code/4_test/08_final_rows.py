"""Collect the main-table rows (development OOF and Metop03 test) of the three final operating points into results/eval_1015/final_rows_1019.csv.

최종 운용점의 본 표 행(채점: s 채점은 다시 매칭, 채점별 TP/FP/FN 수, 실제 추론 비율 infer 포함).
always-on rule(madlog W1, 소스 OOF 선택)과 always-on TCN(madlog 40 tick)은 저장된 F1 최대 선택 설정을 그대로 읽어 여기서 평가하고,
rule-gated TCN 은 게이트 시점 고정 재선택(code/lib/sweep_freeze.py final)의 criteria_rows.csv 를 그대로 붙인다(같은 채점으로 이미 계산된 줄).
Usage (from sem2/): python code/4_test/08_final_rows.py
Output: results/eval_1015/final_rows_1019.csv
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import numpy as np
import pandas as pd
import sweep_full as S
import eval_model as EM
import eval_tables as T

OUT = EM.OUT / "final_rows_1019.csv"
TAG, SPEC = "v_madlog_W1_win40", "results/training_full_1015/all5/madlog_W1_win40"


def pick(path, **q):
    d = pd.read_csv(path)
    for k, v in q.items():
        d = d[d[k] == v]
    return d[(d.setting == "split") & (d.criterion == "f1") & (d["where"] == "test") & (d.scoring == "h")]


def cfg(r, mode):
    return dict(mode=mode, gc="", ns=int(r.ns), ne=int(r["ne"]), ms=int(r.ms), me=int(r.me), ts=float(r.ts), te=float(r.te)), float(r.k)


def main():
    rows = []
    fsm = pick(EM.OUT / "criteria_1016.csv", bg="madlog", mode="fsm").iloc[0]
    c, k = cfg(fsm, "fsm")
    src = EM.src_parts("all5", "madlog", 1, k, None)
    rep0 = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    m, s = EM.bg("metop03", "madlog", 1)
    tst = T.test_parts("all5", "hand", 0, rep=S.Replay(rep0.t, rep0.x, EM.thr(m, s, k, "madlog"), np.full(len(rep0.t), np.nan)))
    rows += [{**r, "op": "always-on rule", "k": k} for r in T.rows_for("all5", "hand", -1, "split", "fsm", c, src, tst)]
    ai = pick(EM.OUT / "criteria_win_1016.csv", tag=TAG, mode="ai")
    for seed in (0, 1, 2):
        c, k = cfg(ai[ai.seed == seed].iloc[0], "ai")
        oof = pd.read_parquet(EM.roots(SPEC, "all5", seed)[0])
        rows += [{**r, "op": "always-on TCN", "k": k} for r in T.rows_for("all5", "hand", seed, "split", "ai", c,
                                                                          EM.src_parts("all5", "madlog", 1, k, oof),
                                                                          EM.test_parts(TAG, SPEC, "all5", "madlog", 1, k, seed))]
        print("ai", seed, flush=True)
    g = pd.read_csv(EM.OUT / "freeze_gate_1016_madlog_W1_win40" / "criteria_rows.csv")
    g = g[(g.setting == "split") & (g.criterion == "f1")].assign(op="rule-gated TCN")
    d = pd.concat([pd.DataFrame(rows), g], ignore_index=True)
    d.to_csv(OUT, index=False)
    t = d[d["where"] == "test"].groupby(["op", "scoring"])[["f1", "pod", "far", "n_tp", "n_fp", "n_fn", "call", "infer", "d1"]].mean().round(3)
    print(t.to_string())


if __name__ == "__main__":
    main()
