"""Build the alert-review viewer data (review_data.json) for the final operating points of the three detectors on the Metop03 test period.

경보 검토 뷰어 자료, 최종 운용점판(입력 길이 40 tick, 진입·해제 분리 설정 하나).
code/lib/review_data_base.py 와 같은 형식. 판은 하나:
  final  최종: FSM madlog, always-on AI madlog 40 tick, gated madlog 40 tick + 게이트 시점 배경 고정(고정 포함 재선택)
설정값은 모두 소스 OOF 선택(F1 최대, 시드 공통 한 조합)을 저장된 선택 결과에서 읽는다. 경보 판정은 본 표와 같은 손라벨 일대일(±24 h).
P(event)는 배포 모델의 매일 배경 확률(gated 의 고정 구간 확률은 경보 판정에만 쓰이고 그림에는 매일 배경 확률을 그린다).
Usage (from sem2/): python code/0_data/06_review_labels.py [gated_tag]   (기본 v_madlog_W1_win40)
Output: results/paper/review_1017/review_data.json
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json, sys
import numpy as np
import pandas as pd
import sweep_full as S
import eval_tables as T
import eval_model as EM
import sweep_freeze as SF
import freeze_engine_gate as E2
from review_data_base import events, verdicts

OUT = S.ACTA / "results/paper/review_1017"
SEEDS = (0, 1, 2)
TITLES = {"fsm": "FSM", "ai": "always-on AI", "gated": "gated"}


def sel_rows(path, **q):
    d = pd.read_csv(path)
    for k, v in q.items():
        d = d[d[k] == v]
    return d[(d.setting == "split") & (d.criterion == "f1") & (d["where"] == "test") & (d.scoring == "h")]


def cfg(r, mode):
    return dict(mode=mode, gc="latch" if mode == "gated" else "", ns=int(r.ns), ne=int(r["ne"]), ms=int(r.ms), me=int(r.me),
                ts=float(r.ts), te=float(r.te)), float(r.k)


def plan(gated_tag):
    c16, cw = EM.OUT / "criteria_1016.csv", EM.OUT / "criteria_win_1016.csv"
    fz = EM.OUT / f"freeze_gate_1016_{gated_tag[2:]}" / "criteria_rows.csv"
    return {
        "final": {"method": "madlog", "probs": ("v_madlog_W1_win40", "results/training_full_1015/all5/madlog_W1_win40"),
                  "modes": [("fsm", sel_rows(c16, bg="madlog", mode="fsm"), None),
                            ("ai", sel_rows(cw, tag="v_madlog_W1_win40", mode="ai"), None),
                            ("gated", sel_rows(fz), (gated_tag, f"results/training_full_1015/all5/{gated_tag[2:]}"))]},
        # 07_labels_table 은 final 판정만 읽는다. 뷰어의 배경 그림에는 mad 배경(median + MAD)도 함께 넣는다(main() 안의 bgs).
    }


def main(gated_tag):
    import torch, tcn
    torch.set_num_threads(4)
    t, x = S.test_raw()[:2]
    period = T.test_period()
    refs = S.tr8.reference_sets(S.TEST_LABEL, S.BIN)[0]
    hand, _ = S.prepare_refs(refs["hand_labels"], period)
    bgs = {}
    for name, method in (("mad", "mad"), ("madlog", "madlog")):
        m, s = EM.bg("metop03", method, 1)
        bgs[name] = {"m": m, "s": s, "log": method in EM.LOG_METHODS}
    C = {"t0": int(t[0]), "dt": int(S.BIN), "raw": [None if not np.isfinite(v) else round(float(v), 4) for v in x],
         "events": events(), "start": int(period[0]), "end": int(period[1]),
         "background": {k: {"m": [None if not np.isfinite(v) else round(float(v), 5) for v in b["m"]],
                            "s": [None if not np.isfinite(v) else round(float(v), 5) for v in b["s"]], "log": b["log"]} for k, b in bgs.items()},
         "floor": EM.floor(), "goes": None}
    runs, run_data, P = [], {}, {}
    for bg, pl in plan(gated_tag).items():
        method = pl["method"]
        m, s = EM.bg("metop03", method, 1)
        for seed in SEEDS:
            p = EM.test_probs(*pl["probs"], "all5", method, 1, seed)
            pkey = f"{bg}_seed{seed}"
            P[pkey] = [None if not np.isfinite(v) else round(float(v), 4) for v in p]
            runs.append({"key": pkey, "bg": bg, "seed": seed})
            modes, fsm_k = [], None
            for mode, rows, freeze in pl["modes"]:
                r = rows[rows.seed.isin([seed, -1])].iloc[0]
                c, k = cfg(r, mode)
                pm = EM.test_probs(freeze[0], freeze[1], "all5", method, 1, seed) if freeze is not None else p   # gated 모델의 확률
                rep = S.Replay(t, x, EM.thr(m, s, k, method), pm)
                if freeze is not None:
                    dep, meta = tcn.load(S.ACTA / freeze[1] / f"seed{seed}" / "deploy.pt")
                    E2.set_window(int(meta.get("window_len", 14)))
                    a, e, _ = E2.EngineGate(rep, E2.ProviderLog(rep, m, s, SF.infer_fn(dep), EM.floor()), c).run()
                else:
                    a, e, _ = S.run_cfg(rep, c)
                a, e = np.asarray(a, dtype=int), np.asarray(e, dtype=int)
                te = c["ts"] if c["te"] < 0 else c["te"]
                if mode == "fsm":
                    fsm_k = k
                    cf = {"k": k, "N_start": c["ns"], "N_end": c["ne"]}
                else:
                    cf = {"M_start": c["ms"], "M_end": c["me"], "tau_start": c["ts"], "tau_end": te} | \
                         ({"gate_k": k, "gated_N": c["ns"]} | ({"배경 고정": "게이트 시점"} if freeze else {}) if mode == "gated" else {})
                al = verdicts(t, a, e, hand, period)
                tp = sum(v["verdict"] == "TP" for v in al); fp = sum(v["verdict"] == "FP" for v in al)
                assert (tp, fp) == (int(r.tp), int(r.fp)), (bg, seed, mode, tp, fp, r.tp, r.fp)     # 본 표 TP·FP 와 같아야 한다
                modes.append({"key": mode, "title": TITLES[mode], "cfg": cf, "alerts": al})
            run_data[f"{pkey}_split"] = {"key": pkey, "bg": bg, "seed": seed, "W": 1, "modes": modes, "pkey": pkey,
                                         "fsm_k": fsm_k, "probability_available": True}
            print(bg, seed, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review_data.json").write_text(json.dumps({"COMMON": C, "RUNS": runs, "RUN_DATA": run_data, "PROBS": P}, ensure_ascii=False,
                                                     separators=(",", ":")), encoding="utf-8")
    print("saved", OUT / "review_data.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v_madlog_W1_win40")
