"""Build the data file of the alert-review viewer: Metop-C alerts of each mode and background with their TP/FP verdicts (review_data.json).
경보 검토 뷰어 자료. all5 손라벨 기준, Metop03 2019-01-01 ~ 2026-09-30, 시드 0·1·2.
배경 3가지: mad(매일 선형 median + MAD), madlog(log 계수 median + MAD, 그 배경으로 학습한 TCN), freeze(mad + TCN 입력 배경을 게이트 진입 때 고정).
설정 2가지: 진입 = 해제(eq), 진입·해제 분리(split). 모드 4가지: FSM(Rule), always-on AI(TCN), gated 튜닝, gated 병합.
설정값은 모두 소스 OOF 로 고른 값(본 표·eval_model·bg_methods·sweep_freeze 의 selection)을 그대로 읽는다.
경보 판정은 본 표와 같은 손라벨 일대일(±24 h) 채점.
Usage (from sem2/): python code/lib/review_data_base.py   → results/paper/review_1016/review_data.json
events(), verdicts() 는 code/0_data/06_review_labels.py 도 불러 쓴다.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import numpy as np
import pandas as pd
import sweep_full as S
import eval_tables as T
import eval_model as EM
import match
import dataset as dsm

OUT = S.ACTA / "results/paper/review_1016"
TOL = int(match.TOL_H * match.H_MS)
SEEDS = (0, 1, 2)
SETS = {"eq": "entry_eq_release", "split": "split"}
TITLES = {"fsm": "FSM", "ai": "always-on AI", "gated": "gated · 튜닝", "merged": "gated · best 병합"}


def events():
    L = dsm.load_hand_labels("metop03", commit=S.TEST_LABEL)
    out = []
    for _, r in L.iterrows():
        ms = lambda v: int(pd.Timestamp(v).value // 10**6)
        peaks = [ms(p) for p in str(r.peaks).replace(",", ";").replace("|", ";").split(";") if p.strip() and p.strip() != "nan"]
        out.append({"id": int(r.event_id), "start": ms(r.onset), "end": ms(r.end), "peaks": peaks,
                    "unsure": str(r.unsure).lower() == "true", "note": "" if pd.isna(r.note) else str(r.note)})
    return out


def configs(bg, setting):
    """mode -> (cfg, k). 시드 공통 한 조합."""
    st = SETS[setting]
    out = {}
    if bg in ("mad", "freeze"):
        t = pd.read_csv(S.OUT / "tables_1015b.csv")
        z = t[(t.source == "all5") & (t.basis == "hand") & (t["mode"] == "fsm") & (t.setting == st)].iloc[0]
        out["fsm"] = (dict(mode="fsm", gc="", ns=int(z.ns), ne=int(z["ne"]), ms=1, me=1, ts=0.5, te=-1.0), 1.0)
    else:
        z = pd.read_csv(S.ACTA / "results/bg_methods_1016/fsm_selected.csv")
        z = z[(z.method == "madlog") & (z.basis == "hand") & (z.setting == st)].iloc[0]
        out["fsm"] = (dict(mode="fsm", gc="", ns=int(z.ns), ne=int(z["ne"]), ms=1, me=1, ts=0.5, te=-1.0), float(z.k))
    if bg == "freeze":
        sel = json.loads((S.OUT / "freeze_1016_selection.json").read_text(encoding="utf-8"))
        for mode, key in (("ai", "ai"), ("gated", "gated"), ("merged", "gated")):
            c = sel[f"{key}|{st}|{'merged' if mode == 'merged' else 'tuned'}"]
            out[mode] = (c, 1.0)
    else:
        tag = "mad" if bg == "mad" else "v_madlog_W1"
        sel = json.loads((EM.OUT / tag / "selection.json").read_text(encoding="utf-8"))
        for mode, key in (("ai", "ai"), ("gated", "gated"), ("merged", "gated")):
            c = dict(sel[f"{key}|{st}|{'merged' if mode == 'merged' else 'tuned'}"])
            out[mode] = ({kk: v for kk, v in c.items() if kk != "k"}, float(c.get("k", 1.0)))
    return out


def probs(bg, seed, t):
    if bg == "madlog":
        return np.load(EM.OUT / "v_madlog_W1" / f"probs_s{seed}.npz")["p"]
    return S.test_inputs("all5", "hand", seed)[0].p


def verdicts(t, starts, ends, refs, period):
    """본 표 채점과 같은 일대일 매칭. 각 경보: TP / FP(이벤트 안 재경보 · 늦은 첫 경보 · 이벤트 밖)."""
    keep = (t[starts] > period[0]) & (t[starts] <= period[1])
    on = refs.onset_ms.to_numpy(dtype=np.int64); off = refs.end_ms.to_numpy(dtype=float); ids = refs.ref_id.to_numpy(dtype=int)
    idx = np.flatnonzero(keep)
    pairs = match.match_onsets(t[starts[idx]], on, TOL)
    matched_events = {ids[j] for j in pairs.values()}
    out = []
    n = len(t)
    for k, (a, b) in enumerate(zip(starts, ends)):
        ta = int(t[a]); tb = int(t[min(b, n - 1)])
        inside = [int(ids[j]) for j in range(len(on)) if on[j] <= ta <= off[j]]
        if not keep[k]:
            v, why, ref = "구간 밖", "", None
        else:
            pos = int(np.flatnonzero(idx == k)[0])
            if pos in pairs:
                v, why, ref = "TP", "", int(ids[pairs[pos]])
            elif inside and any(i in matched_events for i in inside):
                v, why, ref = "FP", "이벤트 안 재경보", None
            elif inside:
                v, why, ref = "FP", "늦은 첫 경보(±24 h 밖)", None
            else:
                v, why, ref = "FP", "이벤트 밖", None
        out.append({"id": k + 1, "start": ta, "end": tb, "openEnd": bool(b >= n), "verdict": v, "reason": why,
                    "inside": inside, "ref": ref})
    return out


def main():
    import torch, tcn
    import sweep_freeze as SF, freeze_engine as E, freeze_bg as Z
    torch.set_num_threads(8)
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
    prm, _ = S.param_of("all5", "hand")
    for bg in ("mad", "madlog", "freeze"):
        b = bgs["madlog" if bg == "madlog" else "mad"]
        method = "madlog" if bg == "madlog" else "mad"
        for seed in SEEDS:
            p = probs(bg, seed, t)
            pkey = f"{'madlog' if bg == 'madlog' else 'mad'}_seed{seed}"
            P[pkey] = [None if not np.isfinite(v) else round(float(v), 4) for v in p]
            runs.append({"key": f"{bg}_seed{seed}", "bg": bg, "seed": seed})
            prov = None
            if bg == "freeze":
                md, sd = Z.bg(t, x, prm.bg_window_days)
                dep = tcn.load(S.tr7.ckpt_dir("all5", "C1", S.model_tag("all5", "hand")) / f"seed{seed}" / "deploy.pt")[0]
            for setting in SETS:
                modes = []
                for mode, (c, k) in configs(bg, setting).items():
                    rep = S.Replay(t, x, EM.thr(b["m"], b["s"], k, method), p)
                    if bg == "freeze" and mode != "fsm":
                        prov = E.Provider(rep, md, sd, SF.infer_fn(dep))
                        a, e, _ = E.Engine(rep, prov, c).run()
                    else:
                        a, e, _ = S.run_cfg(rep, c)
                    a, e = np.asarray(a, dtype=int), np.asarray(e, dtype=int)
                    te = c["ts"] if c["te"] < 0 else c["te"]
                    cfg = {"k": k, "N_start": c["ns"], "N_end": c["ne"]} if mode == "fsm" else \
                          {"M_start": c["ms"], "M_end": c["me"], "tau_start": c["ts"], "tau_end": te} | ({"gate_k": k, "gated_N": c["ns"]} if mode != "ai" else {})
                    modes.append({"key": mode, "title": TITLES[mode], "cfg": cfg, "alerts": verdicts(t, a, e, hand, period)})
                run_data[f"{bg}_seed{seed}_{setting}"] = {"key": f"{bg}_seed{seed}", "bg": bg, "seed": seed, "W": 1, "modes": modes,
                                                          "pkey": pkey, "fsm_k": configs(bg, setting)["fsm"][1], "probability_available": True}
            print(bg, seed, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review_data.json").write_text(json.dumps({"COMMON": C, "RUNS": runs, "RUN_DATA": run_data, "PROBS": P}, ensure_ascii=False,
                                                     separators=(",", ":")), encoding="utf-8")
    print("saved", OUT / "review_data.json")


if __name__ == "__main__":
    main()
