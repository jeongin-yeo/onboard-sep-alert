"""Run the onboard core (onboard_detector) tick by tick over the Metop03 test period and compare its alerts with the evaluation engine.

탑재 코어(onboard_detector) 폐루프 = 평가 엔진 대조(연속 지속 운용점, Jetson 에 싣기 전 확인).
Metop03 2019-01-01 ~ 2026-09-30 전 구간을 코어 Detector 로 tick 마다 돌리고(log 배경·log z·입력 길이·게이트 시점 배경 고정),
같은 설정의 평가 엔진(sweep_full.run_cfg, freeze_engine_gate.EngineGate) 경보 진입·해제 tick 과 비교한다.
설정은 저장된 선택 결과(소스 OOF 선택, 시드 0 배포 모델)에서 읽는다. always-on AI 는 확률도 tick 마다 비교한다(평가 npz 와 최대 차이).
Usage (from sem2/): python code/5_deploy/04_verify_core.py fsm | ai | gated [tag] [seed]
       (tag 기본: ai v_madlog_W1_win40, gated v_madlog_W1_win27 — 최종 40 tick 모델은 tag 에 v_madlog_W1_win40 을 준다)
Output: results/eval_1015/verify_core_1017/<mode>_<tag>.json
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json, sys, time
import numpy as np
import pandas as pd
import sweep_full as S
import eval_model as EM
import sweep_freeze as SF
import freeze_engine_gate as E2
from onboard_detector.step import Detector, ChannelParams
from onboard_detector.actionpoint import ALERT
from onboard_detector import classifier as clm

OUT = EM.OUT / "verify_core_1017"
CH = "omni_p6"
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0


def pick(mode, tag):
    if mode == "fsm":
        d = pd.read_csv(EM.OUT / "criteria_1016.csv")
        d = d[(d.bg == "madlog") & (d["mode"] == "fsm")]
    elif mode == "ai":
        d = pd.read_csv(EM.OUT / "criteria_win_1016.csv")
        d = d[(d.tag == tag) & (d["mode"] == "ai")]
    else:
        d = pd.read_csv(EM.OUT / f"freeze_gate_1016_{tag[2:]}" / "criteria_rows.csv")
    r = d[(d.setting == "split") & (d.criterion == "f1") & (d["where"] == "test") & (d.seed.isin([SEED, -1]))].iloc[0]
    c = dict(mode=mode, gc="latch" if mode == "gated" else "", ns=int(r.ns), ne=int(r["ne"]), ms=int(r.ms), me=int(r.me),
             ts=float(r.ts), te=float(r.te))
    return c, float(r.k)


def episodes_core(t, x, c, k, model, meta, freeze):
    fl = EM.floor()
    ap, hyst, te = E2.E.make_ap(c) if c["mode"] != "fsm" else (None, False, None)
    from onboard_detector.actionpoint import APConfig
    if c["mode"] == "fsm":
        ap = APConfig(mode="always_on_rule", gate_n=c["ns"], alert_m=c["ms"], release_n=c["ne"])
    chans = {CH: ChannelParams(1.0, k, fl, 1, "log10")}
    clf = None
    if c["mode"] != "fsm":
        clf = clm.ClassifierWrapper(model=model, channels=[CH], tau=c["ts"], window_len=int(meta.get("window_len", 14)),
                                    space="log10", floors={CH: fl}, freeze=freeze)
    det = Detector(chans, ap, S.BIN, 450, classifier=clf, watchpoints=[CH], classifier_inputs=[CH])
    starts, ends, prev = [], [], None
    for i in range(len(t)):
        tk = det.step_tick(int(t[i]), {CH: float(x[i])})
        st = tk.ap.state
        if st == ALERT and prev != ALERT:
            starts.append(i)
        if "ALERT_CLEARED" in tk.ap.events:
            ends.append(i)
        prev = st
    if len(ends) < len(starts):
        ends.append(len(t))
    return np.asarray(starts), np.asarray(ends), (clf.probs if clf is not None else {})


def main(mode, tag):
    import torch, tcn
    torch.set_num_threads(1)
    t0 = time.time()
    c, k = pick(mode, tag)
    rep0 = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    t, x = rep0.t, rep0.x
    m, s = EM.bg("metop03", "madlog", 1)
    spec = S.ACTA / "results/training_full_1015/all5" / tag[2:] if mode != "fsm" else None
    model = meta = None
    p = np.full(len(t), np.nan)
    if mode != "fsm":
        net, meta = tcn.load(spec / f"seed{SEED}" / "deploy.pt")
        model = tcn.TorchModel(net)
        p = EM.test_probs(tag, str(spec), "all5", "madlog", 1, SEED)
    rep = S.Replay(t, x, EM.thr(m, s, k, "madlog"), p)
    if mode == "gated":
        E2.set_window(int(meta.get("window_len", 14)))
        prov = E2.ProviderLog(rep, m, s, SF.infer_fn(net), EM.floor())
        a_e, b_e, _ = E2.EngineGate(rep, prov, c).run()
    else:
        a_e, b_e, _ = S.run_cfg(rep, c)
    a_c, b_c, probs = episodes_core(t, x, c, k, model, meta, "gate_open" if mode == "gated" else None)
    res = {"mode": mode, "tag": tag, "config": c, "k": k, "n_ticks": int(len(t)),
           "eval_alerts": int(len(a_e)), "core_alerts": int(len(a_c)),
           "same_starts": bool(len(a_e) == len(a_c) and np.array_equal(a_e, a_c)),
           "same_ends": bool(len(b_e) == len(b_c) and np.array_equal(np.minimum(b_e, len(t)), np.minimum(b_c, len(t))))}
    if not (res["same_starts"] and res["same_ends"]):
        se, sc = set(map(int, a_e)), set(map(int, a_c))
        res["only_eval_starts"] = sorted(se - sc)[:20]
        res["only_core_starts"] = sorted(sc - se)[:20]
    if probs and mode == "ai":                        # always-on: 매일 배경 확률은 평가 npz 와 같아야 한다
        idx = np.searchsorted(t, np.fromiter(probs.keys(), np.int64))
        pc = np.fromiter(probs.values(), float)
        ok = np.isfinite(p[idx])
        res["prob_max_abs_diff"] = float(np.max(np.abs(pc[ok] - p[idx][ok]))) if ok.any() else None
        res["prob_core_only"] = int((~ok).sum())
    res["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{mode}_{tag}{'' if SEED == 0 else f'_s{SEED}'}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    md = sys.argv[1]
    main(md, sys.argv[2] if len(sys.argv) > 2 else {"fsm": "madlog", "ai": "v_madlog_W1_win40", "gated": "v_madlog_W1_win27"}[md])
