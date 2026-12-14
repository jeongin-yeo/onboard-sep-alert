"""Split the alert delay of each true-positive alert on the Metop03 test period into two parts for the three final operating points.

경보 지연 분해, 최종 운용점. 질문: 지연이 어디서 생기나.
TP 경보마다 지연 = 경보 진입 시각 − 손라벨 onset(본 표 d1 과 같은 정의, onset_raw)을 두 구간으로 나눈다.
  FSM            ① onset → 진입한 연속 구간의 첫 tick(규칙이 처음 넘은 tick) ② 그 tick → 진입(N_start 연속 채우기)
  always-on AI   ① onset → 진입한 연속 구간의 첫 tick(p ≥ τ_start 처음) ② 그 tick → 진입(M_start 연속)
  gated          ① onset → 게이트가 열린 tick ② 게이트 → 진입(AI 가 M_start 연속 양성)
연속 구간의 첫 tick: 진입 tick 에서 거슬러 올라가 그 조건이 참인 tick 이 끊김 없이(결측 tick 은 건너뜀) 이어지는 처음.
음수는 onset 보다 먼저 조건이 참이 된 경우(손라벨 onset 은 "살짝 앞에" 찍는 규칙이라 드묾). 설정은 소스 OOF 선택(F1 최대, 분리).
Usage (from sem2/): python code/4_test/03_delay.py
Output: results/eval_1015/delay_1018.csv(경보별), delay_summary_1018.csv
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
import sweep_freeze as SF
import freeze_engine_gate as E2
import match
from bootstrap import rows as sel_rows, cfg_of

H = 3_600_000


def run_start(ok, valid, a):
    """a 에서 거슬러 올라가 ok 가 끊김 없이(결측 tick 건너뜀) 이어지는 첫 tick."""
    i = a
    j = a - 1
    while j >= 0:
        if not valid[j]:
            j -= 1
            continue
        if not ok[j]:
            break
        i = j
        j -= 1
    return i


def ops():
    c16, cw = EM.OUT / "criteria_1016.csv", EM.OUT / "criteria_win_1016.csv"
    fz = EM.OUT / "freeze_gate_1016_madlog_W1_win40" / "criteria_rows.csv"
    spec = "results/training_full_1015/all5/madlog_W1_win40"
    return [("FSM madlog", "fsm", None, False, sel_rows(c16, bg="madlog", mode="fsm")),
            ("always-on AI madlog 40", "ai", ("v_madlog_W1_win40", spec), False, sel_rows(cw, tag="v_madlog_W1_win40", mode="ai")),
            ("gated madlog 40 + 게이트 시점 고정", "gated", ("v_madlog_W1_win40", spec), True, sel_rows(fz))]


def main():
    import tcn
    rep0 = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    t, x = rep0.t, rep0.x
    m, s = EM.bg("metop03", "madlog", 1)
    out = []
    for name, mode, ts_, freeze, sel in ops():
        for seed in (0, 1, 2):
            r = sel[sel.seed.isin([seed, -1])].iloc[0]
            c, k = cfg_of(r, mode)
            p = EM.test_probs(*ts_, "all5", "madlog", 1, seed) if ts_ else np.full(len(t), np.nan)
            rep = S.Replay(t, x, EM.thr(m, s, k, "madlog"), p)
            (_, hand, exh, _, _, period), = T.test_parts("all5", "hand", seed, rep=rep)
            if freeze:
                dep, meta = tcn.load(S.ACTA / ts_[1] / f"seed{seed}" / "deploy.pt")
                E2.set_window(int(meta.get("window_len", 14)))
                a_, b_, gates = E2.EngineGate(rep, E2.ProviderLog(rep, m, s, SF.infer_fn(dep), EM.floor()), c).run()
            else:
                a_, b_, gates = S.run_cfg(rep, c)
            times = t[a_]
            keep = (times > period[0]) & (times <= period[1])
            for e in exh:
                keep &= np.abs(times - e) > match.TOL_H * match.H_MS
            idx = np.flatnonzero(keep)
            on = hand.onset_ms.to_numpy(dtype=np.int64)
            raw = hand.onset_raw_ms.to_numpy(dtype=float) if "onset_raw_ms" in hand else on
            pairs = match.match_onsets(times[idx], on, int(match.TOL_H * match.H_MS))
            g_open = np.array(sorted(g for g, _ in gates)) if mode == "gated" else None
            for i, j in pairs.items():
                a = int(a_[idx[i]])
                if mode == "fsm":
                    first = run_start(rep.rule_yes, np.isfinite(x) & np.isfinite(rep.threshold), a)
                elif mode == "ai":
                    first = run_start(np.isfinite(p) & (p >= c["ts"]), np.isfinite(p), a)
                else:
                    first = int(g_open[np.searchsorted(g_open, a, side="right") - 1])
                out.append({"op": name, "mode": mode, "seed": seed, "event": int(hand.ref_id.iloc[j]),
                            "small": bool(hand.small.iloc[j]) if "small" in hand else None,
                            "delay_h": (t[a] - raw[j]) / H, "part1_h": (t[first] - raw[j]) / H, "part2_h": (t[a] - t[first]) / H})
    d = pd.DataFrame(out)
    d.to_csv(EM.OUT / "delay_1018.csv", index=False)
    q = lambda v: v.quantile(0.75)
    q.__name__ = "q75"
    sm = d.groupby("op", sort=False)[["delay_h", "part1_h", "part2_h"]].agg(["median", q]).round(2)
    sm.columns = [f"{a}_{b}" for a, b in sm.columns]
    sm["n_tp"] = d.groupby("op", sort=False).size() / 3
    sm.to_csv(EM.OUT / "delay_summary_1018.csv")
    print(sm.to_string())


if __name__ == "__main__":
    main()
