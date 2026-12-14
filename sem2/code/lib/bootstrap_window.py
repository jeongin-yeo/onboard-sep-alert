"""Month-block bootstrap 95% intervals for the window-persistence (k-of-N) Rule and always-on TCN operating points on Metop-C (CSV tables out).

창 지속(최근 창 중 비율) 운용점의 95 % 구간 — 원고 표 3 의 Rule·상시 TCN 창 지속 행에 bootstrap.py 와 같은 구간을 붙인다.
방법은 bootstrap.py 그대로: Metop-C 2019-01 ~ 2026-09 의 93 달을 복원 추출(B = 2000, rng 시드 0 → 같은 표본 달), 이벤트(TP·FN)는 손라벨
onset 의 달, FP 는 경보 시작의 달. 시드 3개는 같은 표본 달로 평균. 같은 표본 달이라 기존 행과 쌍 차이도 낸다.
경보: kofn_tcn 엔진, 운용점은 results/operating_points.json 에서 읽는다(Rule = 진입 창 T 중 비율 q 이상·해제 창 Te 중 qe 이하;
상시 TCN = 확률 ts 이상이 T 중 q 이상·te 초과가 Te 중 qe 이하), 채점은 OV.score_arrays 와 같은 걸름(시험 기간, 제외 구간 ±24 h)과
match.match_onsets. 점 추정이 원고(시험 라벨 v2 기준 .903, .943)와 같은지 확인한다. 비교 행(Rule 연속형, Rule-gated TCN)은
bootstrap.outcomes 를 그대로 불러 같은 표본 달로 다시 계산.
Usage (from sem2/): python code/lib/bootstrap_window.py
Output: results/kofn_tcn_1107/bootstrap_window_1109.csv, bootstrap_window_diff_1109.csv
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA)); sys.path.insert(0, str((_EW / "sem2/code/lib")))
import bootstrap as BS  # noqa: E402
import eval_model as EM  # noqa: E402
import kofn_rule as K10  # noqa: E402
import kofn_tcn as KT  # noqa: E402
import match  # noqa: E402

import json as _json  # noqa: E402
_OPS = _json.loads((_EW / "sem2/results/operating_points.json").read_text(encoding="utf-8"))   # 배포 운용점(숫자를 여기 적지 않음)
RULE_W = {k: _OPS["rule"][k] for k in ("k", "T", "q", "Te", "qe")}
TCN_W = {k: _OPS["ai"][k] for k in ("ts", "T", "q", "te", "Te", "qe")}
TOL = int(match.TOL_H * match.H_MS)


def outcome(rep, starts, hand, ex, period):
    times = rep.t[starts]
    keep = (times > period[0]) & (times <= period[1])
    for e in ex:
        keep &= np.abs(times - e) > TOL
    times = times[keep]
    on = hand.onset_ms.to_numpy(dtype=np.int64)
    pairs = match.match_onsets(times, on, TOL)
    hit = np.zeros(len(on), bool); hit[list(pairs.values())] = True
    return on, hit, times[[i for i in range(len(times)) if i not in pairs]]


def rule_w():
    parts = KT.load_parts("test")
    rep, hand, ex, period, m, s = parts[0][0]
    c = RULE_W
    thr = np.where(np.isfinite(m), np.maximum(10 ** (m + c["k"] * np.maximum(s, 0)), EM.floor()), np.nan)
    n, ne = c["T"] // 15, c["Te"] // 15
    valid = np.isfinite(rep.x) & np.isfinite(thr)
    a, _ = K10.run_kofn(rep.x, thr, K10.roll(valid, n), K10.roll(valid & (rep.x >= thr), n), n, c["q"], ne, c["qe"])
    o = outcome(rep, a, hand, ex, period)
    return [(*o, np.nan)] * 3                                   # 규칙은 시드와 무관


def tcn_w():
    parts = KT.load_parts("test")
    per = []
    for seed in KT.SEEDS:
        rep, hand, ex, period, m, s = parts[seed][0]
        valid = np.isfinite(rep.p)
        e = KT.cond(valid, rep.p >= TCN_W["ts"], TCN_W["T"], TCN_W["q"])
        r = KT.cond_release(valid, rep.p > TCN_W["te"], TCN_W["Te"], TCN_W["qe"])
        a, _, _ = KT.run_ai(e, r, len(rep.p))
        per.append((*outcome(rep, a, hand, ex, period), np.nan))
    return per


def main():
    rng = np.random.default_rng(0)                              # bootstrap.py 와 같은 표본 달
    months = pd.period_range("2019-01", "2026-09", freq="M").astype(str).to_numpy()
    M = len(months)
    draws = rng.integers(0, M, size=(BS.B, M))
    W = np.zeros((BS.B, M)); np.add.at(W, (np.repeat(np.arange(BS.B), M), draws.ravel()), 1)
    ops = {"Rule, window": rule_w(), "TCN, window": tcn_w()}
    for name, mode, method, tagspec, freeze, sel in BS.ops("v_madlog_W1_win40"):
        if name in ("FSM madlog", "gated madlog 40 + 게이트 시점 고정"):
            ops[{"FSM madlog": "Rule, consecutive"}.get(name, "Rule-gated TCN")] = BS.outcomes(name, mode, method, tagspec, freeze, sel)
    res, boot = [], {}
    for name, per in ops.items():
        f1s, pods, fars, pt = [], [], [], []
        for on, hit, fp_t, _ in per:
            tp_m = np.bincount(BS.month_idx(on[hit], months), minlength=M)
            fn_m = np.bincount(BS.month_idx(on[~hit], months), minlength=M)
            fp_m = np.bincount(BS.month_idx(fp_t, months), minlength=M)
            TP, FN, FP = W @ tp_m, W @ fn_m, W @ fp_m
            with np.errstate(invalid="ignore", divide="ignore"):
                f1s.append(np.where(2 * TP + FP + FN > 0, 2 * TP / (2 * TP + FP + FN), np.nan))
                pods.append(np.where(TP + FN > 0, TP / (TP + FN), np.nan))
                fars.append(np.where(TP + FP > 0, FP / (TP + FP), np.nan))
            tp, fn, fp = tp_m.sum(), fn_m.sum(), fp_m.sum()
            pt.append((2 * tp / (2 * tp + fp + fn), tp / (tp + fn), fp / (tp + fp)))
        b = (np.mean(f1s, 0), np.mean(pods, 0), np.mean(fars, 0))
        p = np.mean(pt, 0)
        boot[name] = (*b, p)
        row = {"op": name, "f1": p[0], "pod": p[1], "far": p[2]}
        for k, v in zip(("f1", "pod", "far"), b):
            row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(v, [2.5, 97.5])
        res.append(row)
        print(name, {k: round(float(v), 3) for k, v in row.items() if k != "op"}, flush=True)
    chk = {r["op"]: round(r["f1"], 3) for r in res}
    assert chk["Rule, window"] == 0.903 and chk["TCN, window"] == 0.943, chk         # 원고 점 추정(시험 라벨 v2, rescore_test_labels 와 같음)
    KT.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res).to_csv(KT.OUT / "bootstrap_window_1109.csv", index=False)
    diffs = []
    for a, b_ in (("Rule, window", "Rule, consecutive"), ("TCN, window", "Rule, window"), ("Rule-gated TCN", "Rule, window"),
                  ("TCN, window", "Rule-gated TCN")):
        for i, k in enumerate(("f1", "pod", "far")):
            d = boot[a][i] - boot[b_][i]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            diffs.append({"a": a, "b": b_, "metric": k, "diff": float(boot[a][3][i] - boot[b_][3][i]), "lo": lo, "hi": hi})
    dd = pd.DataFrame(diffs)
    dd.to_csv(KT.OUT / "bootstrap_window_diff_1109.csv", index=False)
    print(dd.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
