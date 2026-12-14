"""Month-block bootstrap 95% confidence intervals of F1 / POD / FAR for the selected operating points on the Metop-C test period (CSV tables out).

운용점 성능의 95% 신뢰구간.
방법: 달력 월 블록 부트스트랩(Metop03 2019-01 ~ 2026-09, 93개월). 이벤트(TP·FN)는 손라벨 onset 의 달, FP 는 경보 진입 시각의 달에 둔다.
월을 복원 추출(B = 2000)해 TP·FP·FN 을 합하고 F1 = 2TP/(2TP + FP + FN), POD, FAR = FP/(TP + FP) 를 다시 계산한다.
같은 이벤트 안 재경보와 이벤트 사이 상관을 월 단위로 묶어 보존한다(이벤트 단위 재추출보다 보수적). 시드 3개는 같은 표본 월로 평균.
같은 표본 월로 두 운용점의 차이(쌍 부트스트랩)도 낸다. 새 지표가 아니라 기존 F1·POD·FAR 의 구간이다.
채점은 손라벨 일대일(h), 진입·해제 분리, 설정은 저장된 소스 OOF 선택(F1 최대). 점 추정은 본 표와 같아야 한다(확인해 출력).
Usage (from sem2/): python code/lib/bootstrap.py [gated_tag]      (기본 v_madlog_W1_win40: 고정 포함 재선택 결과가 있으면 그것)
Output: results/eval_1015/bootstrap_1017.csv, bootstrap_diff_1017.csv
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
import numpy as np
import pandas as pd
import sweep_full as S
import eval_model as EM
import eval_tables as T
import sweep_freeze as SF
import freeze_engine_gate as E2
import match

B = 2000
OUT = EM.OUT


def cfg_of(r, mode):
    return dict(mode=mode, gc="latch" if mode == "gated" else "", ns=int(r.ns), ne=int(r["ne"]), ms=int(r.ms), me=int(r.me),
                ts=float(r.ts), te=float(r.te)), float(r.k)


def rows(path, **q):
    d = pd.read_csv(path)
    for k, v in q.items():
        d = d[d[k] == v] if not (isinstance(v, float) and np.isnan(v)) else d[d[k].isna()]
    return d[(d.setting == "split") & (d.criterion == "f1") & (d["where"] == "test") & (d.scoring == "h")]


def ops(gated_tag):
    """(이름, 모드, 배경, 태그·모델 폴더, 고정 여부, 선택 행 DataFrame)."""
    c16, cw = OUT / "criteria_1016.csv", OUT / "criteria_win_1016.csv"
    out = [
        ("FSM mad", "fsm", "mad", None, False, rows(c16, bg="mad", mode="fsm")),
        ("FSM madlog", "fsm", "madlog", None, False, rows(c16, bg="madlog", mode="fsm")),
        ("always-on AI mad 14", "ai", "mad", ("mad", "base"), False, rows(c16, bg="mad", mode="ai")),
        ("always-on AI madlog 40", "ai", "madlog", ("v_madlog_W1_win40", "results/training_full_1015/all5/madlog_W1_win40"),
         False, rows(cw, tag="v_madlog_W1_win40", mode="ai")),
        ("gated mad 14", "gated", "mad", ("mad", "base"), False, rows(c16, bg="mad", mode="gated")),
    ]
    fz = OUT / f"freeze_gate_1016_{gated_tag[2:]}" / "criteria_rows.csv"
    spec = f"results/training_full_1015/all5/{gated_tag[2:]}"
    if fz.exists():
        out.append((f"gated madlog {gated_tag[-2:]} + 게이트 시점 고정", "gated", "madlog", (gated_tag, spec), True, rows(fz)))
    out.append((f"gated madlog {gated_tag[-2:]}", "gated", "madlog", (gated_tag, spec), False, rows(cw, tag=gated_tag, mode="gated")))
    return out


def outcomes(name, mode, method, tagspec, freeze, sel):
    """시드별 (이벤트 onset 시각, 맞춤 여부), FP 경보 시각, 그리고 확인용 F1."""
    import tcn
    rep0 = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    t, x = rep0.t, rep0.x
    m, s = EM.bg("metop03", method, 1)
    per = []
    for seed in (0, 1, 2):
        r = sel[sel.seed.isin([seed, -1])].iloc[0]
        c, k = cfg_of(r, mode)
        p = np.full(len(t), np.nan)
        if mode != "fsm":
            p = EM.test_probs(tagspec[0], tagspec[1], "all5", method, 1, seed)
        rep = S.Replay(t, x, EM.thr(m, s, k, method), p)
        (_, hand, exh, _, _, period), = T.test_parts("all5", "hand", seed, rep=rep)
        if freeze:
            dep = tcn.load(S.ACTA / tagspec[1] / f"seed{seed}" / "deploy.pt")
            E2.set_window(int(dep[1].get("window_len", 14)))
            a, b, g = E2.EngineGate(rep, E2.ProviderLog(rep, m, s, SF.infer_fn(dep[0]), EM.floor()), c).run()
        else:
            a, b, g = S.run_cfg(rep, c)
        times = t[a]
        keep = (times > period[0]) & (times <= period[1])
        for e in exh:
            keep &= np.abs(times - e) > match.TOL_H * match.H_MS
        times = times[keep]
        on = hand.onset_ms.to_numpy(dtype=np.int64)
        pairs = match.match_onsets(times, on, int(match.TOL_H * match.H_MS))
        hit = np.zeros(len(on), bool); hit[list(pairs.values())] = True
        fp_t = times[[i for i in range(len(times)) if i not in pairs]]
        f1_check = float(r.f1)
        per.append((on, hit, fp_t, f1_check))
        if mode == "fsm":                                     # FSM 은 시드와 무관
            per = per * 3
            break
    return per


def month_idx(ms_arr, months):
    """경보·onset 시각(bin 끝 시각) → 달 번호. bin 이 덮는 시간(끝 − 1 ms)의 달, 범위 밖이면 멈춘다."""
    lab = pd.to_datetime(np.asarray(ms_arr, dtype=np.int64) - 1, unit="ms", utc=True).tz_localize(None).to_period("M").astype(str).to_numpy()
    idx = np.searchsorted(months, lab)
    ok = (idx < len(months)) & (months[np.minimum(idx, len(months) - 1)] == lab)
    assert ok.all(), f"시험 기간 밖 달: {sorted(set(lab[~ok]))}"
    return idx


def main(gated_tag):
    rng = np.random.default_rng(0)
    months = pd.period_range("2019-01", "2026-09", freq="M").astype(str).to_numpy()
    M = len(months)
    draws = rng.integers(0, M, size=(B, M))
    W = np.zeros((B, M)); np.add.at(W, (np.repeat(np.arange(B), M), draws.ravel()), 1)   # 각 월이 뽑힌 횟수
    res, boot = [], {}
    for name, mode, method, tagspec, freeze, sel in ops(gated_tag):
        per = outcomes(name, mode, method, tagspec, freeze, sel)
        f1s, pods, fars, pt = [], [], [], []
        for on, hit, fp_t, f1c in per:
            tp_m = np.bincount(month_idx(on[hit], months), minlength=M)
            fn_m = np.bincount(month_idx(on[~hit], months), minlength=M)
            fp_m = np.bincount(month_idx(fp_t, months), minlength=M)
            TP, FN, FP = W @ tp_m, W @ fn_m, W @ fp_m
            with np.errstate(invalid="ignore", divide="ignore"):         # 분모 0 = 정의 불가(NaN, 0 으로 치지 않음)
                f1s.append(np.where(2 * TP + FP + FN > 0, 2 * TP / (2 * TP + FP + FN), np.nan))
                pods.append(np.where(TP + FN > 0, TP / (TP + FN), np.nan))
                fars.append(np.where(TP + FP > 0, FP / (TP + FP), np.nan))
            tp, fn, fp = tp_m.sum(), fn_m.sum(), fp_m.sum()
            pt.append((2 * tp / (2 * tp + fp + fn), tp / (tp + fn), fp / (tp + fp), f1c))
        f1b, podb, farb = np.mean(f1s, 0), np.mean(pods, 0), np.mean(fars, 0)
        pt = np.mean(pt, 0)
        boot[name] = (f1b, podb, farb, pt[:3])
        row = {"op": name, "f1": pt[0], "pod": pt[1], "far": pt[2], "f1_table": pt[3]}
        for k, v in (("f1", f1b), ("pod", podb), ("far", farb)):
            row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(v, [2.5, 97.5])
            row[f"{k}_undefined_frac"] = float(np.mean(~np.isfinite(v)))
        res.append(row)
        print(name, {k: round(float(v), 3) for k, v in row.items() if k != "op"}, flush=True)
    pd.DataFrame(res).to_csv(OUT / "bootstrap_1017.csv", index=False)
    names = list(boot)
    diffs = []
    for a in names:
        for b in names:
            if a >= b:
                continue
            for i, k in enumerate(("f1", "pod", "far")):
                d = boot[a][i] - boot[b][i]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                diffs.append({"a": a, "b": b, "metric": k, "diff": float(boot[a][3][i] - boot[b][3][i]),   # 관측 차이(점 추정)
                              "boot_mean": float(np.nanmean(d)), "lo": lo, "hi": hi, "p_a_le_b": float(np.nanmean(d <= 0))})
    pd.DataFrame(diffs).to_csv(OUT / "bootstrap_diff_1017.csv", index=False)
    print("saved")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v_madlog_W1_win40")
