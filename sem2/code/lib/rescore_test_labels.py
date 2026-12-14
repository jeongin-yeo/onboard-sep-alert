"""Score the three Metop-C operating points (Rule, always-on TCN, Rule-gated TCN) against a chosen version of the test hand labels.
시험 라벨(Metop-C 손라벨)의 판을 바꿔 성능 표를 같은 코드로 다시 채점한다.
라벨: 기본은 고정 시험 라벨(sweep_full.TEST_LABEL 커밋, data/labels/v2/hand_labels_metop03_omni_p6.csv).
  --v1 은 v1(data/labels/hand_labels_metop03_omni_p6.csv, 커밋 V1).
  --labels <파일> 은 그 파일의 커밋된 판(HEAD)으로 채점한다(작업 중인 라벨 확인용).
운용점·가중치·경보는 그대로이고 채점 기준만 바뀐다 → 탑재 확인은 다시 하지 않아도 된다.
  Rule          = bootstrap_window.RULE_W 와 같은 k-of-N 규칙(k 0.5, 6 h 중 60 %, 해제 2 h 중 ≤ 20 %)
  상시 TCN      = bootstrap_window.TCN_W 와 같은 창 지속(0.99 가 2 h 중 60 %, 해제 8 h 중 0.8 초과 ≤ 10 %), 시드 0·1·2
  Rule-gated    = bootstrap.outcomes 의 '게이트 시점 고정' 운용점(시드마다 배포 모델로 다시 추론), 시드 0·1·2
채점·작은 사건(세기 < 1.2)·제외 구간은 eval_tables.test_parts 그대로, 구간은 bootstrap 과 같은 달 블록(B 2000, 시드 0).
--v1 로 돌리면 v1 라벨 기준 값(F1 .822·.853·.850, 작은 사건 POD .571·.746·.730)과 같아야 한다.
Usage (from sem2/): python code/lib/rescore_test_labels.py [--v1 | --labels <파일>]
Output: results/rescore_test_labels/<v1_커밋 | v2_커밋>/{summary.md, metrics.csv, events.csv}
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA)); sys.path.insert(0, str((_EW / "sem2/code/lib"))); sys.path.insert(0, str((_EW / "sem2/outputs/deck/talk_class_1120")))
import bootstrap as BS  # noqa: E402
import bootstrap_window as BW  # noqa: E402
import dataset as dsm  # noqa: E402
import kofn_rule as K10  # noqa: E402
import kofn_tcn as KT  # noqa: E402
import match  # noqa: E402

TOL = BW.TOL
H = 3_600_000
LAB = (_EW / "sem2/data/labels/hand_labels_metop03_omni_p6.csv")          # v1 파일
V1 = "2b3e828b8ce34ea67ce984eca120018ba9268032"


def judge(t, starts, hand, ex, period):
    times = t[starts]
    keep = (times > period[0]) & (times <= period[1])
    for e in ex:
        keep &= np.abs(times - e) > TOL
    times = times[keep]
    on = hand.onset_ms.to_numpy(dtype=np.int64)
    raw = hand.onset_raw_ms.to_numpy(dtype=float) if "onset_raw_ms" in hand else on      # 지연은 라벨 원래 시각부터(operating.score_arrays 와 같음)
    pairs = match.match_onsets(times, on, TOL)
    hit = np.zeros(len(on), bool)
    delay = np.full(len(on), np.nan)
    for i, j in pairs.items():
        hit[j], delay[j] = True, (times[i] - raw[j]) / H
    fp_t = times[[i for i in range(len(times)) if i not in pairs]]
    ids = hand["ref_id"].to_numpy() if "ref_id" in hand else np.arange(1, len(on) + 1)
    return dict(on=on, hit=hit, delay=delay, fp_t=fp_t, small=hand.small.to_numpy(bool), ids=ids)


def rule():
    rep, hand, ex, period, m, s = KT.load_parts("test")[0][0]
    c = BW.RULE_W
    thr = np.where(np.isfinite(m), np.maximum(10 ** (m + c["k"] * np.maximum(s, 0)), BW.EM.floor()), np.nan)
    n, ne = c["T"] // 15, c["Te"] // 15
    valid = np.isfinite(rep.x) & np.isfinite(thr)
    a, _ = K10.run_kofn(rep.x, thr, K10.roll(valid, n), K10.roll(valid & (rep.x >= thr), n), n, c["q"], ne, c["qe"])
    return [judge(rep.t, a, hand, ex, period)] * 3


def tcn():
    parts, per = KT.load_parts("test"), []
    for seed in KT.SEEDS:
        rep, hand, ex, period, m, s = parts[seed][0]
        valid = np.isfinite(rep.p)
        e = KT.cond(valid, rep.p >= BW.TCN_W["ts"], BW.TCN_W["T"], BW.TCN_W["q"])
        r = KT.cond_release(valid, rep.p > BW.TCN_W["te"], BW.TCN_W["Te"], BW.TCN_W["qe"])
        a, _, _ = KT.run_ai(e, r, len(rep.p))
        per.append(judge(rep.t, a, hand, ex, period))
    return per


def gated():
    """bootstrap.outcomes 의 고정 판과 같은 계산, 판정만 judge 로(지연·작은 사건까지)."""
    import tcn as tcnm
    name, mode, method, tagspec, freeze, sel = [o for o in BS.ops("v_madlog_W1_win40") if o[0].startswith("gated madlog") and o[4]][0]
    rep0 = BS.S.test_inputs("all5", "hand", 0, with_p=False)[0]
    t, x = rep0.t, rep0.x
    m, s = BS.EM.bg("metop03", method, 1)
    per = []
    for seed in (0, 1, 2):
        r = sel[sel.seed.isin([seed, -1])].iloc[0]
        c, k = BS.cfg_of(r, mode)
        p = BS.EM.test_probs(tagspec[0], tagspec[1], "all5", method, 1, seed)
        rep = BS.S.Replay(t, x, BS.EM.thr(m, s, k, method), p)
        (_, hand, exh, _, _, period), = BS.T.test_parts("all5", "hand", seed, rep=rep)
        dep = tcnm.load(BS.S.ACTA / tagspec[1] / f"seed{seed}" / "deploy.pt")
        BS.E2.set_window(int(dep[1].get("window_len", 14)))
        a, b, g = BS.E2.EngineGate(rep, BS.E2.ProviderLog(rep, m, s, BS.SF.infer_fn(dep[0]), BS.EM.floor()), c).run()
        per.append(judge(t, a, hand, exh, period))
    return per


def metrics(per):
    out = {}
    for k in ("tp", "fp", "fn", "f1", "pod", "far", "small", "other", "delay"):
        out[k] = []
    for d in per:
        tp, fn, fp = int(d["hit"].sum()), int((~d["hit"]).sum()), len(d["fp_t"])
        out["tp"].append(tp); out["fp"].append(fp); out["fn"].append(fn)
        out["f1"].append(2 * tp / (2 * tp + fp + fn)); out["pod"].append(tp / (tp + fn)); out["far"].append(fp / max(1, tp + fp))
        sm = d["small"]
        out["small"].append(d["hit"][sm].mean() if sm.any() else np.nan)
        out["other"].append(d["hit"][~sm].mean() if (~sm).any() else np.nan)
        out["delay"].append(float(np.nanmedian(d["delay"])))
    r = {k: float(np.mean(v)) for k, v in out.items()}
    r["delay_pooled"] = float(np.nanmedian(np.concatenate([d["delay"] for d in per])))   # 시드를 합친 지연의 중앙(비교용)
    return r


def boot(per, months, W):
    M = len(months)
    f1s, pods, fars = [], [], []
    for d in per:
        tp_m = np.bincount(BS.month_idx(d["on"][d["hit"]], months), minlength=M)
        fn_m = np.bincount(BS.month_idx(d["on"][~d["hit"]], months), minlength=M)
        fp_m = np.bincount(BS.month_idx(d["fp_t"], months), minlength=M)
        TP, FN, FP = W @ tp_m, W @ fn_m, W @ fp_m
        with np.errstate(invalid="ignore", divide="ignore"):
            f1s.append(np.where(2 * TP + FP + FN > 0, 2 * TP / (2 * TP + FP + FN), np.nan))
            pods.append(np.where(TP + FN > 0, TP / (TP + FN), np.nan))
            fars.append(np.where(TP + FP > 0, FP / (TP + FP), np.nan))
    return {k: np.nanpercentile(np.mean(v, 0), [2.5, 97.5]) for k, v in (("f1", f1s), ("pod", pods), ("far", fars))}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=None, help="고친 시험 라벨 파일(커밋된 HEAD 판을 읽음). 없으면 원고와 같은 고정 커밋")
    ap.add_argument("--v1", action="store_true", help="v1 시험 라벨(labels/ @ 2b3e828b)로 채점")
    args = ap.parse_args()
    git = lambda *a: subprocess.run(["git", "-C", str(ACTA), *a], capture_output=True, text=True).stdout.strip()
    if args.v1:
        dsm.TEST_LABEL_DIR = dsm.LABEL_DIR
        BS.S.TEST_LABEL = V1
        lab, dirty = LAB, ""
        tag, src = f"v1_{V1[:8]}", f"labels/hand_labels_metop03_omni_p6.csv @ {V1[:8]}(v1)"
    elif args.labels:
        lab = (ACTA / args.labels).resolve()
        rel = lab.relative_to(Path(git("rev-parse", "--show-toplevel")).resolve()).as_posix()
        if subprocess.run(["git", "-C", str(ACTA), "show", f"HEAD:{rel}"], capture_output=True).returncode:
            raise SystemExit(f"{rel} 이 HEAD 에 없음 — 먼저 커밋")
        dirty = git("status", "--porcelain", str(lab))
        orig = dsm.label_path
        dsm.label_path = lambda sat, channel=dsm.LABEL_CHANNEL, label_dir=dsm.LABEL_DIR: lab if sat == "metop03" else orig(sat, channel, label_dir)
        BS.S.TEST_LABEL = "HEAD"                                      # sweep_full → eval_tables.test_parts 가 읽는 커밋
        tag, src = f"v2_{git('rev-parse', 'HEAD')[:8]}", f"{rel} @ HEAD {git('rev-parse', 'HEAD')[:8]}"
    else:
        lab, dirty = dsm.label_path("metop03"), ""
        tag, src = f"v2_{BS.S.TEST_LABEL[:8]}", f"{lab.relative_to(ACTA).as_posix()} @ {BS.S.TEST_LABEL[:8]}(원고 고정)"
    if dirty:
        print(f"!! {lab.name} 에 커밋 안 된 변경이 있음 — 커밋된 판으로 채점한다", flush=True)
    rev = tag
    out = ACTA / "results" / "rescore_test_labels" / tag
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)                                   # bootstrap·bootstrap_window 와 같은 표본 달
    months = pd.period_range("2019-01", "2026-09", freq="M").astype(str).to_numpy()
    M = len(months)
    draws = rng.integers(0, M, size=(BS.B, M))
    W = np.zeros((BS.B, M)); np.add.at(W, (np.repeat(np.arange(BS.B), M), draws.ravel()), 1)
    ops = {"rule": rule(), "tcn": tcn(), "gated": gated()}
    import deck_tables as RT
    paper = RT.perf_values()
    rows, ev = [], []
    for k, per in ops.items():
        mt, ci = metrics(per), boot(per, months, W)
        rows.append(dict(op=k, **mt, **{f"{m}_lo": ci[m][0] for m in ci}, **{f"{m}_hi": ci[m][1] for m in ci}))
        d0 = per[0]
        hits = np.mean([d["hit"] for d in per], 0)
        dl = np.nanmean([d["delay"] for d in per], 0)
        for j in range(len(d0["on"])):
            ev.append(dict(op=k, event=d0["ids"][j], onset=str(pd.to_datetime(d0["on"][j], unit="ms")), small=bool(d0["small"][j]),
                           hit_share=float(hits[j]), delay_h=float(dl[j])))
    R = pd.DataFrame(rows)
    R.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(ev).to_csv(out / "events.csv", index=False)
    f3 = lambda v: f"{v:.3f}"
    L = [f"# 시험 라벨 다시 채점 ({src}{' — 작업 트리에 커밋 안 된 변경 있음' if dirty else ''})", "",
         f"사건 {len(ops['rule'][0]['on'])}개, 그중 작은 사건 {int(ops['rule'][0]['small'].sum())}개. TCN·Rule-gated 는 시드 3개 평균. 괄호 = 원고(v1) 값.", "",
         "| 운용점 | F1 [95 % 구간] | POD | FAR | TP / FP / FN | 작은 사건 POD | 그 밖 POD | 지연 중앙(h) |", "|---|---|---|---|---|---|---|---|"]
    nm = {"rule": "Rule", "tcn": "상시 TCN", "gated": "Rule-gated TCN"}
    for r in R.itertuples():
        p = paper[r.op]
        L.append(f"| {nm[r.op]} | {f3(r.f1)} [{f3(r.f1_lo)}, {f3(r.f1_hi)}] ({p['f1']}) | {f3(r.pod)} ({p['pod']}) | {f3(r.far)} ({p['far']}) | "
                 f"{r.tp:.1f} / {r.fp:.1f} / {r.fn:.1f} ({p['tpfpfn']}) | {f3(r.small)} ({p['small']}) | {f3(r.other)} ({p['other']}) | "
                 f"{r.delay:.1f} ({p['delay']}) |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
