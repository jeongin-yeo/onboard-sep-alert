"""Run the Python onboard core tick by tick over the Metop-C test period with the deployment tables and score the three operating points.

통일 결측 규칙을 넣은 탑재 코어로 Metop-C 시험 라벨 v2 성능(세 운용점, TCN 은 시드 3 개).
파이썬 탑재 코어(onboard_detector, C 코어와 tick 일치)를 배포 묶음 표(data/bundles/final)로 평가 기간 전체에 tick 마다 돌린다.
  gaprule  묶음 표 그대로(배경 이월 1 일, 결측 만료 96 tick, gated 고정 상한 288 tick) — main 이 돌리는 것은 이 줄뿐이다
  paper    묶음 표에서 통일 결측 규칙 칸(bg_carry_days, alert_expire_missing, ai_background_freeze_max)을 뺀 표(tables(mode, "paper"), 기본 실행에서는 쓰지 않음)
TCN 은 시드마다 그 시드의 배포 모델(results/training_full_1015/all5/madlog_W1_win40/seed<s>/deploy.pt), 표는 시드 공통.
채점: rescore_test_labels.judge(±24 h, 시험 라벨 v2)와 eval_tables.evaluate(원고 표와 같은 정의) 두 가지이고, TP/FP/FN 이 서로 같아야 한다(assert).
Usage (from sem2/): python code/4_test/06_gaprule_test.py [rule tcn gated] [--bundle 묶음 폴더] [--out 결과 폴더]
Output: results/gaprule/test.csv, test.md, rows_v4.csv(원고 표 정의의 줄), event_hits_v4.csv(사건별 탐지·지연)
  --out 을 주면 alerts_<운용점>_seed<s>.csv(경보 구간)도 쓴다.
  test.csv 의 칸: 그 밖 사건 POD(other), FP/년(관측일 = 관측 tick ÷ 96), 게이트 열림 비율(gate_open), 사건 안 재경보(realert, 원고 Supplement 견고성 표와 같은 정의)·재경보 뺀 F1(f1_re)
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import copy
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA)); sys.path.insert(0, str((_EW / "sem2/code/lib")))
import poes_io  # noqa: E402
from onboard_detector import classifier as clm, tables as tbm  # noqa: E402
from onboard_detector.actionpoint import ALERT  # noqa: E402
from onboard_detector.step import Detector  # noqa: E402

BUNDLE = Path(os.environ.get("GAPRULE_BUNDLE", str(_EW / "sem2/data/bundles/final")))   # --bundle 로 바꿀 수 있음(작업자 프로세스도 환경 변수로 받음)
MODELS = ACTA / "results" / "training_full_1015" / "all5" / "madlog_W1_win40"
OUT = Path(os.environ.get("GAPRULE_OUT", str(ACTA / "results" / "gaprule")))              # --out 으로 바꿀 수 있음
SLOT = "omni_p6"
OPS = {"rule": "always_on_rule", "tcn": "always_on_classifier", "gated": "gated"}
ROWS = {"rule": "Rule, window", "tcn": "TCN, window", "gated": "rule-gated TCN"}   # rows_v4.csv 의 op(원고 표 이름)
GAP_KEYS_AP = ("alert_expire_missing", "ai_background_freeze_max")
GAP_KEYS_WP = ("bg_carry_days",)


def tables(mode, variant):
    w = poes_io.load_tables(BUNDLE / mode / "watchpoint_table.yaml", BUNDLE / mode / f"actionpoint_table_{mode}.yaml")
    w = copy.deepcopy(w)
    if variant == "paper":
        for k in GAP_KEYS_AP:
            w["actionpoint"].pop(k, None)
        for ch in w["watchpoint"]["watchpoints"].values():
            for k in GAP_KEYS_WP:
                ch.pop(k, None)
    return tbm.from_tables(w["watchpoint"], w["actionpoint"], mode)


def run(job):
    op, variant, seed = job
    import torch
    torch.set_num_threads(1)
    sys.stdout.reconfigure(encoding="utf-8")
    import sweep_full as S
    import kofn_tcn as KT
    import rescore_test_labels as RT
    mode = OPS[op]
    tb = tables(mode, variant)
    clf = None
    if op != "rule":
        import tcn
        net, meta = tcn.load(MODELS / f"seed{seed}" / "deploy.pt")
        clf = clm.from_tables(tcn.TorchModel(net), tb, meta)
    det = Detector(tb.channels, tb.ap, tb.bin_ms, tb.nominal, classifier=clf, watchpoints=tb.watchpoints, classifier_inputs=tb.classifier_inputs)
    rep0 = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    t, x = np.asarray(rep0.t, np.int64), np.asarray(rep0.x, float)
    t0 = time.time()
    alert = np.zeros(len(t), bool)
    gate = np.zeros(len(t), bool)
    for i in range(len(t)):
        ap = det.step_tick(int(t[i]), {SLOT: float(x[i])}).ap
        alert[i], gate[i] = ap.state == ALERT, bool(ap.gate_open)
    st = np.flatnonzero(alert & ~np.r_[False, alert[:-1]])
    en = np.flatnonzero(alert & ~np.r_[alert[1:], False]) + 1
    rep, hand, ex, period, _, _ = KT.load_parts("test")[seed][0]
    assert np.array_equal(np.asarray(rep.t, np.int64), t)
    jd = RT.judge(t, st, hand, ex, period)
    r = RT.metrics([jd])
    dur = (en - st) / 96 if len(st) else np.array([0.0])
    if "GAPRULE_OUT" in os.environ:            # 다른 운용점 시험(--out)일 때만 경보 구간을 남김(05_verify_window 의 expected_alerts.csv 와 같은 열)
        utc = lambda i: pd.to_datetime(int(t[i]), unit="ms").strftime("%Y-%m-%d %H:%M") if i < len(t) else None
        pd.DataFrame([{"start_t_end_ms": int(t[a]), "end_t_end_ms": int(t[b]) if b < len(t) else None, "start_utc": utc(a), "end_utc": utc(b)}
                      for a, b in zip(st, en)], columns=["start_t_end_ms", "end_t_end_ms", "start_utc", "end_utc"]).to_csv(
            OUT / f"alerts_{op}_seed{seed}.csv", index=False)
    # 평가 엔진의 채점 함수(eval_tables.evaluate)에 이 탑재 코어의 경보를 넣어 원고 표와 같은 정의로 채점(h·r·s·c, 지연, 호출, 게이트)
    import eval_tables as ET
    p = np.full(len(t), np.nan)
    if clf is not None:
        idx = np.searchsorted(t, np.fromiter(clf.probs.keys(), np.int64))
        p[idx] = np.fromiter(clf.probs.values(), float)
    g = gate if op == "gated" else np.full(len(t), op == "tcn")
    gates = list(zip(np.flatnonzero(g & ~np.r_[False, g[:-1]]), np.flatnonzero(g & ~np.r_[g[1:], False]) + 1))
    rep0.p, rep0.score_cache = p, {}
    sc, common = ET.evaluate(ET.test_parts("all5", "hand", seed, rep=rep0), {"mode": {"rule": "fsm", "tcn": "ai", "gated": "gated"}[op]},
                             runner=lambda rep_, c_: (st, en, gates))
    rows = [dict(op=ROWS[op], variant=variant, seed=seed, where="test", scoring=k, **v, **common) for k, v in sc.items()]
    hits = pd.DataFrame({"op": op, "variant": variant, "seed": seed, "ref_id": jd["ids"], "hit": jd["hit"].astype(int), "delay_h": jd["delay"]})
    tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
    row = dict(op=op, variant=variant, seed=seed, tp=tp, fp=fp, fn=fn, f1=r["f1"], pod=r["pod"], far=r["far"],
               small=r["small"], other=r["other"], delay=r["delay"], n_alerts=int(len(st)), max_alert_d=float(dur.max()),
               calls=(clf.n_infer / len(t)) if clf is not None else 0.0, gate_open=float(gate.mean()) if op == "gated" else np.nan,
               fp_per_year=sc["h"]["fpd"] * 365.25, realert=int(common["realert"]), f1_re=sc["r"]["f1"], seconds=round(time.time() - t0, 1))
    assert (sc["h"]["n_tp"], sc["h"]["n_fp"], sc["h"]["n_fn"]) == (tp, fp, fn), (op, variant, seed, sc["h"], (tp, fp, fn))   # 두 채점의 TP/FP/FN 이 같아야 한다
    print(row, flush=True)
    return row, rows, hits


def engine_rows():
    """평가 엔진(rescore_test_labels)의 시드별 결과 — paper 표로 돌린 결과와 비교할 때 쓴다(main 은 부르지 않는다)."""
    import rescore_test_labels as RT
    rows = []
    for op, fn in (("rule", RT.rule), ("tcn", RT.tcn), ("gated", RT.gated)):
        per = fn()
        for seed, d in zip((0, 1, 2), per):
            if op == "rule" and seed:
                break
            m = RT.metrics([d])
            rows.append(dict(op=op, variant="engine", seed=seed, tp=int(m["tp"]), fp=int(m["fp"]), fn=int(m["fn"]), f1=m["f1"], pod=m["pod"],
                             far=m["far"], small=m["small"], delay=m["delay"]))
    return rows


def main(ops):
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(op, v, s) for op in ops for v in ("gaprule",) for s in ((0,) if op == "rule" else (0, 1, 2))]   # 배포 표(gaprule)만 돌린다
    # 원고 수치는 gaprule(배포 표 v4) 줄에서 읽는다(code/7_paper)
    with Pool(min(len(jobs), 6)) as pool:
        res = pool.map(run, jobs)
    rows = [r for r, _, _ in res]
    full = pd.DataFrame([x for _, rr, _ in res for x in rr])
    hits = pd.concat([h for _, _, h in res], ignore_index=True)
    # 운용점은 공통 격자로 고른 것(results/operating_points.json)이고,
    # 배포 표 = 운용점을 고른 평가 엔진(engine_v4) 대조는 code/5_deploy/05_verify_window.py 가 한다
    for nm, df in (("rows_v4.csv", full), ("event_hits_v4.csv", hits)):
        old_ = OUT / nm
        if old_.exists():
            o = pd.read_csv(old_)
            df = pd.concat([o[~o.op.isin([ROWS[k] for k in ops] + list(ops))], df], ignore_index=True)
        df.to_csv(old_, index=False, lineterminator=chr(10))
    d = pd.DataFrame(rows)
    old = OUT / "test.csv"
    if old.exists():                                    # 다른 운용점 결과는 남긴다
        o = pd.read_csv(old)
        d = pd.concat([o[~o.op.isin(ops)], d], ignore_index=True)
    d.to_csv(old, index=False)
    L = ["# 통일 결측 규칙을 넣은 탑재 코어, Metop-C 시험 라벨 v2(±24 h)", "",
         "paper = 원고 표(이월·만료·고정 상한 없음), gaprule = jetson_bundle_1107 표(배경 이월 1 일, 결측 만료 96 tick, gated 고정 상한 288 tick), "
         "engine = 원고 평가 엔진(rescore_test_labels). TCN 은 시드 3 개 평균(합계 TP/FP/FN 은 시드 합).", "",
         "| 운용점 | 표 | 시드 | TP/FP/FN(시드별) | F1 평균 | POD | FAR | 작은 사건 | 지연 h | 경보 수 | 최장 경보 d | 호출 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (op, v), g in d.groupby(["op", "variant"], sort=False):
        g = g.sort_values("seed")
        cnt = "; ".join(f"{int(r.tp)}/{int(r.fp)}/{int(r.fn)}" for _, r in g.iterrows())
        na = f"{g.n_alerts.mean():.1f}" if "n_alerts" in g and g.n_alerts.notna().all() else "–"
        md = f"{g.max_alert_d.max():.2f}" if "max_alert_d" in g and g.max_alert_d.notna().all() else "–"
        ca = f"{100 * g.calls.mean():.1f} %" if "calls" in g and g.calls.notna().all() else "–"
        L.append(f"| {op} | {v} | {len(g)} | {cnt} | {g.f1.mean():.3f} | {g.pod.mean():.3f} | {g.far.mean():.3f} | {g.small.mean():.3f} | "
                 f"{g.delay.mean():.1f} | {na} | {md} | {ca} |")
    (OUT / "test.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("ops", nargs="*", default=["rule", "tcn", "gated"])
    ap.add_argument("--bundle", help="묶음 폴더(기본 data/bundles/final), 다른 운용점 시험용")
    ap.add_argument("--out", help="결과 폴더(기본 results/gaprule)")
    a = ap.parse_args()
    if a.bundle or a.out:                       # spawn 작업자가 같은 경로를 쓰게 환경 변수로(모듈 전역을 다시 읽음)
        if a.bundle:
            os.environ["GAPRULE_BUNDLE"] = str(Path(a.bundle).resolve())
        if a.out:
            os.environ["GAPRULE_OUT"] = str(Path(a.out).resolve())
        BUNDLE = Path(os.environ.get("GAPRULE_BUNDLE", str(BUNDLE)))
        OUT = Path(os.environ.get("GAPRULE_OUT", str(OUT)))
    print("bundle", BUNDLE, "out", OUT, flush=True)
    main(a.ops)
