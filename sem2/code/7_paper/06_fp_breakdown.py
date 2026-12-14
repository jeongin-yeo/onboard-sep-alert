"""Classifies the unmatched (false-positive) alerts of the stored seed-0 core runs by where they fall relative to the hand-labeled events.

오경보의 성격. 새 실험 없음: 저장된 seed-0 탑재 코어 실행의 경보를 원고와 같은 매칭(match.match_onsets, ±24 h 일대일)으로
수동 라벨과 맞춘 뒤, 맞지 않은 경보(FP)가 어디에서 났는지 나눈다.
  late     : 라벨 구간(onset–end) 안, 그 사건의 첫 경보인데 onset 뒤 24 h 를 넘겨 맞지 않음(그 사건은 FN 으로도 세어짐 = 이중 벌점)
  realert  : 라벨 구간 안, 그 사건에 이미 앞선 경보가 있음(끊겼다 다시 울림)
  after    : 어떤 사건의 end 뒤 72 h 안
  before   : 어떤 사건의 onset 앞 24–72 h(너무 이른 경보)
  quiet    : 그 밖(라벨된 사건과 무관)
운용점: Rule(창 지속)·상시 TCN(창 지속)·Rule-gated TCN 의 tick 기록 = core_copies.CORE / core_ticks_<운용점>.parquet
  (code/lib/core_copies.py 의 prepare() 가 준비한다 — main() 첫머리에서 부르므로 07_figures.py 를 먼저 돌릴 필요는 없다).
출력: results/paper_figs/fp_breakdown.csv(경보별), outputs/paper/tables_figs/tables/S_fp.tex(Supplement 표), 표준출력 요약.
Usage (from sem2/): python code/7_paper/06_fp_breakdown.py
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = (_EW / "sem2/outputs/paper/tables_figs")
ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
import match  # noqa: E402

import core_copies  # noqa: E402
CORE = core_copies.CORE                  # 운용점별 tick 기록 폴더(main() 첫머리의 core_copies.prepare() 가 채운다)
H = 3_600_000
OPS = [("Rule, fraction of window", "always_on_rule"), ("Always-on TCN", "always_on_classifier"), ("Rule-gated TCN", "gated")]
CATS = ["late", "realert", "after", "before", "quiet"]


def main():
    core_copies.prepare()
    lab = pd.read_csv(ACTA / "results" / "paper" / "labels_1018.csv", parse_dates=["onset_utc", "end_utc"])
    lab = lab[lab.sat == "metop03"].sort_values("onset_utc").reset_index(drop=True)
    on = lab.onset_utc.astype("int64").to_numpy() // 10**6
    en = lab.end_utc.astype("int64").to_numpy() // 10**6
    tol = int(match.TOL_H * match.H_MS)
    rows, summ = [], []
    for name, tag in OPS:
        d = pd.read_parquet(CORE / f"core_ticks_{tag}.parquet", columns=["t_end_ms", "state"])
        f = d.state.eq("ALERT").to_numpy()
        st = d.t_end_ms.to_numpy()[np.flatnonzero(f & ~np.r_[False, f[:-1]])].astype(np.int64)
        pair = match.match_onsets(st, on, tol)                 # 경보 번호 → 사건 번호
        matched_ev = set(pair.values())
        n = dict.fromkeys(CATS, 0)
        lates = []
        for i, t in enumerate(st):
            if i in pair:
                continue
            inside = np.flatnonzero((on <= t) & (t <= en))
            if len(inside):
                j = int(inside[0])
                earlier = np.any((st < t) & (st >= on[j] - tol))   # 이 사건에 이미 걸린(또는 맞은) 앞선 경보가 있나
                cat = "realert" if (j in matched_ev or earlier) else "late"
                if cat == "late":
                    lates.append((int(lab.event_id[j]), round((t - on[j]) / H, 1), float(lab.intensity[j]), round(float(lab.duration_h[j]) / 24, 1)))
            elif np.any((t > en) & (t <= en + 72 * H)):
                cat, j = "after", int(np.flatnonzero((t > en) & (t <= en + 72 * H))[0])
            elif np.any((t < on) & (t >= on - 72 * H)):
                cat, j = "before", int(np.flatnonzero((t < on) & (t >= on - 72 * H))[0])
            else:
                cat, j = "quiet", -1
            n[cat] += 1
            rows.append(dict(op=name, alert_utc=pd.to_datetime(t, unit="ms"), category=cat, event_id=int(lab.event_id[j]) if j >= 0 else None,
                             hours_after_onset=round((t - on[j]) / H, 1) if j >= 0 else None))
        tp, fp, fn = len(pair), len(st) - len(pair), len(on) - len(matched_ev)
        assert sum(n.values()) == fp
        inside = int(sum(np.any((on <= t) & (t <= en)) for t in st))              # 경보 시작이 라벨 구간(onset–end) 안인 경보(TP·FP 모두)
        tp_early = int(sum(st[i] < on[j] for i, j in pair.items()))                 # 맞은 경보 가운데 onset 보다 이른 것(±24 h 안)
        assert inside == tp - tp_early + n["late"] + n["realert"], (inside, tp, tp_early, n)
        # 겹침 채점(부차). 사건 = 라벨 구간 안에서 시작한 경보가 하나라도 있으면 검출, 오경보 = 어떤 라벨 구간에도 들지 않는 경보.
        ev_hit = int(sum(np.any((st >= a) & (st <= b)) for a, b in zip(on, en)))
        out = n["after"] + n["before"] + n["quiet"]
        assert ev_hit == tp + n["late"] and inside + out == len(st)
        f1o = 2 * ev_hit / (2 * ev_hit + out + (len(on) - ev_hit))
        summ.append((name, len(st), tp, fp, fn, n, lates, inside, tp_early, ev_hit, out, f1o))
        print(f"    overlap scoring: events with an alert {ev_hit}/{len(on)}, alerts outside every event {out}, F1 {f1o:.3f} "
              f"(strict: F1 {2 * tp / (2 * tp + fp + fn):.3f})")
        print(f"{name}: alerts {len(st)}, TP {tp}, FP {fp}, FN {fn} | " + ", ".join(f"{k} {v}" for k, v in n.items())
              + f" | started inside a labeled event {inside}, matched but before the onset {tp_early}, "
              f"outside any labeled event and unmatched {n['after'] + n['before'] + n['quiet']}")
        for e in lates:
            print(f"    late first alert: event #{e[0]}, {e[1]} h after onset, intensity {e[2]:.2f}, length {e[3]} d")
    pd.DataFrame(rows).to_csv((_EW / "sem2/results/paper_figs/fp_breakdown.csv"), index=False)
    L = [r"\begin{table}", r"\centering",
         r"\caption{Where the false alarms occur. Unmatched alerts of the deployed seed-0 models on Metop-C (2019--2026), with the matching of the main text.}",
         r"\label{tab:s_fp}", r"\small", r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lccccccccccc@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Inside a labeled event} & \multicolumn{2}{c}{Near a labeled event} & & \multicolumn{3}{c}{Overlap scoring} \\ "
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){9-11}",
         r"Operating point & Alerts & FP & \shortstack{late first\\alert} & \shortstack{repeated\\alert} & \shortstack{$\le$72\,h\\after end} & "
         r"\shortstack{24--72\,h\\before onset} & \shortstack{Unrelated to\\any event} & \shortstack{events with\\an alert} & "
         r"\shortstack{alerts outside\\every event} & F1 \\", r"\midrule"]
    for name, na, tp, fp, fn, n, lates, inside, tp_early, ev_hit, out, f1o in summ:
        L.append(f"{name} & {na} & {fp} & {n['late']} & {n['realert']} & {n['after']} & {n['before']} & {n['quiet']} & {ev_hit} of {tp + fn} & {out} & "
                 f"{f1o:.2f} \\\\")
    lo = [e[1] for s in summ for e in s[6]]
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}",
          r"\par\smallskip\footnotesize Late first alert: the first alert of an event came more than 24\,h after the hand-labeled onset, so the event counts "
          r"as missed and the alert as false. Repeated alert: the event already had an earlier alert. Seed-0 counts; Table~2 of the main text gives "
          r"means over three seeds." + (f" The late first alerts came {min(lo):.0f}--{max(lo):.0f}\\,h after the onset." if lo else "")
          + r" Overlap scoring, given for comparison only: an event counts as detected when at least one alert begins between its labeled onset "
          r"and end, an alert counts as false when it begins outside every labeled event, and F1 is computed from these counts; "
          r"the scores of the main text use the one-to-one matching within 24\,h of the onset.",
          r"\end{table}"]
    (HERE / "tables" / "S_fp.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
