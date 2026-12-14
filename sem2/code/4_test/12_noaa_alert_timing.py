"""NOAA 실시간 양성자 경보와 온보드 경보의 시각 비교(2026-12-02).
시험 기간(Metop-C 2019-01-01 ~ 2026-09-30)의 NOAA 양성자 사건 목록 사건마다:
  begin      목록의 시작(GOES ≥10 MeV 5분 평균이 10 pfu 이상이 된 첫 시각)
  issue      그 사건의 실시간 경보 ALTPX1 발령 시각(SWPC 월별 기록, Begin Time 이 목록 begin 과 30분 안인 것); 발령 지연은 경보 자신의 Begin Time 기준
  onset      Metop-C 손라벨(v2) onset 가운데 begin ±24 h 안의 가장 가까운 것(지역 증가의 시작)
  alert_<op> 원고 운용점의 첫 경보 시작(최종 묶음 expected_alerts.csv, 시드 0 파이썬 코어 전 기간) 가운데 issue ±24 h 안의 첫 것(SWPC 경보가 없는 사건 2개만 begin ±24 h)
           (Supplement 의 NOAA 목록 채점 표와 같은 창)
출력: results/noaa_alert_timing_1202/{events.csv, summary.json}
입력: data/catalogue/noaa_sep_catalogue.csv, data/catalogue/swpc_alerts/(code/0_data/09_download_swpc_alerts.py), data/labels/v2,
      data/bundles/final/<모드>/expected_alerts.csv(code/5_deploy/05_verify_window.py)
Usage (from sem2/): python code/4_test/12_noaa_alert_timing.py [--bundle 묶음 폴더] [--out 결과 폴더]
English summary: compare, event by event, the NOAA real-time proton alert (ALTPX1) issue time with the onboard alert times of the three
operating points and write events.csv and summary.json.
주의: 이 docstring 의 첫 줄은 summary.json 의 "_about" 값으로 그대로 쓰인다(main() 이 __doc__ 을 읽음).
"""
import sys as _sys
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json

import numpy as np
import pandas as pd

import swpc_alerts as SA

ACTA = _EW / "sem2"
OUT = ACTA / "results" / "noaa_alert_timing_1202"
T0, T1 = pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2026-10-01", tz="UTC")
OPS = {"rule": "always_on_rule", "tcn": "always_on_classifier", "gated": "gated"}
WIN = pd.Timedelta(hours=24)


def stats(x, unit):
    x = pd.Series(x, dtype=float).dropna()
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": float(x.median()), "mean": float(x.mean()), "p25": float(x.quantile(0.25)),
            "p75": float(x.quantile(0.75)), "min": float(x.min()), "max": float(x.max()), "unit": unit}


def main():
    import argparse                              # 다른 운용점 시험용 인자: 묶음 폴더(경보 = <묶음>/<모드>/expected_alerts.csv)와 결과 폴더
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(ACTA / "data/bundles/final"))
    ap.add_argument("--out", default=str(OUT))
    a_ = ap.parse_args()
    OUT, bundle = _Path(a_.out).resolve(), _Path(a_.bundle).resolve()
    cat = pd.read_csv(ACTA / "data/catalogue/noaa_sep_catalogue.csv")
    cat["begin"] = pd.to_datetime(cat.begin_time, utc=True)
    cat = cat[(cat.begin >= T0) & (cat.begin < T1)].reset_index(drop=True)
    alt = SA.proton_alerts("ALTPX1")
    lab = pd.read_csv(ACTA / "data/labels/v2/hand_labels_metop03_omni_p6.csv")
    onset = pd.to_datetime(lab.onset, utc=True)
    alerts = {k: pd.to_datetime(pd.read_csv(bundle / m / "expected_alerts.csv").start_t_end_ms, unit="ms", utc=True)
              for k, m in OPS.items()}
    rows = []
    for _, r in cat.iterrows():
        b = r.begin
        rec = {"catalogue_id": r.catalogue_id, "begin": b, "max_pfu": r.max_pfu}
        d = (alt.begin - b).abs()
        ok = len(alt) and d.min() <= pd.Timedelta(minutes=30)
        rec["issue"] = alt.issue[d.idxmin()] if ok else pd.NaT
        rec["alert_begin"] = alt.begin[d.idxmin()] if ok else pd.NaT       # 경보 메시지 자신의 Begin Time(목록 begin 과 몇 분 다를 수 있음)
        near = onset[(onset - b).abs() <= WIN]
        rec["onset"] = near.iloc[(near - b).abs().argmin()] if len(near) else pd.NaT
        for k, a in alerts.items():
            c = rec["issue"] if pd.notna(rec["issue"]) else b              # 12-14 밤: 창 중심 = SWPC 발령 시각(없으면 목록 begin)
            w = a[(a >= c - WIN) & (a <= c + WIN)]
            rec[f"alert_{k}"] = w.min() if len(w) else pd.NaT
        rows.append(rec)
    ev = pd.DataFrame(rows)
    h = lambda a, b: (ev[a] - ev[b]).dt.total_seconds() / 3600
    ev["issue_minus_begin_min"] = h("issue", "alert_begin") * 60          # 발령 지연 = 경보의 Issue Time − 경보의 Begin Time
    ev["onset_minus_begin_h"] = h("onset", "begin")
    for k in OPS:
        ev[f"{k}_minus_begin_h"] = h(f"alert_{k}", "begin")
        ev[f"{k}_minus_issue_h"] = h(f"alert_{k}", "issue")
    OUT.mkdir(parents=True, exist_ok=True)
    ev.to_csv(OUT / "events.csv", index=False, lineterminator="\n")
    summ = {"_about": __doc__.strip().splitlines()[0], "period": [str(T0.date()), "2026-09-30"], "n_noaa_events": int(len(ev)),
            "n_with_altpx1": int(ev.issue.notna().sum()), "issue_minus_begin": stats(ev.issue_minus_begin_min, "min"),
            "onset_minus_begin": stats(ev.onset_minus_begin_h, "h"), "ops": {}}
    for k in OPS:
        both = ev[f"alert_{k}"].notna() & ev.issue.notna()
        summ["ops"][k] = {"n_matched": int(ev[f"alert_{k}"].notna().sum()),
                          "alert_minus_begin": stats(ev[f"{k}_minus_begin_h"], "h"),
                          "alert_minus_issue": stats(ev.loc[both, f"{k}_minus_issue_h"], "h"),
                          "share_before_issue": float((ev.loc[both, f"{k}_minus_issue_h"] < 0).mean()) if both.any() else None}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps({k: summ[k] for k in ("n_noaa_events", "n_with_altpx1", "issue_minus_begin", "onset_minus_begin")}, indent=1))
    for k, v in summ["ops"].items():
        print(k, v["n_matched"], "alert-begin med %.2f h" % v["alert_minus_begin"]["median"], "alert-issue med %.2f h" % v["alert_minus_issue"]["median"],
              "before issue %.0f%%" % (100 * v["share_before_issue"]))


if __name__ == "__main__":
    main()
