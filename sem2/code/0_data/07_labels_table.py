"""Build the supplementary tables of hand labels and NOAA catalogue events (CSV/JSON) from the labels, the catalogue and the review data.

논문 부록용 손라벨·카탈로그 표.
손라벨(소스 5기 168개는 학습 라벨 커밋, Metop03 67개는 시험 라벨 커밋)마다 onset·end·지속·peak 수·세기·작은 이벤트·unsure·메모와
±24 h 안의 카탈로그 begin(NOAA SEP 목록, GOES ≥10 MeV ≥10 pfu)을 붙인다. Metop03 은 최종 운용점의 탐지 결과(시드 3개 중 TP 인 수)도
붙인다(06_review_labels.py 가 만든 results/paper/review_1017/review_data.json 의 판정, 본 표와 같은 일대일 채점).
카탈로그 표는 이벤트마다 ±24 h 안 손라벨이 있는 위성.
세기 = 이벤트 중 median ÷ onset 전 24 h median(채점 s 와 같은 정의), 작은 이벤트 = 1.2배 미만.
Usage (from sem2/): python code/0_data/07_labels_table.py
Output: results/paper/labels_1018.csv, catalogue_1018.csv, labels_catalogue_1018.json
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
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
import dataset as dsm
import match

OUT = S.ACTA / "results/paper"
H = 3_600_000
SATS = S.sel.TRAIN_SOURCES["all5"] + ["metop03"]
MODES = {"fsm": "always-on rule", "ai": "always-on TCN", "gated": "rule-gated TCN"}


def iso(ms):
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M") if np.isfinite(ms) else ""


def main():
    cat = pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv"))
    cat["begin_ms"] = pd.to_datetime(cat.begin_time, utc=True).astype("int64") // 10**6
    rv = json.loads((OUT / "review_1017/review_data.json").read_text(encoding="utf-8"))
    det = {k: {} for k in MODES}
    for key, run in rv["RUN_DATA"].items():
        if run["bg"] != "final":
            continue
        for m in run["modes"]:
            for a in m["alerts"]:
                if a["verdict"] == "TP":
                    det[m["key"]][a["ref"]] = det[m["key"]].get(a["ref"], 0) + 1
    period = T.test_period()
    rows = []
    for sat in SATS:
        test = sat == "metop03"
        L = dsm.load_hand_labels(sat, commit=S.TEST_LABEL if test else S.TRAIN_LABEL)
        refs = dsm.event_refs(L, S.BIN)
        t, x = (S.test_raw()[:2] if test else S.src_raw(sat)[:2])
        refs = T.with_small(refs, t, x)
        inten = S.tr8.event_intensity(refs, t, x)
        for i, r in refs.reset_index(drop=True).iterrows():
            lab = L.iloc[i]
            near = cat[np.abs(cat.begin_ms - r.onset_raw_ms) <= 24 * H]
            row = {"sat": sat, "set": "시험" if test else "소스", "event_id": int(r.ref_id), "onset_utc": iso(r.onset_raw_ms),
                   "end_utc": iso(r.end_raw_ms), "duration_h": round((r.end_raw_ms - r.onset_raw_ms) / H, 1),
                   "n_peaks": int(r.n_peaks), "intensity": round(float(inten[i]), 2) if np.isfinite(inten[i]) else None,
                   "small": bool(r.small), "unsure": bool(r.unsure), "note": "" if pd.isna(lab.note) else str(lab.note),
                   "catalogue_id": ";".join(str(int(v)) for v in near.catalogue_id) or "",
                   "catalogue_max_pfu": ";".join(f"{v:g}" for v in near.max_pfu) or ""}
            if test:
                bnd = np.asarray(match.boundary_events(refs.iloc[[i]], *period), dtype=bool)
                row["scored"] = bool((period[0] < r.onset_ms <= period[1]) and not bnd.any())   # 시험 경계 24 h 안이면 채점 제외
                for k in MODES:
                    row[f"tp_seeds_{k}"] = det[k].get(int(r.ref_id), 0)
            rows.append(row)
    lab = pd.DataFrame(rows)
    crow = []
    for _, c in cat.iterrows():
        near = lab[np.abs(pd.to_datetime(lab.onset_utc, utc=True).astype("int64") // 10**6 - c.begin_ms) <= 24 * H]
        crow.append({"catalogue_id": int(c.catalogue_id), "begin_utc": iso(c.begin_ms),
                     "max_utc": pd.Timestamp(c.max_time).strftime("%Y-%m-%d %H:%M"), "max_pfu": c.max_pfu,
                     "flare": "" if pd.isna(c.flare_class) else str(c.flare_class), "location": "" if pd.isna(c.location) else str(c.location),
                     "cme_kms": None if pd.isna(c.cme_speed_kms) else int(c.cme_speed_kms),
                     "period": "소스(2013–2018)" if c.begin_ms < pd.Timestamp("2019-01-01", tz="UTC").value // 10**6 else "시험(2019–2026)",
                     "labeled_sats": ";".join(sorted(set(near.sat))), "n_labeled_sats": int(near.sat.nunique())})
    cat_t = pd.DataFrame(crow)
    OUT.mkdir(parents=True, exist_ok=True)
    lab.to_csv(OUT / "labels_1018.csv", index=False)
    cat_t.to_csv(OUT / "catalogue_1018.csv", index=False)
    summ = {"n_labels": lab.groupby("sat").size().to_dict(), "n_small": lab.groupby("sat").small.sum().astype(int).to_dict(),
            "n_unsure": lab.groupby("sat").unsure.sum().astype(int).to_dict(),
            "n_catalogue": int(len(cat_t)), "n_catalogue_test": int((cat_t.period != "소스(2013–2018)").sum())}
    (OUT / "labels_catalogue_1018.json").write_text(json.dumps({"labels": lab.to_dict("records"), "catalogue": cat_t.to_dict("records"),
                                                              "summary": summ}, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
