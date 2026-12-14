"""Tests of the event-level scorer (match): TP/FN/FP reasons, alert-to-event assignment, delays, tick metrics, Excel output.
운용 채점기 테스트: TP, FN, 중복, 창 겹침, 해제, 이벤트 도중 FP, 배정 우선순위 ①②③, Excel 출력."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import itertools

import numpy as np
import pandas as pd
import pytest

import match

H = match.H_MS
T0 = 1_546_300_800_000                          # 2019-01-01T00:00Z
BIN = 15 * 60 * 1000
OBS = {"obs_days": 10.0, "alert_occupancy_h": 5.0, "n_ticks": 960, "n_alert_ticks": 20}


def alerts(times_h, cleared_h=None):
    c = cleared_h or [None] * len(times_h)
    return pd.DataFrame({"alert_id": np.arange(1, len(times_h) + 1),
                         "alert_ms": [T0 + int(t * H) for t in times_h],
                         "cleared_ms": [np.nan if x is None else float(T0 + int(x * H)) for x in c]})


def cat_refs(times_h):
    return pd.DataFrame({"ref_id": np.arange(1, len(times_h) + 1), "onset_ms": [T0 + int(t * H) for t in times_h]})


def label_refs(onsets_h, ends_h, n_peaks=None):
    return pd.DataFrame({"ref_id": np.arange(1, len(onsets_h) + 1),
                         "onset_ms": [T0 + int(t * H) for t in onsets_h],
                         "end_ms": [float(T0 + int(t * H)) for t in ends_h],
                         "n_peaks": n_peaks or [1] * len(onsets_h), "unsure": [False] * len(onsets_h)})


def verdicts(a_log):
    ids = [None if pd.isna(m) else int(m) for m in a_log["matched_id"]]
    return list(zip(a_log["verdict"], ids, a_log["fp_reason"]))


def test_tp_and_fn():
    a, ev, s = match.score(alerts([2]), cat_refs([0, 100]), "catalogue", OBS)
    assert verdicts(a) == [("TP", 1, "")]
    assert list(ev["verdict"]) == ["TP", "FN"] and ev["onset_offset_h"].iat[0] == 2
    assert (s["tp"], s["fn"], s["fp"], s["n_events"]) == (1, 1, 0, 2)
    assert s["f1"] == pytest.approx(2 / 3) and s["miss_rate"] == 0.5


def test_duplicate_is_fp_and_earlier_alert_wins():
    a, _, s = match.score(alerts([-10, 5]), cat_refs([0]), "catalogue", OBS)
    assert verdicts(a) == [("TP", 1, ""), ("FP", None, "duplicate")]
    assert s["fp_duplicate"] == 1 and s["fp_per_obs_day"] == pytest.approx(0.1)


def test_tolerance_boundary_inclusive():
    a, _, _ = match.score(alerts([-24, 24 + 1 / 3600]), cat_refs([0]), "catalogue", OBS)
    assert verdicts(a) == [("TP", 1, ""), ("FP", None, "no_event")]


def test_overlapping_windows_keep_both_tp():
    # 가장 가까운 이벤트에 붙이는 배정이면 16h ALERT 가 E2(14h 거리)로 가서 E1 이 FN 이 된다.
    a, ev, s = match.score(alerts([16, 40]), cat_refs([0, 30]), "catalogue", OBS)
    assert (s["tp"], s["fp"], s["fn"]) == (2, 0, 0)
    assert verdicts(a) == [("TP", 1, ""), ("TP", 2, "")]


def test_overlap_nearest_greedy_counterexample():
    a, _, s = match.score(alerts([2, 10]), cat_refs([-20, 0]), "catalogue", OBS)
    assert s["tp"] == 2 and verdicts(a) == [("TP", 1, ""), ("TP", 2, "")]


def test_max_matching_then_earliest_alerts():
    # A(10h) 는 E1 만, B(20h) 는 둘 다, C(30h) 는 E2 만. 최대 2개 중 가장 이른 집합 {A, B}.
    a, _, _ = match.score(alerts([10, 20, 30]), cat_refs([0, 40]), "catalogue", OBS)
    assert verdicts(a) == [("TP", 1, ""), ("TP", 2, ""), ("FP", None, "duplicate")]


def test_tie_rule_earlier_alert_to_earlier_event():
    a, ev, _ = match.score(alerts([4, 2]), cat_refs([10, 0]), "catalogue", OBS)
    # alert_id 2(2h) 가 이른 이벤트 ref 2(0h), alert_id 1(4h) 이 ref 1(10h)
    assert verdicts(a) == [("TP", 1, ""), ("TP", 2, "")]
    assert ev.set_index("ref_id")["onset_offset_h"].to_dict() == {1: -6.0, 2: 2.0}


def _brute(a_ms, r_ms, tol):
    """모든 ALERT 부분집합 중 일대일 배정이 되는 것: 크기 최대, 그중 시각 순서로 가장 이른 집합."""
    order = sorted(range(len(a_ms)), key=lambda i: (a_ms[i], i))
    best = None
    for k in range(len(a_ms), -1, -1):
        for sub in itertools.combinations(order, k):
            ok = any(all(abs(a_ms[i] - r_ms[j]) <= tol for i, j in zip(sub, perm))
                     for perm in itertools.permutations(range(len(r_ms)), k))
            if ok:
                key = sorted((a_ms[i], i) for i in sub)
                best = key if best is None or key < best else best
        if best is not None:
            return {i for _, i in best}
    return set()


@pytest.mark.parametrize("seed", range(40))
def test_priority_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    a_ms = sorted((rng.integers(0, 120, size=rng.integers(1, 7)) * H).tolist())
    r_ms = (rng.integers(0, 120, size=rng.integers(1, 4)) * H).tolist()
    got = set(match.match_onsets(np.array(a_ms), np.array(r_ms), 24 * H))
    assert got == _brute(a_ms, r_ms, 24 * H)


def test_release_confirmed_and_offsets():
    a, ev, s = match.score(alerts([1, 101, 201], [60, 180, None]), label_refs([0, 100, 200], [48, 148, 248]),
                           "hand_labels", OBS)
    assert list(ev["release_offset_h"].iloc[:2]) == [12.0, 32.0] and np.isnan(ev["release_offset_h"].iat[2])
    assert list(ev["release_confirmed"]) == [True, False, False]
    assert s["n_release_confirmed"] == 1 and s["release_offset_h_median"] == 22.0


def test_fp_reasons_during_event_and_no_event():
    a, _, s = match.score(alerts([1, 10, 50, 150]), label_refs([0], [100]), "hand_labels", OBS)
    assert verdicts(a) == [("TP", 1, ""), ("FP", None, "duplicate"), ("FP", None, "during_event"),
                           ("FP", None, "no_event")]
    assert (s["fp_duplicate"], s["fp_during_event"], s["fp_no_event"]) == (1, 1, 1)


def test_catalogue_has_no_during_event():
    a, _, _ = match.score(alerts([50]), cat_refs([0]), "catalogue", OBS)
    assert verdicts(a) == [("FP", None, "no_event")]


def test_sets_scored_separately_and_alert_log():
    al = alerts([1, 30], [40, None])
    per = {"hand_labels": match.score(al, label_refs([0], [20]), "hand_labels", OBS)[:2],
           "catalogue": match.score(al, cat_refs([20]), "catalogue", OBS)[:2]}
    log = match.alert_log_sheet(al, per)
    assert list(log["kind"]) == ["ALERT", "ALERT", "ALERT_CLEARED"]
    assert list(log["hand_labels_verdict"]) == ["TP", "FP", "release_confirmed"]
    assert list(log["catalogue_verdict"])[:2] == ["TP", "FP"]        # 둘 다 창 안: 이른 1h 가 TP, 30h 는 중복


def test_by_n_peaks():
    _, ev, _ = match.score(alerts([1]), label_refs([0, 100], [10, 110], n_peaks=[1, 2]), "hand_labels", OBS)
    pk = match.by_n_peaks(ev)
    assert list(pk["n_peaks"]) == [1, 2] and list(pk["pod"]) == [1.0, 0.0]


def test_hand_label_times_to_bin_end():
    labels = pd.DataFrame({"event_id": [3, 4], "onset": ["2019-01-01T00:07:31.000Z", ""],
                           "peaks": ["2019-01-01T01:00:01.000Z;2019-01-01T02:00:00.000Z", ""],
                           "end": ["2019-01-01T03:00:00.000Z", ""], "unsure": ["False", "True"]})
    r = match.hand_label_refs(labels, BIN)
    assert len(r) == 1 and r["onset_ms"].iat[0] == T0 + BIN and r["end_ms"].iat[0] == T0 + 13 * BIN
    assert r["n_peaks"].iat[0] == 2


def test_excel_sheets(tmp_path):
    al = alerts([1])
    a, ev, s = match.score(al, cat_refs([0]), "catalogue", OBS)
    p = tmp_path / "m.xlsx"
    match.write_excel(p, match.alert_log_sheet(al, {"catalogue": (a, ev)}), {"catalogue": ev},
                      pd.DataFrame([s]), {"catalogue": match.by_n_peaks(ev.assign(n_peaks=1))})
    assert pd.ExcelFile(p).sheet_names == ["alert_log", "events_catalogue", "summary", "n_peaks_catalogue"]


def test_unsure_sensitivity_rows(tmp_path):
    import importlib
    import json
    mm = importlib.import_module("match_cli")
    rdir = tmp_path / "replay"
    rdir.mkdir()
    alerts([1, 101]).to_csv(rdir / "alerts.csv", index=False)
    (rdir / "_replay_manifest.json").write_text(json.dumps({
        "bin_ms": BIN, "preliminary": False, "tables": {"undecided": []}, "summary": OBS,
        "period": {"start_utc": "2019-01-01T00:00:00.000Z", "end_utc": "2019-02-01T00:00:00.000Z"}}), encoding="utf-8")
    lab = pd.DataFrame({"sat": "metop03", "channel": "omni_p6", "event_id": [1, 2],
                        "onset": ["2019-01-01T00:00:00.000Z", "2019-01-05T04:00:00.000Z"], "peaks": ["", ""],
                        "end": ["2019-01-02T00:00:00.000Z", "2019-01-06T00:00:00.000Z"], "note": "",
                        "unsure": ["False", "True"], "labeled_at_utc": "", "gui_git": ""})
    lab.to_csv(tmp_path / "hl.csv", index=False)
    cat = pd.DataFrame({"catalogue_id": [9], "begin_time": ["2019-01-01T00:30:00+00:00"]})
    cat.to_csv(tmp_path / "cat.csv", index=False)
    log, events, summary, peaks, _ = mm.score_replay(rdir, tmp_path / "cat.csv", tmp_path / "hl.csv", label_commit=None)
    s = summary.set_index("reference_set")
    assert list(s.index) == ["catalogue", "hand_labels", "hand_labels_no_unsure"]
    assert (s.loc["hand_labels", "n_events"], s.loc["hand_labels", "tp"], s.loc["hand_labels", "n_unsure"]) == (2, 2, 1)
    assert (s.loc["hand_labels_no_unsure", "n_events"], s.loc["hand_labels_no_unsure", "fp"]) == (1, 1)
    assert "hand_labels_no_unsure_verdict" not in log.columns and set(peaks) == {"hand_labels", "hand_labels_no_unsure"}


def test_event_metrics_far_csi():
    m = match.event_metrics(2, 2, 1, 4.0)
    assert (m["precision"], m["far"], m["pod"]) == (0.5, 0.5, pytest.approx(2 / 3))
    assert m["f1"] == pytest.approx(4 / 7) and m["csi"] == pytest.approx(2 / 5) and m["fp_per_obs_day"] == 0.5
    assert np.isnan(match.event_metrics(0, 0, 3, 0.0)["precision"]) and match.event_metrics(0, 0, 3, 0.0)["pod"] == 0


def test_no_events_gives_numeric_columns():
    a, ev, s = match.score(alerts([5]), cat_refs([]), "catalogue", OBS)
    assert len(ev) == 0 and ev["onset_offset_h"].dtype == float and s["fp"] == 1 and np.isnan(s["pod"])


def test_delay_from_raw_label_time():
    labels = pd.DataFrame({"event_id": [1], "onset": ["2019-01-01T00:07:31.000Z"], "peaks": [""],
                           "end": ["2019-01-01T05:10:00.000Z"], "unsure": ["False"]})
    r = match.hand_label_refs(labels, BIN)
    al = pd.DataFrame({"alert_id": [1], "alert_ms": [T0 + 2 * BIN], "cleared_ms": [float(T0 + 22 * BIN)]})
    _, ev, s = match.score(al, r, "hand_labels", OBS)
    # 매칭은 bin 종료(00:15) 기준, 지연은 원래 시각(00:07:31) 기준
    assert ev["onset_offset_h"].iat[0] == pytest.approx((2 * 900 - 451) / 3600)
    assert ev["onset_offset_bin_h"].iat[0] == pytest.approx(0.25)
    assert ev["release_offset_h"].iat[0] == pytest.approx((22 * 900 - (5 * 3600 + 600)) / 3600)
    assert ev["release_offset_bin_h"].iat[0] == pytest.approx((22 - 21) * 0.25)
    assert s["onset_offset_h_median"] == pytest.approx(ev["onset_offset_h"].iat[0])


def test_catalogue_same_begin_is_one_onset():
    cat = pd.DataFrame({"catalogue_id": [8, 9, 10], "begin_time": ["2014-01-06T09:15:00+00:00"] * 2
                        + ["2014-02-20T08:50:00+00:00"]})
    refs = match.catalogue_refs(cat, BIN)
    assert list(refs["ref_id"]) == [8, 10] and list(refs["merged_ids"]) == ["8;9", "10"]
    al = pd.DataFrame({"alert_id": [1], "alert_ms": [refs["onset_ms"].iat[0] + H], "cleared_ms": [np.nan]})
    s = match.score(al, refs.iloc[:1], "catalogue", OBS)[2]
    assert (s["tp"], s["fn"]) == (1, 0)                          # 두 번째 행이 FN 으로 남지 않음


# ── 시험 경계 ─────────────
def test_score_period_cuts_and_excludes_boundary_events():
    """채점은 (a, b] 만. 경계 ±24 h 안 onset 이벤트(10 h, 995 h)는 주 채점에서 빼고, 그 근처 경보(12 h, 996 h)도 FP 로 세지 않는다."""
    a, b = T0, T0 + 1000 * H
    refs = pd.DataFrame({"ref_id": [1, 2, 3, 4], "onset_ms": [T0 + int(t * H) for t in (10, 500, 995, -100)]})
    al = pd.DataFrame({"alert_id": [1, 2, 3, 4, 5, 6], "alert_ms": [T0 + int(t * H) for t in (-5, 12, 501, 700, 996, 1010)],
                       "cleared_ms": np.nan})
    a_log, ev, s, excl = match.score_period(al, refs, "catalogue", {"obs_days": 41.0, "n_ticks": 10, "n_alert_ticks": 1}, a, b)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 0) and sorted(excl["ref_id"]) == [1, 3]
    assert list(a_log["alert_id"]) == [3, 4] and s["n_boundary_excluded"] == 2
    assert match.boundary_events(refs, a, b).tolist() == [True, False, True, False]


def test_alert_log_has_four_alert_times():
    """경보 로그는 bin 종료·bin 확정(자료 시간)·판정·명령 송신 시각을 나눠 둔다. 리플레이는 앞의 둘만 채운다."""
    al = pd.DataFrame({"alert_id": [1], "alert_ms": [T0 + 4 * BIN], "cleared_ms": [float(T0 + 8 * BIN)],
                       "alert_confirm_ms": [float(T0 + 4 * BIN + 20_000)], "cleared_confirm_ms": [float(T0 + 8 * BIN + 9_000)]})
    refs = cat_refs([1.0])
    a_log, ev, _ = match.score(al, refs, "catalogue", OBS)
    log = match.alert_log_sheet(al, {"catalogue": (a_log, ev)})
    assert {"time_utc", "bin_confirmed_utc", "decision_utc", "command_sent_utc"} <= set(log.columns)
    assert log["kind"].tolist() == ["ALERT", "ALERT_CLEARED"]
    assert log["bin_confirmed_utc"].iat[0] == match.iso(T0 + 4 * BIN + 20_000) and log["decision_utc"].iat[0] == ""


def test_tick_metrics_perfect_classifier():
    y = np.array([0, 0, 1, 1, 0, 1])
    m = match.tick_metrics(y, y.astype(float), tau=0.5)
    assert (m["pr_auc"], m["roc_auc"], m["brier"], m["tss"], m["hss"]) == (1.0, 1.0, 0.0, 1.0, 1.0)


def test_tick_metrics_contingency_values():
    """a=3, b=2, c=1, d=10: TSS = 3/4 − 2/12, HSS = 2(30 − 2) / (4·11 + 5·12)."""
    y = np.array([1] * 4 + [0] * 12)
    pos = np.array([1, 1, 1, 0] + [1, 1] + [0] * 10, dtype=float)
    m = match.tick_metrics(y, positive=pos)
    assert (m["a"], m["b"], m["c"], m["d"]) == (3, 2, 1, 10)
    assert m["tss"] == pytest.approx(0.75 - 2 / 12) and m["hss"] == pytest.approx(56 / 104)


def test_tick_metrics_skip_missing_and_single_class():
    y = np.array([0, 1, 1, 0])
    m = match.tick_metrics(y, np.array([0.1, np.nan, 0.9, 0.2]), tau=0.5)
    assert m["n_ticks"] == 3 and m["roc_auc"] == 1.0
    one = match.tick_metrics(np.zeros(4), np.array([0.1, 0.2, 0.3, 0.4]), tau=0.5)
    assert np.isnan(one["pr_auc"]) and np.isnan(one["roc_auc"]) and np.isnan(one["tss"])
    r = match.tick_metrics(y, positive=np.array([0, np.nan, 1, 0]))
    assert r["n_ticks"] == 3 and (r["a"], r["b"], r["c"], r["d"]) == (1, 0, 0, 2)


def test_fp_reason_codes_counted_in_summary():
    """FP 사유: 중복(duplicate)·이벤트 도중(during_event)·이벤트 없음(no_event)을 요약에 센다."""
    refs = label_refs([10], [100])
    _, _, s = match.score(alerts([12, 20, 60, 300]), refs, "hand_labels", OBS)
    assert (s["tp"], s["fp_duplicate"], s["fp_during_event"], s["fp_no_event"]) == (1, 1, 1, 1)


def test_catalogue_begin_and_flare_delays():
    """카탈로그 대응 이벤트는 GOES begin_time·flare_time 기준 지연도 남긴다(보조, 손라벨 onset 기준이 주 지표)."""
    cat = pd.DataFrame({"catalogue_id": [7, 8, 9],
                        "begin_time": ["2019-01-01T10:00:00+00:00", "2019-01-10T00:00:00+00:00", "2019-01-10T00:00:00+00:00"],
                        "flare_time": ["2019-01-01T04:00:00+00:00", "2019-01-09T20:00:00+00:00", None]})
    cr = match.catalogue_refs(cat, BIN)
    assert len(cr) == 2 and cr["flare_ms"].iat[1] == T0 + int((9 * 24 - 4) * H)       # 같은 begin 은 작은 ID 행의 flare
    _, ev, s = match.score(alerts([12]), cr, "catalogue", OBS)
    assert ev["offset_begin_h"].iat[0] == pytest.approx(2.0) and ev["offset_flare_h"].iat[0] == pytest.approx(8.0)
    refs = match.attach_catalogue(label_refs([5, 200], [30, 230]), cr)
    assert list(refs["catalogue_id"].astype("float").fillna(-1)) == [7, 8]                # ±24 h 안 begin
    far = match.attach_catalogue(label_refs([180], [260]), cr)
    assert far["catalogue_id"].iat[0] == 8                                               # ±24 h 밖이지만 [onset, end] 안
    _, ev, s = match.score(alerts([12]), refs, "hand_labels", OBS)
    assert ev["onset_offset_h"].iat[0] == pytest.approx(7.0) and ev["offset_begin_h"].iat[0] == pytest.approx(2.0)
    assert s["offset_flare_h_median"] == pytest.approx(8.0) and np.isnan(ev["offset_begin_h"].iat[1])
