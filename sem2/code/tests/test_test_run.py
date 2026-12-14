"""Tests of the Metop-C test-period runner and scorer (metopc_run) on synthetic data, covering every condition type.
metop03 시험 채점 실행기 테스트: 합성 자료로 1차·2차 모든 조건 종류가 같은 실행기로 끝까지 돈다.
연속 실행(④), 경계 이벤트 제외(②), 구간 집계(③), 2022-01-01 의 AI 모델 교체·table load, tick 지표, 출력 파일."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import importlib
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

import dataset as dsm  # noqa: E402
import match  # noqa: E402
from onboard_detector.actionpoint import APConfig  # noqa: E402
from onboard_detector.step import ChannelParams  # noqa: E402
from onboard_detector.tables import Tables  # noqa: E402

tr = importlib.import_module("metopc_run")
BIN = 15 * 60 * 1000
CH = "omni_p6"
START = tr.ft.ms("2021-10-01")
SWITCH = tr.ft.ms("2022-01-01")
END = tr.ft.ms("2022-02-15")
P = {CH: ChannelParams(1, 3.0, 0.0011111111111111111)}
PERIODS = {"main": (SWITCH, END), "aux_2019": (START, END)}
EVENTS = [("2021-11-10T06:00:00.000Z", "2021-11-11T06:00:00.000Z"),      # 교체 전
          ("2022-01-01T05:00:00.000Z", "2022-01-01T20:00:00.000Z"),      # 경계 ±24 h(②로 빠짐)
          ("2022-01-20T03:00:00.000Z", "2022-01-21T03:00:00.000Z")]


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(START + BIN, END + 1, BIN, dtype=np.int64)
    x = 1.0 + 0.1 * rng.standard_normal(len(t))
    for a, b in EVENTS:
        x[(t > tr.ft.ms(a)) & (t <= tr.ft.ms(b))] = 9.0
    x[(t > tr.ft.ms("2022-02-01")) & (t <= tr.ft.ms("2022-02-01") + 2 * BIN)] = 6.0     # 짧은 스파이크
    labels = pd.DataFrame({"event_id": [str(i + 1) for i in range(3)], "onset": [a for a, _ in EVENTS],
                           "end": [b for _, b in EVENTS], "peaks": "", "unsure": "False"})
    return t, {CH: x}, labels


def model_a(w):
    return float(1 / (1 + np.exp(-(w[0, -1] - 2.0))))


def model_b(w):
    return float(1 / (1 + np.exp(-(w[0, -1] - 4.0))))


def spec(name, mode, schedule=None, loads=(), periods=PERIODS, gate_n=2, k=3.0):
    params = {CH: ChannelParams(1, k, 0.0011111111111111111)}
    return tr.Spec(name, mode, params, APConfig(mode, gate_n, 2), BIN, 450, dict(periods), classifier_inputs=[CH],
                   tau=0.5 if schedule else None, schedule=schedule, loads=list(loads))


def all_specs():
    retune = Tables({CH: ChannelParams(3, 5.0, 0.0011111111111111111)}, APConfig("always_on_rule", 3, 2), BIN, 450,
                    0.5, [], None, [CH], [CH])
    main = {"main": PERIODS["main"]}
    return [spec("rule_source", "always_on_rule"),
            spec("rule_retune_2021", "always_on_rule", loads=[(SWITCH, retune)], periods=main),
            spec("primary_gated", "gated", [(START, model_a)]),
            spec("primary_always_on", "always_on_classifier", [(START, model_a)]),
            spec("finetune_2021_gated", "gated", [(START, model_a), (SWITCH, model_b)], periods=main),
            spec("scratch_2021_gated", "gated", [(SWITCH, model_b)], periods=main)]


def refs_for(labels):
    return {"hand_labels": match.hand_label_refs(labels, BIN),
            "catalogue": pd.DataFrame({"ref_id": [1, 2], "onset_ms": [tr.ft.ms(EVENTS[0][0]), tr.ft.ms(EVENTS[2][0])]})}


def test_all_conditions_run_to_the_end(tmp_path):
    t, means, labels = synthetic()
    refs, y_refs = refs_for(labels), dsm.event_refs(labels, BIN)
    summ, tms = [], []
    for s in all_specs():
        run = tr.run_spec(s, t, means)
        rows, tm, tabs = tr.score_spec(s, run, refs, y_refs)
        tr.write_spec(tmp_path, s, run, rows, tabs)
        summ += rows
        tms += tm
        assert (tmp_path / s.name / "alert_log.csv").exists() and (tmp_path / s.name / f"{s.name}.xlsx").exists()
    df = pd.DataFrame(summ)
    assert set(df["spec"]) == {s.name for s in all_specs()}
    main = df[(df["period"] == "main") & (df["reference_set"] == "hand_labels")]
    assert (main["n_boundary_excluded"] == 1).all() and (main["n_events"] == 1).all()     # ② 경계 이벤트 제외
    aux = df[(df["period"] == "aux_2019") & (df["reference_set"] == "hand_labels")]
    assert (aux["n_events"] == 3).all() and (aux["n_boundary_excluded"] == 0).all()   # 보조 구간에서는 2022-01-01 이 경계가 아님
    rs = df[(df["spec"] == "rule_source") & (df["reference_set"] == "hand_labels")].set_index("period")
    assert rs.loc["main", "obs_days"] < rs.loc["aux_2019", "obs_days"]          # ③ 구간 안 tick 만
    assert {"fp_duplicate", "fp_during_event", "fp_no_event"} <= set(df.columns)
    kinds = {(m["spec"], m["kind"]) for m in tms}
    assert ("rule_source", "rule_exceedance") in kinds and ("primary_always_on", "classifier_probability") in kinds
    assert not any(m["spec"].endswith("gated") for m in tms)
    assert (tmp_path / "rule_retune_2021" / "table_load.json").exists()
    log = pd.read_csv(tmp_path / "rule_source" / "alert_log.csv")
    first = log[log["kind"] == "ALERT"].iloc[0]                  # 2022-01-01 경계 이벤트의 경보
    assert first["hand_labels_verdict"] == "boundary_excluded" and first["time_utc"].startswith("2022-01-01")


def test_model_switch_keeps_detector_state_before_switch():
    t, means, _ = synthetic()
    s_all = {s.name: s for s in all_specs()}
    a = tr.run_spec(s_all["primary_gated"], t, means)
    b = tr.run_spec(s_all["finetune_2021_gated"], t, means)
    c = tr.run_spec(s_all["scratch_2021_gated"], t, means)
    ra, rb = next(iter(a["recs"].values())).alerts(), next(iter(b["recs"].values())).alerts()
    pre = lambda r: r[r["alert_ms"] < SWITCH][["alert_ms", "cleared_ms"]].to_numpy()
    np.testing.assert_array_equal(pre(ra), pre(rb))
    assert all(a["probs"][k] == b["probs"][k] for k in b["probs"] if k < SWITCH)
    assert any(a["probs"][k] != b["probs"][k] for k in b["probs"] if k >= SWITCH and k in a["probs"])
    assert c["probs"] and min(c["probs"]) >= SWITCH                             # 교체 전 분류기 출력 없음


def test_identical_table_load_changes_nothing():
    t, means, _ = synthetic()
    same = Tables(dict(P), APConfig("always_on_rule", 2, 2), BIN, 450, 0.5, [], None, [CH], [CH])
    a = tr.run_spec(spec("x", "always_on_rule"), t, means)
    b = tr.run_spec(spec("y", "always_on_rule", loads=[(SWITCH, same)]), t, means)
    ra, rb = (next(iter(r["recs"].values())).alerts() for r in (a, b))
    np.testing.assert_array_equal(ra[["alert_ms", "cleared_ms"]].to_numpy(), rb[["alert_ms", "cleared_ms"]].to_numpy())
    assert b["table_load"][0]["changes"] == {}


def test_test_period_constants():
    assert tr.run_end() == "2026-10-01" and tr.TEST_START == "2022-01-01" and tr.RUN_START == "2019-01-01"
    assert set(tr.periods(True)) == {"main", "aux_2019_2021"} and set(tr.periods(False)) == {"main"}
    assert tr.periods(True)["aux_2019_2021"] == (tr.ft.ms("2019-01-01"), tr.ft.ms("2022-01-01"))   # 보조 2019–2021


def tradeoff_setup():
    t, means, labels = synthetic()
    refs = refs_for(labels)["hand_labels"]
    main = {"main": PERIODS["main"]}
    specs = [spec("primary_always_on", "always_on_classifier", [(START, model_a)], periods=main),
             spec("primary_gated", "gated", [(START, model_a)], periods=main),
             spec("rule_source", "always_on_rule", periods=main, k=3.0)]
    runs = {s.name: tr.run_spec(s, t, means) for s in specs}
    live = {s.name: tr.score_spec(s, runs[s.name], {"hand_labels": refs}, None)[0][0] for s in specs}
    return t, means, refs, specs, runs, live


def test_tradeoff_envelope_marks_oof_point_and_matches_run():
    """trade-off 포락선: 전체 격자, 축 값마다 나머지 최적(선택 규칙 순서), 축마다 OOF(표) 값 하나 표시, OOF 점은 실제 실행과 같다."""
    t, means, refs, specs, runs, live = tradeoff_setup()
    rows, grids = tr.tradeoff(specs, runs, live, refs, t, means)
    rows = pd.DataFrame(rows)
    nt = len(tr.trm.TAU_GRID)
    assert len(grids["grid_gated"]) == 2 * 6 * 6 * nt and len(grids["grid_always_on_classifier"]) == 6 * nt
    assert len(grids["grid_rule_rule_source"]) == len(tr.sw.W_GRID) * len(tr.sw.K_GRID) * len(tr.sw.N_GRID)
    assert min(tr.trm.TAU_GRID) >= 0.5
    axes = {"primary_always_on": {"tau": tr.trm.TAU_GRID, "alert_m": tr.trm.M_GRID},
            "primary_gated": {"tau": tr.trm.TAU_GRID, "alert_m": tr.trm.M_GRID, "gate_n": tr.trm.GATE_N_GRID,
                              "gate_close": tr.trm.GATE_CLOSE_GRID},
            "rule_source": {"bg_window_days": tr.sw.W_GRID, "k": tr.sw.K_GRID, "gate_n": tr.sw.N_GRID}}
    key = {"primary_always_on": "grid_always_on_classifier", "primary_gated": "grid_gated", "rule_source": "grid_rule_rule_source"}
    for s in specs:
        g = grids[key[s.name]]
        for param, grid in axes[s.name].items():
            r = rows[(rows["spec"] == s.name) & (rows["param"] == param)]
            assert len(r) == len(grid) and r["oof_value"].sum() == 1
            for _, x in r.iterrows():                                    # 포락선 = 그 값에서 F1 최고
                assert x["f1"] == g[g[param] == x["value"]]["f1"].max() or np.isnan(x["f1"])
        pt = rows[(rows["spec"] == s.name) & (rows["param"] == "oof_point")].iloc[0]
        assert (pt["tp"], pt["fp"], pt["fn"]) == tuple(live[s.name][k] for k in ("tp", "fp", "fn"))
    assert {"meets_pod_0.8", "meets_far_0.15", "meets_ai_call_frac_0.3"} <= set(rows.columns)


def test_ap_scan_equals_core_rerun():
    """건너뛰기(아무 변화 없는 tick)를 쓴 ap_scan 이 코어 rerun_ap + replay.Recorder 와 같은 경보·집계를 낸다."""
    import replay
    t, means, refs, specs, _, _ = tradeoff_setup()
    probs = {int(x): model_a(np.array([[v]])) for x, v in zip(t, means[CH])}
    for s in specs:
        ticks = tr.detector_ticks(s, s.params, t, means)
        if s.mode == "always_on_classifier":
            ticks = [tr.dataclasses.replace(q, watch=None) for q in ticks]
        a, b = s.periods["main"]
        inp, judge, inferable, nxt = tr.scan_inputs(ticks, a, b)
        for n, m, tau, gc in ((1, 1, 0.5, "rule"), (2, 3, 0.9, "classifier"), (4, 2, 0.7, "rule")):
            cfg = tr.dataclasses.replace(s.cfg, gate_n=n, alert_m=m, gate_close=gc)
            clf = None if s.mode == "always_on_rule" else tr.StoredClassifier(probs, tau)
            al, obs, ai = tr.ap_scan(ticks, cfg, clf, list(s.watchpoints), inp, judge, inferable, nxt, s.bin_ms)
            res = tr.stm.rerun_ap(ticks, cfg, clf, list(s.watchpoints))
            rec = replay.Recorder(s.bin_ms, period=(a, b))
            for q, r in zip(ticks, res):
                rec.add(tr.dataclasses.replace(q, ap=r))
            ref = rec.alerts()
            np.testing.assert_array_equal(al[["alert_ms", "cleared_ms"]].to_numpy(), ref[["alert_ms", "cleared_ms"]].to_numpy())
            assert obs == rec.summary()
            assert ai == float(np.mean([r.gate_open for r, k in zip(res, inp) if k]))


def test_kind_table_counts_and_intensity_bins():
    """이벤트 종류별 표: 카탈로그 대응 + 손라벨에만 = 전체, u + u 아님 = 전체, 세기 3구간 합 = 전체, 맞춘 수가 요약과 같다."""
    t, means, labels = synthetic()
    labels.loc[0, "unsure"] = "True"
    on = tr.ft.ms(EVENTS[2][0])
    cat = pd.DataFrame({"ref_id": [7], "onset_ms": [on], "begin_ms": [on], "flare_ms": [on]})
    hand = match.attach_catalogue(match.hand_label_refs(labels, BIN), cat)
    hand = tr.intensity_bins(hand, t, means[CH], [2.0, 9.5])
    assert (hand["intensity_bin"] == "2.00-9.50").all() and (hand["intensity"] > 5).all()
    assert tr.intensity_bins(hand, t, means[CH], [1.0, 2.0])["intensity_bin"].eq(">=2.00").all()
    s = spec("primary_always_on", "always_on_classifier", [(START, model_a)], periods={"aux_2019": (START, END)})
    rows, _, tabs = tr.score_spec(s, tr.run_spec(s, t, means), {"hand_labels": hand}, None)
    k = tabs["kinds_aux_2019"].set_index(["kind", "group"])
    for kind in ("catalogue", "unsure", "intensity", "n_peaks"):
        assert k.loc[kind, "n_events"].sum() == rows[0]["n_events"] and k.loc[kind, "tp"].sum() == rows[0]["tp"]
    assert k.loc[("catalogue", "catalogue_matched"), "n_events"] == 1 and k.loc[("unsure", "u"), "n_events"] == 1


def test_freeze_check_refuses_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "FREEZE", tmp_path / "_freeze.json")
    state = {"tag": "", "combo": "C1", "labels": {"commit": "x"}, "catalogue_csv_sha256": "c", "core_sha256": {"a": 1},
             "sources": {"metop01": {"seeds": {"0": {"deploy_pt": "d0"}}}}}
    monkeypatch.setattr(tr, "freeze_record", lambda *a, **k: json.loads(json.dumps(state)))
    with pytest.raises(SystemExit):
        tr.check_freeze("", "x", "C1")                                          # 고정 파일 없음
    (tmp_path / "_freeze.json").write_text(json.dumps(state), encoding="utf-8")
    tr.check_freeze("", "x", "C1")                                              # 같으면 통과
    state["sources"]["metop01"]["seeds"]["0"]["deploy_pt"] = "changed"
    with pytest.raises(SystemExit):
        tr.check_freeze("", "x", "C1")


def test_reference_sets_have_two_sensitivities():
    from sweep_full import TEST_LABEL                                       # 원고의 시험 라벨(v2) 커밋
    refs, _, rec = tr.reference_sets(TEST_LABEL, BIN)
    assert set(refs) == {"hand_labels", "hand_no_unsure", "hand_catalogue_only", "catalogue"}
    assert len(refs["hand_no_unsure"]) <= len(refs["hand_labels"]) and refs["hand_catalogue_only"]["catalogue_id"].notna().all()
    assert rec["files"]["metop03"]["sha256"]
