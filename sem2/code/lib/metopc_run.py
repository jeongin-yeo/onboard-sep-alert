"""Run every Metop-C (metop03) test condition (rule tables, direct inference, fine-tuned and from-scratch TCN) with one detector runner and score it.

code/lib/metopc_run.py -- metop03 시험 채점 실행기: 1차(바로 추론)·2차(파인튜닝)의 모든 조건을 같은 실행기로 돌린다.

실행(시험 경계 처리): metop03 을 2019-01-01 부터 시험 종료일(poes_io.METOP03_TEST_END, 포함)까지 검출기 하나로
  끊지 않고 돌리고, 채점만 구간으로 자른다. 주 채점 = 2022-01-01 ~ 시험 종료일(모든 조건 공통).
  경계 ±24 h 안 onset 이벤트는 주 채점에서 빼고 따로 낸다(match.score_period),
  유효 관측일·점유는 구간 안 tick 만 센다(replay.Recorder(period)). 입력은 집계 캐시(코어 집계 함수 출력).
  보조 구간은 2019-01-01 ~ 2021-12-31(aux_2019_2021, 파인튜닝 자료를 쓰지 않는 조건만).
조건(spec):
  rule_source              규칙 단독(C1), data/params/<소스>/ 표 그대로(카탈로그 채점 최고 표, 시험 자료로 다시 튜닝하지 않음).
  rule_hand_table          규칙 단독(C1), 손라벨 채점 최고 표(results/rule_sweep_wkn_hand/tables/<소스>/).
  rule_retune_<구간>        2022-01-01 에 code/lib/rule_retune.py 의 재튜닝 표를 TC 에 의한 table load 로 넣는다(TCN 모델 교체와
                           같은 시각). 적용 방식은 onboard_detector.table_load(카운터 0·ALERT 유지, W 증가는 전환).
                           재튜닝하지 않은 구간(이벤트 없음)은 실행하지 않고 상태만 남긴다.
  primary_<모드>            1차: 소스 배포 모델(checkpoints/<소스>/<조합>/seed<k>/deploy.pt)로 바로 추론. gated 는 OOF 선택
                           (primary_gated)과 비교용 방식별 최고(primary_gated_rule_best, primary_gated_classifier_best).
  finetune_<구간>_<모드>    2차: 2022-01-01 에 TCN 모델만 파인튜닝 모델로 바꾼다(검출기 상태·입력 버퍼는 이어짐).
                           파인튜닝 불가(양성 없음) 구간은 1차 모델 그대로이므로 실행하지 않고 primary 와 같다고 적는다.
  scratch_<구간>_<모드>     2차 대조군: 2022-01-01 부터 사전학습 없는 모델. 그 전 tick 은 분류기 출력 없음(학습 전이라
                           TCN 이 없는 운용 상황).
  모드: gated(게이트 = omni_p6), always_on_classifier. τ·M·gate_n·게이트 닫힘 방식은 소스 OOF 선택값(train_cv.py 의 selection.csv) 그대로.
채점: 손라벨(metop03, 있으면)과 NOAA 카탈로그를 따로. 손라벨 민감도 두 가지(hand_no_unsure = u 제외,
  hand_catalogue_only = 카탈로그 대응 이벤트만, 뺀 이벤트 근처 경보는 FP). FP 사유(중복·이벤트 도중·이벤트 없음)는 요약의 fp_<사유>.
  지연 세 기준(손라벨 onset, 카탈로그 begin·flare), 해제 확인(n_release_confirmed), ALERT 점유, AI 호출 비율(게이트 열린 tick ÷ 구간 tick).
trade-off 곡선(tradeoff_curve.csv, 1등 조합만 보고하지 않기 위한 포락선): 주 구간 손라벨 채점의
  F1·POD·FAR·FP율·지연·AI 호출 비율. 전체 격자(tradeoff_grid_*.csv)를 돌리고, 축마다 그 값에서 나머지 축을 최적(선택 규칙 순서)으로 둔
  포락선을 낸다. OOF(표) 값인 점을 표시하고 OOF(표) 점 자체의 행(param = oof_point)도 낸다(시험 최댓값을 대표로 쓰지 않음).
  AI: 1차 always-on 실행의 확률(배포 모델, 판정 가능한 모든 tick)로 gate_close × gate_n × M × τ(τ ≥ 0.5)를
  바꿔 코어 상태기계를 다시 돌린다(τ 행이 τ–F1 곡선). 규칙: omni_p6 의 W × k × N(W·k 마다 검출기, N 은 actionpoint 만 다시).
  격자의 OOF(표) 점이 실제 실행과 다르면 멈춘다.
이벤트 종류별(kinds.csv, 주 구간 손라벨): 카탈로그 대응 / 손라벨에만 있음 / u / u 아님 / peak 수 / 세기 구간별 이벤트 수·맞춘 수·POD·지연.
  세기 = 이벤트 중 omni_p6 15분 평균의 중앙값 ÷ onset 앞 24 h 중앙값. 세기 구간 경계 = 6기 전체 손라벨
  이벤트 세기의 3분위(results/test_metop03/intensity_bins.json 에 고정한 값, 보고용).
목표(참고) 값(거르는 조건 아님): POD ≥ 0.8, FAR ≤ 0.15, AI 호출 비율 ≤ 0.3. 요약의 meets_* 열로 표시만 한다.
  ai_call_frac = 게이트가 열린 tick ÷ 구간 tick(실제 추론 횟수가 아님, always-on 은 1).
고정(freeze, 시험 순서): --freeze 가 시험 전에 소스·시드별 selection.csv, deploy.pt, 소스 표·손라벨 표, 라벨 커밋, 카탈로그,
  코드(git·코어) 해시를 _freeze.json(--tag 가 있으면 _freeze_<tag>.json)에 남기고, 시험 실행은 지금 해시가 그 파일과 같을 때만
  돈다(--no-freeze-check 는 시험용). 이미 있는 고정 파일은 덮어쓰지 않는다.
tick 수준 지표(진단): always-on AI 는 추론한 모든 tick 확률의 PR-AUC·ROC-AUC·Brier·τ 의 TSS·HSS, 규칙은 bin 임계 초과
  여부의 TSS·HSS. 표적은 손라벨 nowcast(dataset.nowcast_target). gated 는 확률이 게이트 열린 tick 에만 있어 내지 않는다.

출력: results/test_metop03/<소스>/rule/ 또는 <소스>/<조합>[_<tag>]/seed<k>/<part>/(part = primary, secondary, primary_secondary)
        summary.csv(spec × 구간 × 정답 집합), tick_metrics.csv, conditions.csv(실행하지 않은 조건 포함), kinds.csv,
        <spec>/alert_log.csv, <spec>/events_<정답>_<구간>.csv, <spec>/excluded_<정답>_<구간>.csv, <spec>/<spec>.xlsx,
        <spec>/table_load.json(table load 가 있을 때), tradeoff_curve.csv, tradeoff_grid_<방식>.csv, _test_manifest.json
사용법(sem2/ 에서):
        python code/lib/metopc_run.py --freeze --label-commit <라벨 커밋> [--tag W30]
        python code/lib/metopc_run.py --source metop01 --part rule --label-commit <라벨 커밋>
        python code/lib/metopc_run.py --source metop01 --combo C1 --seed 0 --part primary,secondary --label-commit <라벨 커밋>
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import dataclasses
import importlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import dataset as dsm
import match
import poes_io
import replay
import training as trm
from onboard_detector import rule
from onboard_detector import step as stm
from onboard_detector.classifier import StoredClassifier
from onboard_detector import table_load as tlm
from onboard_detector import tables as tbm
from onboard_detector.actionpoint import ALERT, ALERT_CLEARED, NOMINAL, Actionpoint, APConfig
from onboard_detector.step import Detector

sw = importlib.import_module("rule_sweep")
sel = importlib.import_module("rule_select")
fin = importlib.import_module("rule_finish")
tr7 = importlib.import_module("train_cv")
ft = importlib.import_module("finetune")
rt = importlib.import_module("rule_retune")
OUT = poes_io.HERE / "results" / "test_metop03"
SAT = ft.TEST_SAT
RUN_START = ft.START                                       # 2019-01-01(검출기 실행 시작)
TEST_START = ft.CONDITIONS["2019-2021"][1]                 # 2022-01-01(모든 조건 공통 시험 기간의 시작)
HAND_TABLES = poes_io.HERE / "results" / "rule_sweep_wkn_hand" / "tables"
FREEZE = OUT / "_freeze.json"
INTENSITY_FILE = OUT / "intensity_bins.json"                # 세기 구간 경계(6기 전체 손라벨 이벤트 세기의 3분위)
AI_MODES = ("gated", "always_on_classifier")
TARGETS = {"pod": (">=", 0.8), "far": ("<=", 0.15), "ai_call_frac": ("<=", 0.3)}  # 목표(참고) 값, 거르지 않음
CURVE_METRICS = ("tp", "fp", "fn", "f1", "pod", "far", "fp_per_obs_day", "onset_offset_h_median", "offset_begin_h_median",
                 "offset_flare_h_median", "alert_occupancy_frac")


def run_end() -> str:
    """시험 종료일(포함)의 다음 날 00:00."""
    return str((pd.Timestamp(poes_io.METOP03_TEST_END) + pd.Timedelta(days=1)).date())


@dataclass
class Spec:
    name: str
    mode: str
    params: dict                       # 채널 -> ChannelParams(검출기 채널 = 게이트 채널 ∪ AI 입력)
    cfg: APConfig
    bin_ms: int
    nominal: int
    periods: dict                      # 구간 이름 -> (a_ms, b_ms]
    watchpoints: list = field(default_factory=lambda: list(trm.GATE_CHANNELS))
    classifier_inputs: list | None = None
    tau: float | None = None
    schedule: list | None = None       # [(시작 ms, 모델)] AI 모델 교체 일정
    loads: list = field(default_factory=list)      # [(적용 ms, tables.Tables)] TC 에 의한 table load
    zero_frame_channel: str | None = None          # 표 값. 집계 캐시 입력에는 이미 적용됨(poes_io.load_agg)
    info: dict = field(default_factory=dict)       # 경로·해시 등 manifest 용


def run_spec(spec: Spec, t_end_ms, means: dict) -> dict:
    """검출기 하나로 전체 기간을 돌린다. 반환: 구간별 Recorder, 규칙 판정 배열, 분류기 확률, table load 기록."""
    clf = None
    if spec.schedule is not None:
        clf = trm.SwitchClassifierWrapper(spec.schedule, spec.classifier_inputs, spec.tau)
    det = Detector(dict(spec.params), spec.cfg, spec.bin_ms, spec.nominal, classifier=clf,
                   watchpoints=list(spec.watchpoints), classifier_inputs=spec.classifier_inputs,
                   zero_frame_channel=spec.zero_frame_channel)
    recs = {p: replay.Recorder(spec.bin_ms, period=ab) for p, ab in spec.periods.items()}
    loads, log = sorted(spec.loads, key=lambda x: x[0]), []
    chs = list(spec.params)
    cols = [np.asarray(means[c], dtype=np.float64).tolist() for c in chs]
    t_list = np.asarray(t_end_ms, dtype=np.int64).tolist()
    watch = np.full(len(t_list), np.nan)
    gate = np.zeros(len(t_list), dtype=bool)
    for i, t in enumerate(t_list):
        while loads and t >= loads[0][0]:
            log += tlm.load_detector(det, loads.pop(0)[1], t)
        tick = det.step_tick(t, {c: cols[j][i] for j, c in enumerate(chs)})
        for r in recs.values():
            r.add(tick)
        if tick.watch in (rule.TRUE, rule.FALSE):
            watch[i] = tick.watch == rule.TRUE
        gate[i] = tick.ap.gate_open
    return {"recs": recs, "t": np.asarray(t_list, dtype=np.int64), "watch": watch, "gate": gate,
            "probs": dict(clf.probs) if clf is not None else {}, "table_load": log + det.table_events}


def score_spec(spec: Spec, run: dict, refs: dict, y_refs: pd.DataFrame | None) -> tuple[list, list, dict]:
    """반환: (요약 행, tick 지표 행, 산출 표 {이름: DataFrame})."""
    alerts = next(iter(run["recs"].values())).alerts()            # episode 는 구간과 무관하게 같다
    summ, ticks, tabs, per_set = [], [], {}, {}
    for p, (a, b) in spec.periods.items():
        rec = run["recs"][p]
        for name, r in refs.items():
            a_log, ev, s, excl = match.score_period(alerts, r, name, rec.summary(), a, b)
            inp = (run["t"] > a) & (run["t"] <= b)
            s["ai_call_frac"] = float(run["gate"][inp].mean()) if inp.any() else np.nan
            summ.append({"spec": spec.name, "mode": spec.mode, "period": p, **s, **target_flags(s)})
            tabs[f"events_{name}_{p}"], tabs[f"excluded_{name}_{p}"] = ev, excl
            if name == "hand_labels" and "intensity_bin" in r:
                tabs[f"kinds_{p}"] = kind_table(ev, r)
            if p == "main":
                per_set[name] = (a_log, ev)
        if y_refs is not None:
            t = run["t"]
            inp = (t > a) & (t <= b)
            y = dsm.nowcast_target(t, y_refs).astype(np.float64)
            if spec.mode == "always_on_classifier":
                p_arr = np.array([run["probs"].get(int(x), np.nan) for x in t])
                ticks.append({"spec": spec.name, "period": p, "kind": "classifier_probability",
                              **match.tick_metrics(y[inp], p_arr[inp], tau=spec.tau)})
            elif spec.mode == "always_on_rule":
                ticks.append({"spec": spec.name, "period": p, "kind": "rule_exceedance",
                              **match.tick_metrics(y[inp], positive=run["watch"][inp])})
    if per_set:
        a, b = spec.periods["main"]
        al = alerts[((alerts["alert_ms"] > a) & (alerts["alert_ms"] <= b)).to_numpy()].reset_index(drop=True)
        tabs["alert_log"] = match.alert_log_sheet(al, {k: (aligned_log(al, v[0]), v[1]) for k, v in per_set.items()})
    return summ, ticks, tabs


def aligned_log(alerts: pd.DataFrame, a_log: pd.DataFrame) -> pd.DataFrame:
    """주 구간 모든 경보에 맞춘 판정. 경계 이벤트 ±24 h 라 채점에서 뺀 경보는 verdict = boundary_excluded."""
    m = alerts[["alert_id"]].merge(a_log, on="alert_id", how="left")
    m["verdict"] = m["verdict"].fillna("boundary_excluded")
    m["fp_reason"] = m["fp_reason"].fillna("")
    return m


def target_flags(s: dict) -> dict:
    """목표(참고) 값을 넘는지(표시만, 선택에 쓰지 않음)."""
    out = {}
    for k, (op, v) in TARGETS.items():
        x = s.get(k, np.nan)
        out[f"meets_{k}_{v}"] = bool(np.isfinite(x) and (x >= v if op == ">=" else x <= v))
    return out


def event_intensity(refs: pd.DataFrame, t_end, x) -> np.ndarray:
    """이벤트 세기: 이벤트 중 15분 평균의 중앙값 ÷ onset 앞 24 h 의 중앙값(최댓값은 SAA 스파이크가 정하므로 중앙값을 쓴다)."""
    t, x = np.asarray(t_end, dtype=np.int64), np.asarray(x, dtype=np.float64)
    out = []
    for on, en in zip(refs["onset_ms"].to_numpy(dtype=np.float64), refs["end_ms"].to_numpy(dtype=np.float64)):
        pre, inev = x[(t > on - 24 * 3_600_000) & (t <= on)], x[(t >= on) & (t <= en)]
        bg = np.nanmedian(pre) if np.isfinite(pre).any() else np.nan
        peak = np.nanmedian(inev) if np.isfinite(inev).any() else np.nan
        out.append(peak / bg if np.isfinite(bg) and bg > 0 else np.nan)
    return np.array(out)


def bin_names(edges: list) -> list:
    return [f"<{edges[0]:.2f}", f"{edges[0]:.2f}-{edges[1]:.2f}", f">={edges[1]:.2f}"]


def intensity_bins(refs: pd.DataFrame, t_end, x, edges: list) -> pd.DataFrame:
    """손라벨 refs 에 intensity·intensity_bin 을 붙인다. 경계 = intensity_bins.json 에 고정한 값(6기 전체 3분위)."""
    out = refs.copy()
    out["intensity"] = event_intensity(out, t_end, x)
    names = bin_names(edges)
    out["intensity_bin"] = [names[int(np.searchsorted(edges, i, side="right"))] if np.isfinite(i) else "" for i in out["intensity"]]
    return out


def kind_table(ev: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """이벤트 종류별 맞춘 수·POD·지연(카탈로그 대응 / 손라벨에만 / u / peak 수 / 세기 구간)."""
    e = ev.merge(refs[["ref_id", "intensity", "intensity_bin"]], on="ref_id", how="left")
    cat = e["catalogue_id"].notna() if "catalogue_id" in e else pd.Series(False, index=e.index)
    groups = [("catalogue", "catalogue_matched", cat), ("catalogue", "hand_only", ~cat),
              ("unsure", "u", e["unsure"] == True), ("unsure", "not_u", e["unsure"] != True)]       # noqa: E712
    groups += [("n_peaks", str(int(k)), e["n_peaks"] == k) for k in sorted(e["n_peaks"].dropna().unique())]
    groups += [("intensity", b, e["intensity_bin"] == b) for b in sorted(set(e["intensity_bin"]) - {""}, key=lambda b: (b[0] != "<", b))]
    rows = []
    for kind, group, m in groups:
        g = e[m.to_numpy()]
        tp = g["verdict"] == "TP"
        rows.append({"kind": kind, "group": group, "n_events": len(g), "tp": int(tp.sum()), "fn": int((~tp).sum()),
                     "pod": float(tp.mean()) if len(g) else np.nan,
                     "onset_offset_h_median": float(g.loc[tp, "onset_offset_h"].median()) if tp.any() else np.nan,
                     "offset_begin_h_median": float(g.loc[tp, "offset_begin_h"].median())
                     if "offset_begin_h" in g and g.loc[tp, "offset_begin_h"].notna().any() else np.nan,
                     "intensity_median": float(g["intensity"].median()) if g["intensity"].notna().any() else np.nan})
    return pd.DataFrame(rows)


def write_spec(out: Path, spec: Spec, run: dict, summ: list, tabs: dict) -> None:
    d = out / spec.name
    d.mkdir(parents=True, exist_ok=True)
    for k, df in tabs.items():
        df.to_csv(d / f"{k}.csv", index=False, lineterminator="\n")
    if run["table_load"]:
        (d / "table_load.json").write_text(json.dumps(run["table_load"], indent=1, ensure_ascii=False, default=str),
                                           encoding="utf-8", newline="\n")
    match.write_excel(d / f"{spec.name}.xlsx", tabs.get("alert_log", pd.DataFrame()),
                      {k[len("events_"):]: v for k, v in tabs.items() if k.startswith("events_")},
                      pd.DataFrame(summ), {k[len("events_"):]: match.by_n_peaks(v) for k, v in tabs.items()
                                           if k.startswith("events_hand_labels")})


# ── 조건 만들기 ──────────────────────────────────────────────
def periods(aux: bool) -> dict:
    p = {"main": (ft.ms(TEST_START), ft.ms(run_end()))}
    if aux:
        p["aux_2019_2021"] = (ft.ms(RUN_START), ft.ms(TEST_START))
    return p


def rule_specs(source: str, retune_dir: Path = rt.OUT) -> tuple[list, list]:
    """규칙 단독 조건. 반환: (실행할 spec, 상태 행)."""
    wpt, apt = tr7.SOURCE_TABLES / source / "watchpoint_table.yaml", tr7.SOURCE_TABLES / source / "actionpoint_table_always_on_rule.yaml"
    tables = poes_io.load_tables(wpt, apt)
    t = tbm.from_tables(tables["watchpoint"], tables["actionpoint"], "always_on_rule")
    base = dict(params=t.channels, cfg=t.ap, bin_ms=t.bin_ms, nominal=t.nominal, watchpoints=t.watchpoints,
                classifier_inputs=t.classifier_inputs, zero_frame_channel=t.zero_frame_channel)
    specs = [Spec("rule_source", "always_on_rule", periods=periods(True), info={"tables": tables["sha256"]}, **base)]
    status = [{"spec": "rule_source", "status": "실행"}]
    hd = HAND_TABLES / source
    if (hd / "watchpoint_table.yaml").exists():
        ht = poes_io.load_tables(hd / "watchpoint_table.yaml", hd / "actionpoint_table_always_on_rule.yaml")
        h = tbm.from_tables(ht["watchpoint"], ht["actionpoint"], "always_on_rule")
        specs.append(Spec("rule_hand_table", "always_on_rule", h.channels, h.ap, h.bin_ms, h.nominal, periods(True),
                          watchpoints=h.watchpoints, classifier_inputs=h.classifier_inputs, zero_frame_channel=h.zero_frame_channel,
                          info={"tables": ht["sha256"]}))
        status.append({"spec": "rule_hand_table", "status": "실행"})
    else:
        status.append({"spec": "rule_hand_table", "status": "손라벨 표 없음(results/rule_sweep_wkn_hand/tables/<소스>/ 에 표가 있어야 한다)"})
    cond = pd.read_csv(retune_dir / "conditions.csv") if (retune_dir / "conditions.csv").exists() else None
    for c in ft.CONDITIONS:
        row = None if cond is None else cond[cond["condition"] == c]
        wr, ar = retune_dir / c / "watchpoint_table.yaml", retune_dir / c / "actionpoint_table_always_on_rule.yaml"
        if row is None or not len(row) or not wr.exists():
            status.append({"spec": f"rule_retune_{c}", "status": "재튜닝 결과 없음(code/lib/rule_retune.py 먼저)" if row is None
                           or not len(row) else str(row["status"].iat[0])})
            continue
        new = poes_io.load_tables(wr, ar)
        nt = tbm.from_tables(new["watchpoint"], new["actionpoint"], "always_on_rule")
        specs.append(Spec(f"rule_retune_{c}", "always_on_rule", periods=periods(False),
                          loads=[(ft.ms(TEST_START), nt)], info={"tables": tables["sha256"], "retune_tables": new["sha256"]},
                          **base))
        status.append({"spec": f"rule_retune_{c}", "status": "실행"})
    return specs, status


def operating_point(sdir: Path, mode: str, gate_close: str | None = None) -> pd.Series:
    """OOF 선택(note 없음). gate_close 를 주면 그 방식의 최고(note = 방식별 최고, 비교용)."""
    s = pd.read_csv(sdir / "selection.csv")
    if gate_close is None:
        s = s[(s["mode"] == mode) & s.get("note", pd.Series(np.nan, index=s.index)).isna()]
    else:
        s = s[(s["mode"] == mode) & (s["note"] == "방식별 최고") & (s["gate_close"] == gate_close)]
    return s.iloc[0]


def ai_specs(source: str, combo: str, seed: int, parts: list, tag: str = "") -> tuple[list, list]:
    import tcn
    channels = fin.COMBOS[combo]
    wpt = tr7.table_path(source, tag)
    tables = poes_io.load_tables(watchpoint_path=wpt)
    bin_ms, nominal = poes_io.aggregation_params(tables)
    params = dsm.channel_params(tables["watchpoint"], list(dict.fromkeys(trm.GATE_CHANNELS + channels)), bin_ms)
    sdir = tr7.run_dir(source, combo, tag) / f"seed{seed}"
    cdir = tr7.ckpt_dir(source, combo, tag) / f"seed{seed}"
    deploy, _ = tcn.load(cdir / "deploy.pt")
    t0, t1 = ft.ms(RUN_START), ft.ms(TEST_START)
    specs, status = [], []

    def add(name, mode, schedule, aux, info, gate_close=None):
        op = operating_point(sdir, mode, gate_close)
        gc = str(op["gate_close"]) if mode == "gated" and isinstance(op.get("gate_close"), str) and op.get("gate_close") else "rule"
        cfg = APConfig(mode, int(op["gate_n"]) if mode == "gated" else 1, int(op["alert_m"]), gate_close=gc)
        specs.append(Spec(name, mode, params, cfg, bin_ms, nominal, periods(aux), classifier_inputs=channels,
                          tau=float(op["tau"]), schedule=schedule, zero_frame_channel=poes_io.zero_frame_channel(tables),
                          info={**info, "operating_point": {**{k: op[k] for k in ("gate_n", "alert_m", "tau")}, "gate_close": gc},
                                "watchpoint_table": tables["sha256"]["watchpoint"]}))
        status.append({"spec": name, "status": "실행"})

    ck = lambda p: {"checkpoint": str(p.relative_to(poes_io.HERE)), "sha256": poes_io.sha256_text(p)}
    for mode in AI_MODES:
        short = "gated" if mode == "gated" else "always_on"
        if "primary" in parts:
            add(f"primary_{short}", mode, [(t0, deploy)], True, {"models": [ck(cdir / "deploy.pt")]})
            if mode == "gated":
                for gc in trm.GATE_CLOSE_GRID:                      # 비교용: 방식별 최고(선택은 primary_gated)
                    add(f"primary_gated_{gc}_best", mode, [(t0, deploy)], True, {"models": [ck(cdir / "deploy.pt")]}, gc)
        if "secondary" in parts:
            for c in ft.CONDITIONS:
                f, s = cdir / f"finetune_{c}.pt", cdir / f"scratch_{c}.pt"
                if f.exists():
                    add(f"finetune_{c}_{short}", mode, [(t0, deploy), (t1, tcn.load(f)[0])], False,
                        {"models": [ck(cdir / "deploy.pt"), ck(f)], "switch_at": TEST_START})
                else:
                    status.append({"spec": f"finetune_{c}_{short}", "status": "파인튜닝 불가(1차 모델 그대로)",
                                   "same_as": f"primary_{short}"})
                if s.exists():
                    add(f"scratch_{c}_{short}", mode, [(t1, tcn.load(s)[0])], False,
                        {"models": [ck(s)], "switch_at": TEST_START, "before_switch": "분류기 출력 없음"})
                else:
                    status.append({"spec": f"scratch_{c}_{short}", "status": "학습 안 함(양성 없음)"})
    return specs, status


def load_inputs(channels: list, tables: dict) -> tuple[np.ndarray, dict]:
    aggs = {c: poes_io.load_agg(SAT, c, tables) for c in channels}
    t = next(iter(aggs.values())).index.asi8 // 10**6
    k = (t > ft.ms(RUN_START)) & (t <= ft.ms(run_end()))
    return t[k], {c: aggs[c]["mean"].to_numpy()[k] for c in channels}


def reference_sets(label_commit, bin_ms: int) -> tuple[dict, pd.DataFrame | None, dict | None]:
    refs = {"catalogue": match.catalogue_refs(pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")), bin_ms)}
    lab = dsm.load_hand_labels(SAT, commit=label_commit)
    if lab is None:
        return refs, None, None
    y_refs = dsm.event_refs(lab, bin_ms)
    hand = match.attach_catalogue(match.hand_label_refs(lab, bin_ms), refs["catalogue"])
    refs = {"hand_labels": hand, "hand_no_unsure": hand[~hand["unsure"]].reset_index(drop=True),
            "hand_catalogue_only": hand[hand["catalogue_id"].notna()].reset_index(drop=True), **refs}
    return refs, y_refs, dsm.label_record([SAT], label_commit)


def ap_scan(ticks: list, cfg: APConfig, clf, wps: list, inp: np.ndarray, judge: np.ndarray, inferable: np.ndarray,
            nxt: np.ndarray, bin_ms: int) -> tuple[pd.DataFrame, dict, float]:
    """코어 actionpoint 를 처음부터 다시 돌린다(stm.rerun_ap 와 같은 결과). gated·always_on_rule 은 아무 변화가 없는 tick
    (NOMINAL, 카운터 0, 규칙 판정 TRUE 아님)을 건너뛴다. 반환: (경보, 구간 집계, AI 호출 비율)."""
    n = len(ticks)
    alert = np.zeros(n, dtype=bool)
    gate = np.zeros(n, dtype=bool)
    ap, eps, i = Actionpoint(cfg), [], 0
    skip = cfg.mode != "always_on_classifier"
    while i < n:
        if skip and ap.state == NOMINAL and ap.n_rule == 0 and ap.n_cls == 0 and ap.n_rel == 0 and nxt[i] != i:
            i = nxt[i]
            continue
        prev = ap.state
        r = stm._ap_step(ap, ticks[i], clf, wps)
        if r.state == ALERT and prev != ALERT:                     # replay.Recorder 와 같은 episode 시작
            eps.append([ticks[i].t_end_ms, None])
        if ALERT_CLEARED in r.events:
            eps[-1][1] = ticks[i].t_end_ms
        alert[i], gate[i] = r.state == ALERT, r.gate_open
        i += 1
    al = pd.DataFrame({"alert_id": np.arange(1, len(eps) + 1), "alert_ms": np.array([e[0] for e in eps], dtype=np.int64),
                       "cleared_ms": np.array([np.nan if e[1] is None else e[1] for e in eps], dtype=np.float64)})
    jg = judge if cfg.mode != "always_on_classifier" else inferable
    obs = {"n_ticks": int(inp.sum()), "n_inferable": int((inferable & inp).sum()), "n_judgeable": int((jg & inp).sum()),
           "n_alert_ticks": int((alert & inp).sum()), "obs_days": int((jg & inp).sum()) / (86_400_000 / bin_ms),
           "alert_occupancy_h": int((alert & inp).sum()) * bin_ms / 3_600_000, "n_alerts": len(eps)}
    return al, obs, float(gate[inp].mean()) if inp.any() else np.nan


def scan_inputs(ticks: list, a: int, b: int) -> tuple:
    t = np.array([q.t_end_ms for q in ticks], dtype=np.int64)
    is_true = np.array([q.watch == rule.TRUE for q in ticks])
    judge = np.array([q.watch in (rule.TRUE, rule.FALSE) for q in ticks])
    inferable = np.array([bool(q.inferable) for q in ticks])
    nxt = np.full(len(ticks) + 1, len(ticks))
    for i in range(len(ticks) - 1, -1, -1):
        nxt[i] = i if is_true[i] else nxt[i + 1]
    return (t > a) & (t <= b), judge, inferable, nxt[:-1]


def detector_ticks(spec: Spec, params: dict, t_end, means: dict) -> list:
    """run_spec 과 같은 검출기(분류기 없음)로 tick 목록을 만든다(배경·임계·규칙 판정까지, AP 는 다시 돌린다)."""
    det = Detector(dict(params), spec.cfg, spec.bin_ms, spec.nominal, watchpoints=list(spec.watchpoints),
                   classifier_inputs=spec.classifier_inputs, zero_frame_channel=spec.zero_frame_channel)
    chs = list(params)
    cols = [np.asarray(means[c], dtype=np.float64).tolist() for c in chs]
    return [det.step_tick(t, {c: cols[j][i] for j, c in enumerate(chs)})
            for i, t in enumerate(np.asarray(t_end, dtype=np.int64).tolist())]


def grid_row(point: dict, s: dict, ai: float) -> dict:
    return {**point, **{k: s.get(k, np.nan) for k in CURVE_METRICS}, "ai_call_frac": ai, **target_flags({**s, "ai_call_frac": ai})}


def ai_grid(spec: Spec, probs: dict, refs: pd.DataFrame, t_end, means: dict) -> pd.DataFrame:
    """주 구간 손라벨 채점 전체 격자(gated: gate_close × gate_n × M × τ, always-on: M × τ). 확률은 1차 always-on 실행의 것."""
    a, b = spec.periods["main"]
    ticks = detector_ticks(spec, spec.params, t_end, means)
    if spec.mode == "always_on_classifier":
        ticks = [dataclasses.replace(t, watch=None) for t in ticks]
    inp, judge, inferable, nxt = scan_inputs(ticks, a, b)
    gated = spec.mode == "gated"
    rows = []
    for gc in (trm.GATE_CLOSE_GRID if gated else [spec.cfg.gate_close]):
        for n in (trm.GATE_N_GRID if gated else [spec.cfg.gate_n]):
            for m in trm.M_GRID:
                cfg = dataclasses.replace(spec.cfg, gate_n=n, alert_m=m, gate_close=gc)
                for tau in trm.TAU_GRID:
                    al, obs, ai = ap_scan(ticks, cfg, StoredClassifier(probs, tau), list(spec.watchpoints), inp, judge, inferable,
                                          nxt, spec.bin_ms)
                    _, _, s, _ = match.score_period(al, refs, "hand_labels", obs, a, b)
                    rows.append(grid_row({"mode": spec.mode, "gate_close": gc, "gate_n": n, "alert_m": m, "tau": tau,
                                          "gate_close_rank": trm.GATE_CLOSE_GRID.index(gc) if gc in trm.GATE_CLOSE_GRID else 0},
                                         s, ai))
    return pd.DataFrame(rows)


def rule_grid(spec: Spec, refs: pd.DataFrame, t_end, means: dict) -> pd.DataFrame:
    """규칙 단독: omni_p6 W × k × N 전체 격자(주 구간 손라벨 채점). W·k 마다 검출기를 한 번 돌리고 N 은 actionpoint 만 다시 돌린다."""
    a, b = spec.periods["main"]
    ch = spec.watchpoints[0]
    p0 = spec.params[ch]
    rows = []
    for w in sw.W_GRID:
        for k in sw.K_GRID:
            params = {c: (dataclasses.replace(p0, bg_window_days=float(w), k=float(k)) if c == ch else q) for c, q in spec.params.items()}
            ticks = detector_ticks(spec, params, t_end, means)
            inp, judge, inferable, nxt = scan_inputs(ticks, a, b)
            for n in sw.N_GRID:
                al, obs, _ = ap_scan(ticks, dataclasses.replace(spec.cfg, gate_n=n), None, list(spec.watchpoints), inp, judge,
                                     inferable, nxt, spec.bin_ms)
                _, _, s, _ = match.score_period(al, refs, "hand_labels", obs, a, b)
                rows.append(grid_row({"mode": spec.mode, "bg_window_days": w, "k": k, "gate_n": n}, s, 0.0))
    return pd.DataFrame(rows)


def oof_point(spec: Spec) -> dict:
    if spec.mode == "always_on_rule":
        p = spec.params[spec.watchpoints[0]]
        return {"bg_window_days": p.bg_window_days, "k": p.k, "gate_n": spec.cfg.gate_n}
    return {"tau": spec.tau, "alert_m": spec.cfg.alert_m, "gate_n": spec.cfg.gate_n, "gate_close": spec.cfg.gate_close}


def at_point(grid: pd.DataFrame, pt: dict) -> pd.DataFrame:
    m = np.ones(len(grid), dtype=bool)
    for k, v in pt.items():
        m &= np.isclose(grid[k].astype(float), float(v)) if k != "gate_close" else (grid[k] == v).to_numpy()
    return grid[m]


def tradeoff(specs: list, runs: dict, live: dict, refs: pd.DataFrame, t_end, means: dict) -> tuple[list, dict]:
    """trade-off 포락선: 축(AI: τ·M·gate_n·gate_close, 규칙: W·k·N)의 값마다 나머지 축을 최적(선택 규칙 순서)으로
    둔 주 구간 손라벨 지표. OOF(표) 값인 점을 표시하고, OOF(표) 점 자체의 행(param = oof_point)도 낸다. 격자의 OOF 점이 실제 실행
    (live: spec → 주 구간 손라벨 요약)과 다르면 멈춘다. 반환: (곡선 행, {격자 이름: DataFrame})."""
    probs = runs.get("primary_always_on", {}).get("probs")
    grids, rows = {}, []
    for spec in specs:
        if spec.name.startswith("primary_") and probs:
            key, axes, order, asc = f"grid_{spec.mode}", ["tau", "alert_m"] + (["gate_n", "gate_close"] if spec.mode == "gated" else []), \
                trm.SELECT_ORDER, trm.SELECT_ASC
            if key not in grids:
                grids[key] = ai_grid(spec, probs, refs, t_end, means)
        elif spec.mode == "always_on_rule" and not spec.loads:
            key, axes, order, asc = f"grid_rule_{spec.name}", ["bg_window_days", "k", "gate_n"], sw.SELECT_ORDER, sw.SELECT_ASC
            grids[key] = rule_grid(spec, refs, t_end, means)
        else:
            continue
        g, pt = grids[key], oof_point(spec)
        own = at_point(g, pt)
        lv = live[spec.name]
        if len(own) != 1 or tuple(own.iloc[0][c] for c in ("tp", "fp", "fn")) != tuple(lv[c] for c in ("tp", "fp", "fn")) \
                or not np.isclose(own.iloc[0]["ai_call_frac"], lv["ai_call_frac"]):
            raise RuntimeError(f"[test] {spec.name}: 격자의 OOF 점이 실제 실행과 다르다 {own.to_dict('records')} != {lv}")
        env = match.envelope(g, axes, order, asc)
        env["oof_value"] = [bool(np.isclose(float(v), float(pt[p]))) if p != "gate_close" else v == pt[p]
                            for p, v in zip(env["param"], env["value"])]
        rows += [{"spec": spec.name, **r} for r in env.to_dict("records")]
        rows.append({"spec": spec.name, "param": "oof_point", "value": None, **own.iloc[0].to_dict(), "oof_value": True})
    return rows, grids


def freeze_record(tag: str, label_commit: str, combo: str = "C1", seeds=(0, 1, 2)) -> dict:
    """시험 전에 고정할 해시: 소스·시드별 선택·배포 모델, 소스 표·손라벨 표, 라벨 커밋, 카탈로그, 코드."""
    rec = {"tag": tag, "combo": combo, "labels": dsm.label_record(sw.SOURCES + [SAT], label_commit),
           "catalogue_csv_sha256": poes_io.sha256_text((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")),
           "core_sha256": poes_io.core_sha256(), "sources": {},
           "intensity_bins_sha256": poes_io.sha256_text(INTENSITY_FILE) if INTENSITY_FILE.exists() else None}
    for src in sel.TRAIN_SOURCES:
        d = {"tables": {p.name: poes_io.sha256_text(p) for p in sorted((tr7.table_path(src, tag)).parent.glob("*.yaml"))},
             "hand_tables": {p.name: poes_io.sha256_text(p) for p in sorted((HAND_TABLES / src).glob("*.yaml"))}, "seeds": {}}
        for seed in seeds:
            sdir, cdir = tr7.run_dir(src, combo, tag) / f"seed{seed}", tr7.ckpt_dir(src, combo, tag) / f"seed{seed}"
            d["seeds"][str(seed)] = {"selection_csv": poes_io.sha256_text(sdir / "selection.csv"),
                                     "deploy_pt": poes_io.sha256_text(cdir / "deploy.pt")}
        rec["sources"][src] = d
    return rec


def freeze_path(tag: str) -> Path:
    """tag 마다 고정 파일 하나(카탈로그 표 설정 = _freeze.json, 예: 손라벨 표 설정 --tag hand = _freeze_hand.json)."""
    return FREEZE.with_name(f"_freeze_{tag}.json") if tag else FREEZE


def check_freeze(tag: str, label_commit: str, combo: str) -> None:
    fz = freeze_path(tag)
    if not fz.exists():
        sys.exit(f"[test] {fz} 없음: 시험 전에 --freeze 로 선택·모델·표 해시를 고정한다")
    old = json.loads(fz.read_text(encoding="utf-8"))
    now = freeze_record(tag, label_commit, combo)
    keys = ("tag", "combo", "labels", "catalogue_csv_sha256", "core_sha256", "sources", "intensity_bins_sha256")
    diff = [k for k in keys if old.get(k) != now.get(k)]
    if diff:
        sys.exit(f"[test] 고정한 해시와 다르다: {diff}(시험 전 고정 뒤 바뀐 것이 있음)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=list(sel.TRAIN_SOURCES))
    ap.add_argument("--combo", choices=list(fin.COMBOS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--part", default="primary,secondary", help="rule, primary, secondary 중 쉼표로")
    ap.add_argument("--label-commit", default=dsm.LABEL_COMMIT, help="손라벨을 읽을 git 커밋(기본 HEAD)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--retune-dir", default=str(rt.OUT), help="code/lib/rule_retune.py 출력 폴더")
    ap.add_argument("--tag", default="", help="code/lib/train_cv.py 의 --tag(AI 입력 W 선택 뒤)")
    ap.add_argument("--freeze", action="store_true", help="시험 전 해시 고정(_freeze.json)만 하고 끝낸다")
    ap.add_argument("--no-freeze-check", action="store_true", help="고정 확인을 건너뛴다(시험용이 아닌 기능 확인에만)")
    ap.add_argument("--threads", type=int, default=0, help="torch 스레드 수(0 = torch 기본). manifest 에 남긴다")
    args = ap.parse_args()
    t_start = time.time()
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    fz = freeze_path(args.tag)
    if args.freeze:
        if fz.exists():
            sys.exit(f"[test] {fz} 가 이미 있다: 시험 뒤 다시 고정하지 않는다(덮어쓰지 않음)")
        fz.parent.mkdir(parents=True, exist_ok=True)
        rec = {**freeze_record(args.tag, args.label_commit, args.combo or "C1"), "created_utc": datetime.now(timezone.utc).isoformat(),
               "git": poes_io.git_info()}
        fz.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")
        print(f"[test] 고정 -> {fz}")
        return
    if args.source is None:
        sys.exit("--source 가 필요하다")
    if not args.no_freeze_check:
        check_freeze(args.tag, args.label_commit, args.combo or "C1")
    parts = args.part.split(",")
    if "rule" in parts:
        specs, status = rule_specs(args.source, Path(args.retune_dir))
        out = Path(args.out) / args.source / "rule"
    else:
        if args.combo is None or args.seed is None:
            sys.exit("--combo 와 --seed 가 필요하다(AI 조건)")
        specs, status = ai_specs(args.source, args.combo, args.seed, parts, args.tag)
        out = Path(args.out) / args.source / (f"{args.combo}_{args.tag}" if args.tag else args.combo) / f"seed{args.seed}" \
            / "_".join(p for p in ("primary", "secondary") if p in parts)
    tables = poes_io.load_tables()
    bin_ms, _ = poes_io.aggregation_params(tables)
    refs, y_refs, label_sha = reference_sets(args.label_commit, bin_ms)
    if y_refs is None:
        print(f"[test] {SAT} 손라벨 없음: 카탈로그로만 채점하고 tick 지표는 내지 않는다", flush=True)
    chans = list(dict.fromkeys(c for s in specs for c in s.params))
    t_end, means = load_inputs(chans, tables)
    bins = json.loads(INTENSITY_FILE.read_text(encoding="utf-8")) if INTENSITY_FILE.exists() else None
    if "hand_labels" in refs:
        if bins is None:
            sys.exit(f"[test] {INTENSITY_FILE} 없음(세기 구간 경계 파일이 있어야 한다)")
        refs["hand_labels"] = intensity_bins(refs["hand_labels"], t_end, means[trm.GATE_CHANNELS[0]], bins["edges"])
        refs["hand_no_unsure"] = refs["hand_labels"][~refs["hand_labels"]["unsure"]].reset_index(drop=True)
        refs["hand_catalogue_only"] = refs["hand_labels"][refs["hand_labels"]["catalogue_id"].notna()].reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    summ, tms, info, runs, kinds, live = [], [], {}, {}, [], {}
    for spec in specs:
        t1 = time.time()
        run = run_spec(spec, t_end, {c: means[c] for c in spec.params})
        runs[spec.name] = {"probs": run["probs"]}
        s, tm, tabs = score_spec(spec, run, refs, y_refs)
        write_spec(out, spec, run, s, tabs)
        summ += s
        tms += tm
        kinds += [df.assign(spec=spec.name, period=k[len("kinds_"):]) for k, df in tabs.items() if k.startswith("kinds_")]
        live.update({spec.name: r for r in s if r["period"] == "main" and r["reference_set"] == "hand_labels"})
        info[spec.name] = {**spec.info, "runtime_s": round(time.time() - t1, 1), "n_table_loads": len(run["table_load"])}
        print(f"[test] {spec.name}: {time.time() - t1:.0f} s", flush=True)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(tms).to_csv(out / "tick_metrics.csv", index=False, lineterminator="\n")
    pd.DataFrame(status).to_csv(out / "conditions.csv", index=False, lineterminator="\n")
    if kinds:
        pd.concat(kinds, ignore_index=True).to_csv(out / "kinds.csv", index=False, lineterminator="\n")
    if "hand_labels" in refs:
        t2 = time.time()
        curve, grids = tradeoff(specs, runs, live, refs["hand_labels"], t_end, means)
        pd.DataFrame(curve).to_csv(out / "tradeoff_curve.csv", index=False, lineterminator="\n")
        for k, g in grids.items():
            g.to_csv(out / f"tradeoff_{k}.csv", index=False, lineterminator="\n")
        print(f"[test] trade-off 포락선 {len(curve)}행, 격자 {sum(len(g) for g in grids.values())}점 {time.time() - t2:.0f} s", flush=True)
    (out / "_test_manifest.json").write_text(json.dumps({
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(), "core_sha256": poes_io.core_sha256(),
        "sat": SAT, "run": [RUN_START, run_end()], "test_period_main": [TEST_START, poes_io.METOP03_TEST_END],
        "boundary": "연속 실행, 경계 ±24 h onset 이벤트 제외, 구간 안 tick 만 집계",
        "labels": label_sha, "tag": args.tag, "part": parts, "threads": args.threads, "targets": TARGETS,
        "intensity_bins": {"file": str(INTENSITY_FILE.relative_to(poes_io.HERE)), "edges": bins["edges"] if bins else None,
                           "sha256": poes_io.sha256_text(INTENSITY_FILE) if bins else None},
        "freeze": {"file": str(fz.relative_to(poes_io.HERE)), "sha256": poes_io.sha256_text(fz)} if fz.exists() else None,
        "catalogue_csv_sha256": poes_io.sha256_text((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")),
        "file_list_sha256": poes_io.sha256_text((_EW / "sem2/data/splits/metop03_files.json")),
        "l1a_parquet_manifest_sha256": poes_io.sha256_text(poes_io.l1a_parquet_dir(SAT) / "_l1a_parquet_manifest.json"),
        "table_load": "카운터 0·ALERT 유지, actionpoint 즉시, W 감소 즉시·W 증가는 버퍼가 새 W 의 3/4 를 채울 때까지 이전 W·k",
        "specs": info, "conditions": status,
        "runtime_s": round(time.time() - t_start, 1)}, indent=1, ensure_ascii=False, default=str),
        encoding="utf-8", newline="\n")
    show = pd.DataFrame(summ)
    if len(show):
        print(show[["spec", "period", "reference_set", "tp", "fp", "fn", "f1", "fp_per_obs_day"]].to_string(index=False))
    print(f"-> {out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
