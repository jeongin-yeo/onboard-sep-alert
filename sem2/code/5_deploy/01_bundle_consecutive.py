"""Build the Jetson deployment bundle (tables, model, manifest) of the consecutive-persistence operating points in data/bundles/consecutive.

code/5_deploy/01_bundle_consecutive.py -- 연속 지속(N/M tick 연속) 운용점의 Jetson 묶음(입력 길이 40 tick, FSM·AI·gated).

모드마다 게이트·규칙 k 가 달라 폴더를 나눈다. data/bundles/consecutive/<모드>/ 에:
  watchpoint_table.yaml                omni_p6 하나, W1, k(그 모드의 선택값, 무차원), background_space log10(코어 log 배경)
  actionpoint_table_<모드>.yaml         진입·해제 분리 설정(N_start/N_end 또는 M_start/M_end·τ_start/τ_end), gated 는 래치와
                                       ai_background_freeze gate_open
  deploy.pt, deploy.json               always-on AI·gated: madlog 40 tick 배포 모델(시드 0, results/training_full_1015/all5/madlog_W1_win40)
  bundle_manifest.json                 파일별 sha256, 원본 경로, 표를 해석한 값, 남은 UNDECIDED 키, 선택 근거 행
모드: always_on_rule(FSM madlog) · always_on_classifier(always-on AI 40 tick) · gated(40 tick + 게이트 시점 배경 고정).
설정은 저장된 소스 OOF 선택(F1 최대, 진입·해제 분리, 시드 공통 한 조합)에서 읽는다. 표를 코어 tables.from_tables 로 다시 읽어
선택값과 같은지, 체크포인트 채널·입력 길이가 표와 맞는지 확인하고 다르면 멈춘다.
코어 폐루프 = 평가 엔진은 code/5_deploy/04_verify_core.py(전 구간), 노드 = 리플레이는 code/jetson/node_replay_check.py --bundle 로 확인한다.
사용법(sem2/ 에서): python code/5_deploy/01_bundle_consecutive.py [--gated-tag v_madlog_W1_win40] [--seed 0]
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import copy
import importlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import pandas as pd

import poes_io
from onboard_detector import tables as tbm

sel = importlib.import_module("rule_select")
OUT = (_EW / "sem2/data/bundles/consecutive")
# 바탕 표(표 형식과 고정 설계값 — floor·표본 간격·결측 규칙 등; 운용점마다 고른 값만 아래에서 덮어씀).
# data/bundles/base 는 설계 입력으로 저장소에 들어 있다(이 코드가 만들지 않는다).
BASE = (_EW / "sem2/data/bundles/base")
EV = poes_io.HERE / "results" / "eval_1015"
AI_TAG = "v_madlog_W1_win40"
CH = "omni_p6"


def d(value, unit, note):
    return {"value": value, "unit": unit, "status": "decided", "note": note}


def pick(path, seed, **q):
    g = pd.read_csv(path)
    for k, v in q.items():
        g = g[g[k] == v]
    g = g[(g.setting == "split") & (g.criterion == "f1") & (g["where"] == "test") & (g.scoring == "h") & g.seed.isin([seed, -1])]
    return g.iloc[0]


def rel(p):
    return p.relative_to(poes_io.HERE).as_posix()


def build(mode, r, src_file, model_dir, seed, w_base, a_base):
    out = OUT / mode
    out.mkdir(parents=True, exist_ok=True)
    note = f"소스 OOF 선택(F1 최대, 진입·해제 분리, 시드 공통 한 조합): {rel(src_file)}"
    w = copy.deepcopy(w_base)
    w["watchpoints"] = {CH: copy.deepcopy(w_base["watchpoints"][CH])}
    w["watchpoints"][CH]["bg_window_days"] = d(1, "day", "W1(매일 00 UTC, 지난 1일). " + note)
    w["watchpoints"][CH]["k"] = d(float(r.k), "dimensionless", "무차원(log 배경: m·s 가 dex, 임계 10^(m + k s)). " + note)
    w["watchpoints"][CH]["background_space"] = d("log10", None, "log10(max(x, floor)) 의 median·1.4826·MAD(madlog, bg_methods_1016 과 같음)")
    a = copy.deepcopy(a_base)
    a["watchpoints"] = d([CH], None, "omni_p6 단일 채널")
    a["classifier_inputs"] = d([CH], None, "AI 입력 omni_p6(C1)")
    if mode == "always_on_rule":
        a["gate_n"] = d(int(r.ns), "tick", "N_start. " + note)
        a["release_n"] = d(int(r["ne"]), "tick", "N_end(진입 때 저장한 임계 아래 연속). " + note)
    else:
        a["alert_m"] = d(int(r.ms), "tick", "M_start. " + note)
        a["release_m"] = d(int(r.me), "tick", "M_end. " + note)
        a["tau"] = d(float(r.ts), "dimensionless", "τ_start. " + note)
        if float(r.te) >= 0:
            a["tau_start"] = d(float(r.ts), "dimensionless", "τ_start. " + note)
            a["tau_end"] = d(float(r.te), "dimensionless", "τ_end. " + note)
        if mode == "gated":
            a["gate_n"] = d(int(r.ns), "tick", "gated 게이트 N(게이트 k 는 watchpoint k). " + note)
            a["gate_close"] = d("classifier", None, "래치(분류기 음성 M_end 연속이면 닫힘)")
            a["ai_background_freeze"] = d("gate_open", None, "ALERT 다음 tick 부터 해제까지 게이트 열린 tick 의 배경으로 AI 입력(E40)")
        else:
            a["gate_n"]["note"] = "always-on AI 에서는 쓰지 않음"
    head = f"# 최종 운용점 Jetson 묶음(all5, 시드 {seed}, code/5_deploy/01_bundle_consecutive.py), 모드 {mode}.\n"
    sel.write_yaml(out / "watchpoint_table.yaml", w, head)
    sel.write_yaml(out / f"actionpoint_table_{mode}.yaml", a, head)
    files = {"watchpoint_table.yaml": None, f"actionpoint_table_{mode}.yaml": None}
    meta = None
    if model_dir is not None:
        for name in ("deploy.pt", "deploy.json"):
            shutil.copyfile(model_dir / name, out / name)
            files[name] = rel(model_dir / name)
        meta = json.loads((out / "deploy.json").read_text(encoding="utf-8"))
    bt = poes_io.load_tables(out / "watchpoint_table.yaml", out / f"actionpoint_table_{mode}.yaml")   # 노드가 읽는 파일 그대로
    t = tbm.from_tables(bt["watchpoint"], bt["actionpoint"], mode)
    p = t.channels[CH]
    te = None if float(r.te) < 0 else float(r.te)
    want = {"k": float(r.k), "W": 1.0, "space": "log10",
            "entry": int(r.ns) if mode == "always_on_rule" else int(r.ms),
            "release": int(r["ne"]) if mode == "always_on_rule" else int(r.me),
            "tau_end": te if mode != "always_on_rule" else None, "freeze": "gate_open" if mode == "gated" else None,
            "gate_n": int(r.ns) if mode == "gated" else None}
    got = {"k": p.k, "W": p.bg_window_days, "space": p.space, "entry": t.ap.entry_count, "release": t.ap.release_count,
           "tau_end": t.ap.tau_end if mode != "always_on_rule" else None, "freeze": t.ai_freeze,
           "gate_n": t.ap.gate_n if mode == "gated" else None}
    if got != want:
        sys.exit(f"[bundle] {mode}: 표 해석값 {got} != 선택 {want}")
    if meta is not None:
        if list(meta["channels"]) != list(t.classifier_inputs):
            sys.exit(f"[bundle] {mode}: 체크포인트 채널 {meta['channels']} != 표 AI 입력 {t.classifier_inputs}")
        import tcn
        mm = tcn.load(out / "deploy.pt")[1]
        if int(mm.get("window_len", 14)) != 40:
            sys.exit(f"[bundle] {mode}: 체크포인트 입력 길이 {mm.get('window_len')} != 40")
    rec = {"mode": mode, "seed": seed, "selection_row": {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()},
           "selection_file": rel(src_file), "selection_file_sha256": poes_io.sha256_text(src_file),
           "files": {p_.name: poes_io.sha256_text(p_) for p_ in sorted(out.iterdir()) if p_.name != "bundle_manifest.json"},
           "from": files, "parsed": got, "undecided": t.undecided,
           "z_eps_log_dex": 0.05, "window_len": None if meta is None else meta.get("window_len"),
           "created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(), "core_sha256": poes_io.core_sha256(),
           "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()}}
    (out / "bundle_manifest.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")
    print(mode, got)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gated-tag", default="v_madlog_W1_win40")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    base = poes_io.load_tables(BASE / "watchpoint_table.yaml", BASE / "actionpoint_table_always_on_rule.yaml")
    w_base, a_base = base["watchpoint"], base["actionpoint"]
    a_base = {k: v for k, v in a_base.items() if k != "basis"}
    c16, cw = EV / "criteria_1016.csv", EV / "criteria_win_1016.csv"
    fz = EV / f"freeze_gate_1016_{args.gated_tag[2:]}" / "criteria_rows.csv"
    md = lambda tag: poes_io.HERE / "results/training_full_1015/all5" / tag[2:] / f"seed{args.seed}"
    build("always_on_rule", pick(c16, args.seed, bg="madlog", mode="fsm"), c16, None, args.seed, w_base, a_base)
    build("always_on_classifier", pick(cw, args.seed, tag=AI_TAG, mode="ai"), cw, md(AI_TAG), args.seed, w_base, a_base)
    build("gated", pick(fz, args.seed), fz, md(args.gated_tag), args.seed, w_base, a_base)


if __name__ == "__main__":
    main()
