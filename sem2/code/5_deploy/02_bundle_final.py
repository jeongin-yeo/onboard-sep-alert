"""Build the final deployment bundle (data/bundles/final) for the three operating points read from results/operating_points.json.

배포 표(data/bundles/final) — 세 운용점. 운용점 값은 코드에 적지 않고 results/operating_points.json 에서만 읽는다.
consecutive 묶음(01_bundle_consecutive.py)의 표와 모델을 복사하고, 운용점 칸은 opselect.apply_op(other_detectors 의 10_transfer_hand 채점 코어와 같은 대응)로,
always_on_rule·always_on_classifier 는 창 비율 지속(persistence window) 칸을 더한다. 폴더 이름은 모드 이름과 같아 code/jetson/run_resource_acta.sh 를
BUNDLE_ROOT 만 바꿔 그대로 쓴다. operating_points.json 은 code/3_tcn/09_select_operating_points.py(v4 평가 엔진, 개발 위성 다섯 기)가 쓴다.
통일 결측 규칙(세 모드 모두): 배경 이월 1 일(watchpoint bg_carry_days), 결측 만료 96 tick = 24 h(alert_expire_missing),
  gated 고정 상한 288 tick = 3 일(ai_background_freeze_max). 배경 3/4·창 관측 3/4 는 consecutive 묶음의 값 그대로.
expected_alerts.csv 는 code/5_deploy/05_verify_window.py 가 파이썬 코어 실행으로 채운다(gated 포함).
주의: 출력 폴더(--out, 기본 data/bundles/final)는 통째로 지우고 다시 만든다.
Usage (from sem2/): python code/5_deploy/02_bundle_final.py [--ops 운용점 json] [--out 묶음 폴더]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
SRC, OUT = (_EW / "sem2/data/bundles/consecutive"), (_EW / "sem2/data/bundles/final")


def d(value, unit, note):
    return {"value": value, "unit": unit, "status": "decided", "note": note}


OPS = ACTA / "results" / "operating_points.json"          # 운용점 값은 여기서만 읽는다(code/3_tcn/09_select_operating_points.py 가 씀), 이 파일에 숫자를 적지 않는다
SEL = "개발 위성 다섯 기 손라벨 F1 로 v4 평가 엔진 선택(code/3_tcn/09_select_operating_points.py → results/operating_points.json)"
WINDOW = {   # 창 비율 지속 칸의 뜻(값은 OPS 에서 opselect.apply_op 가 넣음, 여기 0 은 자리)
    "always_on_rule": {
        "persistence": d("window", None, "fraction-of-window 지속(k-of-N, 2026-11-07). 평가 엔진 kofn_rule.run_kofn·engine_v4.run_kofn_v4 와 같은 정의"),
        "entry_window": d(0, "tick", f"진입 창. {SEL}"),
        "entry_fraction": d(0, "dimensionless", "창 안 관측 tick 중 임계 이상 비율"),
        "release_window": d(0, "tick", f"해제 창. {SEL}"),
        "release_fraction": d(0, "dimensionless", "창 안 관측 tick 중 진입 때 저장한 임계 이상 비율의 상한"),
        "observed_fraction": d(0.75, "dimensionless", "창 안 관측 tick 비율 하한(배경의 3/4 규칙과 같게)"),
    },
    "always_on_classifier": {
        "persistence": d("window", None, "fraction-of-window 지속(k-of-N, 2026-11-07). 평가 엔진 kofn_tcn.run_ai·engine_v4.run_ai_v4 와 같은 정의"),
        "entry_window": d(0, "tick", f"진입 창. {SEL}"),
        "entry_fraction": d(0, "dimensionless", "창 안 확률 있는 tick 중 p ≥ tau_start 비율"),
        "release_window": d(0, "tick", f"해제 창. {SEL}"),
        "release_fraction": d(0, "dimensionless", "창 안 확률 있는 tick 중 p > tau_end 비율의 상한"),
        "observed_fraction": d(0.75, "dimensionless", "창 안 확률 있는 tick 비율 하한"),
    },
}
GAP_AP = {"alert_expire_missing": d(96, "tick", "결측 만료 24 h: 규칙 채널 자료가 96 tick 연속 없으면 경보 종료(통일 결측 규칙 2026-11-29, "
                                     "other_detectors/results/tune/TUNE.md)")}
GAP_GATED = {"ai_background_freeze_max": d(288, "tick", "고정 상한 3 일: ALERT 진입 tick 뒤 288 tick 이 지나면 매일 배경(통일 결측 규칙 2026-11-29, "
                                            "other_detectors/results/tune/metopc.csv·poes.csv)")}
GAP_WP = {"bg_carry_days": d(1, "day", "배경 이월 1 일: 전날 관측 3/4 를 못 채우면 마지막 유효 배경을 하루까지(통일 결측 규칙 2026-11-29, "
                             "2 일 이상은 Metop-C 결측 직후 FP +1)")}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import argparse
    import re
    import opselect as OS
    global OPS, OUT
    ap_ = argparse.ArgumentParser()                                  # --ops/--out: 다른 운용점 파일로 시험용 묶음을 따로 만들 때(배포 묶음·operating_points.json 은 그대로)
    ap_.add_argument("--ops", default=str(OPS), help="운용점 json(기본 results/operating_points.json)")
    ap_.add_argument("--out", default=str(OUT), help="묶음 폴더(기본 data/bundles/final — 지우고 다시 만듦)")
    a_ = ap_.parse_args()
    OPS, OUT = Path(a_.ops).resolve(), Path(a_.out).resolve()
    ops = json.loads(OPS.read_text(encoding="utf-8"))
    if OUT.exists():
        shutil.rmtree(OUT)
    for mode in ("always_on_rule", "always_on_classifier", "gated"):
        op_mode = {v: k for k, v in OS.MODE_TABLE.items()}[mode]
        op = ops[op_mode]
        src, dst = SRC / mode, OUT / mode
        dst.mkdir(parents=True)
        for f in src.iterdir():
            if f.name != "expected_alerts.csv":
                shutil.copy(f, dst / f.name)
        ap_path = dst / f"actionpoint_table_{mode}.yaml"
        wp_path = dst / "watchpoint_table.yaml"
        a = yaml.safe_load(ap_path.read_text(encoding="utf-8"))
        w_op = yaml.safe_load(wp_path.read_text(encoding="utf-8"))
        if mode in WINDOW:
            a.update(WINDOW[mode])
        OS.apply_op(w_op, a, op_mode, op)                          # 운용점 값: operating_points.json → 표(전이 채점 코어와 같은 대응)
        for key in ("tau", "tau_start", "tau_end", "gate_n", "alert_m", "release_m"):
            if key in a and op_mode != "rule":
                a[key]["note"] = SEL
        a.update(GAP_AP)
        if mode == "gated":
            a.update(GAP_GATED)
        ap_path.write_text(f"# 배포 표 {mode}: 운용점 {OPS.name}(선택 {ops.get('source', '?')}) + 통일 결측 규칙(2026-11-29), code/5_deploy/02_bundle_final.py.\n"
                           + yaml.safe_dump(a, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")
        # watchpoint 표는 원본 글을 그대로 두고 채널마다 bg_carry_days 한 줄을 넣고, 운용점의 k(Rule 임계 여유, Rule-gated 게이트 k)만 그 줄에서 바꾼다
        k_new = float(next(iter(w_op["watchpoints"].values()))["k"]["value"])
        lines = wp_path.read_text(encoding="utf-8").splitlines()
        chans = list(yaml.safe_load("\n".join(lines))["watchpoints"])
        out, cur = [], None
        for i, ln in enumerate(lines):
            if cur is not None and re.match(r"^    k: \{value: [^,]+,", ln):
                ln = re.sub(r"^(    k: \{value: )[^,]+,", lambda mt: f"{mt.group(1)}{k_new!r},", ln)
            out.append(ln)
            if ln.startswith("  ") and not ln.startswith("    ") and ln.strip().rstrip(":") in chans:
                cur = ln.strip().rstrip(":")
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if cur is not None and ln.startswith("    ") and not nxt.startswith("    "):     # 채널 블록의 마지막 줄
                v = GAP_WP["bg_carry_days"]
                out.append(f"    bg_carry_days: {{value: {v['value']}, unit: {v['unit']}, status: {v['status']}, note: '{v['note']}'}}")
                if "D" in op and op_mode in ("rule", "gated"):             # 최소 여유 D → offset_min(opselect.apply_op 와 같은 칸), 운용점에 D 가 없으면 줄을 넣지 않는다
                    out.append(f"    offset_min: {{value: {float(op['D'])!r}, unit: dex, status: decided, note: '최소 여유 D, 임계 10^(m + max(k·s, D)) (09_select_operating_points --rule-D/--gated-D)'}}")
                cur = None
        if out[0].startswith("#"):
            out[0] += " + 통일 결측 규칙 배경 이월(2026-11-29, code/5_deploy/02_bundle_final.py)"
        wp_path.write_text("\n".join(out) + "\n", encoding="utf-8")
        w = yaml.safe_load(wp_path.read_text(encoding="utf-8"))
        assert all(w["watchpoints"][ch]["bg_carry_days"]["value"] == 1 for ch in chans), wp_path
        a_chk = yaml.safe_load(ap_path.read_text(encoding="utf-8"))
        assert OS.op_from_tables(w, a_chk, op_mode) == {k: op[k] for k in OS.op_from_tables(w, a_chk, op_mode)}, (mode, OS.op_from_tables(w, a_chk, op_mode), op)
        man = json.loads((dst / "bundle_manifest.json").read_text(encoding="utf-8"))
        man["derived_from"] = f"jetson_bundle_1017/{mode}"
        man["operating_point"] = op
        man["operating_points_source"] = ops.get("source")
        man["persistence"] = "window" if mode in WINDOW else "consecutive"
        man["gap_rule"] = {"bg_carry_days": 1, "alert_expire_missing": 96, "ai_background_freeze_max": 288 if mode == "gated" else None}
        man["files_sha256"] = {f.name: sha(f) for f in sorted(dst.iterdir()) if f.name != "bundle_manifest.json"}
        (dst / "bundle_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
        print(mode, "->", dst)
    # sanity: the core parses the tables
    import poes_io
    from onboard_detector import tables as tbm
    for mode in ("always_on_rule", "always_on_classifier", "gated"):
        w = poes_io.load_tables(OUT / mode / "watchpoint_table.yaml", OUT / mode / f"actionpoint_table_{mode}.yaml")
        tb = tbm.from_tables(w["watchpoint"], w["actionpoint"], mode)
        ch = next(iter(tb.channels.values()))
        print(mode, tb.ap.persistence, tb.ap.entry_window, tb.ap.entry_fraction, tb.ap.release_window, tb.ap.release_fraction, tb.ap.tau_start, tb.ap.tau_end,
              "carry", ch.bg_carry_days, "expire", tb.ap.expire_missing, "freeze_max", tb.ai_freeze_max)


if __name__ == "__main__":
    main()
