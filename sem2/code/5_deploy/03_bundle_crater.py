"""Build the Jetson bundle for the CRaTER fine-tuned Rule-gated TCN (Table 6) in data/bundles/crater/gated and verify it three ways.

CRaTER(LRO, 달 궤도) 표 6 파인튜닝(파인튜닝 가중치 사용)의 Jetson 묶음. 보드 e5 가 명령으로 올리는
가중치 표·운용점 표(code/mcu/px4_sep_core_bench/board_session.py prep_e5 → work/e5_info.json·e5_table.bin·sd/sep/w_crater.bin)와 같은 값:
배포 Rule-gated 묶음(data/bundles/final/gated)에서 floor·quantum·표본 간격(tick 입력: 표본 하나 = tick 하나)과 운용점 칸만 바꾸고
(원고 표 6 의 전이 채점 10_transfer_hand.core_tables 와 같은 opselect.apply_op), 가중치 = 표 6 CRaTER 2024 파인튜닝 시드 0 체크포인트(deploy.pt).
확인 세 가지(results/crater_python_1208.json):
  1 이 묶음의 표 = 전이 채점 코어가 쓴 표(10_transfer_hand.core_tables 와 같은 Tables)
  2 Python 코어(onboard_detector, 같은 체크포인트)로 CRaTER 15분 tick 전체(work/e5_ticks.bin, 빈 시각 NaN 격자)를 돌려 같은 코어 호스트 출력
    (work/e5_expected.bin, 같은 가중치 표)과 상태·TCN 실행이 tick 마다 같은지
  3 그 경보를 표 6 과 같은 채점(튜닝 해를 뺀 손라벨 기간, onset ±24 h 1:1, opselect.score_wins)으로 매긴 F1 = 표 6 의 시드 0 값
이 코드는 data/bundles/crater/gated 만 쓴다. data/bundles/crater/always_on_rule(Rule 창 모드 묶음)은 건드리지 않는다.
Usage (from sem2/, board_session.py prep 뒤): python code/5_deploy/03_bundle_crater.py   → data/bundles/crater/gated/
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
from onboard_detector import tables as tbm  # noqa: E402
from onboard_detector.step import Detector  # noqa: E402

SRC = (_EW / "sem2/data/bundles/final/gated")
DST = (_EW / "sem2/data/bundles/crater/gated")
BW = (_EW / "sem2/code/mcu/px4_sep_core_bench/work")
TH_PY = _EW / "other_detectors/code/1_eval/10_transfer_hand.py"       # 표 6 전이 채점(core_tables·committed_labels 를 그대로 씀)
TICK = np.dtype([("t", "<i8"), ("x", "<f8"), ("m", "<f8"), ("s", "<f8"), ("thr", "<f8"), ("p", "<f8"),
                 ("state", "i1"), ("gate", "i1"), ("ran", "i1"), ("zf", "i1")])
STATE = {"NOMINAL": 0, "PRE_ALERT": 1, "ALERT": 2}


def transfer_module():
    spec = importlib.util.spec_from_file_location("transfer_hand", TH_PY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    import opselect as OS
    import tcn
    from onboard_detector import classifier as clm
    info = json.loads((BW / "e5_info.json").read_text(encoding="utf-8"))
    assert info.get("mode") == 2, "board_session.py prep 먼저(e5: Rule-gated 가중치·운용점)"
    kv, op = info["table"], info["op"]
    ckpt = _EW / info["weights"]["checkpoint"]
    DST.mkdir(parents=True, exist_ok=True)
    w = yaml.safe_load((SRC / "watchpoint_table.yaml").read_text(encoding="utf-8"))
    a = yaml.safe_load((SRC / "actionpoint_table_gated.yaml").read_text(encoding="utf-8"))
    note = (f"CRaTER 표 6 파인튜닝(2024 라벨, 시드 0) Rule-gated 운용점 {json.dumps(op)} — 출처 {info['op_source']}, "
            f"보드 e5 표와 같은 값(12-08)")
    w["sample_interval_s"]["value"] = 900                       # 10_transfer_hand.core_tables 와 같게(CRaTER 15분 자료: 표본 = tick)
    for ch in w["watchpoints"].values():
        ch["floor"]["value"] = ch["quantum"]["value"] = float(kv["floor"])
    OS.apply_op(w, a, "gated", op)
    w["basis"] = {"note": note, "source": "board_session.py prep_e5 → work/e5_info.json"}
    (DST / "watchpoint_table.yaml").write_text("# " + note + "\n" + yaml.safe_dump(w, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (DST / "actionpoint_table_gated.yaml").write_text("# " + note + "\n" + yaml.safe_dump(a, allow_unicode=True, sort_keys=False), encoding="utf-8")
    shutil.copyfile(ckpt, DST / "deploy.pt")                       # Jetson ai_tcn_node 의 checkpoint
    dj = json.loads((SRC / "deploy.json").read_text(encoding="utf-8"))
    dj.update(source=f"CRaTER 2024 fine-tuned (Table 6), {info['weights']['checkpoint']}", seed=0,
              checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(), weights_table=info["weights"])
    (DST / "deploy.json").write_text(json.dumps(dj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copyfile(BW / "e5_ticks.bin", DST / "crater_ticks.bin")              # Jetson 공급기 tick 입력(ticks_file)
    t = tbm.from_tables(yaml.safe_load((DST / "watchpoint_table.yaml").read_text(encoding="utf-8")),
                        yaml.safe_load((DST / "actionpoint_table_gated.yaml").read_text(encoding="utf-8")), "gated")
    # 1 표 = 전이 채점 코어의 표
    TH = transfer_module()
    same_tables = bool(t == TH.core_tables("gated", float(kv["floor"]), op))
    # 2 Python 코어(같은 체크포인트) 대 호스트 C(같은 가중치 표)
    net, meta = tcn.load(DST / "deploy.pt")
    det = Detector(dict(t.channels), t.ap, t.bin_ms, t.nominal, classifier=clm.from_tables(tcn.TorchModel(net), t, meta),
                   watchpoints=t.watchpoints, classifier_inputs=t.classifier_inputs, zero_frame_channel=t.zero_frame_channel)
    r = np.fromfile(BW / "e5_ticks.bin", dtype=[("t", "<i8"), ("x", "<f8")])
    states, ran = np.empty(len(r), dtype=np.int8), np.zeros(len(r), dtype=np.int8)
    for i, (tt, x) in enumerate(zip(r["t"], r["x"])):
        k = det.step_tick(int(tt), {"omni_p6": float(x)})
        states[i] = STATE[str(k.ap.state)]                  # 경보 상태는 행동점(AP) 결과
        ran[i] = int(bool(k.ap.classifier_ran))
    e = np.fromfile(BW / "e5_expected.bin", dtype=TICK)
    diff = int((states != e["state"]).sum())
    diff_ran = int((ran != (e["ran"] == 1)).sum())
    st = np.flatnonzero((states == 2) & np.r_[True, states[:-1] != 2])
    # 3 표 6 과 같은 채점
    refs = TH.committed_labels(TH.LABELS[info["set"]][0])
    man = json.loads((_EW / info["op_source"] / f"ramp_manifest_{info['set']}_gated.json").read_text(encoding="utf-8"))
    sets = man["sets"] if isinstance(man["sets"], list) else [man["sets"]]
    assert len(sets) == 1, len(sets)
    test = [(pd.Timestamp(lo).value // 10**6, pd.Timestamp(hi).value // 10**6) for lo, hi in sets[0]["test"]]
    sc = OS.score_wins(r["t"], st, refs, test)
    # Jetson E2E 대조(e2e_compare_acta.py) 형식의 기준 경보 목록: 시작 = ALERT 가 된 tick, 끝 = ALERT 가 풀린 첫 tick(호스트 C 출력)
    es = e["state"] == 2
    starts = e["t"][es & np.r_[True, ~es[:-1]]]
    ends = e["t"][1:][~es[1:] & es[:-1]].tolist()
    ends += [None] * (len(starts) - len(ends))
    with open(DST / "expected_alerts.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["start_t_end_ms", "end_t_end_ms"])
        for a_, b_ in zip(starts.tolist(), ends):
            wr.writerow([a_, "" if b_ is None else b_])
    # Metop 평가 기간 tick 입력(Jetson tick 입력 E′, 보드 e1·QEMU 와 같은 ticks_in.bin)
    inp = (_EW / "sem2/data/bundles/jetson_inputs")
    inp.mkdir(exist_ok=True)
    shutil.copyfile((_EW / "sem2/code/mcu/core/work/ticks_in.bin"), inp / "ticks_metop03.bin")
    res = {"set": info["set"], "op": op, "op_source": info["op_source"], "weights": info["weights"], "ticks": int(len(r)),
           "tables_equal_transfer_scoring": same_tables, "state_ticks_different_vs_host_c": diff, "tcn_ticks_different_vs_host_c": diff_ran,
           "alerts": int(len(st)), "alerts_host": info["episodes"], "tcn_calls": int(ran.sum()), "tcn_calls_host": info["tcn"],
           "score_test": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
                          for k, v in sc.items() if k in ("tp", "fp", "fn", "f1", "pod", "far", "delay_h")},
           "table6_f1_seed0": info["table6_f1_seed0"]}
    res["f1_equals_table6"] = bool(abs(res["score_test"]["f1"] - info["table6_f1_seed0"]) < 1e-12)
    res["pass"] = bool(same_tables and diff == 0 and diff_ran == 0 and res["f1_equals_table6"])
    (ACTA / "results" / "crater_python_1208.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    main()
