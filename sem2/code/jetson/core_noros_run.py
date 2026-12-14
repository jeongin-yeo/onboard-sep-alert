"""Run the same onboard detector core in one process without ROS 2, paced like the replay feeder, to isolate the ROS 2 overhead.

core_noros_run.py -- ROS 2 없이 같은 탑재 코어(onboard_detector Detector 하나)를 한 프로세스에서 돌린다(층별 측정 L3).

노드 경로(replay_feeder → WP → AP(·AI))와 같은 입력·같은 표·같은 모델을 쓰고, 공급 시각도 replay_feeder_node 와 같은 규칙으로 맞춘다
(묶음 마지막 표본 시각 / speed). 다른 점은 토픽·JSON 직렬화·프로세스 사이 전달이 없다는 것뿐이라, 노드 경로와의 차이가 ROS 2 비용이다.
run_resource_acta.sh 의 noros_* 시나리오가 'feeder' 이름으로 띄운다(proc_sampler·tegrastats·FEEDER_DONE 처리를 그대로 씀).
  feeder_log.csv  묶음마다 wall_ts(ram_within 의 '자료 전/후' 경계로 씀)
  core_log.csv    묶음마다 t_end_ms(그 묶음에서 나온 마지막 tick), n_ticks, compute_ms(push_sample 들에 든 시간), tcn_ran
  core_startup.json  준비 시간, 경보 수
--speed 0 이면 기다리지 않고 최대 속도(처리 시간만 볼 때).
판정이 노드·개발 PC 와 같다는 것은 node_replay_check.py 의 replay_episodes(같은 Detector 경로)로 확인한다.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import csv
import json
import os
import time

import numpy as np

import _node_common as nc
from node_replay_check import wrap_kw
from onboard_detector.actionpoint import ALERT
from onboard_detector.classifier import ClassifierWrapper
from onboard_detector.step import Detector
from replay_feeder_node import sample_batches


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--mode", required=True, choices=["always_on_rule", "always_on_classifier", "gated"])
    ap.add_argument("--sat", default="metop03")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--speed", type=float, default=9000.0)
    ap.add_argument("--batch", type=int, default=450)
    ap.add_argument("--result-dir", default=".")
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--settle", type=float, default=10.0, help="준비 뒤 첫 공급 전 대기(s): 자료 전 RSS 기준 구간")
    a = ap.parse_args()
    t_setup = time.perf_counter()
    from pathlib import Path
    d = Path(a.bundle)
    tables, sha = nc.read_tables(d / "watchpoint_table.yaml", d / f"actionpoint_table_{a.mode}.yaml", a.mode)
    clf = None
    if a.mode != "always_on_rule":
        import torch
        import tcn
        torch.set_num_threads(a.torch_threads)
        m, meta = tcn.load(str(d / "deploy.pt"))
        clf = ClassifierWrapper(tcn.TorchModel(m), tables.classifier_inputs, tables.tau, **wrap_kw(tables, meta))
    det = Detector(dict(tables.channels), tables.ap, tables.bin_ms, tables.nominal, classifier=clf, watchpoints=tables.watchpoints,
                   classifier_inputs=tables.classifier_inputs, zero_frame_channel=tables.zero_frame_channel)
    ms = lambda s: int(np.datetime64(s, "ms").astype(np.int64))
    it = sample_batches(a.sat, list(tables.channels), ms(a.start), ms(a.end), a.batch)
    setup_s = time.perf_counter() - t_setup
    time.sleep(a.settle)
    os.makedirs(a.result_dir, exist_ok=True)
    fl = open(os.path.join(a.result_dir, "feeder_log.csv"), "w", newline="", encoding="utf-8")
    cl = open(os.path.join(a.result_dir, "core_log.csv"), "w", newline="", encoding="utf-8")
    fw, cw = csv.writer(fl), csv.writer(cl)
    fw.writerow(["wall_ts", "first_t_ms", "n_samples", "publish_ms"])
    cw.writerow(["wall_ts", "t_end_ms", "n_ticks", "compute_ms", "tcn_ran"])
    t0_wall = t0_data = None
    n_alert = n_ticks = 0
    n_infer0 = 0
    for b in it:
        if t0_wall is None:
            t0_wall, t0_data = time.time(), b[0][0]
        if a.speed > 0:
            wait = t0_wall + (b[-1][0] - t0_data) / 1000.0 / a.speed - time.time()
            if wait > 0:
                time.sleep(wait)
        fw.writerow([time.time(), b[0][0], len(b), 0.0])
        c0 = time.perf_counter()
        ticks = []
        for t_ms, ifc, values in b:
            ticks += det.push_sample(t_ms, values, ifc)
        dt = (time.perf_counter() - c0) * 1000.0
        n_inf = len(clf.probs) if clf is not None else 0
        for tk in ticks:
            n_alert += any(e.endswith("->" + ALERT) for e in tk.ap.events)
        n_ticks += len(ticks)
        cw.writerow([time.time(), ticks[-1].t_end_ms if ticks else "", len(ticks), dt, n_inf - n_infer0])
        n_infer0 = n_inf
    for tk in det.flush():
        n_alert += any(e.endswith("->" + ALERT) for e in tk.ap.events)
        n_ticks += 1
    fl.close(); cl.close()
    json.dump({"mode": a.mode, "bundle": str(d), "tables_sha256": sha, "setup_s": setup_s, "speed": a.speed, "ticks": n_ticks,
               "alerts": n_alert, "tcn_calls": len(clf.probs) if clf is not None else 0},
              open(os.path.join(a.result_dir, "core_startup.json"), "w", encoding="utf-8"), indent=1)
    with open(os.path.join(a.result_dir, "FEEDER_DONE"), "w", encoding="utf-8") as f:
        f.write(str(time.time()) + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
