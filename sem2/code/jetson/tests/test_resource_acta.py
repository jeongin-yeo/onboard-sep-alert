"""Test of aggregate_resource_acta.py on a synthetic results folder (scenario table values).

자원 측정 집계(aggregate_resource_acta.py): 합성 결과 폴더로 시나리오 표가 맞게 나오는지.
tegrastats prestart 줄 빼기, MEASURE_FROM 이전 tick 빼기, 노드별 CPU·RSS, idle 대비 전력 차이, p95 표본 부족 표시."""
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

import aggregate_resource_acta as agg

T0 = 1_635_120_000_000          # 2021-10-25 00:00 UTC


def make_run(root, name, scenario, power, n_ticks=40, pre=2):
    d = root / name
    d.mkdir()
    json.dump({"scenario": scenario, "rep": "1", "measure_from": "2021-10-25", "speed": 1800.0,
               "tegra_interval_ms": 1000, "tegra_prestart_sec_excluded": pre}, open(d / "run_meta.json", "w"))
    lines = [f"RAM 9999/7620MB CPU [99%@1510,99%@1510] VDD_IN 99999mW/99999mW"] * pre
    lines += [f"RAM 2000/7620MB (lfb 4x4MB) CPU [10%@1510,20%@1510] GR3D 0% VDD_IN {power}mW/{power}mW"] * 5
    (d / "tegrastats.log").write_text("\n".join(lines) + "\n")
    if scenario in ("idle", "idle_ros"):
        return d
    t = T0 + (np.arange(n_ticks) - 4) * 900_000          # 앞 5 tick(00:00 에 끝나는 tick 포함)은 MEASURE_FROM 이전
    pd.DataFrame({"t_end_ms": t, "ap_state": "NOMINAL", "events": "", "gate_open": [i % 4 == 0 for i in range(n_ticks)],
                  "classifier_ran": False, "wp_eval_ms": np.where(t > T0, 2.0, 999.0), "bg_update": False,
                  "dds_transport_ms": 0.5, "fsm_eval_ms": 0.1, "node_latency_ms": 0.7, "decision_wall_ts": 0.0}).to_csv(d / "log_ap.csv", index=False)
    if scenario != "fsm":
        pd.DataFrame({"t_end_ms": t[::4], "alert_transport_ms": 0.4, "infer_ms": 3.0, "activation_total_ms": 3.2,
                      "p": 0.1, "positive": False}).to_csv(d / "ai_log.csv", index=False)
        pd.DataFrame({"t_end_ms": t, "zbuf_update_ms": 0.05}).to_csv(d / "zbuf_log.csv", index=False)
        json.dump({"model_load_ms": 120.0}, open(d / "ai_startup.json", "w"))
    rows = []
    for k in range(3):
        for name_, rss in (("wp", 60_000), ("ap", 50_000), ("ai", 300_000)):
            rows.append({"wall_ts": 100.0 + k, "name": name_, "pid": 1, "cpu_pct": "" if k == 0 else 5.0, "rss_kb": rss,
                         "hwm_kb": rss + 1024})
    pd.DataFrame(rows).to_csv(d / "proc_log.csv", index=False)
    return d


def test_aggregate(tmp_path):
    make_run(tmp_path, "a_idle", "idle", 4000)
    make_run(tmp_path, "b_gated", "gated", 4500)
    t, r = agg.run(tmp_path)
    g = t[t.scenario == "gated"].iloc[0]
    assert g.board_power_mW_mean == 4500 and g.board_ram_MB_mean == 2000 and g.board_cpu_pct_mean == 15
    assert g.n_ticks == 35                                     # MEASURE_FROM 이전 5 tick 제외(00:00 bin 은 전날)
    assert g.wp_eval_ms_median == 2.0 and g.wp_eval_ms_p95 == 2.0
    assert g.infer_ms_median == 3.0 and g.infer_ms_p95 == "n<30" and g.n_infer == 8   # 8 개 < 30
    assert abs(g.ai_call_frac - 8 / 35) < 1e-9
    assert g.cpu_pct_ai == 5.0 and abs(g.rss_MB_max_ai - (300_000 + 1024) / 1024) < 1e-9
    assert abs(g.rss_MB_nodes_sum_max - 410_000 / 1024) < 1e-9 and g.cpu_pct_nodes_sum == 15.0
    assert g.dP_vs_idle_mW == 500 and g.model_load_ms == 120.0
