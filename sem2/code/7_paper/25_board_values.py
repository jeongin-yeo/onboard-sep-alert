"""Collects the Section 4 values (Tables 4-5, Sections 4.2-4.3, Supplement S5) from the Pixhawk 6X board measurements of 2026-12-09/10 into one JSON file.

2026-12-09~10 보드(Pixhawk 6X) 측정 U·B·C 에서 원고 4장 값을 한 파일로 모은다. (이 docstring 의 첫 줄은 출력 JSON 의 "_about" 에 그대로 들어간다.)
정의는 08_main_tables_figs.res_values 와 같음:
  처리 시간 = e6(2초 표본, 시험 구간 전체) timing.all 평균·p99, TCN 1회 = timing.tcn 중앙값
  CPU·전력 증가 = c(9개 사례 9000배속 3회) 비행 기록 14_56_01.ulg 의 구간 − 앞뒤 대기, 힙 = cpuload.ram_usage 구간 차
  대기 전력 범위 = 같은 기록 2100 s 부터 10분 구간 중앙값의 최소·최대
  경보→무장 = a(9개 사례 3회) 비행 기록 시각 vehicle_status − 판정, 링크 경보 = e3 10번
  부하 시험 = e2 두 번(13_07_50, 14_20_27)의 A1(알고리즘 없음)·C(20 ms 마다 TCN) 평균. A2 는 ESC 비콘 구간이라 안 씀
  명령어 수 = QEMU Cortex-M7, C99 코어만(results/mcu/light/prof_stages.json: 2초 표본 묶기 + tick 단계들의 합 / tick 수)
  스택 = PX4 top 의 검출기 작업(sep_svc) 사용량 최대(steps.json 에 찍힌 값)
비행 기록(.ulg)은 저장소에 없다 — 대기 전력 범위를 다시 계산하려면 14_56_01.ulg 가 있는 폴더를 --ulog-dir 로 준다
(기본값은 results/px4_board_1209/sd/BC/log/2026-12-09, pyulog 필요). .ulg 가 없으면 같은 폴더의 14_56_01_topics.npz
(code/mcu/px4_sep_core_bench/ulog_extract.py 가 그 기록에서 뽑은 battery_status·cpuload)를 읽는다. 입력 파일이 하나라도 없으면 목록을 찍고 멈춘다.
Usage (from sem2/): python code/7_paper/25_board_values.py [--ulog-dir DIR] → results/px4_board_1209/paper_values.json
"""
import argparse
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

ACTA = next(q for q in Path(__file__).resolve().parents if q.name == "sem2")
sys.path.insert(0, str(ACTA / "code/lib"))
import ulog_topics  # noqa: E402
B = ACTA / "results/px4_board_1209"
MODE = {"rule": 3, "tcn": 4, "gated": 2}
INSN = {"rule": "always_on_rule_window", "tcn": "always_on_classifier_window", "gated": "gated"}
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
rh = lambda x, n: str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ulog-dir", default=str(B / "sd/BC/log/2026-12-09"))
    a = ap.parse_args()
    # stop before reading anything if an input is missing (the flight log and some session records are not in the repository)
    need = [B / "session_130847/analysis.json", B / "analysis/c_resources.json", B / "analysis/c_14_56_01.json",
            ulog_topics.source(Path(a.ulog_dir) / "14_56_01.ulg") or Path(a.ulog_dir) / "14_56_01.ulg",
            *(B / f"session_{s}/steps.json" for s in ("130847", "235425", "204407", "230604")),
            ACTA / "results/mcu/light/prof_stages.json", B / "analysis/e2_13_07_50.json", B / "analysis/e2_14_20_27.json"]
    miss = [str(p) for p in need if not Path(p).is_file()]
    if miss:
        raise SystemExit("25_board_values: missing input files, nothing written:\n  " + "\n  ".join(miss))
    out = {"_about": __doc__.split("\n")[0]}
    # 판정 일치·처리 시간
    u = J(B / "session_130847/analysis.json")
    tm = {}
    for k, m in MODE.items():
        r = u[f"e6_mode{m}"]
        assert r["compare"]["ticks"] == 271680 and r["compare"]["state_ticks_different"] == 0 and r["compare"]["alerts_identical"], k
        t = r["timing"]
        tm[k] = dict(mean_ms=t["all"]["mean_us"] / 1e3, p99_ms=t["all"]["p99_us"] / 1e3,
                     tcn_median_ms=t["tcn"]["median_us"] / 1e3 if k != "rule" else None)
    out["time_per_tick"] = {"src": "session_130847/analysis.json e6_mode{3,4,2}", **tm}
    # CPU·전력·힙
    c = J(B / "analysis/c_resources.json")
    ph = J(B / "analysis/c_14_56_01.json")["phases"]
    assert [p["phase"] for p in ph] == ["idle", "svc-file-m3", "idle", "svc-file-m4", "idle", "svc-file-m2", "idle"]
    heap = {k: 100 * (ph[i]["ram_usage_mean"] - (ph[i - 1]["ram_usage_mean"] + ph[i + 1]["ram_usage_mean"]) / 2) for k, i in zip(MODE, (1, 3, 5))}
    assert max(abs(v) for v in heap.values()) < 0.1, heap                 # 힙 사용률 변화 0.1 %p 미만 = 늘지 않음
    out["cpu_power_heap"] = {"src": "analysis/c_resources.json, analysis/c_14_56_01.json", "heap_added_pp": heap,
                             "cpu_added_pp": {k: c["modes"][k]["cpu_added_pp"] for k in MODE},
                             "power_added_w": {k: c["modes"][k]["power_added_w"] for k in MODE}}
    start, topics = ulog_topics.load(Path(a.ulog_dir) / "14_56_01.ulg", ["battery_status"])      # the .ulg, or the stored extract
    bs = topics["battery_status"]
    t = (bs["timestamp"] - start) / 1e6
    ok = (bs["connected"] == 1) & (bs["voltage_v"] > 1)
    p = bs["voltage_v"] * bs["current_a"]
    blk = [float(np.median(p[ok & (t >= s) & (t < s + 600)])) for s in np.arange(2100.0, t[ok][-1] - 600, 600.0)]
    assert len(blk) == c["baseline_blocks"] and abs(max(blk) - min(blk) - c["baseline_10min_median_range_w"]) < 1e-6
    out["idle_power"] = {"src": "14_56_01.ulg battery_status", "min_w": min(blk), "max_w": max(blk), "range_w": max(blk) - min(blk)}
    # 스택
    used = {tuple(map(int, m)) for s in ("130847", "235425") for m in
            re.findall(r"sep_svc\s+\d+\s+[\d.]+\s+(\d+)/ ?(\d+)", (B / f"session_{s}/steps.json").read_text(encoding="utf-8"))}
    out["stack"] = {"src": "PX4 top, session_130847·235425 steps.json", "max_b": max(x for x, _ in used), "alloc_b": max(y for _, y in used)}
    # 경보 → 무장
    runs = J(B / "session_204407/steps.json")["a"]["runs"]
    v = [e["vs_us"] / 1e3 for r in runs for e in r["board"]["arm"] if e.get("event") == "armed" and e.get("vs_us", -1) >= 0]
    out["alert_to_armed"] = {"src": "session_204407/steps.json a", "n": len(v), "median_ms": float(np.median(v)), "min_ms": min(v), "max_ms": max(v)}
    v = [s["decision_to_status_us"] / 1e3 for r in J(B / "session_230604/steps.json")["e3"]["runs"] for s in r["stages"] if s["code"] == 6]
    out["link_alerts"] = {"src": "session_230604/steps.json e3", "n": len(v), "median_ms": float(np.median(v)), "min_ms": min(v), "max_ms": max(v)}
    # 명령어 수
    R = J(ACTA / "results/mcu/light/prof_stages.json")["runs"]
    agg = R["samples_always_on_rule"]["aggregate_per_tick"]
    ins = {k: agg + sum(R[f"ticks_{m}"]["total_insn"][s] for s in ("bg_update", "rule", "bg_push", "z_buffer", "ap_step", "gate_freeze")) / R[f"ticks_{m}"]["ticks"]
           for k, m in INSN.items()}
    out["instructions_per_tick"] = {"src": "results/mcu/light/prof_stages.json", **ins, "tcn_over_gated": ins["tcn"] / ins["gated"]}
    # 부하 시험 두 번
    e2 = {}
    for f in ("e2_13_07_50", "e2_14_20_27"):
        d = {x["phase"]: x for x in J(B / f"analysis/{f}.json")["phases"]}
        e2[f] = {w: dict(cpu_pct=100 * d[q]["cpu_load_mean"], rate_p99_ms=d[q]["vehicle_angular_velocity"]["lat_p99_us"] / 1e3,
                         missed_pct=100 * d[q]["vehicle_angular_velocity"]["missed_frac"], log_hz=1e6 / d[q]["vehicle_angular_velocity"]["dt_med_us"])
                 for w, q in (("without", "A1"), ("with", "C"))}
    e2["mean"] = {w: {k: float(np.mean([e2[f][w][k] for f in ("e2_13_07_50", "e2_14_20_27")])) for k in ("cpu_pct", "rate_p99_ms", "missed_pct", "log_hz")}
                  for w in ("without", "with")}
    out["load_test"] = {"src": "analysis/e2_*.json, A1·C", **e2}
    M = e2["mean"]
    P = out["cpu_power_heap"]
    z = lambda s: s[1:] if s.startswith("-") and float(s) == 0 else s         # −0.00 → 0.00
    out["shown"] = {
        "t4": {"time_mean": [rh(tm[k]["mean_ms"], 2) for k in MODE], "time_p99": [rh(tm[k]["p99_ms"], 2) for k in MODE],
               "tcn": [rh(tm[k]["tcn_median_ms"], 2) for k in ("tcn", "gated")], "cpu": [rh(P["cpu_added_pp"][k], 1) for k in MODE],
               "power": [z(rh(P["power_added_w"][k], 2)) for k in MODE]},
        "idle": [rh(min(blk), 2), rh(max(blk), 2), rh(max(blk) - min(blk), 2)],
        "stack_kb": rh(out["stack"]["max_b"] / 1e3, 2), "stack_pct": rh(100 * out["stack"]["max_b"] / out["stack"]["alloc_b"], 0),
        "armed": [rh(out["alert_to_armed"][k], 2) for k in ("median_ms", "min_ms", "max_ms")],
        "load": {k: [rh(M[w][k], n) for w in ("without", "with")] for k, n in (("cpu_pct", 1), ("rate_p99_ms", 2), ("missed_pct", 2))}}
    (B / "paper_values.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
