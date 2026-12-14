"""Summarise the alert → PX4 arm/disarm command latencies logged by run_jetson_px4.sh (bench_log.csv → summary.json, summary.md).

arm_bench_summary.py -- 경보 → 시동 명령 지연(bench_log.csv) 집계. 보드 e3(board_session.py)와 같은 단계 이름으로 낸다.
행 = 명령 하나(bench_log.csv). Jetson 벽시계(s)와 PX4 시각(us, commander 가 낸 때)이 섞여 있어 PX4 시각은 timesync 로 바꾼다:
  PX4 /fmu/out/timesync_status 의 estimated_offset(us)의 부호 정의가 판마다 헷갈리므로, 변환 없음(0)·두 부호 중 '명령 발행 ≤ 수락 ≤ 수락을 받은 때'를
  더 많은 행에서 지키는 쪽을 고르고, 고른 부호와 지킨 행 수를 같이 적는다. 부호와 무관한 상한(명령 발행 → 수락을 받은 때)도 낸다.
  (PX4 v1.16 은 이미 Jetson 시각으로 보내서 0 이 맞음)
단계(us): rx_to_decision(그 tick 의 마지막 표본 수신 → AP 판정), decision_to_sc(판정 → SC 노드가 받음, ROS 2 한 번),
          decision_to_command(판정 → 명령 발행), command_to_ack(명령 발행 → commander 수락, PX4 시각), decision_to_status(판정 → 무장 상태 실린
          vehicle_status, PX4 시각), decision_to_seen(판정 → SC 노드가 무장 상태를 받음), command_to_ack_rx(명령 발행 → 수락을 받은 때, 상한)
경보 tick 확인: ARM 의 tick 시각이 파이썬 코어 기준(core_ticks_gated.parquet)의 그 구간 경보 시작 tick 과 같은지.
9 사례 폴더(run_jetson_px4.sh a, <시각>_<사례>_rep<k>)도 읽는다. 사례 폴더의 기준 = cases_expected_1119.json(같은 C 코어를 사례
       시작에서 새로 돌린 출력, Python 코어와 같은 판정): 그 사례의 ARM tick 이 기준 경보 시작 tick 과 모두 같고 수가 같은지.
Usage (from sem2/): python3 code/jetson/arm_bench_summary.py results/arm_bench_1119 | results/jetson_px4_1119/a
       → 그 폴더에 summary.json, summary.md
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import csv
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = _EW
REF = ((_EW / "sem2/results/core_window_1107/core_ticks_gated.parquet"))   # Rule-gated = final 묶음의 파이썬 코어 기준


def num(v):
    try:
        return float(v) if v not in ("", "None", None) else None
    except ValueError:
        return None


def ref_alerts(t0, t1):
    try:
        import pandas as pd
        r = pd.read_parquet(REF, columns=["t_end_ms", "state"])
        r = r[(r.t_end_ms >= t0) & (r.t_end_ms <= t1)]
        a = (r.state == "ALERT").to_numpy()
        t = r.t_end_ms.to_numpy()
        starts = [int(t[i]) for i in range(len(a)) if a[i] and (i == 0 or not a[i - 1])]
        ends = [int(t[i]) for i in range(1, len(a)) if not a[i] and a[i - 1]]
        return starts, ends
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def case_reference(out):
    """사례 폴더면 사례·반복마다 ARM tick 과 기준 경보 시작 tick 비교. 사례 폴더가 아니면 None"""
    import re
    f = (_EW / "sem2/data/bundles/jetson_inputs/cases_expected_1119.json")
    runs = {}
    for o in out:
        m = re.search(r"_([a-z_]+)_rep(\d+)$", o["cycle"])
        if m:
            runs.setdefault(o["cycle"], {"case": m.group(1), "rep": int(m.group(2)), "arm": []})
            if o["event"] == "ARM_CMD":
                runs[o["cycle"]]["arm"].append(o["t_end_ms"])
    if not runs or not f.exists():
        return None
    exp = {c["case"]: c["m2"]["alert_starts"] for c in json.loads(f.read_text(encoding="utf-8"))["cases"]}
    return [{"run": k, "case": v["case"], "rep": v["rep"], "arm_ticks": sorted(v["arm"]), "expected": exp.get(v["case"]),
             "match": sorted(v["arm"]) == sorted(exp.get(v["case"], []))} for k, v in sorted(runs.items())]


def main(root):
    rows = []
    for f in sorted(set(Path(root).glob("*_cycle*/bench_log.csv")) | set(Path(root).glob("*_rep*/bench_log.csv"))):
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                r["cycle"] = f.parent.name
                rows.append(r)
    if not rows:
        print("no bench_log.csv")
        return 1
    best = None
    # PX4 us → 벽시계 us = px4 + sign·offset. PX4 v1.16 uXRCE 는 내보내는 timestamp 를 이미 Agent(Jetson) 시각으로 바꿔 보냄
    # (px4_ack_ts ≈ 1.795e15 us, offset ≈ −1.795e15) → sign 0(변환 없음)을 먼저 본다(같으면 0)
    for sign in (0, +1, -1):
        ok = 0
        for r in rows:
            a, o, c, rx = num(r["px4_ack_ts"]), num(r["ts_estimated_offset_us"]), num(r["t_cmd"]), num(r["ack_rx"])
            if None in (a, o, c, rx):
                continue
            w = (a + sign * o) / 1e6
            ok += c <= w <= rx
        if best is None or ok > best[1]:
            best = (sign, ok)
    sign = best[0] if best[1] > 0 else None                 # 어느 부호도 맞지 않으면 PX4 시각을 바꾸지 않는다(PX4 안 차이만 냄)
    out = []
    for r in rows:
        g = {k: num(r[k]) for k in r if k not in ("event", "cycle")}
        conv = (lambda ts: (ts + sign * g["ts_estimated_offset_us"]) / 1e6
                if sign is not None and ts is not None and g["ts_estimated_offset_us"] is not None else None)
        ack_w, st_w = conv(g["px4_ack_ts"]), conv(g["px4_status_ts"])
        d = lambda a, b: (a - b) * 1e6 if a is not None and b is not None else None
        out.append({"cycle": r["cycle"], "event": r["event"], "t_end_ms": int(g["t_end_ms"]) if g["t_end_ms"] else None,
                    "ack_result": g["ack_result"], "rx_to_decision_us": d(g["t_decision"], g["t_sample_rx"]),
                    "decision_to_sc_us": d(g["t_sc_rx"], g["t_decision"]), "decision_to_command_us": d(g["t_cmd"], g["t_decision"]),
                    "command_to_ack_us": d(ack_w, g["t_cmd"]), "decision_to_status_us": d(st_w, g["t_decision"]),
                    "decision_to_seen_us": d(g["status_rx"], g["t_decision"]), "command_to_ack_rx_us": d(g["ack_rx"], g["t_cmd"]),
                    "ack_to_status_px4_us": (g["px4_status_ts"] - g["px4_ack_ts"]) if g["px4_status_ts"] and g["px4_ack_ts"] else None,
                    "timesync_rtt_us": g["ts_rtt_us"]})
    arm = [o for o in out if o["event"] == "ARM_CMD"]
    t_arm = sorted({o["t_end_ms"] for o in arm})
    case_check = case_reference(out)
    starts, ends = ref_alerts(min(t_arm) - 3 * 86_400_000, max(t_arm) + 86_400_000) if t_arm and case_check is None else (None, None)
    stats = {}
    for k in ("rx_to_decision_us", "decision_to_sc_us", "decision_to_command_us", "command_to_ack_us", "decision_to_status_us",
              "decision_to_seen_us", "command_to_ack_rx_us", "ack_to_status_px4_us", "timesync_rtt_us"):
        v = [o[k] for o in arm if o[k] is not None]
        stats[k] = {"n": len(v), "median": st.median(v) if v else None, "min": min(v) if v else None, "max": max(v) if v else None}
    res = {"rows": len(out), "arm": len(arm), "accepted": sum(o["ack_result"] == 0 for o in arm), "timesync_sign": sign,
           "timesync_consistent_rows": best[1], "arm_ticks": t_arm, "reference_alert_starts": starts, "reference_alert_ends": ends,
           "arm_tick_matches_reference": (all(c["match"] for c in case_check) if case_check is not None else bool(starts) and all(t in starts for t in t_arm)),
           "case_check": case_check, "arm_stages": stats,
           "disarm_stages": {k: (lambda v: {"n": len(v), "median": st.median(v) if v else None, "min": min(v) if v else None,
                                            "max": max(v) if v else None})([o[k] for o in out if o["event"] == "DISARM_CMD" and o[k] is not None])
                             for k in ("decision_to_command_us", "command_to_ack_us", "decision_to_status_us", "decision_to_seen_us")},
           "all": out}
    Path(root, "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = [f"ARM {len(arm)} (수락 {res['accepted']}), 경보 tick = 기준 {res['arm_tick_matches_reference']}, timesync 부호 {sign if sign is not None else '-'} "
         f"({best[1]} 행 일관{', 맞는 부호 없음 → PX4 시각 단계 비움' if sign is None else ''})", "", "| 단계 | n | 중앙값 ms | 최소 | 최대 |", "|---|---|---|---|---|"]
    for k, s in stats.items():
        f = (lambda x: f"{x / 1000:.2f}" if x is not None else "-")
        L.append(f"| {k} | {s['n']} | {f(s['median'])} | {f(s['min'])} | {f(s['max'])} |")
    Path(root, "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results/arm_bench_1119")))
