"""Analyse the PX4 flight log of the Jetson -> ROS 2 -> uXRCE-DDS -> Pixhawk experiment: arming delays and flight-software interference per phase.

Jetson → ROS 2 → uXRCE-DDS → Pixhawk 실험(run_jetson_px4.sh a·i)의 PX4 비행 로그 분석. 보드 e2(flight_ulog.py)와 같은 정의.
구간 표시: Jetson 의 px4_mark.py 가 보낸 MAV_CMD_USER_1(31010)은 짧게 떴다 꺼지는 프로세스라 DDS 연결 전에 보내 일부가 로그에 없다(측정 로그에서는
  64개 중 약 40개만 남음). 그래서 J-i 의 B·C 경계는 Jetson 쪽 공급기 기록(feeder_log.csv 의 벽시계)을 PX4 시각으로 바꿔 정한다.
  시계 맞춤: 시동·해제 명령(sc 노드가 Jetson 벽시계로 timestamp 를 적고 PX4 uXRCE 클라이언트가 PX4 시각으로 바꿔 기록) 쌍으로
  PX4 시각 − Jetson 시각을 Jetson 시각의 일차식으로 맞춤(드리프트 포함). 쌍 수·드리프트·남는 오차를 같이 적는다.
  J-i 구간: A1 = 표시 1 부터 600 s, B = 공급기가 2022-07-09 00:00 tick 을 보낸 때 → B 공급 끝(FEEDER_DONE),
            C = C 공급기 첫 묶음 → 마지막 묶음, A2 = 표시 4 → 표시 5. (보드 e2: A1 600 s, B 사건 #11 192 tick, C 600 s, A2 600 s)
J-a 시동: 명령마다 PX4 로그 안에서 (1) 도착 늦음 = 명령이 로그 파일에 쓰일 때까지 쓰인 각속도 timestamp 최대값 − 명령 timestamp
  (= Jetson 발행 → PX4 uORB 도착 + logger 주기, timesync 오차 포함) (2) 명령 → commander 수락 (3) 수락 → 무장 상태. (1) 로 늦음이 전달
  구간인지 commander 처리인지 가른다.
Jetson 쪽(J-i): tegrastats(1 s) 구간 평균 VDD_IN 전력·CPU(코어 % 합, 한 코어 = 100 %)·RAM, 노드별 CPU %·RSS(proc_log.csv).
tegrastats 의 날짜·시각은 KST(UTC+9)로 읽는다(Jetson 시계가 KST 였음).
Usage (from sem2/): python code/mcu/px4_sep_core_bench/jetson_px4_ulog.py <ulog> <results/jetson_px4_1119> [-o 출력 이름]   (pip install pyulog)
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import csv
import glob
import json
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from pyulog import ULog

from flight_ulog import CMD_USER_1, rms, window
from jitter_ulog import TOPICS, interval_stats, latency_stats

KST = timezone(timedelta(hours=9))
B_EVENT_START_MS = 1657324800000                       # 2022-07-09 00:00 UTC: 사건 #11 재생 시작(앞 96 tick 은 데움)
BOARD_E2 = (_EW / "sem2/results/px4_board_1119/analysis/e2_13_12_58.json")


def write_order(path, names):
    """ULog 를 순서대로 훑어 주제(multi 0)마다 [(timestamp, 그때까지 쓰인 각속도 timestamp 최대)] — logger 가 쓴 때의 근사."""
    buf = Path(path).read_bytes()
    hdr, pos, ids, last, out = struct.Struct("<HB"), 16, {}, 0, {n: [] for n in names}
    av = None
    while pos + 3 <= len(buf):
        size, typ = hdr.unpack_from(buf, pos)
        b = pos + 3
        if typ == 0x41:                                 # 'A' 기록 주제 추가
            multi, mid = struct.unpack_from("<BH", buf, b)
            name = buf[b + 3:b + size].decode()
            if multi == 0:
                if name == "vehicle_angular_velocity":
                    av = mid
                if name in out:
                    ids[mid] = name
        elif typ == 0x44:                               # 'D' 자료
            mid, ts = struct.unpack_from("<HQ", buf, b)
            if mid == av:
                last = max(last, ts)
            elif mid in ids:
                out[ids[mid]].append((ts, last))
        pos = b + size
    return {k: np.array(v, dtype=np.int64).reshape(-1, 2) for k, v in out.items()}


def bench_rows(root):
    rows = []
    # 시험 실행(TAG=<tag>_test)은 옆 폴더 <root>_test/a 에 있음 — 같은 비행 로그에 명령이 남으므로 함께 읽어 시계 맞춤에만 씀
    test = sorted(glob.glob(f"{root}/test/*/bench_log.csv") + glob.glob(f"{root}_test/a/*_rep*/bench_log.csv"))
    for f in sorted(glob.glob(f"{root}/a/*_rep*/bench_log.csv") + test + glob.glob(f"{root}/i/*/B/bench_log.csv")):
        run = Path(f).parent.name if Path(f).parent.name != "B" else "i/B"
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["t_cmd"]:
                rows.append({"run": run, "set": "test" if f in test else (Path(f).parts[-3] if run != "i/B" else "i"), "event": r["event"], "t_cmd": float(r["t_cmd"])})
    return sorted(rows, key=lambda r: r["t_cmd"])


def tegra(path):
    t, p, cpu, ram = [], [], [], []
    for ln in open(path, encoding="utf-8", errors="replace"):
        s = ln.split()
        if len(s) < 3:
            continue
        t.append(datetime.strptime(s[0] + " " + s[1], "%m-%d-%Y %H:%M:%S").replace(tzinfo=KST).timestamp())
        ram.append(float(ln.split("RAM ")[1].split("/")[0]))
        cores = ln.split("CPU [")[1].split("]")[0].split(",")
        cpu.append(sum(float(c.split("%")[0]) for c in cores if "%" in c))
        p.append(float(ln.split("VDD_IN ")[1].split("mW")[0]))
    return np.array(t), np.array(p), np.array(cpu), np.array(ram)


def procs(path, lo, hi):
    by = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if not (lo <= float(r["wall_ts"]) <= hi):
            continue
        d = by.setdefault(r["name"], {"cpu": [], "rss": []})
        if r["cpu_pct"]:
            d["cpu"].append(float(r["cpu_pct"]))
        d["rss"].append(float(r["rss_kb"]))
    return {k: {"cpu_pct_mean": float(np.mean(v["cpu"])) if v["cpu"] else None, "rss_mb_max": max(v["rss"]) / 1024} for k, v in by.items()}


def main():
    a = sys.argv[1:]
    name = a[a.index("-o") + 1] if "-o" in a else str(Path(a[0]).with_name("jetson_px4"))
    ulg, root = a[0], a[1]
    keep = ["vehicle_command", "vehicle_command_ack", "vehicle_status", "cpuload", "battery_status", "vehicle_rates_setpoint", *TOPICS]
    u = ULog(ulg, message_name_filter_list=keep)
    D = {d.name: d.data for d in u.data_list if d.multi_id == 0}
    t0 = u.start_timestamp
    vc, va, vs = D["vehicle_command"], D["vehicle_command_ack"], D["vehicle_status"]

    # ---- 시계 맞춤(시동·해제 명령 쌍)
    rows = bench_rows(root)
    k400 = vc["command"] == 400
    pt = vc["timestamp"][k400].astype(np.int64)
    assert len(rows) == len(pt), (len(rows), len(pt))
    assert all((r["event"] == "ARM_CMD") == (p > 0.5) for r, p in zip(rows, vc["param1"][k400])), "명령 순서가 Jetson 기록과 다름"
    jt = np.array([r["t_cmd"] for r in rows]) * 1e6
    j0 = jt[0]
    s, c = np.linalg.lstsq(np.vstack([jt - j0, np.ones_like(jt)]).T, (pt - jt).astype(float), rcond=None)[0]
    resid = (pt - jt) - (s * (jt - j0) + c)
    to_px4 = lambda w: int(w * 1e6 + s * (w * 1e6 - j0) + c)          # Jetson 벽시계 s → PX4 us
    to_jet = lambda p: (p - c + s * j0) / (1 + s) / 1e6                 # PX4 us → Jetson 벽시계 s
    clock = {"pairs": len(rows), "drift_ppm": s * 1e6, "resid_max_ms": float(np.abs(resid).max() / 1e3)}

    # ---- J-a·J-i 시동: 도착 늦음 / 수락 / 무장
    wo = write_order(ulg, ["vehicle_command", "vehicle_command_ack"])
    o, oa = wo["vehicle_command"], wo["vehicle_command_ack"]
    assert (o[:, 0] == vc["timestamp"]).all() and (oa[:, 0] == va["timestamp"]).all()
    ka = va["command"] == 400
    at = va["timestamp"][ka].astype(np.int64)
    assert len(at) == len(pt) and (va["result"][ka] == 0).all()
    arr = (o[k400, 1] - o[k400, 0]) / 1e3
    cmds = []
    for i, r in enumerate(rows):
        want = 2 if r["event"] == "ARM_CMD" else 1
        m = (vs["timestamp"] >= at[i]) & (vs["arming_state"] == want)
        st = int(vs["timestamp"][m][0]) if m.any() else None
        cmds.append({**r, "arrival_ms": float(arr[i]), "command_to_ack_ms": (at[i] - pt[i]) / 1e3,
                     "ack_to_status_ms": (st - at[i]) / 1e3 if st else None})
    arm_a = [x for x in cmds if x["event"] == "ARM_CMD" and x["set"] == "a"]
    stat = lambda v: {"n": len(v), "median": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}
    slow = [x for x in arm_a if x["command_to_ack_ms"] > 100]
    ja = {"arm_n": len(arm_a), "arrival_ms": stat([x["arrival_ms"] for x in arm_a]), "command_to_ack_ms": stat([x["command_to_ack_ms"] for x in arm_a]),
          "ack_to_status_ms": stat([x["ack_to_status_ms"] for x in arm_a if x["ack_to_status_ms"] is not None]),
          "slow": [{"run": x["run"], "command_to_ack_ms": x["command_to_ack_ms"], "arrival_ms": x["arrival_ms"],
                    "commander_ms": x["command_to_ack_ms"] - x["arrival_ms"]} for x in slow]}

    # ---- J-i 구간
    km = vc["command"] == CMD_USER_1
    marks = {}
    for code, ts in zip(np.round(vc["param1"][km]).astype(int), vc["timestamp"][km].astype(np.int64)):
        marks.setdefault(int(code), []).append(int(ts))
    irun = sorted(glob.glob(f"{root}/i/*/"))[-1]
    fb = list(csv.DictReader(open(f"{irun}/B/feeder_log.csv", encoding="utf-8")))
    fc = list(csv.DictReader(open(f"{irun}/C/feeder_log.csv", encoding="utf-8")))
    b0 = next(float(r["wall_ts"]) for r in fb if int(r["first_t_ms"]) >= B_EVENT_START_MS)
    b1 = float(Path(f"{irun}/B/FEEDER_DONE").read_text().strip())
    m1, m4, m5, m9 = min(marks[1]), min(marks[4]), max(marks[5]), min(marks[9])
    spans = {"A1": (m1, m1 + 600_000_000), "B": (to_px4(b0), to_px4(b1)), "C": (to_px4(float(fc[0]["wall_ts"])), to_px4(float(fc[-1]["wall_ts"]))),
             "A2": (m4, m5)}
    check = {"B_feeder_start_minus_mark9_s": (to_px4(float(fb[0]["wall_ts"])) - m9) / 1e6}
    T, P, CPU, RAM = tegra(f"{irun}/tegrastats.log")
    phases = []
    for ph, (lo, hi) in spans.items():
        r = {"phase": ph, "duration_s": (hi - lo) / 1e6, "t_start_s": (lo - t0) / 1e6}
        for nm in TOPICS:
            d = D[nm]
            m = window(d["timestamp"], lo, hi)
            st = interval_stats(d["timestamp"][m])
            if st and "timestamp_sample" in d:
                st.update(latency_stats(d["timestamp"][m], d["timestamp_sample"][m]) or {})
            r[nm] = st
        sp, av = D["vehicle_rates_setpoint"], D["vehicle_angular_velocity"]
        m = window(av["timestamp"], lo, hi)
        r["rate_err_rms_dps"] = {ax: rms(np.degrees(np.interp(av["timestamp"][m], sp["timestamp"], sp[ax]) - av[f"xyz[{i}]"][m]))
                                 for i, ax in enumerate(("roll", "pitch", "yaw"))}
        m = window(D["cpuload"]["timestamp"], lo, hi)
        r["cpu_load_mean"], r["cpu_load_max"] = float(D["cpuload"]["load"][m].mean()), float(D["cpuload"]["load"][m].max())
        r["ram_usage_mean"] = float(D["cpuload"]["ram_usage"][m].mean())
        bs = D["battery_status"]
        m = window(bs["timestamp"], lo, hi) & (bs["connected"] == 1) & (bs["voltage_v"] > 1.0)
        pw = bs["voltage_v"][m] * bs["current_a"][m]
        r["px4_power_w_median"], r["px4_power_w_mean"], r["px4_power_frac_above_5w"] = float(np.median(pw)), float(pw.mean()), float((pw > 5).mean())
        r["n_dropouts"] = sum(1 for d in u.dropouts if lo <= d.timestamp < hi)
        r["dropout_ms"] = float(sum(d.duration for d in u.dropouts if lo <= d.timestamp < hi))
        r["arm_cmds"] = int(((pt > lo) & (pt <= hi) & (vc["param1"][k400] > 0.5)).sum())
        wl, wh = to_jet(lo), to_jet(hi)
        mt = (T > wl) & (T <= wh)
        r["jetson"] = {"vdd_in_w_mean": float(P[mt].mean() / 1e3), "cpu_sum_pct_mean": float(CPU[mt].mean()), "ram_mb_mean": float(RAM[mt].mean()),
                       "n": int(mt.sum())}
        if ph in ("B", "C"):
            r["jetson"]["nodes"] = procs(f"{irun}/{ph}/proc_log.csv", wl, wh)
        phases.append(r)

    board = None
    if BOARD_E2.exists():
        e2 = json.loads(BOARD_E2.read_text(encoding="utf-8"))
        board = {p["phase"]: p for p in e2["phases"] if p["phase"] in spans}
    res = {"ulog": Path(ulg).name, "clock": clock, "check": check, "ja_arm": ja, "commands": cmds, "ji_phases": phases}
    Path(f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    f = lambda v, k=2: "–" if v is None else f"{v:.{k}f}"
    L = [f"시계 맞춤: 명령 {clock['pairs']}쌍, 드리프트 {clock['drift_ppm']:.1f} ppm, 남는 오차 최대 {clock['resid_max_ms']:.1f} ms; "
         f"B 공급 시작 − 표시 9 = {check['B_feeder_start_minus_mark9_s']:.2f} s", "",
         f"## J-a 시동 {ja['arm_n']}번 (PX4 로그 안)", "", "| 단계 | 중앙값 ms | 최소 | 최대 |", "|---|---|---|---|"]
    for k, lab in (("arrival_ms", "Jetson 발행 → PX4 uORB 도착(+ logger 주기)"), ("command_to_ack_ms", "명령 timestamp → commander 수락"),
                   ("ack_to_status_ms", "수락 → 무장 상태")):
        L.append(f"| {lab} | {f(ja[k]['median'])} | {f(ja[k]['min'])} | {f(ja[k]['max'])} |")
    L += ["", "느린 시동: " + "; ".join(f"{x['run']} 수락까지 {x['command_to_ack_ms']:.1f} ms = 도착 {x['arrival_ms']:.1f} + commander {x['commander_ms']:.1f}"
                                     for x in ja["slow"]), "",
          "## J-i 비행 소프트웨어 간섭 (보드 e2 와 같은 구간·정의; 괄호 = 보드 e2)", "",
          "| 구간 | 길이 (s) | 시동 | PX4 CPU 평균 | 각속도 지연 p99 (us) | 놓친 주기 (%) | 각속도 오차 RMS r/p/y | 로그 손실 | PX4 전력 중앙값 (W) | "
          "Jetson VDD_IN (W) | Jetson CPU 합 (%) | Jetson RAM (MB) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in phases:
        bd = (board or {}).get(r["phase"], {})
        bav = bd.get("vehicle_angular_velocity") or {}
        av, re_, j = r["vehicle_angular_velocity"], r["rate_err_rms_dps"], r["jetson"]
        L.append(f"| {r['phase']} | {r['duration_s']:.1f} | {r['arm_cmds']} | {r['cpu_load_mean']:.3f} ({f(bd.get('cpu_load_mean'), 3)}) | "
                 f"{av['lat_p99_us']:.0f} ({f(bav.get('lat_p99_us'), 0)}) | {100 * av['missed_frac']:.3f} ({f(100 * bav['missed_frac'] if bav else None, 3)}) | "
                 f"{re_['roll']:.2f} / {re_['pitch']:.2f} / {re_['yaw']:.2f} | {r['n_dropouts']} ({bd.get('n_dropouts', '–')}) | "
                 f"{r['px4_power_w_median']:.2f} | {j['vdd_in_w_mean']:.2f} | {j['cpu_sum_pct_mean']:.0f} | {j['ram_mb_mean']:.0f} |")
    L += ["", "| 구간 | 노드 | CPU % 평균 | RSS 최대 (MB) |", "|---|---|---|---|"]
    for r in phases:
        for nd, v in (r["jetson"].get("nodes") or {}).items():
            L.append(f"| {r['phase']} | {nd} | {f(v['cpu_pct_mean'], 1)} | {v['rss_mb_max']:.1f} |")
    Path(f"{name}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
