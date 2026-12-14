"""Split a PX4 ulog by the phase marks of the sep_core_bench module and compare control timing, tracking error, CPU load and power between phases.

비행 절차(sep_core_bench flight) ulog 분석. 한 비행의 ulog 하나를 모듈이 남긴 단계 표시로 나눠 단계끼리 비교한다.
모듈이 남기는 주제(SDLOG_PROFILE 디버그 비트 +32 필요):
  debug_value      ind = 단계(0 WAIT, 1 A1, 2 B, 3 C, 4 A2, 5 DONE), value = 동작 기록(0 없음, 1 Hold, 2 Land, 3 임무 재개, 4 알림, 5 해제 알림,
                   음수 = 하지 않은 까닭: -1 비행 중 아님, -2 failsafe, -3 모드 부적합, -4 조종사가 모드 바꿈, -5 명령 뒤 모드 안 바뀜)
  debug_key_value  key sep_state, value = 판정 상태(0/1/2). timestamp = 판정 시각
  debug_vect       name sep_tick, x = 재생한 계수율, y = 상태, z = TCN 점수(돌지 않은 tick 은 -1)
단계마다(같은 비행 안에서 A1·A2 가 기준선):
  제어 주기 지터  vehicle_angular_velocity / vehicle_torque_setpoint / actuator_motors 의 간격·지연(jitter_ulog.py 와 같은 정의)
  추종 오차      각속도(목표 − 측정) RMS [deg/s], 위치(목표 − 추정) RMS [m] (목표가 기록된 구간만)
  CPU 부하       cpuload.load 평균·최대
  로그 손실      단계 안의 dropout 수·시간
동작: 판정(debug_key_value) → 명령(vehicle_command) → 수락(vehicle_command_ack) → 모드 바뀜(vehicle_status.nav_state) 시각 차 [ms]
Usage (from sem2/): python code/mcu/px4_sep_core_bench/flight_ulog.py flight.ulg [-o 결과이름] [--fig]   (pip install pyulog; --fig 는 matplotlib)
                    python code/mcu/px4_sep_core_bench/flight_ulog.py --selftest
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import sys
from pathlib import Path

import numpy as np

from jitter_ulog import TOPICS, interval_stats, latency_stats

PHASES = {0: "WAIT", 1: "A1", 2: "B", 3: "C", 4: "A2", 5: "DONE"}
# 서비스 검출기(svc) 구간 = 20 + 10 × 입력(0 tick, 1 표본) + 모드(0..4 배포 표, 8 올린 상태, 9 올린 표)
PHASES.update({20 + 10 * k + m: f"svc-{('tick', 'sample', 'file')[k]}-m{m}" for k in (0, 1, 2) for m in range(10)})
PHASES[19] = "idle"                                     # 대기 구간(모듈은 떠 있고 입력 없음) — CPU·전력·RAM 기준선
EVENTS = {1: "hold", 2: "land", 3: "resume mission", 4: "notify", 5: "all clear", -1: "skipped: not armed/flying", -2: "skipped: failsafe",
          -3: "skipped: mode not eligible", -4: "skipped: pilot changed mode", -5: "command sent, state did not change",
          6: "armed", 7: "disarmed", -6: "skipped: arm only on the ground while disarmed"}
NAV = {0: "Manual", 1: "Altitude", 2: "Position", 3: "Mission", 4: "Hold", 5: "Return", 12: "Descend", 14: "Offboard", 15: "Stabilized",
       17: "Takeoff", 18: "Land"}
CMD_SET_NAV_STATE, CMD_NAV_LAND, CMD_ARM_DISARM = 100001, 21, 400
CMD_USER_1 = 31010                                      # px4_mark.py 의 구간 표시(Jetson → DDS → PX4)
ARMING = {6: 2, 7: 1}                                   # 동작 → 바뀌어야 할 arming_state(2 = 무장, 1 = 해제), 지상 시동 시험
WANT = {1: (4,), 2: (18, 12), 3: (3,)}                  # 동작 → 바뀌어야 할 nav_state


def phase_spans(t, ind):
    """단계 표시(시각 t, 단계 ind) → [(단계, 시작, 끝)]. 끝 = 다음 단계의 첫 표시(마지막 단계는 마지막 표시)."""
    t, ind = np.asarray(t, dtype=np.int64), np.asarray(ind, dtype=int)
    cut = np.flatnonzero(np.diff(ind) != 0) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(t) - 1]])
    return [(int(ind[a]), int(t[a]), int(t[b])) for a, b in zip(starts, ends)]


def rms(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else None


def window(ts, a, b):
    """단계 구간 (a, b]. 단계 표시는 그 반복의 맨 끝에 발행되므로, 단계의 마지막 tick 은 다음 단계 첫 표시보다 앞이거나
    (모의 비행처럼 시계가 계산 중에 멈추면) 같은 시각이다. 첫 표시와 같은 시각의 메시지는 앞 단계 것이다."""
    ts = np.asarray(ts, dtype=np.int64)
    return (ts > a) & (ts <= b)


def first_after(ts, t0, cond=None, limit_us=2_000_000):
    """t0 뒤 limit 안에서 cond 가 참인 첫 시각. 없으면 None."""
    ts = np.asarray(ts, dtype=np.int64)
    m = (ts >= t0) & (ts <= t0 + limit_us)
    if cond is not None:
        m &= np.asarray(cond)
    i = np.flatnonzero(m)
    return int(ts[i[0]]) if len(i) else None


def action_latency(t_dec, code, cmd_t, cmd_id, ack_t, ack_cmd, st_t, st_nav, st_arm=None):
    """동작 하나의 시각 차 [ms]: 판정 → 명령 발행 → 수락 → 모드(시동 시험은 무장 상태) 바뀜. 명령이 없는 기록(알림·건너뜀)은 빈 dict."""
    if code in ARMING and st_arm is not None:
        cid, changed = CMD_ARM_DISARM, np.asarray(st_arm) == ARMING[code]
    elif code in WANT:
        cid, changed = (CMD_NAV_LAND if code == 2 else CMD_SET_NAV_STATE), np.isin(st_nav, WANT[code])
    else:
        return {}
    tc = first_after(cmd_t, t_dec, np.asarray(cmd_id) == cid)
    if tc is None:
        return {}
    out = {"decision_to_command_ms": (tc - t_dec) / 1e3}
    ta = first_after(ack_t, tc, np.asarray(ack_cmd) == cid)
    if ta is not None:
        out["command_to_ack_ms"] = (ta - tc) / 1e3
    tm = first_after(st_t, tc, changed)
    if tm is not None:
        out["command_to_mode_ms"] = (tm - tc) / 1e3
        out["decision_to_mode_ms"] = (tm - t_dec) / 1e3
    return out


def analyse(path):
    from pyulog import ULog
    u = ULog(str(path))
    D = {}
    for d in u.data_list:
        if d.multi_id == 0:
            D[d.name] = d.data
    vc0 = D.get("vehicle_command")
    if "debug_value" not in D and vc0 is not None and (vc0["command"] == CMD_USER_1).any():
        # Jetson → DDS → PX4 실험은 보드 모듈이 없으므로 Jetson 의 px4_mark.py 가 보낸 MAV_CMD_USER_1(param1 = 구간 번호)로 나눈다.
        # 표시 일부가 빠진 로그는 구간이 틀어지므로 jetson_px4_ulog.py(공급기 기록으로 경계 복원)로 분석한다
        k = vc0["command"] == CMD_USER_1
        D["debug_value"] = {"timestamp": vc0["timestamp"][k], "ind": np.round(vc0["param1"][k]).astype(int), "value": np.zeros(int(k.sum()))}
    if "debug_value" not in D:
        raise SystemExit("debug_value 없음: SDLOG_PROFILE 에 디버그 비트(+32)를 더했는지, flight 절차를 돌렸는지 확인")
    dv = D["debug_value"]
    spans = phase_spans(dv["timestamp"], dv["ind"])
    out = {"file": Path(path).name, "phases": [], "events": []}

    for ph, a, b in spans:
        if ph not in (1, 2, 3, 4, 19) and ph < 20:
            continue
        r = {"phase": PHASES[ph], "t_start_s": (a - u.start_timestamp) / 1e6, "duration_s": (b - a) / 1e6}
        for name in TOPICS:
            d = D.get(name)
            if d is None:
                r[name] = None
                continue
            m = window(d["timestamp"], a, b)
            s = interval_stats(d["timestamp"][m])
            if s and "timestamp_sample" in d:
                s.update(latency_stats(d["timestamp"][m], d["timestamp_sample"][m]) or {})
            r[name] = s
        # 각속도 추종: 목표를 측정 시각으로 보간
        if "vehicle_rates_setpoint" in D and "vehicle_angular_velocity" in D:
            sp, av = D["vehicle_rates_setpoint"], D["vehicle_angular_velocity"]
            m = window(av["timestamp"], a, b)
            if m.sum() > 10 and len(sp["timestamp"]) > 2:
                e = []
                for ax, k in zip(("roll", "pitch", "yaw"), ("xyz[0]", "xyz[1]", "xyz[2]")):
                    ref = np.interp(av["timestamp"][m], sp["timestamp"], sp[ax])
                    e.append(np.degrees(ref - av[k][m]))
                r["rate_err_rms_dps"] = {ax: rms(v) for ax, v in zip(("roll", "pitch", "yaw"), e)}
        if "vehicle_local_position_setpoint" in D and "vehicle_local_position" in D:
            sp, lp = D["vehicle_local_position_setpoint"], D["vehicle_local_position"]
            m = window(lp["timestamp"], a, b)
            if m.sum() > 10 and len(sp["timestamp"]) > 2:
                e = {}
                for ax in ("x", "y", "z"):
                    ok = np.isfinite(sp[ax])
                    if ok.sum() > 2:
                        e[ax] = rms(np.interp(lp["timestamp"][m], sp["timestamp"][ok], sp[ax][ok]) - lp[ax][m])
                r["pos_err_rms_m"] = e
        if "cpuload" in D:
            m = window(D["cpuload"]["timestamp"], a, b)
            if m.any():
                r["cpu_load_mean"], r["cpu_load_max"] = float(D["cpuload"]["load"][m].mean()), float(D["cpuload"]["load"][m].max())
                # NuttX RAM 사용률(cpuload.ram_usage, 2 Hz) — 실행 중 RAM(R3)
                if "ram_usage" in D["cpuload"]:
                    r["ram_usage_mean"], r["ram_usage_max"] = float(D["cpuload"]["ram_usage"][m].mean()), float(D["cpuload"]["ram_usage"][m].max())
        if "battery_status" in D:                           # 보드 입력 전력(R6) = 배터리 전압 × 전류(PM02D 디지털 모니터, 5 Hz 기록)
            bs = D["battery_status"]
            m = window(bs["timestamp"], a, b) & (bs["connected"] == 1) & (bs["voltage_v"] > 1.0)
            if m.sum() > 10:
                p = bs["voltage_v"][m] * bs["current_a"][m]
                r["power_w_mean"], r["power_w_sd"], r["power_n"] = float(p.mean()), float(p.std()), int(m.sum())
                r["current_a_mean"], r["voltage_v_mean"] = float(bs["current_a"][m].mean()), float(bs["voltage_v"][m].mean())
        dr = [d for d in u.dropouts if a <= d.timestamp < b]
        r["n_dropouts"], r["dropout_ms"] = len(dr), float(sum(d.duration for d in dr))
        if "debug_vect" in D:
            m = window(D["debug_vect"]["timestamp"], a, b)
            r["ticks"], r["alert_ticks"], r["tcn_ticks"] = int(m.sum()), int((D["debug_vect"]["y"][m] == 2).sum()), int((D["debug_vect"]["z"][m] >= 0).sum())
        if "vehicle_status" in D:
            m = window(D["vehicle_status"]["timestamp"], a, b)
            r["nav_states"] = [NAV.get(int(v), int(v)) for v in dict.fromkeys(D["vehicle_status"]["nav_state"][m].tolist())]
        out["phases"].append(r)

    kv, vc, va, vs = D.get("debug_key_value"), D.get("vehicle_command"), D.get("vehicle_command_ack"), D.get("vehicle_status")
    for i in np.flatnonzero(dv["value"] != 0):
        code, t_mark = int(dv["value"][i]), int(dv["timestamp"][i])
        t_dec = t_mark
        if kv is not None:                                  # 판정 시각 = 표시 바로 앞의 sep_state 메시지
            j = np.flatnonzero(kv["timestamp"] <= t_mark)
            if len(j):
                t_dec = int(kv["timestamp"][j[-1]])
        e = {"t_s": (t_dec - u.start_timestamp) / 1e6, "code": code, "event": EVENTS.get(code, str(code))}
        if vc is not None and va is not None and vs is not None:
            e.update(action_latency(t_dec, code, vc["timestamp"], vc["command"], va["timestamp"], va["command"], vs["timestamp"], vs["nav_state"],
                                    vs["arming_state"] if "arming_state" in vs else None))
        out["events"].append(e)
    return out, D, u


def table(res):
    f = lambda v, fmt="{:.1f}": "–" if v is None else fmt.format(v)
    rows = ["| 단계 | 길이 (s) | 모드 | tick (경보, TCN) | CPU 평균 / 최대 | 각속도 오차 RMS r/p/y (deg/s) | 위치 오차 RMS x/y/z (m) | 로그 손실 (회, ms) |",
            "|---|---|---|---|---|---|---|---|"]
    for r in res["phases"]:
        re_, pe = r.get("rate_err_rms_dps") or {}, r.get("pos_err_rms_m") or {}
        rows.append(f"| {r['phase']} | {r['duration_s']:.1f} | {', '.join(map(str, r.get('nav_states', [])))} | "
                    f"{r.get('ticks', 0)} ({r.get('alert_ticks', 0)}, {r.get('tcn_ticks', 0)}) | "
                    f"{f(r.get('cpu_load_mean'), '{:.3f}')} / {f(r.get('cpu_load_max'), '{:.3f}')} | "
                    f"{f(re_.get('roll'), '{:.2f}')} / {f(re_.get('pitch'), '{:.2f}')} / {f(re_.get('yaw'), '{:.2f}')} | "
                    f"{f(pe.get('x'), '{:.2f}')} / {f(pe.get('y'), '{:.2f}')} / {f(pe.get('z'), '{:.2f}')} | {r['n_dropouts']}, {r['dropout_ms']:.0f} |")
    rows += ["", "| 단계 | 주제 | n | dt 중앙 (us) | dt sd | dt p99 | dt max | 놓친 주기 | 지연 평균 | 지연 p99 | 지연 max |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["phases"]:
        for name in TOPICS:
            s = r.get(name)
            if not s:
                rows.append(f"| {r['phase']} | {name} | – | | | | | | | | |")
                continue
            g = lambda k, fmt="{:.1f}": fmt.format(s[k]) if k in s else "–"
            rows.append(f"| {r['phase']} | {name} | {s['n']} | {g('dt_med_us')} | {g('dt_sd_us', '{:.2f}')} | {g('dt_p99_us')} | {g('dt_max_us')} | "
                        f"{100 * s['missed_frac']:.3f} % | {g('lat_mean_us')} | {g('lat_p99_us')} | {g('lat_max_us')} |")
    rows += ["", "| 시각 (s) | 동작 | 판정 → 명령 (ms) | 명령 → 수락 (ms) | 명령 → 모드·무장 바뀜 (ms) | 판정 → 모드·무장 바뀜 (ms) |", "|---|---|---|---|---|---|"]
    for e in res["events"]:
        g = lambda k: f"{e[k]:.2f}" if k in e else "–"
        rows.append(f"| {e['t_s']:.1f} | {e['event']} | {g('decision_to_command_ms')} | {g('command_to_ack_ms')} | {g('command_to_mode_ms')} | "
                    f"{g('decision_to_mode_ms')} |")
    return "\n".join(rows)


def figure(res, D, u, name):
    """한 비행의 시간축 그림: 재생한 계수율, 판정 상태·TCN 점수, 비행 모드, 고도, 각속도 제어 출력 간격."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = u.start_timestamp
    sec = lambda ts: (np.asarray(ts, dtype=np.int64) - t0) / 1e6
    fig, ax = plt.subplots(5, 1, figsize=(7.2, 8.0), sharex=True, constrained_layout=True)
    v = D.get("debug_vect")
    if v is not None:
        ax[0].semilogy(sec(v["timestamp"]), np.maximum(v["x"], 1e-2), lw=0.8, color="k")
        ax[0].set_ylabel("replayed P6\ncount rate (s$^{-1}$)")
        ax[1].step(sec(v["timestamp"]), v["y"], where="post", lw=1.0, color="C3", label="detector state")
        z = np.where(v["z"] >= 0, v["z"], np.nan)
        ax[1].plot(sec(v["timestamp"]), z * 2, ".", ms=2, color="C0", label="TCN score × 2")
        ax[1].set_yticks([0, 1, 2], ["nominal", "pre-alert", "alert"])
        ax[1].legend(loc="upper left", fontsize=7, frameon=False)
    s = D.get("vehicle_status")
    if s is not None:
        ks = sorted(set(int(k) for k in s["nav_state"]))          # 나온 모드만 같은 간격으로
        rank = {k: i for i, k in enumerate(ks)}
        ax[2].step(sec(s["timestamp"]), [rank[int(k)] for k in s["nav_state"]], where="post", lw=1.0, color="C2")
        ax[2].set_yticks(range(len(ks)), [NAV.get(k, str(k)) for k in ks])
        ax[2].set_ylim(-0.4, len(ks) - 0.6)
        ax[2].set_ylabel("flight mode")
    lp = D.get("vehicle_local_position")
    if lp is not None:
        ax[3].plot(sec(lp["timestamp"]), -lp["z"], lw=0.8, color="k")
        ax[3].set_ylabel("height (m)")
    tq = D.get("vehicle_torque_setpoint")
    if tq is not None:
        ax[4].plot(sec(tq["timestamp"][1:]), np.diff(tq["timestamp"].astype(np.int64)) / 1e3, ",", color="k")
        ax[4].set_ylabel("rate-controller\noutput interval (ms)")
    for r in res["phases"]:
        for a in ax:
            a.axvline(r["t_start_s"], color="0.6", lw=0.5, ls=":")
        ax[0].text(r["t_start_s"], 1.02, r["phase"], transform=ax[0].get_xaxis_transform(), fontsize=7)
    for e in res["events"]:
        for a in ax:
            a.axvline(e["t_s"], color="C3" if e["code"] in (1, 2) else "C2", lw=0.7, ls="--")
    ax[-1].set_xlabel("time since log start (s)")
    fig.savefig(f"{name}.png", dpi=200)
    fig.savefig(f"{name}.pdf")


def selftest():
    t = np.arange(0, 100) * 1_000_000
    ind = np.r_[np.zeros(10), np.ones(30), np.full(40, 2), np.full(20, 4)].astype(int)
    sp = phase_spans(t, ind)
    assert [p for p, _, _ in sp] == [0, 1, 2, 4] and sp[1][1:] == (10_000_000, 40_000_000) and sp[3][2] == 99_000_000, sp
    assert abs(rms([3, 4, np.nan]) - np.sqrt(12.5)) < 1e-12 and rms([]) is None
    assert window([10, 11, 20, 21], 10, 20).tolist() == [False, True, True, False]
    cmd_t, cmd_id = np.array([5_000_000, 50_002_000]), np.array([400, CMD_SET_NAV_STATE])
    ack_t, ack_c = np.array([50_010_000]), np.array([CMD_SET_NAV_STATE])
    st_t, st_nav = np.array([49_000_000, 50_030_000, 51_000_000]), np.array([3, 4, 4])
    lat = action_latency(50_000_000, 1, cmd_t, cmd_id, ack_t, ack_c, st_t, st_nav)
    assert lat == {"decision_to_command_ms": 2.0, "command_to_ack_ms": 8.0, "command_to_mode_ms": 28.0, "decision_to_mode_ms": 30.0}, lat
    assert action_latency(50_000_000, 5, cmd_t, cmd_id, ack_t, ack_c, st_t, st_nav) == {}
    assert action_latency(60_000_000, 3, cmd_t, cmd_id, ack_t, ack_c, st_t, st_nav) == {}
    print("selftest ok")


def main():
    a = sys.argv[1:]
    if a == ["--selftest"]:
        return selftest()
    fig = "--fig" in a
    a = [x for x in a if x != "--fig"]
    name = None
    if "-o" in a:
        i = a.index("-o")
        name = a[i + 1]
        a = a[:i] + a[i + 2:]
    name = name or str(Path(a[0]).with_suffix("")) + "_flight"
    res, D, u = analyse(a[0])
    md = table(res)
    print(md)
    Path(f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    Path(f"{name}.md").write_text(md + "\n", encoding="utf-8")
    if fig:
        figure(res, D, u, name)
    print(f"-> {name}.json, {name}.md" + (f", {name}.png/.pdf" if fig else ""))


if __name__ == "__main__":
    main()
