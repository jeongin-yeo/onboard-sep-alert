"""Compare PX4 control-loop timing jitter (message intervals and sample-to-publication latency) between ulogs recorded under different conditions.

PX4 비행 제어 지터: 섀도 모드 조건별 ulog 비교.
조건마다 ulog 하나(같은 보드·같은 펌웨어·같은 로그 설정 SDLOG_PROFILE 고속 비트). 주제마다:
  간격 dt = 연속한 timestamp 차 [us]: 중앙값(공칭 주기), 표준편차, p99, 최대, 공칭의 1.5 배를 넘은 비율(놓친 주기)
  지연   = timestamp − timestamp_sample [us](센서 표본 → 그 주제 발행): 평균, p99, 최대
  주제: vehicle_angular_velocity(자이로 처리), vehicle_torque_setpoint(각속도 제어 출력), actuator_motors(제어 할당 출력)
로그 기록 손실(dropout)도 같이 적는다(손실 구간은 dt 가 커 보이므로 조건끼리 같은지 확인).
섀도 작업이 돈 것은 debug_key_value(key sep_state) 개수로 확인(로그에 있을 때).
Usage (from sem2/): python code/mcu/px4_sep_core_bench/jitter_ulog.py 기준선=a.ulg 섀도1s=b.ulg 부하=c.ulg [-o 결과이름]   (pip install pyulog)
                    python code/mcu/px4_sep_core_bench/jitter_ulog.py --selftest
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

TOPICS = ("vehicle_angular_velocity", "vehicle_torque_setpoint", "actuator_motors")


def interval_stats(ts):
    ts = np.asarray(ts, dtype=np.int64)
    dt = np.diff(ts).astype(float)
    if len(dt) < 10:
        return None
    nom = float(np.median(dt))
    return dict(n=int(len(ts)), dt_med_us=nom, dt_sd_us=float(np.std(dt)), dt_p99_us=float(np.percentile(dt, 99)),
                dt_max_us=float(dt.max()), missed_frac=float(np.mean(dt > 1.5 * nom)))


def latency_stats(ts, ts_sample):
    lat = (np.asarray(ts, dtype=np.int64) - np.asarray(ts_sample, dtype=np.int64)).astype(float)
    lat = lat[(lat >= 0) & (lat < 1e6)]
    if len(lat) < 10:
        return None
    return dict(lat_mean_us=float(lat.mean()), lat_p99_us=float(np.percentile(lat, 99)), lat_max_us=float(lat.max()))


def one(path):
    from pyulog import ULog
    u = ULog(str(path), message_name_filter_list=list(TOPICS) + ["debug_key_value"])
    out = {"file": Path(path).name, "dropout_ms": float(sum(d.duration for d in u.dropouts)), "n_dropouts": len(u.dropouts)}
    for name in TOPICS:
        ds = [d for d in u.data_list if d.name == name and d.multi_id == 0]
        if not ds:
            out[name] = None
            continue
        d = ds[0].data
        s = interval_stats(d["timestamp"])
        if s and "timestamp_sample" in d:
            s.update(latency_stats(d["timestamp"], d["timestamp_sample"]) or {})
        out[name] = s
    kv = [d for d in u.data_list if d.name == "debug_key_value"]
    n_sep = 0
    for d in kv:
        keys = [k for k in d.data if k.startswith("key[")]
        if keys:
            chars = np.stack([d.data[k] for k in sorted(keys, key=lambda k: int(k[4:-1]))], axis=1).astype(np.uint8)
            n_sep += int(sum(bytes(r).split(b"\0")[0] == b"sep_state" for r in chars))
    out["sep_state_msgs"] = n_sep
    return out


def table(res):
    rows = ["| 조건 | 주제 | n | dt 중앙 (us) | dt sd | dt p99 | dt max | 놓친 주기 | 지연 평균 | 지연 p99 | 지연 max |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond, r in res.items():
        for name in TOPICS:
            s = r.get(name)
            if not s:
                rows.append(f"| {cond} | {name} | – | | | | | | | | |")
                continue
            g = lambda k, f="{:.1f}": f.format(s[k]) if k in s else "–"
            rows.append(f"| {cond} | {name} | {s['n']} | {g('dt_med_us')} | {g('dt_sd_us', '{:.2f}')} | {g('dt_p99_us')} | {g('dt_max_us')} | "
                        f"{100 * s['missed_frac']:.3f} % | {g('lat_mean_us')} | {g('lat_p99_us')} | {g('lat_max_us')} |")
    rows.append("")
    rows.append("| 조건 | 로그 손실 (회, ms) | sep_state 메시지 |")
    rows.append("|---|---|---|")
    for cond, r in res.items():
        rows.append(f"| {cond} | {r['n_dropouts']}, {r['dropout_ms']:.0f} | {r['sep_state_msgs']} |")
    return "\n".join(rows)


def selftest():
    rng = np.random.default_rng(0)
    ts = np.cumsum(np.full(10000, 1250) + rng.integers(-5, 6, 10000))      # 800 Hz, ±5 us
    ts[5000:] += 1250                                                        # 한 주기 놓침
    s = interval_stats(ts)
    assert abs(s["dt_med_us"] - 1250) <= 1 and s["dt_max_us"] >= 2490 and 0 < s["missed_frac"] < 2e-4, s
    lt = latency_stats(ts, ts - 300)
    assert abs(lt["lat_mean_us"] - 300) < 1e-9, lt
    print("selftest ok", {k: round(v, 3) for k, v in s.items()})


def main():
    a = sys.argv[1:]
    if a == ["--selftest"]:
        return selftest()
    name = "jitter"
    if "-o" in a:
        i = a.index("-o")
        name = a[i + 1]
        a = a[:i] + a[i + 2:]
    res = {}
    for arg in a:
        cond, path = arg.split("=", 1)
        res[cond] = one(path)
    md = table(res)
    print(md)
    Path(f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    Path(f"{name}.md").write_text(md + "\n", encoding="utf-8")
    print(f"-> {name}.json, {name}.md")


if __name__ == "__main__":
    main()
