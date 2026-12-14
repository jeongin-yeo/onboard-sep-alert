"""Compute the added CPU load and input power of each operating point on the Pixhawk board from the resource step ('c') ulog (-> c_resources.json).

c 단계(9 사례 × 3 × 운용점 3, 배속 9000, 운용점 앞뒤 대기 10분)의 Pixhawk 보드 CPU·전력 증가분.
입력: flight_ulog.py 결과 json(단계 = debug_value 표시: idle 19, svc-file-m3/m4/m2)과 같은 ulog(battery_status).
  CPU   cpuload.load 단계 평균 − 앞뒤 대기 평균의 평균 [%p, 코어 하나(Cortex-M7) 기준]
  전력  battery_status 전압 × 전류(PM02D, 5 Hz)의 단계 중앙값 − 앞뒤 대기 중앙값의 평균 [W].
        평균이 아니라 중앙값인 까닭: 측정 로그에서 c 시작 약 10분 뒤부터 대기·재생과 상관없이 표본의 약 20 % 가 5 W 를 넘는 짧은 펄스
        (ESC 비콘 삑 소리로 보임, 마지막 시동 해제의 약 10분 뒤)라 평균이 0.27 W 뛰었다. 펄스 비율은 단계마다 같다(19–21 %).
  분해능  대기·재생과 무관한 기준선 흔들림 = 안정 구간(시작 35분 뒤부터) 10분 중앙값들의 표준편차·범위.
Usage (from sem2/): python code/mcu/px4_sep_core_bench/c_resources.py <flight_ulog json> <ulog> [-o 출력 json]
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
from pyulog import ULog

MODE = {"svc-file-m3": "rule", "svc-file-m4": "tcn", "svc-file-m2": "gated"}


def main():
    a = sys.argv[1:]
    out = Path(a[a.index("-o") + 1]) if "-o" in a else Path(a[0]).with_name("c_resources.json")
    res = json.loads(Path(a[0]).read_text(encoding="utf-8"))
    u = ULog(a[1], message_name_filter_list=["battery_status"])
    bs = [d for d in u.data_list if d.name == "battery_status" and d.multi_id == 0][0].data
    t = (bs["timestamp"] - u.start_timestamp) / 1e6
    ok = (bs["connected"] == 1) & (bs["voltage_v"] > 1.0)
    p = bs["voltage_v"] * bs["current_a"]
    ph = res["phases"]
    span = lambda x: (x["t_start_s"], x["t_start_s"] + x["duration_s"])
    med = lambda lo, hi: float(np.median(p[ok & (t >= lo) & (t < hi)]))
    rows = {}
    for i, x in enumerate(ph):
        if x["phase"] not in MODE:
            continue
        b, f = ph[i - 1], ph[i + 1]
        assert b["phase"] == "idle" and f["phase"] == "idle", (b["phase"], f["phase"])
        idle_cpu = (b["cpu_load_mean"] + f["cpu_load_mean"]) / 2
        idle_p = (med(*span(b)) + med(*span(f))) / 2
        rows[MODE[x["phase"]]] = {
            "cpu_load_mode": x["cpu_load_mean"], "cpu_load_idle": idle_cpu, "cpu_added_pp": 100 * (x["cpu_load_mean"] - idle_cpu),
            "power_median_mode_w": med(*span(x)), "power_median_idle_w": idle_p, "power_added_w": med(*span(x)) - idle_p,
            "power_mean_mode_w": x.get("power_w_mean"), "duration_s": x["duration_s"]}
    t_end = t[ok][-1]
    blk = [med(s, s + 600) for s in np.arange(2100.0, t_end - 600, 600.0)]
    frac5 = {x["phase"] + f"#{i}": float(np.mean(p[ok & (t >= span(x)[0]) & (t < span(x)[1])] > 5.0)) for i, x in enumerate(ph)}
    doc = {"ulog": Path(a[1]).name, "modes": rows,
           "baseline_10min_median_sd_w": float(np.std(blk)), "baseline_10min_median_range_w": float(max(blk) - min(blk)), "baseline_blocks": len(blk),
           "fraction_samples_above_5w": frac5,
           "power_resolved": bool(max(abs(r["power_added_w"]) for r in rows.values()) > 3 * float(np.std(blk)))}
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, r in rows.items():
        print(f"{k:6s} CPU +{r['cpu_added_pp']:.2f} %p   power {r['power_added_w']:+.3f} W (median)")
    print(f"baseline 10-min median sd {doc['baseline_10min_median_sd_w']:.3f} W, range {doc['baseline_10min_median_range_w']:.3f} W, "
          f"power resolved: {doc['power_resolved']} -> {out}")


if __name__ == "__main__":
    main()
