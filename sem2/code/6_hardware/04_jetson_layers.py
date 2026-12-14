"""Aggregate the layer-by-layer Jetson measurements (ROS 2 nodes, Python core without ROS 2, C core) into results/layers_<TAG>.json.

층별 측정 집계(Jetson Orin Nano). 같은 묶음으로 한 층씩 벗김.
  L2  ROS 2 노드 + 자료      results/resource_acta_<TAG>/{fsm,ai,gated}_<case>_x9000_rep*      (9 사례 × 3 회)
  L3  같은 Python 코어, ROS 2 없이 한 프로세스, 같은 공급 시각   results/resource_acta_<TAG>_noros/noros_*   (9 사례 × 3 회)
  L3' 같은 코어, 기다림 없이, 2024-05-01~08-01(8,832 tick)       results/layers_<TAG>/core_unpaced_<mode>
  L4  C99 코어(Jetson gcc 11.4 -O2), 같은 구간, 2-s 표본 입력    results/layers_<TAG>/c_bench.jsonl (모드 3 rule 창, 4 TCN 창, 2 gated, 각 3 회)
처리 시간/tick:
  L2  = (wp_eval_ms + fsm_eval_ms 합 + zbuf_update_ms 합 + ai_log infer_ms 합) / tick   (01_jetson_runtime.py 와 같은 정의)
  L3, L3' = core_log compute_ms 합 / tick 합(배치 하나 = 450 표본 처리 + 생긴 tick 판정)
  L4  = us_per_tick_incl_samples(표본 묶기 포함) 3 회 중앙값
보드 전력: 실행 평균 − 같은 측정 묶음의 idle(노드 없음) 평균. L2 의 공급기는 별도 프로세스로 ROS 2 발행, L3 은 공급기 안에서 코어를 부름.
결과 폴더(R)와 wp_per_tick 은 01_jetson_runtime.py 와 같은 것을 쓴다.
Usage (from sem2/): JETSON_TAG=1119 python code/6_hardware/04_jetson_layers.py → results/layers_1119.json, 표 출력
       코어 v4: JETSON_TAG=core4 (resource_acta_core4 · resource_acta_core4_noros · layers_core4) → results/layers_core4.json
       --out <경로> 로 다른 곳에 쓰면 기존 json 과 대조할 수 있음
"""
import sys as _sys
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import csv
import glob
import json
import os
import statistics as S
from pathlib import Path

from wp_batch import wp_per_tick  # noqa: E402

R = (_EW / "sem2/results")   # 하드웨어 결과는 sem2/results(01_jetson_runtime.py 와 같음)
TAG = os.environ.get("JETSON_TAG", "1110")              # J2(최종 코어) = 1119, 코어 v4 = core4
MODES = [("rule_w", "fsm", "always_on_rule", 3), ("tcn_w", "ai", "always_on_classifier", 4), ("gated", "gated", "gated", 2)]


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def l2_tick(d):
    d = Path(d)
    ap = rd(d / "log_ap.csv")
    tot = sum(wp_per_tick(ap)) + sum(float(r["fsm_eval_ms"]) for r in ap)      # WP 묶음 시간은 묶음의 tick 수로 나눠 더한다(wp_batch.py)
    if (d / "zbuf_log.csv").exists():
        tot += sum(float(r["zbuf_update_ms"]) for r in rd(d / "zbuf_log.csv"))
    if (d / "ai_log.csv").exists():
        tot += sum(float(r["infer_ms"]) for r in rd(d / "ai_log.csv") if r["infer_ms"])
    return tot, len(ap)


def core_tick(d):
    rows = rd(Path(d) / "core_log.csv")
    return sum(float(r["compute_ms"]) for r in rows), sum(int(r["n_ticks"]) for r in rows), sum(int(r["tcn_ran"]) for r in rows)


def session_power(root, prefix):
    rr = rd(R / root / "resource_runs.csv")
    idle = S.mean(float(r["board_power_mW_mean"]) for r in rr if r["scenario"] == "idle")
    run = [float(r["board_power_mW_mean"]) for r in rr if r["scenario"] == prefix]
    return dict(idle_W=idle / 1000, board_W=S.mean(run) / 1000, above_idle_W=(S.mean(run) - idle) / 1000, n=len(run))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help=f"출력 json(기본 results/layers_{TAG}.json)")
    a = ap.parse_args()
    cb = [json.loads(l) for l in open(R / f"layers_{TAG}" / "c_bench.jsonl", encoding="utf-8") if l.strip()]
    out = {}
    for k, sc, bundle_mode, cmode in MODES:
        t2 = [l2_tick(d) for d in sorted(glob.glob(str(R / f"resource_acta_{TAG}" / f"2026*_{sc}_*_x9000_rep*"))) if "idle" not in d]
        t3 = [core_tick(d) for d in sorted(glob.glob(str(R / f"resource_acta_{TAG}_noros" / f"2026*_noros_{sc}_*_x9000_rep*")))]
        cu, nu, tu = core_tick(R / f"layers_{TAG}" / f"core_unpaced_{bundle_mode}")
        c = [r for r in cb if r["mode"] == cmode]
        o = dict(
            L2_ms_per_tick=sum(a for a, _ in t2) / sum(b for _, b in t2), L2_runs=len(t2), L2_ticks=sum(b for _, b in t2),
            L3_ms_per_tick=sum(a for a, _, _ in t3) / sum(b for _, b, _ in t3), L3_runs=len(t3), L3_ticks=sum(b for _, b, _ in t3),
            L3u_ms_per_tick=cu / nu, L3u_ticks=nu, L3u_tcn_calls=tu,
            L4_us_per_tick=S.median(r["us_per_tick_incl_samples"] for r in c), L4_runs=len(c), L4_ticks=c[0]["ticks"], L4_tcn_calls=c[0]["infer"],
            L2_power=session_power(f"resource_acta_{TAG}", sc), L3_power=session_power(f"resource_acta_{TAG}_noros", f"noros_{sc}"))
        o["ros2_ms_per_tick"] = o["L2_ms_per_tick"] - o["L3_ms_per_tick"]
        o["ros2_power_W"] = o["L2_power"]["above_idle_W"] - o["L3_power"]["above_idle_W"]
        o["python_over_c"] = o["L3u_ms_per_tick"] * 1000 / o["L4_us_per_tick"]
        out[k] = o
    # TCN 호출 하나의 값(같은 구간): TCN 창 − Rule 창 을 호출 수로 나눔
    a_, b_ = out["tcn_w"], out["rule_w"]
    out["_per_tcn_call"] = dict(L3u_ms=(a_["L3u_ms_per_tick"] - b_["L3u_ms_per_tick"]) * a_["L3u_ticks"] / a_["L3u_tcn_calls"],
                                L4_us=(a_["L4_us_per_tick"] - b_["L4_us_per_tick"]) * a_["L4_ticks"] / a_["L4_tcn_calls"])
    dst = Path(a.out) if a.out else R / f"layers_{TAG}.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"→ {dst}")
    print(f"{'mode':7s} {'L2 ROS2':>9s} {'L3 noROS':>9s} {'ROS2 cost':>9s} {'L3u':>8s} {'L4 C':>9s} {'Py/C':>6s} | {'P L2':>6s} {'P L3':>6s} {'P ROS2':>6s}")
    for k, o in out.items():
        if k.startswith("_"):
            continue
        print(f"{k:7s} {o['L2_ms_per_tick']:8.2f}ms {o['L3_ms_per_tick']:8.2f}ms {o['ros2_ms_per_tick']:8.2f}ms {o['L3u_ms_per_tick']:7.2f}ms {o['L4_us_per_tick']:8.1f}us {o['python_over_c']:6.0f} | "
              f"{o['L2_power']['above_idle_W']:+.3f} {o['L3_power']['above_idle_W']:+.3f} {o['ros2_power_W']:+.3f}   "
              f"(runs {o['L2_runs']}/{o['L3_runs']}, ticks {o['L2_ticks']}/{o['L3_ticks']}, L3u calls {o['L3u_tcn_calls']}, L4 calls {o['L4_tcn_calls']})")
    print("  per TCN call:", {k: round(v, 3) for k, v in out["_per_tcn_call"].items()})
    print("  idle W: L2 session", round(out["rule_w"]["L2_power"]["idle_W"], 3), " L3 session", round(out["rule_w"]["L3_power"]["idle_W"], 3))


if __name__ == "__main__":
    main()
