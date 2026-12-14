"""Compute the Jetson per-tick runtime of each operating point from the full-period end-to-end run logs and write results/runtime_<TAG>.json.

Jetson 전체 기간 E2E runtime: results/e2e_<TAG>(창 지속 Rule·TCN, Gated)·e2e_<TAG>_consec(연속형 Rule·TCN), 각 1회, 271,680 tick.
TAG 는 환경 변수 JETSON_TAG(기본 1110, 최종 코어 측정은 1119; _consec 폴더는 있을 때만 읽음).
  runtime/tick = (WP 시간(묶음 시간을 묶음의 tick 수로 나눈 값, code/lib/wp_batch.py) + fsm_eval_ms 의 tick 합 + zbuf_update_ms 합 + ai_log infer_ms 합) / tick 수
  runtime_mean_dup = WP 묶음 시간을 tick 마다 그대로 더한 값(묶음 안 tick 에 중복으로 들어감), 비교용
  bg_update_extra = 배경 갱신 tick 의 wp_eval_ms 중앙값 − 나머지 tick 중앙값
  --check : results/e2e_1022·e2e_ai_1023 실행 폴더가 있을 때 같은 정의로 그 실행의 runtime_mean 을 출력한다.
  --fill <다른 TAG> : 이 TAG 에서 재지 않은 시나리오는 results/runtime_<다른 TAG>.json 의 값을 넣고 from 을 적는다.
Usage (from sem2/): python code/6_hardware/01_jetson_runtime.py [--check] [--fill TAG] → results/runtime_<TAG>.json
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
import os
import statistics as S
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str((_EW / "sem2/outputs/deck")))
from wp_batch import wp_per_tick  # noqa: E402

R = (_EW / "sem2/results")   # 하드웨어 결과 폴더
TAG = os.environ.get("JETSON_TAG", "1110")              # J2(최종 코어) = 1119. 연속형(_consec)은 1119 에 없음


def one(d):
    d = Path(d)
    ap = list(csv.DictReader(open(d / "log_ap.csv", encoding="utf-8")))
    n = len(ap)
    # WP 묶음 시간을 묶음의 tick 수로 나눠 더한다(code/lib/wp_batch.py). 나누지 않고 더한 값(중복 합)은 runtime_mean_dup
    dup = sum(float(r["wp_eval_ms"]) for r in ap)
    tot = sum(wp_per_tick(ap)) + sum(float(r["fsm_eval_ms"]) for r in ap)
    zb = d / "zbuf_log.csv"
    if zb.exists():
        tot += sum(float(r["zbuf_update_ms"]) for r in csv.DictReader(open(zb, encoding="utf-8")))
    ai = d / "ai_log.csv"
    n_inf = 0
    if ai.exists():
        for r in csv.DictReader(open(ai, encoding="utf-8")):
            if r["infer_ms"]:
                tot += float(r["infer_ms"])
                n_inf += r["p"] != ""
    bg = [float(r["wp_eval_ms"]) for r in ap if r["bg_update"] == "True"]
    nb = [float(r["wp_eval_ms"]) for r in ap if r["bg_update"] != "True"]
    cmp_ = json.loads((d / "e2e_compare.json").read_text(encoding="utf-8"))
    # tick 마다의 시간(같은 정의, t_end_ms 로 맞춤) → p99·최대, TCN 1회 중앙값(보드 analysis.json 의 timing 과 같은 통계)
    per = {r["t_end_ms"]: w + float(r["fsm_eval_ms"]) for r, w in zip(ap, wp_per_tick(ap))}
    if zb.exists():
        for r in csv.DictReader(open(zb, encoding="utf-8")):
            per[r["t_end_ms"]] = per.get(r["t_end_ms"], 0.0) + float(r["zbuf_update_ms"])
    inf = []
    if ai.exists():
        for r in csv.DictReader(open(ai, encoding="utf-8")):
            if r["infer_ms"]:
                per[r["t_end_ms"]] = per.get(r["t_end_ms"], 0.0) + float(r["infer_ms"])
                if r["p"] != "":
                    inf.append(float(r["infer_ms"]))
    v = np.array(list(per.values()))
    assert len(per) == n and abs(v.sum() / n - tot / n) < 1e-9, (len(per), n)
    return dict(runtime_mean=tot / n, runtime_mean_dup=(tot - sum(wp_per_tick(ap)) + dup) / n, bg_update_extra=S.median(bg) - S.median(nb), n=n, tcn_calls=n_inf,
                runtime_p99=float(np.percentile(v, 99)), runtime_max=float(v.max()), tcn_infer_median=S.median(inf) if inf else None,
                same_alerts=cmp_["same_alerts"], alerts=cmp_["n_jetson"], run=d.name)


def pick(root, sc):
    g = sorted(glob.glob(str(R / root / f"2026*_e2e_{sc}_full_*")))
    assert len(g) == 1, (root, sc, g)
    return g[0]


def main():
    if "--check" in sys.argv:
        old = {"rule": "e2e_1022/resource_acta/*_e2e_fsm_full_*", "tcn": "e2e_ai_1023/resource_acta/*_e2e_ai_full_*", "gated": "e2e_1022/resource_acta/*_e2e_gated_full_*"}
        for k, p in old.items():
            print("  check", k, f"{one(glob.glob(str(R / p))[0])['runtime_mean']:.3f}")
    # --fill <다른 TAG>: 이 TAG 에서 재지 않은 시나리오(코어 v4 측정은 Rule·Rule-gated 만, 상시 TCN 은 없음)는 runtime_<다른 TAG>.json 의
    # 값을 그대로 넣고 그 항목에 from 을 적는다(원고 표에서는 hw_results.CORE 의 묶음으로 † 표시).
    fill = sys.argv[sys.argv.index("--fill") + 1] if "--fill" in sys.argv else None
    out = {}
    for k, sc in (("rule_w", "fsm"), ("tcn_w", "ai"), ("gated", "gated")):
        if glob.glob(str(R / f"e2e_{TAG}" / f"2026*_e2e_{sc}_full_*")) or not fill:
            out[k] = one(pick(f"e2e_{TAG}", sc))
        else:
            out[k] = {**json.loads((R / f"runtime_{fill}.json").read_text(encoding="utf-8"))[k], "from": f"runtime_{fill}.json"}
    if (R / f"e2e_{TAG}_consec").exists():
        out.update(rule=one(pick(f"e2e_{TAG}_consec", "fsm")), tcn=one(pick(f"e2e_{TAG}_consec", "ai")))
    (R / f"runtime_{TAG}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(f"  {k:6s} {v['runtime_mean']:.3f} ms/tick  bg +{v['bg_update_extra']:.3f}  TCN calls {v['tcn_calls']:,}  alerts {v['alerts']} same {v['same_alerts']}")


if __name__ == "__main__":
    main()
