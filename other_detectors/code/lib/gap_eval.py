"""Run the final operating points on the masked Metop-C tick files while varying only the gap-handling rules, scored against the hand labels.
결측 처리 시험 2단계: code/0_data/15_gap_build.py 가 만든 '가린' Metop-C tick 에 결측 규칙을 바꿔 가며 최종 운용점(Jetson 묶음)을 돌리고
손라벨로 채점한다. 운용점(k, N, τ 등)은 바꾸지 않는다. 바꾸는 것은 결측 규칙뿐이다.

결측 규칙(코어 파일은 그대로, 이 프로세스 안에서만 바꿈):
  bin   bin 유효 비율(집계 단계, 15_gap_build.py: 3/4 설계 · 1/8)
  reset 결측 tick 이 이만큼 이어지면 카운터 초기화(gap.RESET_AFTER_TICKS: 3 설계 · 12(3 h) · 없음)
  bg    하루 배경 유효 bin 비율(background.MIN_VALID_FRACTION: 3/4 설계 · 1/4 · 1/8)
  carry 그날 배경을 못 세우면 마지막으로 세운 배경을 며칠까지 이어 쓸지(0 설계 · 3일)
1단계(rule): 마스크 × bin × reset × bg × carry 전부를 Rule 로. 2단계(tcn): 마스크 × bin 마다 설계 규칙과 Rule F1 최고 규칙에서
  상시 TCN·Gated(TCN 은 40 tick 창이 모두 유효해야 추론하므로 가린 자료에서는 거의 못 할 수 있음, 그대로 기록).
채점: 논문 시험 채점과 같은 손라벨(주 구간, 경계 사건 제외), ±24 h 일대일(sweep_full.test_raw, operating.pool).
  기준(none, 설계 규칙)이 원래 집계 캐시 실행과 같은지 먼저 확인한다(입력 tick 이 같아야 함).
Usage (from other_detectors/):
       python code/lib/gap_eval.py rule [--workers 8]   → code/lib/results_rule_1023.csv
       python code/lib/gap_eval.py tcn  [--workers 4]   → code/lib/results_tcn_1023.csv (rule 결과를 읽으므로 rule 을 먼저)
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MULTI = (_EW / "other_detectors")
ACTA = MULTI.parent / "sem2"
for _p in (str((_EW / "other_detectors/code/lib")), str(ACTA)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import apply_tune as AT  # noqa: E402  (tables, run: Jetson 묶음 운용점 그대로)
import sweep_full as S  # noqa: E402
from operating import Replay, score_arrays, pool  # noqa: E402
from onboard_detector import background as bgm, gap as gapm  # noqa: E402

AGG = MULTI / "data" / "gap" / "agg"
MASKS = ["none", "saa", "lat30", "lat45", "lat60", "duty20"]
BINS = ["3-4", "1-8"]
RESETS = [3, 12, None]
BGS = [(3, 4), (1, 4), (1, 8)]
CARRIES = [0, 3]
DESIGN = (3, (3, 4), 0)
DAY = 86_400_000
_ORIG_UPDATE = bgm.Background.update_if_due
_CARRY = {"days": 0}


def _update(self, t_end_ms):
    """carry: 그날 배경이 없으면(유효 bin 부족) 마지막으로 세운 배경을 _CARRY 일까지 이어 쓴다."""
    pm, ps = self.m, self.s
    r = _ORIG_UPDATE(self, t_end_ms)
    if r:
        if np.isfinite(self.m):
            self._ok_at = self.updated_at_ms
        elif _CARRY["days"] and getattr(self, "_ok_at", None) is not None and np.isfinite(pm) \
                and self.updated_at_ms - self._ok_at <= _CARRY["days"] * DAY:
            self.m, self.s = pm, ps
    return r


bgm.Background.update_if_due = _update
_G = {}


def _init():
    import torch
    torch.set_num_threads(1)
    t, x0, hand, exh, cat, exc, period = S.test_raw()
    _G.update(t=t, x0=x0, hand=hand, exh=exh, period=period, x={})


def _x(mask, b):
    k = (mask, b)
    if k not in _G["x"]:
        d = pd.read_parquet(AGG / f"metop03_omni_p6_{mask}_bf{b}.parquet").set_index("t_end_ms")
        _G["x"][k] = d["omni_p6"].reindex(_G["t"]).to_numpy(np.float64)
    return _G["x"][k]


def task(arg):
    mask, b, mode, reset, bg, carry = arg
    t0 = time.time()
    gapm.RESET_AFTER_TICKS = reset if reset is not None else 10**12
    bgm.MIN_VALID_FRACTION = bg
    _CARRY["days"] = carry
    x, t = _x(mask, b), _G["t"]
    r = AT.run(AT.tables(mode), mode, t, x)
    rep = Replay(t, x, r["thr"], r["p"])
    P = pool([score_arrays(rep, r["starts"], r["ends"], [], _G["hand"], _G["exh"], _G["period"])],
             "ai" if mode == "always_on_classifier" else "fsm")
    per = (t > _G["period"][0]) & (t <= _G["period"][1])
    return {"mask": mask, "bin_frac": b.replace("-", "/"), "mode": mode, "reset": "none" if reset is None else reset,
            "bg_frac": f"{bg[0]}/{bg[1]}", "carry_days": carry,
            "design": (reset, bg, carry) == DESIGN and b == "3-4",
            "valid_tick_frac": float(np.isfinite(x[per]).mean()), "bg_valid_frac": float(np.isfinite(r["thr"][per]).mean()),
            "n_alerts": int(len(r["starts"])), "tp": P["tp"], "fp": P["fp"], "fn": P["fn"], "f1": P["strict_f1"],
            "pod": P["strict_pod"], "far": P["strict_far"], "delay_med_h": P["delays_median_h"],
            "infer_frac": r["n_infer"] / len(t), "seconds": round(time.time() - t0, 1)}


def check_baseline():
    """none·bin 3/4 집계가 논문 실행 입력(집계 캐시)과 같은지."""
    _init()
    x = _x("none", "3-4")
    same = np.array_equal(np.isnan(x), np.isnan(_G["x0"])) and np.allclose(x[np.isfinite(x)], _G["x0"][np.isfinite(_G["x0"])], rtol=0, atol=1e-9)
    print("baseline input identical:", same, flush=True)
    assert same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rule", "tcn"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    check_baseline()
    if a.stage == "rule":
        args = [(m, b, "always_on_rule", r, g, c) for m, b, r, g, c in itertools.product(MASKS, BINS, RESETS, BGS, CARRIES)]
        out = HERE / "results_rule_1023.csv"
    else:
        rule = pd.read_csv(HERE / "results_rule_1023.csv")
        args = []
        for (m, b), g in rule.groupby(["mask", "bin_frac"]):
            best = g.sort_values(["f1", "pod"], ascending=False).iloc[0]
            hs = {DESIGN, (None if best.reset == "none" else int(best.reset), tuple(int(v) for v in best.bg_frac.split("/")), int(best.carry_days))}
            for mode in ("gated", "always_on_classifier"):
                for h in hs:
                    args.append((m, b.replace("/", "-"), mode, *h))
        out = HERE / "results_tcn_1023.csv"
    rows = []
    with Pool(a.workers, initializer=_init) as p:
        for row in p.imap_unordered(task, args):
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False), flush=True)
            pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
