"""Rerun only the two Rule-gated core runs (gated, gated_nofreeze) with run() of code/7_paper/01_core_runs.py on the final bundle.
01_core_runs.py 의 run() 을 그대로 써서 Rule-gated 두 실행만 배포 묶음(data/bundles/final/gated)으로 다시 돌린다.
출력·매니페스트 위치는 01_core_runs 와 같음(results/core_runs/source_data). Rule·상시 TCN(consecutive 묶음, 원고 그림 맥락용)은 그대로 둠.
Usage (from sem2/): python outputs/paper/manuscript/build/rerun_core_rule_gated.py"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
spec = importlib.util.spec_from_file_location("cr", EW / "sem2/code/7_paper/01_core_runs.py")
CR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CR)
t, x = CR.series()
mf = CR.OUT / "core_runs_manifest.json"
man = json.loads(mf.read_text(encoding="utf-8"))
for tag, fz in (("gated", True), ("gated_nofreeze", False)):
    t0 = time.time()
    d = CR.run("gated", t, x, fz)
    d.to_parquet(CR.OUT / f"core_ticks_{tag}.parquet", index=False)
    starts = int((d.alert & ~d.alert.shift(fill_value=False)).sum())
    man["bundles"][tag] = {"mode": "gated", "freeze": fz, "alerts": starts, "inferred_frac": float(np.isfinite(d.score).mean()),
                           "gate_open_frac": float(d.gate_open.mean()), "seconds": round(time.time() - t0, 1),
                           "bundle": "data/bundles/final", "rerun": "2026-12-08 (common grid with D, highest development F1)",
                           "bundle_manifest_sha256": CR.poes_io.sha256_text(CR.BUNDLES["gated"] / "gated" / "bundle_manifest.json")}
    print(tag, man["bundles"][tag], flush=True)
mf.write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")
