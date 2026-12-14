"""Compare a retrained TCN folder with the repository checkpoints (file hashes, best epochs, OOF probabilities) and write compare.json.

다시 학습한 TCN 과 저장소 체크포인트를 비교한다(code/00_reproduce_all.sh 의 train 단계).
같은 학습 명령(code/3_tcn/01_train.py, 시드 0·1·2)을 이름만 바꿔 돌린 폴더(<이름>_repro)를 원본과 시드마다 대조:
  - deploy.pt·fold*.pt 의 SHA-256 이 같은가(비트 동일)
  - fold 별 최적 에포크, 배포 에포크
  - OOF 확률 p 의 최대 절대 차, 0.5 기준 판정이 바뀐 창 수
비트가 다르면 원고 숫자는 저장소 체크포인트로 낸 것이므로, 이 비교는 학습 코드가 같은 결과 근처로 다시 학습되는지를 보인다.
Usage (from sem2/): python code/3_tcn/08_compare_retrain.py <원본 폴더> <다시 학습한 폴더>
Output: <다시 학습한 폴더>/compare.json, 표준 출력 요약
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(a, b):
    a, b = Path(a), Path(b)
    out = {}
    for s in (0, 1, 2):
        A, B = a / f"seed{s}", b / f"seed{s}"
        r = {"pt_identical": {f: sha(A / f) == sha(B / f) for f in ["deploy.pt"] + [f"fold{k}.pt" for k in range(5)]}}
        ma, mb = (json.loads((x / "manifest.json").read_text(encoding="utf-8")) for x in (A, B))
        r["best_epochs"] = {"repo": [f["best_epoch"] for f in ma["folds"]], "retrain": [f["best_epoch"] for f in mb["folds"]]}
        r["deploy_epochs"] = {"repo": ma.get("deploy_epochs"), "retrain": mb.get("deploy_epochs")}
        oa, ob = pd.read_parquet(A / "oof.parquet"), pd.read_parquet(B / "oof.parquet")
        key = [c for c in ("sat", "t_end_ms") if c in oa.columns]
        m = oa.merge(ob, on=key, suffixes=("_a", "_b"), how="outer", indicator=True)
        both = m[m["_merge"] == "both"]
        r["oof_rows"] = {"repo": len(oa), "retrain": len(ob), "matched": len(both)}
        d = np.abs(both.p_a.to_numpy() - both.p_b.to_numpy())
        r["oof_p_max_abs_diff"] = float(np.nanmax(d)) if len(d) else None
        r["oof_flips_at_0.5"] = int(((both.p_a >= 0.5) != (both.p_b >= 0.5)).sum())
        out[f"seed{s}"] = r
        print(f"seed{s}: pt identical {sum(r['pt_identical'].values())}/6, best epochs {r['best_epochs']}, "
              f"OOF max |dp| {r['oof_p_max_abs_diff']:.3g}, flips {r['oof_flips_at_0.5']}", flush=True)
    (b / "compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
