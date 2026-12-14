"""Fine-tune the source-trained TCN on Metop-C (metop03) 2019-2021 data and train from-scratch controls on the same data.

code/lib/finetune.py -- TCN 2차 시나리오: metop03 파인튜닝과 사전학습 없는 대조군. 1차(바로 추론) 결과 뒤에 실행한다.

조건: 파인튜닝 구간 = metop03 2019, 2020, 2021, 2019–2021. 시험은 모두 2022-01-01 ~ 시험 종료일(채점은 match.score_period).
파인튜닝: 소스 배포 모델(checkpoints/<소스>/<조합>/seed<k>/deploy.pt)에서 시작, 전 층, lr 1e-4, batch·class weight 는 학습과 같음,
  epoch = 그 배포 모델의 epoch, 조기종료 없음(tcn.finetune). τ·M·gate_n 은 소스 OOF 선택값 그대로(train_cv.py 의 selection.csv).
대조군: 같은 구간을 무작위 초기화·lr 1e-3·같은 epoch(tcn.train_epochs). τ·M·gate_n 같음.
손라벨상 양성 window 가 없는 구간은 학습하지 않고 "파인튜닝 불가(1차 모델 그대로)"로 기록한다(대조군도 학습하지 않음).
입력 z: 소스 표(params/<소스>/)의 W 로 metop03 을 2019-01-01 부터 끊지 않고 코어로 돌린다(dataset.sat_tick_z). 결측 window 는 쓰지 않는다.
시험 실행에서는 2022-01-01 에 AI 모델만 바꾸고 검출기 상태는 이어진다(training.SwitchClassifierWrapper).

--tag: train_cv.py --tag 와 같은 폴더(<조합>_<tag>)의 배포 모델·선택과 표(train_cv.table_path)를 쓴다.

출력: checkpoints/<소스>/<조합>[_<tag>]/seed<k>/finetune_<조건>.pt, scratch_<조건>.pt (+ .json 메타),
      results/training/<소스>/<조합>[_<tag>]/seed<k>/finetune_manifest.json
사용법(sem2/ 에서): python code/lib/finetune.py --source metop01 --combo C1 --seed 0 --label-commit <라벨 커밋> --threads 24
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import dataset as dsm
import poes_io
import tcn
from onboard_detector import classifier as clm

sel = importlib.import_module("rule_select")
fin = importlib.import_module("rule_finish")
tr7 = importlib.import_module("train_cv")
TEST_SAT = "metop03"
START = "2019-01-01"
CONDITIONS = {"2019": ("2019-01-01", "2020-01-01"), "2020": ("2020-01-01", "2021-01-01"),
              "2021": ("2021-01-01", "2022-01-01"), "2019-2021": ("2019-01-01", "2022-01-01")}   # 파인튜닝 구간 [시작, 끝)


def ms(s) -> int:
    return pd.Timestamp(s, tz="UTC").value // 10**6


def condition_windows(df: pd.DataFrame, channels, a_ms: int, b_ms: int, window_len: int = clm.WINDOW_LEN):
    """tick 표에서 window 마지막 tick 이 (a, b] 안인 결측 없는 window 와 표적."""
    z = dsm.z_matrix(df, channels)
    ends = dsm.window_ends(z, window_len)
    t = df["t_end_ms"].to_numpy()[ends]
    keep = ends[(t > a_ms) & (t <= b_ms)]
    return dsm.windows(z, keep, window_len), df["y"].to_numpy()[keep]


def run_condition(deploy, epochs: int, X, y, seed: int):
    """(파인튜닝 모델, 대조군 모델, 상태). 양성이 없으면 (None, None, '파인튜닝 불가(1차 모델 그대로)')."""
    if not np.asarray(y).any():
        return None, None, "파인튜닝 불가(1차 모델 그대로)"
    return tcn.finetune(deploy, X, y, epochs, seed), tcn.train_epochs(X, y, epochs, seed), "학습함"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=list(sel.TRAIN_SOURCES))
    ap.add_argument("--combo", required=True, choices=list(fin.COMBOS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--label-commit", default=dsm.LABEL_COMMIT, help="손라벨을 읽을 git 커밋(기본 HEAD)")
    ap.add_argument("--watchpoint-table", default=None)
    ap.add_argument("--tag", default="", help="code/lib/train_cv.py 의 --tag 와 같은 값")
    ap.add_argument("--threads", type=int, default=0, help="torch 스레드 수(0 = torch 기본). manifest 에 남긴다")
    args = ap.parse_args()
    t0 = time.time()
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    channels = fin.COMBOS[args.combo]
    wpt = Path(args.watchpoint_table) if args.watchpoint_table else tr7.table_path(args.source, args.tag)
    tables = poes_io.load_tables(watchpoint_path=wpt)
    bin_ms, _ = poes_io.aggregation_params(tables)
    lab = dsm.load_hand_labels(TEST_SAT, commit=args.label_commit)
    if lab is None:
        sys.exit(f"[finetune] {TEST_SAT} 손라벨 없음(임시 라벨은 쓰지 않는다)")
    cdir = tr7.ckpt_dir(args.source, args.combo, args.tag) / f"seed{args.seed}"
    deploy, meta = tcn.load(cdir / "deploy.pt")
    epochs = int(meta["epochs"])
    params = dsm.channel_params(tables["watchpoint"], channels, bin_ms)
    df = dsm.sat_tick_z(TEST_SAT, params, ms(START) - bin_ms, ms(CONDITIONS["2019-2021"][1]), tables)
    df["y"] = dsm.nowcast_target(df["t_end_ms"].to_numpy(), dsm.event_refs(lab, bin_ms))
    sel_csv = tr7.run_dir(args.source, args.combo, args.tag) / f"seed{args.seed}" / "selection.csv"
    runs = {}
    for c in args.conditions.split(","):
        a, b = CONDITIONS[c]
        X, y = condition_windows(df, channels, ms(a), ms(b))
        ft, sc, status = run_condition(deploy, epochs, X, y, args.seed)
        base = {"source": args.source, "combo": args.combo, "channels": channels, "input_size": len(channels),
                "window_len": clm.WINDOW_LEN, "seed": args.seed, "condition": c, "period": [a, b], "epochs": epochs,
                "git": poes_io.git_info()}
        if ft is not None:
            tcn.save(ft, cdir / f"finetune_{c}.pt", {**base, "init": "deploy.pt", "lr": tcn.FINETUNE_LR})
            tcn.save(sc, cdir / f"scratch_{c}.pt", {**base, "init": "random", "lr": tcn.LR})
        runs[c] = {"status": status, "n_windows": int(len(X)), "n_positive": int(np.asarray(y).sum())}
        print(f"[finetune] {args.source} {args.combo} seed{args.seed} {c}: {status} (window {len(X)}, 양성 {int(np.asarray(y).sum())})",
              flush=True)
    out = tr7.run_dir(args.source, args.combo, args.tag) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "finetune_manifest.json").write_text(json.dumps({
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(),
        "core_sha256": poes_io.core_sha256(), "deploy_checkpoint": str((cdir / "deploy.pt").relative_to(poes_io.HERE)),
        "deploy_epochs": epochs, "finetune": {"layers": "전 층", "lr": tcn.FINETUNE_LR, "batch": tcn.BATCH,
                                              "class_weight": "balanced", "early_stopping": None},
        "scratch_control": {"init": "random", "lr": tcn.LR, "epochs": epochs},
        "operating_point": "소스 OOF 선택값 그대로(" + str(sel_csv.relative_to(poes_io.HERE)) + ")",
        "labels": dsm.label_record([TEST_SAT], args.label_commit),
        "test_period": ["2022-01-01", poes_io.METOP03_TEST_END], "model_switch_at": "2022-01-01",
        "tag": args.tag, "watchpoint_table": {"file": str(wpt), "sha256": poes_io.sha256_text(wpt)}, "threads": args.threads,
        "runs": runs, "runtime_s": round(time.time() - t0, 1)}, indent=1, ensure_ascii=False, default=str),
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
