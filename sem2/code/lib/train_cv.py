"""Baseline TCN training within the source satellites: windows, calendar blocks and folds, fold training (OOF probabilities) and the deploy model.
code/lib/train_cv.py -- TCN 1차 시나리오의 소스 안 학습: 자료 생성, 달력 block·fold, fold 학습(OOF 확률), 배포 모델.

소스: rule_select.TRAIN_SOURCES(noaa_all, noaa15, noaa18, noaa19, metop_all, metop01, metop02, all5). AI 입력: C1/C3/C5.
개발 구간: 소스 위성별 2013–2018 연속(data/splits/pretrain_test_period.json 의 development_period).
watchpoint(W·k): 소스별 표(data/params/<소스>/watchpoint_table.yaml). z 에는 W 만 쓰인다.
  manifest 에 표 경로와 해시를 남긴다.
표적: 이진 nowcast(dataset.nowcast_target). 손라벨이 없는 위성이 소스에 있으면 멈춘다(임시 라벨은 쓰지 않음).
block: 개발 구간 달력, 이벤트 = 라벨이 있는 모든 소스 위성의 손라벨 ∪ NOAA 카탈로그(folds.calendar_blocks, 위성 공통).
fold: window 표적으로 층화한 StratifiedGroupKFold(그룹 = block). 비교용으로 GroupKFold 의 fold 요약도 함께 낸다.
시드: 0, 1, 2. fold 학습은 fold 마다 같은 시드로 시작한다. 배포 모델은 개발 구간 전체, epoch = fold best epoch 평균.
앙상블(보조 조건)은 fold 모델 checkpoint 로 지원만 한다(tcn.EnsembleModel).

출력: results/training/<소스>/<조합>/  blocks.csv, fold_summary.csv, fold_summary_groupkfold.csv(비교), seed<k>/oof.parquet,
      seed<k>/fold_log.json,
      _train_manifest.json.  checkpoint: results/checkpoints/<소스>/<조합>/seed<k>/fold<f>.pt, deploy.pt (+ .json 메타)
사용법(sem2/ 에서): python code/lib/train_cv.py --source metop01 --combo C1 --seeds 0,1,2
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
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
import torch

import dataset as dsm
import folds as fdm
import poes_io
import tcn
import training as trm
from onboard_detector import classifier as clm

sw = importlib.import_module("rule_sweep")
sel = importlib.import_module("rule_select")
fin = importlib.import_module("rule_finish")
OUT = poes_io.HERE / "results" / "training"
CKPT = (_EW / "sem2/results/checkpoints")
SOURCE_TABLES = poes_io.TABLE_DIR                  # 소스별 표: data/params/<소스>/
W_TABLES = OUT / "w_tables"                         # W 비교용 표: W_TABLES/<tag>/<소스>/


def run_dir(source: str, combo: str, tag: str = ""):
    """결과 폴더. tag(예: W30, W 비교 실행)가 있으면 <조합>_<tag> 로 1차 결과와 나눈다."""
    return OUT / source / (f"{combo}_{tag}" if tag else combo)


def ckpt_dir(source: str, combo: str, tag: str = ""):
    return CKPT / source / (f"{combo}_{tag}" if tag else combo)


def table_path(source: str, tag: str = "", name: str = "watchpoint_table.yaml"):
    """tag 가 없으면 params/<소스>/, 있으면 W_TABLES/<tag>/<소스>/."""
    return (W_TABLES / tag / source if tag else SOURCE_TABLES / source) / name


def label_events(sats, commit, bin_ms) -> dict:
    """위성 → 손라벨 refs(커밋된 라벨). 그 커밋에 라벨 파일이 없는 위성은 넣지 않는다."""
    out = {}
    for s in sats:
        lab = dsm.load_hand_labels(s, commit=commit)
        if lab is not None:
            out[s] = dsm.event_refs(lab, bin_ms)
    return out


def catalogue_events(a, b) -> list:
    """NOAA 카탈로그 이벤트(begin ~ max, max 가 없으면 begin) 중 개발 구간 안의 것. block 을 만드는 데만 쓴다."""
    cat = pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv"))
    s = pd.to_datetime(cat["begin_time"], utc=True).astype("int64") // 10**6
    e = pd.to_datetime(cat["max_time"], utc=True)
    e = np.where(e.isna(), s, e.astype("int64") // 10**6)
    return [(int(x), int(y)) for x, y in zip(s, e) if a < x <= b]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=list(sel.TRAIN_SOURCES))
    ap.add_argument("--combo", required=True, choices=list(fin.COMBOS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--label-commit", default=dsm.LABEL_COMMIT, help="손라벨을 읽을 git 커밋(커밋된 라벨만, 기본 HEAD)")
    ap.add_argument("--watchpoint-table", default=None, help="기본: params/<소스>/watchpoint_table.yaml(--tag 면 W 비교용 표)")
    ap.add_argument("--tag", default="", help="실행 구분(예: W30). 결과·체크포인트 폴더를 <조합>_<tag> 로, 표를 W_TABLES/<tag>/ 에서")
    ap.add_argument("--threads", type=int, default=0, help="torch 스레드 수(0 = torch 기본). manifest 에 남긴다")
    args = ap.parse_args()
    t0 = time.time()
    if args.threads:
        torch.set_num_threads(args.threads)
    sats, channels = sel.TRAIN_SOURCES[args.source], fin.COMBOS[args.combo]
    wpt = Path(args.watchpoint_table) if args.watchpoint_table else table_path(args.source, args.tag)
    tables = poes_io.load_tables(watchpoint_path=wpt)
    bin_ms, _ = poes_io.aggregation_params(tables)
    (_, a, b), = sw.dev_segments()

    events = label_events(sw.SOURCES, args.label_commit, bin_ms)
    missing = [s for s in sats if s not in events]
    if missing:
        sys.exit(f"[train] 손라벨이 없는 위성: {missing} (소스 {args.source}). 임시 라벨은 쓰지 않는다")
    ev_iv = [(r.onset_ms, r.end_ms) for refs in events.values() for r in refs.itertuples()]
    blocks = fdm.calendar_blocks(ev_iv + catalogue_events(a, b), a, b, bin_ms)
    out = run_dir(args.source, args.combo, args.tag)
    out.mkdir(parents=True, exist_ok=True)

    params = dsm.channel_params(tables["watchpoint"], channels, bin_ms)
    ticks = {}
    for s in sats:
        df = dsm.sat_tick_z(s, params, a, b, tables)
        dsm.check_grid(df["t_end_ms"].to_numpy(), bin_ms)
        df["y"] = dsm.nowcast_target(df["t_end_ms"].to_numpy(), events[s])
        ticks[s] = trm.attach_blocks(df, blocks)
    X, y, meta = trm.source_windows(ticks, channels)
    blocks, meta = trm.assign_window_folds(blocks, meta, y)
    blocks.to_csv(out / "blocks.csv", index=False, lineterminator="\n")
    fsum = fdm.fold_summary(blocks, ev_iv, meta["block_id"], y)
    fsum.to_csv(out / "fold_summary.csv", index=False, lineterminator="\n")
    old = fdm.assign_folds_groupkfold(blocks.drop(columns="fold"), bin_ms)
    fdm.fold_summary(old, ev_iv, meta["block_id"], y).to_csv(out / "fold_summary_groupkfold.csv", index=False,
                                                             lineterminator="\n")
    t_data = time.time() - t0
    print(f"[train] {args.source} {args.combo}: window {len(X)}개(양성 {int(y.sum())}), 자료 {t_data:.0f} s", flush=True)

    runs = {}
    for seed in [int(v) for v in args.seeds.split(",")]:
        ts = time.time()
        oof, models, logs = trm.run_oof(X, y, meta, blocks, seed, bin_ms)
        sdir, cdir = out / f"seed{seed}", ckpt_dir(args.source, args.combo, args.tag) / f"seed{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        oof.to_parquet(sdir / "oof.parquet", index=False, compression="zstd")
        (sdir / "fold_log.json").write_text(json.dumps(logs, indent=1, default=float), encoding="utf-8", newline="\n")
        base_meta = {"source": args.source, "combo": args.combo, "channels": channels, "input_size": len(channels),
                     "window_len": clm.WINDOW_LEN, "seed": seed, "git": poes_io.git_info()}
        for f, m in enumerate(models):
            tcn.save(m, cdir / f"fold{f}.pt", {**base_meta, "fold": f, "best_epoch": logs[f]["best_epoch"]})
        t_oof = time.time() - ts
        ep = trm.deploy_epochs(logs)
        deploy = tcn.train_epochs(X, y, ep, seed)
        tcn.save(deploy, cdir / "deploy.pt", {**base_meta, "epochs": ep, "trained_on": "development_period 전체"})
        runs[seed] = {"oof_s": round(t_oof, 1), "deploy_s": round(time.time() - ts - t_oof, 1), "deploy_epochs": ep,
                      "best_epochs": [g["best_epoch"] for g in logs], "checkpoints": str(cdir.relative_to(poes_io.HERE))}
        print(f"[train] seed {seed}: OOF {t_oof:.0f} s, 배포 {ep} epoch {runs[seed]['deploy_s']:.0f} s", flush=True)

    labels = dsm.label_record(sorted(events), args.label_commit)
    (out / "_train_manifest.json").write_text(json.dumps({
        "command": {"argv": [sys.executable, *sys.argv], "cwd": os.getcwd()},
        "created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(),
        "core_sha256": poes_io.core_sha256(), "tables": {"paths": tables["paths"], "sha256": tables["sha256"]},
        "source": args.source, "sats": sats, "combo": args.combo, "channels": channels, "tag": args.tag,
        "development_period_utc": [pd.Timestamp(a, unit="ms", tz="UTC").isoformat(),
                                   pd.Timestamp(b, unit="ms", tz="UTC").isoformat()],
        "split_sha256": poes_io.sha256_text((_EW / "sem2/data/splits/pretrain_test_period.json")),
        "labels": labels, "label_sats_for_blocks": sorted(events),
        "target": "이진 nowcast(window 마지막 tick 이 손라벨 onset~end 안)", "include_unsure": dsm.INCLUDE_UNSURE,
        "window_len": clm.WINDOW_LEN, "z_eps_per_s": clm.Z_EPS, "z_clip": clm.Z_CLIP,
        "blocks": {"pad_days": fdm.PAD_DAYS, "quiet_block_days": fdm.QUIET_BLOCK_DAYS, "k": fdm.K, "n": len(blocks),
                   "events": "손라벨 ∪ NOAA 카탈로그", "fold_assignment": "StratifiedGroupKFold(그룹 = block, 층 = window 표적)"},
        "boundary_exclusion_ticks": clm.WINDOW_LEN,
        "train": {"hidden": tcn.HIDDEN, "kernel": tcn.KERNEL, "dropout": tcn.DROPOUT, "lr": tcn.LR, "batch": tcn.BATCH,
                  "max_epochs": tcn.MAX_EPOCHS, "patience": tcn.PATIENCE, "class_weight": "balanced",
                  "torch": torch.__version__, "threads": torch.get_num_threads()},
        "n_windows": int(len(X)), "n_positive": int(y.sum()), "fold_summary": fsum.to_dict("records"),
        "runs": runs, "data_s": round(t_data, 1), "runtime_s": round(time.time() - t0, 1),
        "undecided": [],
    }, indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")
    print(f"-> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
