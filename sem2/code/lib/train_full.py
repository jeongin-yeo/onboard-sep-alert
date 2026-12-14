"""Train the TCN of the paper (and its ablation variants, chosen by switches) on the source satellites: fold models, OOF probabilities, deploy model.
Usage (from sem2/): python code/3_tcn/01_train.py --seed 0 --name <run name> [switches]   (01_train.py runs this file with the same arguments)
Output: results/training_full_1015/<source>/<run name>/seed<k>/{oof.parquet, fold*.pt, deploy.pt, manifest.json}
Switches (all off by default = standard training):
  --bg/--bg-w     AI-input z from a bg_methods background (m, s) instead of the core rolling median + MAD;
                  --bg madlog = log-space median + MAD, z = clip((log10 x - m) / max(s, 0.05 dex), +-10)
  --exclude-unsure  windows whose last tick is inside a hand-labelled event marked unsure (u) are removed
  --small X       windows whose last tick is inside a hand-labelled event with intensity < X are removed from training,
                  early-stopping validation and deploy training (not relabelled)
  --gate-k/-ns    gate-window training: only windows whose last tick lies within [opening - pre, opening + post] days of a
                  rule-gate opening (N consecutive ticks >= max(m + k s, floor) with the same background) are used
  --input logcount  AI input = log10(max(x, floor)) instead of z (gate threshold still uses --bg)
  --window L      AI input window in ticks (default 14). TCN levels grow so the receptive field covers L
                  (3 levels = 29 ticks, 4 = 61, 5 = 125)
  --epoch alarm   epoch chosen by always-on AI alarm F1 on the validation fold (fixed operating point --alarm-cfg, from the
                  base model's source OOF selection), as in train_alarm_epoch.py; default = val macro-F1
Folds, blocks, labels, max 100 epochs, patience 15 and the deploy rule (mean fold best epoch) are unchanged.
  --until DATE    training period ends before DATE 00 UTC (data-requirement experiment)
No Metop03 data are read.
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import gc
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import dataset as dsm
import folds as fdm
import poes_io
import tcn
import training as trm
import operating_diag as op
from operating import Replay, score_arrays, pool


def checked_probabilities(model, x, thresholds, batch=4096):
    """Batch inference, checked against batch 1; threshold-adjacent values use batch 1.

    The sampled numerical check is not proof of bitwise identity for all windows.
    The maximum observed discrepancy and recomputation count are recorded.
    """
    p = np.empty(len(x), dtype=np.float64)
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            z = torch.as_tensor(x[i:i+batch], dtype=torch.float32)
            p[i:i+batch] = torch.softmax(model(z), dim=1)[:, 1].numpy()
    ids = np.unique(np.linspace(0, len(x)-1, min(64, len(x)), dtype=int))
    check = tcn.predict_proba(model, x[ids])
    error = float(np.max(np.abs(check-p[ids])))
    if error > 1e-6:
        raise RuntimeError(f'batch probability discrepancy: {error}')
    near = np.zeros(len(x), dtype=bool)
    for threshold in thresholds:
        near |= np.abs(p-threshold) <= 1e-6
    if near.any():
        p[near] = tcn.predict_proba(model, x[near])
    return p, dict(batch=batch, batch1_check_n=len(ids), max_abs_error=error,
                   near_threshold_recomputed=int(near.sum()))


def method_z(sat, t_end, method, W):
    from onboard_detector.classifier import Z_EPS, Z_CLIP
    import sweep_full as S
    import eval_model as EM
    log = method in EM.LOG_METHODS                      # log-space background of bg_methods
    z = np.load(EM.bg_path(sat, method, W))
    t, x, _, _ = S.src_raw(sat)
    j = np.searchsorted(t, t_end); ok = (j < len(t)) & (t[np.minimum(j, len(t) - 1)] == t_end)
    out = np.full(len(t_end), np.nan)
    if log:
        zz = np.clip((np.log10(np.maximum(x, EM.floor())) - z["m"]) / np.maximum(z["s"], EM.Z_EPS_LOG), -Z_CLIP, Z_CLIP)
    else:
        zz = np.clip((x - z["m"]) / np.maximum(z["s"], Z_EPS), -Z_CLIP, Z_CLIP)
    out[ok] = zz[j[ok]]
    return out


def logcount_input(sat, t_end, floor):
    """AI input = log10(max(x, floor)) of the 15-min mean count rate (no background, no clip; floor = 1-count
    resolution of the watchpoint table). Missing bins stay missing."""
    import sweep_full as S
    t, x, _, _ = S.src_raw(sat)
    j = np.searchsorted(t, t_end); ok = (j < len(t)) & (t[np.minimum(j, len(t) - 1)] == t_end)
    out = np.full(len(t_end), np.nan)
    out[ok] = np.log10(np.maximum(x[j[ok]], floor))
    return out


def window_mask(meta, args, params):
    import sweep_full as S
    keep = np.ones(len(meta), dtype=bool)
    D = 86_400_000
    for sat, idx in meta.groupby("sat").groups.items():
        idx = np.asarray(idx)
        tt = meta.loc[idx, "t_end_ms"].to_numpy()
        t, x, hand, _ = S.src_raw(sat)
        if args.exclude_unsure:
            uns = hand[hand.unsure.astype(str).str.lower() == "true"]
            bad = np.zeros(len(tt), dtype=bool)
            for on, off in zip(uns.onset_ms.to_numpy(), uns.end_ms.to_numpy()):
                bad |= (tt >= on) & (tt <= off)
            keep[idx[bad]] = False
        if args.small > 0:
            inten = S.tr8.event_intensity(hand, t, x)
            small = hand[np.isfinite(inten) & (inten < args.small)]
            bad = np.zeros(len(tt), dtype=bool)
            for on, off in zip(small.onset_ms.to_numpy(), small.end_ms.to_numpy()):
                bad |= (tt >= on) & (tt <= off)
            keep[idx[bad]] = False
        if args.gate_ns > 0:
            import eval_model as EM                                       # madlog 이면 log 배경·임계(10^(m + k s))
            m_, s_ = EM.bg(sat, args.bg, args.bg_w)
            thr = EM.thr(m_, s_, args.gate_k, args.bg)
            rep = S.Replay(t, x, thr, np.full(len(t), np.nan))
            opens = t[np.flatnonzero(rep.rule.run == args.gate_ns)]      # ticks where a rule run reaches N
            lo = np.searchsorted(opens, tt - args.gate_post * D)            # opening >= t - post
            hi = np.searchsorted(opens, tt + args.gate_pre * D, side="right")  # opening <= t + pre
            keep[idx[hi <= lo]] = False
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='all5')
    ap.add_argument('--base', choices=['catalogue', 'hand'], default='catalogue')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--name', required=True)
    ap.add_argument('--bg', default='mad')
    ap.add_argument('--bg-w', type=int, default=1)
    ap.add_argument('--small', type=float, default=0.0)
    ap.add_argument('--exclude-unsure', action='store_true')
    ap.add_argument('--gate-k', type=float, default=-1.0)
    ap.add_argument('--gate-ns', type=int, default=0)
    ap.add_argument('--gate-pre', type=float, default=1.0)
    ap.add_argument('--gate-post', type=float, default=7.0)
    ap.add_argument('--input', choices=['z', 'logcount'], default='z')
    ap.add_argument('--window', type=int, default=14)
    ap.add_argument('--until', default='', help='학습 구간 끝 날짜(YYYY-MM-DD, 그날 00 UTC 전까지). 데이터 요구량 실험용')
    ap.add_argument('--epoch', choices=['macro', 'alarm'], default='macro')
    ap.add_argument('--alarm-cfg', default='')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    cpu_started = time.process_time()
    tr7 = importlib.import_module('train_cv')
    sw = importlib.import_module('rule_sweep')
    sel = importlib.import_module('rule_select')
    tag = '' if args.base == 'catalogue' else 'hand'
    old = tr7.run_dir(args.source, 'C1', tag)
    out = poes_io.HERE / 'results/training_full_1015' / args.source / args.name / f'seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        raise FileExistsError(f'Existing run is preserved: {out}')
    tables = poes_io.load_tables(watchpoint_path=tr7.table_path(args.source, tag))
    params = dsm.channel_params(tables['watchpoint'], ['omni_p6'], op.BIN)
    (_, a, b), = sw.dev_segments()
    if args.until:                                   # 학습 구간을 앞쪽 일부로(예: 2013 년만)
        b = min(b, int(pd.Timestamp(args.until, tz='UTC').value // 10**6))
    blocks = pd.read_csv(old / 'blocks.csv')
    manifest = dict(status='preparing', source=args.source, base=args.base, seed=args.seed,
        source_satellites=sel.TRAIN_SOURCES[args.source], train_labels=op.TRAIN_LABEL,
        uses_target_data=False, switches=vars(args),
        blocks_sha256=op.sha(old/'blocks.csv'), tables_sha256=tables['sha256'],
        selection_metric=args.epoch, max_epochs=tcn.MAX_EPOCHS, patience=tcn.PATIENCE,
        threads=args.threads, preprocessing=(dict(eps=1., clip=10., window=14) if args.input == 'z' else
                       dict(input='log10(max(x, floor))', floor=params['omni_p6'].floor, window=14)),
        code_sha256={f: op.sha(Path(poes_io.__file__).parent/f) for f in       # code/lib 안의 파일 이름
            ('train_full.py', 'tcn.py', 'training.py', 'operating.py', 'match.py')},
        interpretation='source development selection; no independent validation claim',
        created_utc=pd.Timestamp.now(tz='UTC').isoformat(), folds=[])
    def save_manifest():
        manifest['wall_s'] = time.monotonic()-started
        manifest['cpu_s'] = time.process_time()-cpu_started
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding='utf8')
    save_manifest()
    ticks, references = {}, {}
    for sat in sel.TRAIN_SOURCES[args.source]:
        refs = dsm.event_refs(dsm.load_hand_labels(sat, commit=op.TRAIN_LABEL), op.BIN)
        frame = dsm.sat_tick_z(sat, params, a, b, tables)
        if args.bg != 'mad' or args.bg_w != params['omni_p6'].bg_window_days:
            frame['z_omni_p6'] = method_z(sat, frame.t_end_ms.to_numpy(), args.bg, args.bg_w)
        if args.input == 'logcount':
            frame['z_omni_p6'] = logcount_input(sat, frame.t_end_ms.to_numpy(), params['omni_p6'].floor)
        frame['y'] = dsm.nowcast_target(frame.t_end_ms.to_numpy(), refs)
        ticks[sat] = trm.attach_blocks(frame, blocks)
        references[sat] = refs
    levels = 3
    while 1 + 2 * (tcn.KERNEL - 1) * (2 ** levels - 1) < args.window:
        levels += 1
    tcn.HIDDEN = (16,) * levels
    manifest['window_len'] = args.window; manifest['tcn_hidden'] = list(tcn.HIDDEN)
    x, y, meta = trm.source_windows(ticks, ['omni_p6'], window_len=args.window)
    meta['fold'] = blocks.fold.to_numpy()[meta.block_id.to_numpy()]
    gate = window_mask(meta, args, params)
    manifest['kept_windows'] = int(gate.sum()); manifest['kept_positive'] = int(np.asarray(y)[gate].sum())
    cfg = None
    if args.epoch == 'alarm':
        cfg = json.loads(args.alarm_cfg); cfg['te'] = None if cfg['te'] < 0 else cfg['te']
        import train_alarm_epoch as TA
    oof = meta.copy()
    oof['y'], oof['p'] = np.asarray(y, dtype=np.int8), np.nan
    logs = []
    for fold in range(fdm.K):
        manifest.update(status='training_folds', active_fold=fold)
        save_manifest()
        val = (meta.fold == fold).to_numpy()
        excluded = fdm.boundary_excluded(meta.t_end_ms.to_numpy(), blocks, fold, args.window, op.BIN)
        # window counts may differ from the original run: a method's background starts after its own W days
        train = ~val & ~excluded & gate
        vg = val & gate
        if args.epoch == 'alarm':
            model, history = tcn.train(x[train], y[train], x[val], y[val], args.seed,
                selection_metric='alarm_strict_f1', epoch_evaluator=TA.fold_evaluator(ticks, references, meta, blocks, fold, cfg),
                checkpoint_dir=out/f'fold{fold}/epochs')
        else:
            model, history = tcn.train(x[train], y[train], x[vg], y[vg], args.seed,
                checkpoint_dir=out/f'fold{fold}/epochs')
        p, audit = checked_probabilities(model, x[val], trm.TAU_GRID)
        oof.loc[val, 'p'] = p
        history.update(fold=fold, n_train=int(train.sum()), n_val=int(val.sum()),
                       inference_audit=audit)
        logs.append(history)
        tcn.save(model, out/f'fold{fold}.pt', dict(input_size=1, seed=args.seed, fold=fold, window_len=args.window,
                 best_epoch=history['best_epoch'], selection_metric=args.epoch))
        pd.DataFrame(history['epoch_metrics']).to_csv(out/f'fold{fold}/epoch_metrics.csv', index=False)
        (out/'fold_log.json').write_text(json.dumps(logs, indent=2), encoding='utf8')
        oof.to_parquet(out/'oof.partial.parquet', index=False)
        manifest['folds'].append(dict(fold=fold, best_epoch=history['best_epoch'],
            stopped_epoch=history['stopped_epoch'], best_selection_score=history['best_selection_score']))
        save_manifest()
        del model, p
        gc.collect()
    assert np.isfinite(oof.p).all()
    oof.to_parquet(out/'oof.parquet', index=False)
    epochs = trm.deploy_epochs(logs)
    manifest.update(status='training_deploy', deploy_epochs=epochs)
    save_manifest()
    print(f'Seed {args.seed}: deploy epochs={epochs}', flush=True)
    deploy = tcn.train_epochs(x[gate], y[gate], epochs, args.seed)
    tcn.save(deploy, out/'deploy.pt', dict(input_size=1, window_len=args.window, source=args.source, combo='C1',
        channels=['omni_p6'], seed=args.seed, epochs=epochs, selection_metric=args.epoch, switches=vars(args),
        trained_on='source development period only', label_commit=op.TRAIN_LABEL))
    manifest.update(status='complete', deploy_sha256=op.sha(out/'deploy.pt'))
    save_manifest()
    print(f'COMPLETE {out} wall={manifest["wall_s"]:.1f}s cpu={manifest["cpu_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
