"""Train the single-channel TCN with epochs selected by the alarm-level F1 on the validation fold (source satellites only), then one deploy model.

This is an explicitly separate development run. No Metop03 data are read. The
fixed alarm setting comes from the source OOF grid of operating_diag (including validation
folds), so validation scores are selection scores, not independent test estimates.
max_epochs/patience and preprocessing are those of train_cv. Every epoch is saved.
Usage (from sem2/): python code/lib/train_alarm_epoch.py --seed 0 [--source all5] [--base catalogue|hand] [--threads 4]
Output: results/training_alarm_epoch/<source>/<base>/seed<k>/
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


def fold_evaluator(ticks, references, meta, blocks, fold, config):
    """Score separate validation segments; other folds are gaps that reset counters."""
    vm = meta[meta.fold == fold].reset_index(drop=True)
    pieces = []
    for sat, frame in ticks.items():
        part = vm[vm.sat == sat]
        if not len(part):
            continue
        tt = frame.t_end_ms.to_numpy(dtype=np.int64)
        indices = np.searchsorted(tt, part.t_end_ms.to_numpy())
        observed = np.full(len(tt), np.nan)
        observed[indices] = 1.
        refs = references[sat]
        bid = fdm.block_of(refs.onset_ms.to_numpy(), blocks)
        keep = bid >= 0
        keep[keep] &= blocks.fold.to_numpy()[bid[keep]] == fold
        pieces.append((tt, observed, indices, part.index.to_numpy(), refs[keep].reset_index(drop=True)))

    def evaluate(p, epoch):
        parts = []
        for tt, observed, indices, positions, refs in pieces:
            pp = np.full(len(tt), np.nan)
            pp[indices] = p[positions]
            rep = Replay(tt, observed, np.zeros(len(tt)), pp)
            a, b, g = rep.run('ai', config['ns'], config['ms'], config['ne'],
                              config['me'], config['ts'], config['te'])
            parts.append(score_arrays(rep, a, b, g, refs, np.empty(0, dtype=np.int64)))
        m = pool(parts, 'ai')
        print(f'fold={fold} epoch={epoch} alarm_F1={m["strict_f1"]:.4f} '
              f'POD={m["strict_pod"]:.4f} FAR={m["strict_far"]:.4f}', flush=True)
        return {'alarm_'+k: float(m[k]) for k in ('strict_f1', 'strict_pod', 'strict_far',
                'realert_excluded_f1', 'realert_excluded_far', 'delays_median_h')}
    return evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='all5')
    ap.add_argument('--base', choices=['catalogue', 'hand'], default='catalogue')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    cpu_started = time.process_time()
    tr7 = importlib.import_module('train_cv')
    sw = importlib.import_module('rule_sweep')
    sel = importlib.import_module('rule_select')
    tag = '' if args.base == 'catalogue' else 'hand'
    old = tr7.run_dir(args.source, 'C1', tag)
    out = poes_io.HERE / 'results/training_alarm_epoch' / args.source / args.base / f'seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        raise FileExistsError(f'Existing run is preserved: {out}')
    grid_path = op.OUT / args.source / args.base / f'seed{args.seed}_ai_oof_grid.csv'
    chosen = op.best(pd.read_csv(grid_path), 'strict')
    cfg = {k: chosen[k] for k in ('mode', 'ns', 'ms', 'ne', 'me', 'ts', 'te')}
    for k in ('ns', 'ms', 'ne', 'me'):
        cfg[k] = int(cfg[k])
    tables = poes_io.load_tables(watchpoint_path=tr7.table_path(args.source, tag))
    params = dsm.channel_params(tables['watchpoint'], ['omni_p6'], op.BIN)
    (_, a, b), = sw.dev_segments()
    blocks = pd.read_csv(old / 'blocks.csv')
    manifest = dict(status='preparing', source=args.source, base=args.base, seed=args.seed,
        source_satellites=sel.TRAIN_SOURCES[args.source], train_labels=op.TRAIN_LABEL,
        uses_target_data=False, operating_config=cfg, operating_grid_sha256=op.sha(grid_path),
        blocks_sha256=op.sha(old/'blocks.csv'), tables_sha256=tables['sha256'],
        selection_metric='alarm_strict_f1', max_epochs=tcn.MAX_EPOCHS, patience=tcn.PATIENCE,
        threads=args.threads, preprocessing=dict(eps=1., clip=10., window=14),
        code_sha256={f: op.sha(poes_io.HERE/f) for f in
            ('train_alarm_epoch.py', 'tcn.py', 'training.py', 'code/lib/operating.py', 'match.py')},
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
        frame['y'] = dsm.nowcast_target(frame.t_end_ms.to_numpy(), refs)
        ticks[sat] = trm.attach_blocks(frame, blocks)
        references[sat] = refs
    x, y, meta = trm.source_windows(ticks, ['omni_p6'])
    meta['fold'] = blocks.fold.to_numpy()[meta.block_id.to_numpy()]
    oof = meta.copy()
    oof['y'], oof['p'] = np.asarray(y, dtype=np.int8), np.nan
    logs = []
    original_logs = json.loads((old/f'seed{args.seed}/fold_log.json').read_text(encoding='utf8'))
    for fold in range(fdm.K):
        manifest.update(status='training_folds', active_fold=fold)
        save_manifest()
        val = (meta.fold == fold).to_numpy()
        excluded = fdm.boundary_excluded(meta.t_end_ms.to_numpy(), blocks, fold, 14, op.BIN)
        train = ~val & ~excluded
        assert int(train.sum()) == original_logs[fold]['n_train']
        assert int(val.sum()) == original_logs[fold]['n_val']
        evaluator = fold_evaluator(ticks, references, meta, blocks, fold, cfg)
        model, history = tcn.train(x[train], y[train], x[val], y[val], args.seed,
            selection_metric='alarm_strict_f1', epoch_evaluator=evaluator,
            checkpoint_dir=out/f'fold{fold}/epochs')
        p, audit = checked_probabilities(model, x[val], trm.TAU_GRID)
        oof.loc[val, 'p'] = p
        history.update(fold=fold, n_train=int(train.sum()), n_val=int(val.sum()),
                       inference_audit=audit)
        logs.append(history)
        tcn.save(model, out/f'fold{fold}.pt', dict(input_size=1, seed=args.seed, fold=fold,
                 best_epoch=history['best_epoch'], selection_metric='alarm_strict_f1'))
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
    deploy = tcn.train_epochs(x, y, epochs, args.seed)
    tcn.save(deploy, out/'deploy.pt', dict(input_size=1, source=args.source, combo='C1',
        channels=['omni_p6'], seed=args.seed, epochs=epochs, selection_metric='alarm_strict_f1',
        trained_on='source development period only', label_commit=op.TRAIN_LABEL))
    manifest.update(status='complete', deploy_sha256=op.sha(out/'deploy.pt'))
    save_manifest()
    print(f'COMPLETE {out} wall={manifest["wall_s"]:.1f}s cpu={manifest["cpu_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
