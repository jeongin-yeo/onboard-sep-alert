"""Diagnostic: select split entry/release settings on source OOF only and evaluate them, unchanged, on Metop-C (metop03).

No model retraining, label edits, background changes or ensembles. The N/M
1..6 and tau >= .5 grids of training.py are reused. Start counts are the candidates
2,3; end counts are the grid counts >= start. Gated is latch-only. These are
development candidates, not operational limits.
Both strict and re-alert-excluded source-F1 selections are reported explicitly.
Targets are flags, never achieved by dropping a failed run or changing labels.
Output: results/diagnostics/operating_v2/<source>/<base>/
Usage (from sem2/): python code/lib/operating_diag.py [--sources all5] [--bases catalogue,hand] [--seeds 0,1,2] [--modes ai,gated,fsm]
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse, gc, hashlib, importlib, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import dataset as dsm
import match, poes_io, training as trm
from onboard_detector.background import daily_background
from onboard_detector import tables as tbm
from operating import Replay, prepare_refs, score_arrays, pool

tr7=importlib.import_module('train_cv')
tr8=importlib.import_module('metopc_run')
sw=importlib.import_module('rule_sweep')
sel=importlib.import_module('rule_select')
OUT=poes_io.HERE/'results/diagnostics/operating_v2'
# 고정 라벨 커밋은 sweep_full 한 곳에서 정한다
from sweep_full import TRAIN_LABEL, TEST_LABEL  # noqa: E402
BIN=900000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def raw_input(sat, bounds):
    # Existing aggregation cache includes zero-frame/IFC masks; no cache rebuild.
    path=poes_io.agg_file(sat,'omni_p6')   # data/cache_agg/<sat>/<sat>_omni_p6_15min.parquet(없으면 만든다)
    d=pd.read_parquet(path)
    keep=(d.t_end_ms>bounds[0])&(d.t_end_ms<=bounds[1])
    return d.loc[keep,'t_end_ms'].to_numpy(dtype=np.int64),d.loc[keep,'mean'].to_numpy(dtype=float)


def background(t,x,param):
    b=daily_background(t,x,param.bg_window_days,BIN)
    j=np.searchsorted(b['day_ms'],t,side='right')-1
    m=np.where(j>=0,b['m'][np.maximum(j,0)],np.nan)
    s=np.where(j>=0,b['s'][np.maximum(j,0)],np.nan)
    return m,s


def threshold(t,x,param):
    m,s=background(t,x,param)
    return np.maximum(m+param.k*s,param.floor)


def build_missing_probability_cache(t,x,param,checkpoint,path):
    """Re-infer a current checkpoint; no fitting/selection on target data.

    Cache metadata binds data, preprocessing, weights and batching. Check batch
    numerical agreement against single-window inference before writing the cache.
    """
    import torch, tcn
    from onboard_detector.classifier import Z_EPS,Z_CLIP,WINDOW_LEN
    torch.set_num_threads(2)
    m,s=background(t,x,param)
    z=np.clip((x-m)/np.maximum(s,Z_EPS),-Z_CLIP,Z_CLIP).astype(np.float32)
    w=np.lib.stride_tricks.sliding_window_view(z,WINDOW_LEN)
    good=np.isfinite(w).all(axis=1)
    ends=np.flatnonzero(good)+WINDOW_LEN-1
    data=w[good].copy()[:,None,:]
    model,meta=tcn.load(checkpoint)
    p=np.empty(len(data))
    with torch.inference_mode():
        for start in range(0,len(data),4096):
            p[start:start+4096]=torch.softmax(model(torch.from_numpy(data[start:start+4096])),dim=1)[:,1].numpy()
    ids=np.unique(np.linspace(0,len(data)-1,min(64,len(data)),dtype=int))
    check=tcn.predict_proba(model,data[ids])
    error=float(np.max(np.abs(check-p[ids])))
    if error>1e-6:raise RuntimeError(f'batch1 probability discrepancy {error}')
    # Use the actual single-window path for values close to any candidate threshold.
    near=np.min(np.abs(p[:,None]-np.array(trm.TAU_GRID)[None,:]),axis=1)<=1e-6
    if near.any():p[near]=tcn.predict_proba(model,data[near])
    path.parent.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame({'t_end_ms':t[ends],'p':p})
    frame.to_parquet(path,index=False)
    path.with_suffix('.provenance.json').write_text(json.dumps({'checkpoint_sha256':sha(checkpoint),
        'data_sha256':hashlib.sha256(t.tobytes()+x.tobytes()).hexdigest(),
        'W':param.bg_window_days,'eps':Z_EPS,'clip':Z_CLIP,'window':WINDOW_LEN,
        'checkpoint_metadata':meta,'batch1_check_n':len(ids),'max_abs_error':error,
        'near_threshold_recomputed_batch1':int(near.sum()),'uses_target_labels':False},indent=2),encoding='utf8')
    print(f'REGENERATED CACHE {path.name}, batch1 max error={error:g}',flush=True)
    return frame


def align(t, frame):
    p=np.full(len(t),np.nan)
    tt=frame.t_end_ms.to_numpy(dtype=np.int64)
    j=np.searchsorted(t,tt)
    keep=(j<len(t))
    keep[keep]&=t[j[keep]]==tt[keep]
    p[j[keep]]=frame.loc[keep,'p'].to_numpy(dtype=float)
    return p


def evaluate(inputs, c):
    parts=[]
    for rep,refs,excluded,period in inputs:
        a,b,g=rep.run(c['mode'],c['ns'],c['ms'],c['ne'],c['me'],c['ts'],c['te'])
        parts.append(score_arrays(rep,a,b,g,refs,excluded,period))
    return pool(parts,c['mode'])


def candidates(mode):
    if mode=='fsm':
        for ns in (2,3):
            for ne in trm.M_GRID:
                if ne>=ns:
                    yield dict(mode=mode,ns=ns,ms=1,ne=ne,me=1,ts=.5,te=None)
        return
    for ts in trm.TAU_GRID:
        for te in trm.TAU_GRID:
            if te>=ts:continue
            for ns,ms,me in itertools.product((2,3) if mode=='gated' else (1,), (2,3),trm.M_GRID):
                if me>=ms:
                    yield dict(mode=mode,ns=ns,ms=ms,ne=ns,me=me,ts=ts,te=te)


def best(df, policy):
    # Final keys resolve ties only; no test data or target-feasibility filtering.
    return df.sort_values([policy+'_f1',policy+'_fp_per_obs_day','ns','ms','ts','me','te'],
                          ascending=[False,True,True,True,False,True,False],kind='stable').iloc[0]


def gated_front(ai_grid):
    """Source-only screening of gated candidates: both AI POD/FAR frontiers.

    This is NOT an exhaustive gated optimum. Existing latch settings remain a
    baseline, and the manifest makes the screening explicit. No target scores
    are used. Equivalent points use the same deterministic parameter tie order.
    """
    configs={}
    for policy in ('strict','realert_excluded'):
        z=ai_grid.sort_values([policy+'_far',policy+'_pod','ms','ts','me','te'],
                             ascending=[True,False,True,False,True,False],kind='stable')
        pod=-1.
        for r in z.itertuples():
            newpod=getattr(r,policy+'_pod')
            if newpod<=pod:continue
            pod=newpod
            for ns in (2,3):
                c=dict(mode='gated',ns=ns,ms=int(r.ms),ne=ns,me=int(r.me),ts=float(r.ts),te=float(r.te))
                configs[(ns,c['ms'],c['me'],c['ts'],c['te'])]=c
    return list(configs.values())


def baseline(sdir,mode,rule_n):
    if mode=='fsm':return dict(mode=mode,ns=rule_n,ms=1,ne=rule_n,me=1,ts=.5,te=None)
    name='gated' if mode=='gated' else 'always_on_classifier'
    s=pd.read_csv(sdir/'selection.csv')
    mask=(s['mode']==name)
    mask &= ((s.gate_close=='classifier')&(s.note=='방식별 최고')) if mode=='gated' else s.note.isna()
    z=s[mask].iloc[0]
    return dict(mode=mode,ns=int(z.gate_n) if mode=='gated' else 1,ms=int(z.alert_m),
                ne=int(z.gate_n) if mode=='gated' else 1,me=int(z.alert_m),ts=float(z.tau),te=None),z


def save_alerts(out, inputs, c):
    rep,refs,ex,period=inputs[0]
    a,b,g=rep.run(c['mode'],c['ns'],c['ms'],c['ne'],c['me'],c['ts'],c['te'])
    al=pd.DataFrame({'alert_id':np.arange(1,len(a)+1),'alert_ms':rep.t[a],
                     'cleared_ms':[rep.t[i] if i<len(rep.t) else np.nan for i in b]})
    keep=(al.alert_ms>period[0])&(al.alert_ms<=period[1])
    for e in ex:keep&=np.abs(al.alert_ms-e)>match.TOL_H*match.H_MS
    selected=al[keep].reset_index(drop=True)
    obs={'obs_days':1.}  # scores are already computed using actual valid time above
    log,ev,_=match.score(selected,refs,'hand_labels',obs)
    roles,_=match.split_realerts(selected,refs,log,1.)
    roles.to_csv(out.with_suffix('.alerts.csv'),index=False)
    ev.to_csv(out.with_suffix('.events.csv'),index=False)


def run(source,base,seeds, modes):
    tag='' if base=='catalogue' else 'hand'
    root=OUT/source/base
    root.mkdir(parents=True,exist_ok=True)
    wpath=tr7.table_path(source,tag)
    tables=poes_io.load_tables(watchpoint_path=wpath)
    param=dsm.channel_params(tables['watchpoint'],['omni_p6'],BIN)['omni_p6']
    rule_dir=wpath.parent
    rule_tables=poes_io.load_tables(wpath,rule_dir/'actionpoint_table_always_on_rule.yaml')
    rule_n=tbm.from_tables(rule_tables['watchpoint'],rule_tables['actionpoint'],'always_on_rule').ap.gate_n
    (_,da,db),=sw.dev_segments()
    source_raw=[]
    for sat in sel.TRAIN_SOURCES[source]:
        t,x=raw_input(sat,(da,db))
        refs=dsm.event_refs(dsm.load_hand_labels(sat,commit=TRAIN_LABEL),BIN)
        refs=refs[(refs.onset_ms>da)&(refs.onset_ms<=db)].reset_index(drop=True)
        source_raw.append((sat,t,x,threshold(t,x,param),refs))
    period=tr8.periods(False)['main']
    bounds=(int(pd.Timestamp(tr8.RUN_START,tz='UTC').value//10**6),int(pd.Timestamp(tr8.run_end(),tz='UTC').value//10**6))
    tt,xx=raw_input('metop03',bounds)
    thr=threshold(tt,xx,param)
    refs_all=tr8.reference_sets(TEST_LABEL,BIN)[0]['hand_labels']
    refs_test,excluded=prepare_refs(refs_all,period)
    rows=[]
    for seed in seeds:
        start=time.monotonic()
        print(f'START {source} {base} seed{seed} W={param.bg_window_days} k={param.k}',flush=True)
        sdir=tr7.run_dir(source,'C1',tag)/f'seed{seed}'
        oof=pd.read_parquet(sdir/'oof.parquet')
        inputs=[]
        for sat,t,x,th,refs in source_raw:
            p=align(t,oof[oof.sat==sat].reset_index(drop=True))
            inputs.append((Replay(t,x,th,p),refs,np.empty(0,dtype=np.int64),None))
        ck=tr7.ckpt_dir(source,'C1',tag)/f'seed{seed}'/'deploy.pt'
        checkpoint_sha=sha(ck)
        cache=tr8.OUT/'probs_cache'/f'{checkpoint_sha[:16]}_W{param.bg_window_days:g}.parquet'
        if cache.exists():
            pf=pd.read_parquet(cache)
        else:
            print(f'Current checkpoint has no probability cache; re-inference only: {ck}',flush=True)
            pf=build_missing_probability_cache(tt,xx,param,ck,cache)
        pt=align(tt,pf)
        testing=[(Replay(tt,xx,thr,pt),refs_test,excluded,period)]
        seed_rows=[]
        for mode in modes:
            print(f'BEGIN MODE {mode}',flush=True)
            bc=baseline(sdir,mode,rule_n)
            expected=None
            if isinstance(bc,tuple):bc,expected=bc
            before=evaluate(inputs,bc)
            if expected is not None:
                actual=tuple(before[k] for k in ('tp','fp','fn'))
                want=tuple(int(expected[k]) for k in ('tp','fp','fn'))
                if actual!=want:raise RuntimeError(f'baseline mismatch {mode}: {actual} != {want}')
            common=dict(source=source,base=base,seed=seed,W=param.bg_window_days,k=param.k,
                        checkpoint_sha256=checkpoint_sha)
            for where,data in [('oof',inputs),('metop03',testing)]:
                seed_rows.append({**common,'variant':'baseline_latch' if mode=='gated' else 'baseline',
                                  'selection_policy':'original', 'where':where,**bc,**evaluate(data,bc)})
            grid_path=root/f'seed{seed}_{mode}_oof_grid.csv'
            if grid_path.exists() and mode!='gated':
                grid=pd.read_csv(grid_path)
            else:
                choices=gated_front(pd.read_csv(root/f'seed{seed}_ai_oof_grid.csv')) if mode=='gated' else list(candidates(mode))
                print(f'CANDIDATES {mode} {len(choices)}',flush=True)
                all_rows=[]
                for i,c in enumerate(choices):
                    all_rows.append({**c,**evaluate(inputs,c)})
                    if (i+1)%20==0 and mode=='gated' or (i+1)%500==0:
                        print(f'{source} {base} s{seed} {mode}: {i+1} candidates {time.monotonic()-start:.1f}s',flush=True)
                grid=pd.DataFrame(all_rows)
                grid.to_csv(grid_path,index=False)
            for policy in ('strict','realert_excluded'):
                z=best(grid,policy)
                cfg={k:z[k] for k in ('mode','ns','ms','ne','me','ts','te')}
                for k in ('ns','ms','ne','me'):cfg[k]=int(cfg[k])
                if pd.isna(cfg['te']):cfg['te']=None
                for where,data in [('oof',inputs),('metop03',testing)]:
                    seed_rows.append({**common,'variant':'split_entry_release','selection_policy':policy,
                                      'where':where,**cfg,**evaluate(data,cfg)})
                save_alerts(root/f'seed{seed}_{mode}_{policy}',testing,cfg)
            print(f'DONE {source} {base} s{seed} {mode} {time.monotonic()-start:.1f}s',flush=True)
            pd.DataFrame(seed_rows).to_csv(root/f'seed{seed}_comparison.csv',index=False)
        d=pd.DataFrame(seed_rows)
        for policy in ('strict','realert_excluded'):
            d[f'{policy}_meets_targets']=(d[policy+'_f1']>.8)&(d[policy+'_pod']>.8)&(d[policy+'_far']<.15)
        d.to_csv(root/f'seed{seed}_comparison.csv',index=False)
        rows.extend(seed_rows)
        del inputs,testing,oof
        gc.collect()
    df=pd.DataFrame(rows)
    df.to_csv(root/'per_seed.csv',index=False)
    keys=['source','base','where','mode','variant','selection_policy']
    means=df.groupby(keys,dropna=False).mean(numeric_only=True).reset_index().drop(columns=['seed','ns','ms','ne','me','ts','te'])
    means.to_csv(root/'seed_mean.csv',index=False)
    manifest={'source':source,'base':base,'seeds':seeds,'train_labels':TRAIN_LABEL,'test_labels':TEST_LABEL,
              'selection_uses':'source OOF only','test_period':period,'gate_close':'classifier (latch)',
              'preprocess':'unchanged daily background, eps=1, clip=10, window=14',
              'candidate_status':'development comparison; not deployed',
              'gated_search':'source AI strict/operational POD-FAR frontier screened, then both gate start counts; not exhaustive',
              'start_counts':[2,3],'end_counts':'existing 1..6, end >= start','tau_grid':trm.TAU_GRID,
              'scoring':'original 1-to-1 and interval re-alert-excluded, late first remains FP/FN',
              'code_sha256':{f:sha(poes_io.HERE/f) for f in ['code/lib/operating.py','code/lib/operating_diag.py','match.py','onboard_detector/actionpoint.py']}}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    print(means[['where','mode','variant','selection_policy','strict_f1','realert_excluded_f1','strict_pod','realert_excluded_far']].to_string(index=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sources',default='all5')
    ap.add_argument('--bases',default='catalogue,hand')
    ap.add_argument('--seeds',default='0,1,2')
    ap.add_argument('--modes',default='ai,gated,fsm')
    args=ap.parse_args()
    for source in args.sources.split(','):
        for base in args.bases.split(','):
            run(source,base,list(map(int,args.seeds.split(','))),args.modes.split(','))
