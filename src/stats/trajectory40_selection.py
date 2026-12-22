"""Predetermined 40E rules. Recovery data has no entry point here."""
import numpy as np
from src.stats.ov40_selection import choose

SCORE = ('sweep','likelihood_mean','likelihood_se','whiteness_mean')
SAVED = SCORE+('edge_rank_Spearman','GC_rank_Spearman','GC_relative_change','edge_energy','prediction')
DENSE = ('sweep','cumulative_A_path_length','A_step_norm','weak_movement_fraction',
         'dimension_adjusted_weak_movement','dimension_adjusted_strong_movement')


def select(saved,dense,tie):
    if any(set(r)!=set(SAVED) for r in saved) or any(set(r)!=set(DENSE) for r in dense):
        raise ValueError('40E selector requires an explicit observable schema')
    saved=sorted(saved,key=lambda r:r['sweep'])
    scores=[{k:r[k] for k in SCORE} for r in saved if r['sweep']%10==0]
    original,best=choose(scores,tie)
    s0=original['sweep']
    result={}
    def record(rule,sweep,status='SELECTED',trigger=None,online=False):
        result[rule]=dict(sweep=sweep,status=status,trigger_sweep=trigger,online_trigger=online)
    record('S0',s0)
    for r in (5,10,15,20):
        record('S1' if r==10 else f'FIXED{r}',r)
    record('S2',min(r['sweep'] for r in scores if r['likelihood_mean']>=best['likelihood_mean']-best['likelihood_se']))
    early=[r for r in saved if r['sweep']<=100]
    base=early[0]['likelihood_mean']
    gain=max(r['likelihood_mean'] for r in early)-base
    lens={0:0.,**{r['sweep']:r['cumulative_A_path_length'] for r in dense}}
    curve=[]
    if gain>1e-10:
        path=max(lens[early[-1]['sweep']],1e-12)
        for r in early:
            p=(r['likelihood_mean']-base)/gain
            l=lens[r['sweep']]/path
            curve.append(dict(sweep=r['sweep'],P=p,normalized_path=l,utility=p-l))
        for rule,threshold in [('S3',.90),('S3_95',.95)]:
            record(rule,next(r['sweep'] for r in curve if r['P']+1e-12>=threshold))
        record('S6',max(curve,key=lambda r:(r['utility'],-r['sweep']))['sweep'])
    else:
        for rule in ('S3','S3_95','S6'):
            record(rule,s0,'UNINFORMATIVE_S0_FALLBACK')
    run=0
    record('S4',s0,'NO_TRIGGER_S0_FALLBACK')
    for r in dense:
        if not 3<r['sweep']<=100:
            continue
        ok=(r['A_step_norm']>1e-12 and r['weak_movement_fraction']>=.80 and
            r['dimension_adjusted_weak_movement']>r['dimension_adjusted_strong_movement'])
        run=run+1 if ok else 0
        if run==3:
            record('S4',r['sweep']-3,trigger=r['sweep'],online=True)
            break
    record('S5',s0,'NO_TRIGGER_S0_FALLBACK')
    run=0
    for i,r in enumerate(saved[1:],1):
        ok=(r['edge_energy']>1e-12 and r['edge_rank_Spearman']>=.98 and
            r['GC_rank_Spearman']>=.98 and r['GC_relative_change']<=.02)
        run=run+1 if ok else 0
        if run==3:
            record('S5',saved[i-3]['sweep'],trigger=r['sweep'],online=True)
            break
    normal=np.maximum(np.mean(saved[0]['prediction'],axis=0),1e-12)
    multi=[]
    for r in saved:
        trial=np.mean(np.asarray(r['prediction'])/normal,axis=1)
        multi.append(dict(sweep=r['sweep'],likelihood_mean=-float(trial.mean()),
                          likelihood_se=float(trial.std(ddof=1)/np.sqrt(len(trial))),whiteness_mean=r['whiteness_mean']))
    record('S7',choose(multi,tie)[0]['sweep'])
    return result,curve
