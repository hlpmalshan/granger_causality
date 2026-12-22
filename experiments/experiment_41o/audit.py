"""Baseline reproduction and objective-equivalence checks before the new study."""
import hashlib
import json
from pathlib import Path
import pickle
import zlib
from time import perf_counter

import numpy as np

from experiments.experiment_41n import __main__ as prior
from experiments.experiment_41i.report import text_file
from experiments.experiment_41o import structure as st
from src.stats import weighted_relevance41o as s
from src.utils.gp_nonvar_io import checkpoint_load
from src.utils.qshrink38_io import atomic_csv

n,m,j,g=s.n,s.m,s.j,s.g
FRESH=(370540,370541,370542)
THRESHOLDS=dict(stationary_TP_loss=1.,stationary_AP_loss=.03,GC_AUPRC_gain=.02,GC_AUPRC_loss=.02,
                GC_NRMSE_relative_loss=.05,A_relative_loss=.05,Q_relative_error_increase=.05,
                cost_multiplier=2.)


def configure(out, smoke=False):
    source = g.A.native(prior.ROOT)
    if out==source.resolve() or source.resolve() in out.parents or out.resolve()==Path('results').resolve():
        raise ValueError('Use a dedicated 41O directory')
    config,items=prior.configuration(out)
    archived=json.loads((source/'experiment_config.json').read_text())
    digest=g.A.configuration_digest(archived)
    status=json.loads((source/'terminal_status.json').read_text())
    if config!=archived or status!=dict(status='COMPLETED',stage='report',digest=digest):
        raise ValueError('A complete, checksum-matching 41N report and archived configuration are required')
    expected=dict(window_length=1000,step=1000,budget=1500,sweep_budget=1500,n_frequencies=128,
                  self_prior_precision=1.)
    mismatches={key:(config.get(key),value) for key,value in expected.items() if config.get(key)!=value}
    seeds={(x['seed'],x['rho']) for x in items}
    if mismatches or seeds!={(seed,rho) for seed in (370121,370122,370123) for rho in (0.,.95)}:
        raise ValueError(f'Historical design discrepancy: {mismatches}, panel {sorted(seeds)}')
    inventory=prior.prior.previous.prior.parent.h40.legacy.network_inventory()
    used={seed for name,values in inventory.items()
          if name!=out.name and not name.startswith('experiment_41o_') for seed in values}
    if used.intersection(FRESH):
        raise ValueError('An independent confirmation seed is already registered by another experiment')
    files=[*Path('experiments/experiment_41o').glob('*.py'),Path('src/stats/weighted_relevance41o.py')]
    history={str(p):g.A.file_hash(p) for p in (
        source/'experiment_config.json',source/'terminal_status.json',source/'structural_recovery_results.csv',
        source/'temporal_window_manifest.csv',source/'decision_details.json',
        *sorted((source/'artifacts').glob('*_STREAM.sha256.json')),
        *sorted((source/'artifacts').glob('*_PROBE*.sha256.json')),
        *sorted((source/'artifacts').glob('*_STRUCTURE.sha256.json')),
    )}
    return dict(config,parent_n=digest,source_n=str(source),pool_budget=2 if smoke else 1500,
                budget=2 if smoke else 1500,smoke=smoke,confirmation_seeds=list(FRESH),thresholds=THRESHOLDS,
                precision=dict(protected=300.,baseline=600.,groups=20,relief=6000.),
                code={**config['code'],**{str(p):g.A.file_hash(p) for p in files}},
                historical_hashes={**config['historical_hashes'],**history}),items


def residual(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    return float(np.linalg.norm(a-b)/max(1.,np.linalg.norm(b)))


def assert_residual(rows,check,value,tolerance,**meta):
    if not np.isfinite(value) or value>tolerance:
        raise AssertionError(f'{check}: {value} > {tolerance}; {meta}')
    rows.append(dict(meta,check=check,residual=value,tolerance=tolerance,status='PASS'))


def baseline_41m(config,item,checks,records,ablations,step=False):
    archive=Path(config['source_m'])
    label=f'{g.label(item)}_S0'
    digest=config['parent_m']
    record=j.i41.required(archive,digest,label+'_EVIDENCE')
    saved=j.i41.required(archive,digest,label+'_STRUCTURE')
    local=prior.prior.local(config,item)
    pooled=record['pooled'][5]
    if pooled['termination']!='CONVERGED':
        raise ValueError(f'41M pooled archive did not converge for {label}')
    scores={'LOCAL-MAG':local['MAG'],'CONTEXT-MAG-MEAN':np.mean([m.rank(e['MAG']) for e in record['early']],axis=0),
            'POOLED-CONTEXT-MAG':m.rank(np.linalg.norm(j.groups(pooled['a']),axis=-1)[s.OFF])}
    for name,score in scores.items():
        actual=m.allocate(score,20,'BINARY',name)
        old=saved['maps']['S0',5,name,'BINARY']
        assert_residual(checks,'41M exact precision map',residual(actual['map'],old['map']),0.,**item,method=name)
        row=next(r for r in saved['rows'] if r['b']==20 and r['method']==name and r['K_context']==5)
        archived_edges=sorted([r for r in saved['edges'] if r['method']==name and r['K_context']==5],
                              key=lambda r:(r['target'],r['source']))
        assert_residual(checks,'41M archived directed relevance',residual(score,np.array([r['score'] for r in archived_edges])),
                        1e-12,**item,method=name)
        records.append(dict(row,reference='41M',precision_sha256=actual['precision_sha256'],status='REPRODUCED'))
    if not step:
        return
    trials,_,_=j.i41.required(archive,digest,label+'_DATA_CONTEXT')
    bundle=j.h.bundle(config,item)
    param=record['early'][0]['param']
    weighted=s.WeightedFit(trials,param,np.ones(5),config)
    original=m.ContextFit(config,dict(trials=trials,truth=bundle['truth'],param=param),5,'estimated','P1-FIXED')
    original.prior=weighted.prior
    # Replay one update at the actual terminal point and one update from the same initializer.
    checkpoint=checkpoint_load(archive/'restart'/(label+'_POOL5.pkl'),digest)
    raw=zlib.decompress(checkpoint['data'])
    if hashlib.sha256(raw).hexdigest()!=checkpoint['sha256']:
        raise ValueError('Damaged archived pooled checkpoint')
    terminal,history,_=pickle.loads(raw)
    if not terminal['converged'] or history[-1]['iteration']!=pooled['iteration']:
        raise ValueError('41M pooled restart and terminal archive disagree')
    for phase,old in [('initial',original.initial()),('archived terminal',terminal)]:
        a,b=original.step(old,1),weighted.step(old,1)
        for key in ('a','cov','elbo','ll'):
            assert_residual(checks,f'Equal weights at {phase} {key}',residual(a[key],b[key]),1e-10,**item)
    posts=terminal['posts']
    repeated=[*posts,*posts]
    for factor in (.5,.8,.95):
        weights=s.weight_schedule(len(repeated))['ewma'][f'{round(100*factor):03d}']
        began=perf_counter()
        batch=s.weighted_joint(repeated,weights)['stats']
        batch_seconds=perf_counter()-began
        began=perf_counter()
        recurrence=s.fixed_moment_ewma(repeated,factor)
        recurrent_seconds=perf_counter()-began
        for key in g.MOMENTS:
            assert_residual(checks,f'Weighted batch vs recursion {factor} {key}',residual(batch[key],recurrence[key]),1e-12)
        values=np.arange(len(repeated),dtype=float)
        rank=np.mean(values[:5])
        for value in values[5:]:
            rank=factor*rank+(1-factor)*value
        assert_residual(checks,f'Matched rank weight {factor}',residual(rank,weights@values/5),1e-12)
        natural=np.ones(5+len(posts))
        for t in range(5,len(natural)):
            natural[:t]*=factor
        outcomes=[]
        q=np.diag(param['Q'])
        b=param['Theta'].reshape(20,-1)
        for code,candidate in [('matched_mass',weights),('natural_mass',natural)]:
            mean,_,_=j.vb.update(s.weighted_joint(repeated,candidate),b,q,weighted.prior)
            mag=np.linalg.norm(j.groups(mean),axis=-1)[s.OFF]
            selection=m.allocate(mag,20,'BINARY',code)['map']==300
            outcomes.append((mean,selection))
        ablations.append(dict(item,factor=factor,normalized_mass=weights.sum(),natural_mass=natural.sum(),
                              normalized_batch_seconds=batch_seconds,recursive_seconds=recurrent_seconds,
                              conditional_A_relative_difference=residual(outcomes[1][0],outcomes[0][0]),
                              protected_group_overlap=int((outcomes[0][1]&outcomes[1][1]).sum()),
                              scope='archived fixed-posterior diagnostic'))
    one=s.weighted_joint([posts[-1]],[5.])
    a,c,_=j.vb.update(one,param['Theta'].reshape(20,-1),np.diag(param['Q']),weighted.prior)
    a0,c0,_=j.vb.update(posts[-1],param['Theta'].reshape(20,-1),np.diag(param['Q']),weighted.prior/5)
    assert_residual(checks,'Zero-memory scaled prior coefficient',residual(a,a0),1e-11)
    assert_residual(checks,'Zero-memory scaled prior covariance',residual(c,c0/5),1e-11)
    # With matched scaled covariance the variational E-step correction is identical.
    q=np.diag(param['Q'])
    assert_residual(checks,'Zero-memory variational correction in weighted state objective',
                    residual(j.vb.correction(c,q),j.vb.correction(c0/5,q)),1e-11)


def baseline_41n(config,item,scenario,checks,records):
    label=f'{g.label(item)}_{scenario}'
    archived=st.archive_unit(config,label+'_STRUCTURE')
    stream=st.archive_unit(config,label+'_STREAM')
    magnitudes=[st.archive_unit(config,f'{label}_PROBE{start:05d}')['MAG'] for start in range(0,11000,1000)]
    for count in range(6,12):
        stop=count*1000
        scores=s.rank_baselines(magnitudes[:count])
        meta=dict(item,scenario=scenario,window_end=stop)
        truth=np.linalg.norm((1-stream['blend'][stop-1])*stream['base']+
                             stream['blend'][stop-1]*stream['post'],axis=0)[s.OFF]>0
        for name,score in scores.items():
            legacy=s.BASELINES[name]
            original=next(row for row in archived['structure'] if row['window_end']==stop and row['method']==legacy)
            spec=m.allocate(score,20,'BINARY',name)
            published=np.zeros_like(s.OFF)
            for row in archived['assignments']:
                if row['window_end']==stop and row['method']==legacy and row['precision']==300:
                    published[row['target'],row['source']]=True
            metric=m.l.precision_recall(truth,score)[0]
            assert_residual(checks,'41N archived support',residual(spec['map']==300,published),0.,**meta,method=name)
            assert_residual(checks,'41N AUPRC replay',abs(metric-original['AUPRC']),1e-13,**meta,method=name)
            records.append(dict(meta,method=name,AUPRC=metric,TP=int(np.sum(truth&(spec['map'][s.OFF]==300))),
                                current_target_used=name=='LOCAL-MAG' or 'EWMA' in name,
                                reference='41N',status='REPRODUCED',precision_sha256=spec['precision_sha256']))


def run(root,digest,config,items):
    checks,records,ablations=[],[],[]
    for i,item in enumerate(items):
        baseline_41m(config,item,checks,records,ablations,i==0)
        baseline_41n(config,item,'N0',checks,records)
        baseline_41n(config,item,'N2-04',checks,records)
    item=items[0]
    _,stream,probes=st.source(root,digest,config,item,'N2-04')
    if stream['base'].shape!=(5,20,20) or stream['y'].shape!=(11000,40) or len(stream['prehistory'])!=20:
        raise ValueError('Archived stream dimension discrepancy')
    changed=dict(stream,y=stream['y'].copy(),u=stream['u'].copy())
    changed['y'][6000:]+=100
    changed['u'][6000:]-=100
    a=n.window(stream,5000,6000)
    b=n.window(changed,5000,6000)
    param=probes[0]['param']
    a['data']={}
    b['data']={}
    left=s.WeightedFit([a],param,[5.],config).initial()
    right=s.WeightedFit([b],param,[5.],config).initial()
    assert_residual(checks,'Future perturbation posterior moments through target end',
                    residual(left['posts'][0]['stats']['S_XX'],right['posts'][0]['stats']['S_XX']),0.)
    assert_residual(checks,'Future perturbation weighted cross moment',
                    residual(left['posts'][0]['stats']['S_Xx'],right['posts'][0]['stats']['S_Xx']),0.)
    prior_value=np.tile(j.uniform(20,600),(1,5))
    bcoef=param['Theta'].reshape(20,-1)
    q=np.diag(param['Q'])
    maps=[m.allocate(np.linalg.norm(j.groups(j.vb.update(s.weighted_joint(x['posts'],[5.]),bcoef,q,prior_value)[0]),
                                   axis=-1)[s.OFF],20,'BINARY','audit')['map'] for x in (left,right)]
    assert_residual(checks,'Future perturbation exact precision allocation',residual(*maps),0.)
    atomic_csv(checks,root/'numerical_validation.csv')
    atomic_csv(records,root/'baseline_reproduction.csv')
    atomic_csv(ablations,root/'fixed_posterior_normalization_ablation.csv')
    text_file(root/'methodology.md',[
        '# Experiment 41O methodology','',
        '41M uses a shared Gaussian posterior over A, one variational state factor per window, fixed B and diagonal Q '
        'from the first context initializer, and per-window observation geometry and measurement covariance.',
        'For weights w_j, the objective is sum_j w_j times each window’s expected complete-data log likelihood plus '
        'state entropy, minus one Gaussian KL for A. A positive window weight cancels in its coordinate optimization. '
        'The A update uses weighted S_XX and weighted S_Xx transpose minus B times weighted S_XU transpose, '
        'with the inherited rowwise inverse-Q scaling and one fixed prior.',
        'The primary weights sum to five. They start uniformly over the five history windows. EWMA multiplies old weights '
        'by lambda and gives the current window mass 5(1-lambda). The four-history pre-change diagnostic instead uses mass four. '
        'Local MAG and EWMA use the completed target observations; this is data-dependent regularization. Fixed and rolling '
        'context exclude the current target, matching 41N. The oracle has its own cache namespace.',
        'The zero-memory objective is one current window with power weight five at the same shared B and Q. '
        'At a fixed E-step, dividing the prior by five in the unit-weight coefficient solve gives the same mean '
        'and a covariance five times the power-posterior covariance. The local ten-sweep MAG initializer is a different fit.',
        'Full weighted VB resmooths every positively weighted context window at each sweep. '
        'Only aggregation over fixed posterior moments admits the demonstrated exact recursion. '
        'Effective count is a temporal weight diagnostic. The natural-mass sensitivity is a fixed-posterior archived diagnostic.',
        'Practical pooled recipes share one first-history B and Q anchor. After the initial fit, a recipe can warm start '
        'its structural optimization from the preceding checkpoint. The downstream solver always uses the independent '
        'target-only ten-sweep initializer, frozen target B, Q and R, and an immutable precision map. '
        'Exact 41N observations and chronology are reused for archived configurations.',
        'The development selection uses stationary and strength retention, convergence completion, then moderate emerging-edge '
        'gain, persistent and emerging recovery, obsolete removal, dynamic AUPRC and turnover. '
        'The mandatory downstream pilot runs for all methods regardless of this ordering. Thresholds are frozen in the configuration.',
        'Archived confirmation eligibility requires meaningful favorable paired converged effects in a replacement scenario '
        'on at least two network seeds. Independent support requires three fresh paired networks. '
        'Per-stream and per-network effects are reported without treating shared windows or edges as independent replicates.'])
