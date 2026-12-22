"""Candidate generation, observable selection, and post-freeze evaluation."""
import time
from itertools import combinations
from unittest.mock import patch
import numpy as np
from src.stats.step40g_data import GRID,TRAJECTORIES,BASE,REFERENCE,engine,archived,key,token,label,trials,unit
from src.stats.step40g_fit import trajectory,validation_likelihood,update
from src.stats.anchor40f_workflow import refit,score_anchor,initial
from src.stats.trajectory40_fit import spectra
from src.stats.trajectory40_workflow import evaluate
from src.ssm.pm40_moments import smooth
from src.ssm.ov40_innovations import features
from src.ssm import trajectory40_diagnostics as dx
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius

ORACLES={'GC_AUPRC':1,'A_AUPRC':1,'RelErr_A':-1,'GC_NRMSE':-1}
OLD_GRID=(5,10,15,20,30,50)


def inputs(root,cfg,digest,item,guard):
    return [[t['observed'] for t in trials(root,cfg,digest,item,role,guard)] for role in ('train','validation')]


def source_state(root,digest,item,path,r):
    return unit(root,digest,f'STATE_{key(item)}_{path}_{r:03d}')


def c_baseline(root,cfg,digest,item,train,val,guard,progress):
    name=token(dict(item,arm='C'))
    def run():
        with patch.object(engine,'trials',lambda _r,_c,_d,_s,_rho,role,_g:
                          [dict(observed=o) for o in (train if role=='train' else val)]):
            return engine.fit(root,digest,cfg,dict(item,arm='C',scope='CONF'),guard,progress)
    fit=unit(root,digest,'CBASE_'+name,run)
    return unit(root,digest,label(name,fit['selected']['sweep']))['param']


def generate(root,cfg,digest,item,guard,progress):
    train,val=inputs(root,cfg,digest,item,guard)
    phi=[features(v) for v in val]
    name=key(item)
    old=archived(cfg,'SELECT_'+name) if item['scope']=='DEV' else None
    c=old['base'][f'C-{old["C_VAL"]}']['param'] if old else c_baseline(root,cfg,digest,item,train,val,guard,progress)
    pool={}
    for path in TRAJECTORIES:
        unit(root,digest,f'FIT_{name}_{path}',lambda:trajectory(root,cfg,digest,item,path,train[0],val,guard,progress))
        for r in GRID:
            tag=f'{path}_{r:03d}'
            state=source_state(root,digest,item,path,r)
            base=dict(param=state['param'],anchor=r)
            def nuisance():
                if old and path==BASE and r in OLD_GRID:
                    saved=old['base'][f'FWL-{r}']['param']
                    if all(np.array_equal(saved[k],base['param'][k]) for k in saved):
                        return dict(old['refit'][f'FWL-{r}'],source='VERIFIED_40F')
                return dict(refit(root,cfg,digest,f'REFIT_{name}_{tag}',base,train[0],val,phi,guard,progress),source='40G')
            result=unit(root,digest,f'NUISANCE_{name}_{tag}',nuisance)
            np.testing.assert_array_equal(result['param']['A'],base['param']['A'])
            if (not np.isfinite(result['score']['likelihood_mean']) or
                    not all(np.isfinite(v).all() for v in result['param'].values()) or
                    var_companion_spectral_radius(result['param']['A'])>=.995):
                raise ValueError('Nonfinite or unstable refitted anchor')
            def observable():
                raw,_=validation_likelihood(base['param'],val,cfg,guard)
                post,blocks=validation_likelihood(result['param'],val,cfg,guard,blocks=True)
                np.testing.assert_allclose(np.mean(post),result['score']['likelihood_mean'],rtol=1e-12,atol=1e-12)
                return dict(trial_pre=raw,trial_post=post,blocks_post=blocks,path=path,anchor=r,
                            displacement=state['displacement'],calls=state['calls'],wall=state['wall'],
                            refit_wall=result['runtime'])
            pool[tag]=unit(root,digest,f'SCORES_{name}_{tag}',observable)
    return dict(pool=pool,c_param=c,old_reference_sweep=old['FWL_REFIT_VAL'] if old else None)


def best(pool,field='trial_post'):
    return max(pool,key=lambda k:(np.mean(pool[k][field]),-pool[k]['anchor'],-pool[k]['displacement'],k))


def one_se(pool,multiplier=1.,blocks=False):
    winner=best(pool)
    field='blocks_post' if blocks else 'trial_post'
    eligible=[]
    for k,v in pool.items():
        diff=np.asarray(pool[winner][field])-np.asarray(v[field])
        if blocks:
            # Sensitivity uses contiguous paired blocks and accounts for trial
            # clustering with an additive between-trial variance component.
            within=np.var(diff,axis=1,ddof=1).sum()/(diff.shape[0]**2*diff.shape[1])
            between=np.var(diff.mean(axis=1),ddof=1)/diff.shape[0]
            se=np.sqrt(within+between)
        else:
            se=diff.std(ddof=1)/np.sqrt(len(diff))
        if diff.mean()<=multiplier*se+1e-14:
            eligible.append(k)
    tie=lambda k:(pool[k]['anchor'],pool[k]['calls'],pool[k]['displacement'],k)
    return min(eligible,key=tie)


def saturation(pool,settings):
    ordered=sorted(pool,key=lambda k:pool[k]['anchor'])
    means=np.array([np.mean(pool[k]['trial_post']) for k in ordered])
    span=np.ptp(means);tolerance=max(1e-10,settings['tolerance_fraction']*span)
    incumbent=0;patience=0
    for j in range(1,len(ordered)):
        if means[j]>means[incumbent]+tolerance:
            incumbent=j;patience=0
        else:
            patience+=1
            if patience>=settings['patience']:
                break
    return ordered[incumbent]


def choices(pool,settings=None):
    groups={path:{k:v for k,v in pool.items() if v['path']==path} for path in TRAJECTORIES}
    fixed={k:v for k,v in pool.items() if v['path']!='LINESEARCH'}
    b=groups[BASE];a=groups['LINESEARCH']
    out={'FWL-10-REFIT':f'{BASE}_010','FWL-REFIT-VAL':best({k:v for k,v in b.items() if v['anchor'] in OLD_GRID}),
         'FWL-ONE-SE':one_se(b),'FWL-ETA-VAL':best(fixed),'FWL-ETA-ONE-SE':one_se(fixed),
         'FWL-EXPANDED-VAL':best(pool),'FWL-LINESEARCH-VAL':best(a),'FWL-LINESEARCH-ONE-SE':one_se(a)}
    if settings is not None:
        out['FWL-SATURATION']=saturation(b,settings)
    for path,rows in groups.items():
        out[f'{path}_PRE']=best(rows,'trial_pre')
        out[f'{path}_POST']=best(rows)
        for m in (.5,1.,2.):
            out[f'{path}_1SE_{m}']=one_se(rows,m)
        out[f'{path}_1SE_BLOCK']=one_se(rows,blocks=True)
    return out


def evaluate_case(root,cfg,digest,item,guard,progress):
    name=key(item);freeze=unit(root,digest,item['scope']+'_FREEZE')
    if not freeze or name not in freeze['choices']:
        raise ValueError('Recovery requires the stage selection freeze')
    gen=unit(root,digest,'GENERATE_'+name)
    train=trials(root,cfg,digest,item,'train',guard)[0]
    val,test=[trials(root,cfg,digest,item,r,guard) for r in ('validation','test')]
    truth=train['data']; true_gc=spectra(truth,cfg)
    features_rows=[];refit_features=[];steps=[];targets=[];anchors=[];details={};path_states={}
    for path in TRAJECTORIES:
        previous=None
        for r in range(51):
            st=source_state(root,digest,item,path,r)
            meta=dict(item,path=path,sweep=r)
            features_rows.append(dict(meta,feature_time='post_update_before_next_action',**st['observable'],
                posterior_covariance_trace=st['posterior_covariance_trace'],
                cumulative_A=st['displacement'],E_calls=st['calls'],wall_seconds=st['wall'],
                **{'previous_'+k:v for k,v in st['step'].items()}))
            if r:
                steps.append(dict(meta,from_sweep=r-1,to_sweep=r,**st['step']))
            gc=spectra(st['param'],cfg)
            target=evaluate(st['param'],st['state_mean'],gc,truth,true_gc)
            targets.append(dict(meta,**target))
            if previous is not None:
                targets[-2]['next_GC_AUPRC_gain']=target['GC_AUPRC']-previous
            previous=target['GC_AUPRC']
            if r in GRID or r==0:
                path_states[path,r]=(st,gc)
        for r in (0,)+GRID:
            tag=f'{path}_{r:03d}';st,_=path_states[path,r]
            ref=unit(root,digest,f'NUISANCE_{name}_{tag}') if r else None
            for phase,p in [('PRE',st)]+([('POST',ref)] if ref else []):
                progress(f'{name} {tag} {phase} scoring')
                v=unit(root,digest,f'METRICS_{name}_{tag}_{phase}',lambda:score_anchor(cfg,p,train,val,test,guard))
                row=dict(item,tag=tag,path=path,anchor=r,phase=phase,**v,
                    cumulative_A=st['displacement'],E_calls=st['calls']+(ref['refit_sweeps']+1 if phase=='POST' else 0),
                    recurrent_wall_seconds=st['wall'],runtime_seconds=st['wall']+(ref['runtime'] if phase=='POST' else 0),
                    A_unchanged=ref['A_unchanged'] if phase=='POST' else None,
                    converged=ref['converged'] if phase=='POST' else None)
                if r:
                    val_key='trial_post' if phase=='POST' else 'trial_pre'
                    np.testing.assert_allclose(v['validation_likelihood'],np.mean(gen['pool'][tag][val_key]),rtol=1e-12,atol=1e-12)
                    row['validation_likelihood']=float(np.mean(gen['pool'][tag][val_key]))
                if phase=='POST':
                    observable={k:x for k,x in v.items() if k.startswith(('validation_','train_'))}
                    refit_features.append(dict(item,path=path,sweep=r,feature_time='post_refinement',
                        refinement_sweeps=ref['refit_sweeps'],**observable))
                anchors.append(row);details[tag,phase]=row
    c=unit(root,digest,f'METRICS_{name}_C',lambda:score_anchor(cfg,dict(param=gen['c_param']),train,val,test,guard))
    arms=[dict(item,**c,method='C-VAL')]
    for method,tag in freeze['choices'][name].items():
        arms.append(dict(details[tag,'PRE' if method.endswith('_PRE') else 'POST'],method=method))
    arms.append(dict(details[freeze['choices'][name]['FWL-EXPANDED-VAL'],'PRE'],method='FWL-EXPANDED-VAL-PRE'))
    if item['scope']=='DEV':
        saved=archived(cfg,'EVAL_'+name)
        row=next(r for r in saved['arms'] if r['method']=='FWL-REFIT-VAL')
        arms.append(dict(row,scope=item['scope'],method='40F-ARCHIVED-FWL-REFIT-VAL'))
    oracles=[]
    for family in (*TRAJECTORIES,'FIXED_GRID','EXPANDED'):
        sub=[v for (tag,p),v in details.items() if p=='POST' and
             (v['path']==family or family=='EXPANDED' or family=='FIXED_GRID' and v['path']!='LINESEARCH')]
        for metric,direction in ORACLES.items():
            win=max(sub,key=lambda x:(direction*x[metric],-x['anchor'],x['path']))
            oracles.append(dict(item,family=family,metric=metric,winner=win['tag'],value=win[metric]))
            if metric=='GC_AUPRC' and family in (BASE,'EXPANDED'):
                method='FWL-FIXED-ETA-ORACLE' if family==BASE else 'FWL-ETA-ORACLE'
                arms.append(dict(win,method=method))
    similarity=[]
    for a,b in combinations(TRAJECTORIES,2):
        for r in GRID:
            left,g=path_states[a,r]
            for budget,field in [('sweep',None),('displacement','displacement'),('E_calls','calls'),('runtime','wall')]:
                if field is not None and not (path_states[b,0][0][field]<=left[field]<=path_states[b,50][0][field]):
                    continue
                s=r if field is None else min((0,)+GRID,key=lambda t:abs(path_states[b,t][0][field]-left[field]))
                right,h=path_states[b,s]
                similarity.append(dict(item,left=a,right=b,left_sweep=r,right_sweep=s,match=budget,
                    A_distance=dx.relative(left['param']['A'],right['param']['A']),
                    edge_rank=dx.rank(dx.edge_scores(left['param']['A']),dx.edge_scores(right['param']['A'])),
                    GC_distance=dx.relative(g,h,dx.EPS),left_budget=left[field] if field else r,right_budget=right[field] if field else s,
                    GC_AUPRC_difference=details[f'{a}_{r:03d}','PRE']['GC_AUPRC']-details[f'{b}_{s:03d}','PRE']['GC_AUPRC']))
    refinement=[]
    for tag,v in gen['pool'].items():
        p=unit(root,digest,f'NUISANCE_{name}_{tag}')
        refinement.extend(dict(item,tag=tag,final_sweep=p['refit_sweeps'],converged=p['converged'],source=p['source'],
                               selected=s['sweep']==p['score']['sweep'],**s) for s in p['scores'])
    return dict(item=item,features=features_rows,refit_features=refit_features,steps=steps,targets=targets,anchors=anchors,arms=arms,
                oracles=oracles,similarity=similarity,refinement=refinement)


def preflight(root,cfg,digest,guard,progress):
    from src.stats.step40g_data import SOURCE
    from src.stats.anchor40f_workflow import fixed_A_update
    import pandas as pd
    import psutil
    item=dict(seed=cfg['development_seeds'][0],rho=.95,start=0,scope='DEV',penalty=.012)
    name=key(item);train,val=inputs(root,cfg,digest,item,guard)
    old=archived(cfg,'SELECT_'+name)
    source=archived(cfg,'EVAL_'+name)
    recorded=pd.read_csv(SOURCE/'method_metrics.csv')
    recorded=recorded[(recorded.scope=='CONF')&(recorded.seed==item['seed'])&(recorded.rho==item['rho'])&(recorded.start==item['start'])]
    assert len(source['arms'])==len(recorded)
    for row in source['arms']:
        csv_row=recorded[recorded.method==row['method']].iloc[0]
        for k in ORACLES:
            np.testing.assert_allclose(csv_row[k],row[k],rtol=1e-12,atol=1e-12)
    original=max(OLD_GRID,key=lambda r:(old['post_likelihood'][r],-r))
    assert original==old['FWL_REFIT_VAL']
    # Reproduce the exact 40F sweep path without scoring all intermediate
    # states, then compare the first saved production anchor.
    p=initial(root,digest,item);post=smooth(train[0],p,guard)
    timings={};probes={}
    for path in TRAJECTORIES:
        start=time.perf_counter()
        got,_,_,d,_=update(train[0],p,post,path,cfg,guard)
        timings[path]=time.perf_counter()-start;probes[path]=d
        if path==BASE:
            expected=engine.full_sweep(train[0],p,post,'FWL',cfg['numerical'],guard)[0]
            for k in p:
                np.testing.assert_array_equal(got[k],expected[k])
        if path=='LINESEARCH':
            assert d['surrogate_improvement']>=cfg['armijo']*d['accepted_A_norm']**2-1e-12
        progress('Audited '+path)
    for _ in range(5):
        p,post,_,_,_=update(train[0],p,post,BASE,cfg,guard)
    for k in p:
        np.testing.assert_allclose(p[k],old['base']['FWL-5']['param'][k],rtol=1e-8,atol=1e-10)
    fixed,_=fixed_A_update(train[0],p,post,guard)
    np.testing.assert_array_equal(fixed['A'],p['A'])
    try:
        trials(root,cfg,digest,item,'test',guard)
    except ValueError as error:
        assert 'test access' in str(error)
    else:
        raise AssertionError('Test gate opened early')
    raw,blocks=validation_likelihood(p,val,cfg,guard,blocks=True)
    np.testing.assert_allclose(np.mean(blocks,axis=1),raw,rtol=1e-12,atol=1e-12)
    fixture={str(r):dict(anchor=r,trial_post=[1.,1.,1.],blocks_post=[[1.]*10]*3,displacement=r,calls=r,wall=r,refit_wall=0.)
             for r in GRID}
    assert one_se(fixture)==one_se(fixture,blocks=True)=='3'
    usage=psutil.Process().memory_info()
    return dict(passed=True,reference40f_selection=original,reference40f_csv_reproduced=True,
        baseline_exact_single_step=True,baseline_archived_sweep_5_verified=True,frozen_A=True,
        locked_test=True,one_se_block_verified=True,step_diagnostics=probes,recurrent_seconds=timings,
        worker_peak_RSS=getattr(usage,'peak_wset',usage.rss))
