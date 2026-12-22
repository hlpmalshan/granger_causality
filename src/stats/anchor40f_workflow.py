"""Observable fitting and post-freeze evaluation for 40F."""
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from src.stats.anchor40f_data import ANCHORS,C_EARLY,legacy,historical,key,trials,unit,token,label
from src.stats.trajectory40_fit import fixed_A_update,summary,spectra
from src.stats.trajectory40_workflow import evaluate
from src.ssm.pm40_moments import smooth
from src.ssm.pm40_initialization import for_stage
from src.ssm.ov40_innovations import features,score
from src.ssm.fwl40_moments import profile,geometry
from src.ssm import trajectory40_diagnostics as dx
from src.stats.ov40_selection import choose
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model


def initial(root,digest,item):
    return for_stage(unit(root,digest,'STARTS')['starts'],'II',item['start'])


def observations(root,cfg,digest,item,guard):
    return tuple([t['observed'] for t in trials(root,cfg,digest,item,role,guard)]
                 for role in ('train','validation'))


def start_state(path,digest,identity,param,train,guard):
    if path.with_suffix('.pkl.model.json').exists():
        state=load_model(path,digest)
        if state.identity!=identity:
            raise ValueError('40F checkpoint identity changed')
        return state
    return SimpleNamespace(identity=identity,param=param,post=smooth(train,param,guard),sweep=0,history_=[],
                           fit_wall_seconds_=0.,fit_CPU_seconds_=0.,streak=0,scored=[])


def commit(state,old_time,old_cpu,path,digest):
    state.history_.append(state.sweep)
    state.fit_wall_seconds_+=time.perf_counter()-old_time
    state.fit_CPU_seconds_+=time.process_time()-old_cpu
    save_model(state,path,digest)


def fwl_anchors(root,cfg,digest,item,train,guard,progress):
    name=token(dict(item,arm='FWL'))
    path=root/'checkpoints'/(name+'.pkl')
    state=start_state(path,digest,dict(item,kind='FWL'),initial(root,digest,item),train,guard)
    for r in range(state.sweep,max(ANCHORS)+1):
        if state.sweep!=r:
            start,cpu=time.perf_counter(),time.process_time()
            param,post,_,_=legacy.engine.full_sweep(train,state.param,state.post,'FWL',cfg['numerical'],guard)
            state.param,state.post,state.sweep=param,post,r
            commit(state,start,cpu,path,digest)
        if r in ANCHORS:
            unit(root,digest,label(name,r),lambda:dict(param=state.param,runtime=state.fit_wall_seconds_))
        progress(f'{name} FWL sweep {r}/50')


def sources(root,cfg,digest,item,train,val,guard,progress):
    dev=item['scope']=='DEV'
    c=token(dict(item,arm='C'))
    f=token(dict(item,arm='FWL'))
    if dev:
        archive_fits={arm:historical(cfg,'FIT_'+name) for arm,name in [('C',c),('FWL',f)]}
        c_val=archive_fits['C']['baseline']
        lookup=lambda name:historical(cfg,name)
    else:
        def c_fit():
            # Expose exclusively the observed input records to the reused 40C fit.
            def observed_trials(_root,_cfg,_digest,_s,_r,role,_guard):
                return [dict(observed=v) for v in (train if role=='train' else val)]
            with patch.object(legacy.engine,'trials',observed_trials):
                return legacy.engine.fit(root,digest,cfg,dict(item,arm='C',scope='CONF'),guard,progress)
        c_val=unit(root,digest,'CBASE_'+c,c_fit)['selected']['sweep']
        unit(root,digest,'FWL_GENERATED_'+f,lambda:fwl_anchors(root,cfg,digest,item,train[0],guard,progress) or True)
        lookup=lambda name:unit(root,digest,name)
    result={}
    for arm,r in [('C',C_EARLY),('C',c_val)]+[('FWL',r) for r in ANCHORS]:
        cp=lookup(label(c if arm=='C' else f,r))
        if cp is None:
            raise ValueError(f'Missing {arm} sweep {r}')
        runtime=sum(row['update_wall_seconds'] for row in archive_fits[arm]['history'][:r]) if dev else cp.get('runtime')
        result[f'{arm}-{r}']=dict(param=cp['param'],runtime=runtime,arm=arm,anchor=r)
    return result,c_val


def refit(root,cfg,digest,name,anchor,train,val,phi,guard,progress):
    path=root/'checkpoints'/(name+'.pkl')
    state=start_state(path,digest,dict(name=name,anchor=anchor['anchor']),anchor['param'],train,guard)
    A=anchor['param']['A']
    np.testing.assert_array_equal(state.param['A'],A)
    limit=cfg['nuisance_limit']
    while True:
        r=state.sweep
        if (r%5==0 or state.streak>=3) and (not state.scored or state.scored[-1][0]['sweep']!=r):
            rows=[score(v,state.param,f,guard) for v,f in zip(val,phi)]
            state.scored.append((summary(r,rows),state.param))
        if r>=limit or state.streak>=3:
            break
        start,cpu=time.perf_counter(),time.process_time()
        new,post=fixed_A_update(train,state.param,state.post,guard)
        np.testing.assert_array_equal(new['A'],A)
        stable=all(dx.relative(new[k],state.param[k])<cfg['nuisance_tolerance'] for k in ('Theta','Q'))
        state.streak=state.streak+1 if stable else 0
        state.param,state.post,state.sweep=new,post,r+1
        commit(state,start,cpu,path,digest)
        progress(f'{name} nuisance {state.sweep}/{limit}')
    chosen=choose([row for row,_ in state.scored],cfg['whiteness_tie'])[0]
    p=next(param for row,param in state.scored if row is chosen)
    np.testing.assert_array_equal(p['A'],A)
    return dict(param=p,score=chosen,unrefitted_score=state.scored[0][0],refit_sweeps=state.sweep,
                converged=state.streak>=3,runtime=state.fit_wall_seconds_,A_unchanged=True,
                scores=[s for s,_ in state.scored])


def select_anchor(rows):
    if set(rows)!=set(ANCHORS) or any(not np.isfinite(v) for v in rows.values()):
        raise ValueError('Anchor selection requires six finite observable likelihoods')
    return max(rows,key=lambda r:(rows[r],-r))


def select(root,cfg,digest,item,guard,progress):
    train,val=observations(root,cfg,digest,item,guard)
    cp,c_val=sources(root,cfg,digest,item,train,val,guard,progress)
    phi=[features(v) for v in val]
    out={}
    for k,base in cp.items():
        if base['arm']=='C' and base['anchor']!=C_EARLY:
            continue
        name=f'NUISANCE_{key(item)}_{k}'
        out[k]=unit(root,digest,name,lambda:refit(root,cfg,digest,name,base,train[0],val,phi,guard,progress))
    pre={r:out[f'FWL-{r}']['unrefitted_score']['likelihood_mean'] for r in ANCHORS}
    post={r:out[f'FWL-{r}']['score']['likelihood_mean'] for r in ANCHORS}
    return dict(C_VAL=c_val,FWL_VAL=select_anchor(pre),FWL_REFIT_VAL=select_anchor(post),
                pre_likelihood=pre,post_likelihood=post,base=cp,refit=out)


def score_anchor(cfg,base,train,val,test,guard):
    param=base['param']
    post=smooth(train['observed'],param,guard)
    truth=train['data']
    gc=spectra(param,cfg)
    row=evaluate(param,post['state_mean'],gc,truth,spectra(truth,cfg))
    error=param['A']-truth['A']
    row['self_AR_RMSE']=float(np.sqrt(np.mean(np.diagonal(error,axis1=1,axis2=2)**2)))
    m=post['moments']
    row.update(geometry(m,profile(m)))
    for role,trials_ in [('train',[train]),('validation',val),('test',test)]:
        scores=[];latent_errors=[]
        for sample in trials_:
            obs=sample['observed']
            result=dx.validation(obs,param,features(obs),guard,return_latent=role=='test')
            if role=='test':
                result,latent=result
                x=sample['data']['x']
                latent_errors.append(dx.norm(latent-x)**2/max(dx.norm(x-x.mean(axis=0))**2,dx.EPS))
            scores.append(result)
        ll=np.asarray([v['likelihood_per_time'] for v in scores])
        row.update({role+'_likelihood':float(ll.mean()),role+'_whiteness':float(np.mean([v['whiteness'] for v in scores])),
                    role+'_likelihood_trials':ll.tolist(),role+'_likelihood_SE':float(ll.std(ddof=1)/np.sqrt(len(ll))) if len(ll)>1 else None})
        for h in dx.HORIZONS:
            for metric in ('prediction_NMSE','prediction_NLL'):
                row[f'{role}_{metric}_h{h}']=float(np.mean([v['prediction'][h][metric] for v in scores]))
        if role=='test':
            row['test_state_NMSE']=float(np.mean(latent_errors))
    return row


def assess(root,cfg,digest,item,guard,progress):
    ident=key(item)
    selection=unit(root,digest,'SELECT_'+ident)
    freeze=unit(root,digest,item['scope']+'_FREEZE')
    fields=('C_VAL','FWL_VAL','FWL_REFIT_VAL')
    if not freeze or len(freeze['choices'])!=18 or freeze['choices'].get(ident)!={k:selection[k] for k in fields}:
        raise ValueError('Recovery scoring requires frozen observable choices')
    train=trials(root,cfg,digest,item,'train',guard)[0]
    val=trials(root,cfg,digest,item,'validation',guard)
    test=trials(root,cfg,digest,item,'test',guard)
    rows={}
    for phase,inputs in [('PRE',selection['base']),('POST',selection['refit'])]:
        for k,v in inputs.items():
            progress(f'{ident} {phase} {k} held-out scoring')
            base=selection['base'][k]
            post=phase=='POST'
            result=unit(root,digest,f'METRICS_{ident}_{phase}_{k}',lambda:score_anchor(cfg,v,train,val,test,guard))
            if post or k in selection['refit']:
                expected=v['score'] if post else selection['refit'][k]['unrefitted_score']
                np.testing.assert_allclose(result['validation_likelihood'],expected['likelihood_mean'],rtol=1e-12,atol=1e-12)
                result=dict(result,validation_likelihood_recomputed=result['validation_likelihood'],
                            validation_likelihood=expected['likelihood_mean'])
            rows[phase,k]=dict(item,phase=phase,arm=base['arm'],anchor=base['anchor'],runtime_seconds=v['runtime'],
                refinement_sweeps=v['refit_sweeps'] if post else 0,converged=v['converged'] if post else None,
                A_unchanged=bool(v['A_unchanged']) if post else None,**result)
    oracle=max(ANCHORS,key=lambda r:(rows['POST',f'FWL-{r}']['GC_AUPRC'],-r))
    chosen=selection['FWL_REFIT_VAL']
    arms={'C-VAL':('PRE',f'C-{selection["C_VAL"]}'),'C-EARLY-REFIT':('POST',f'C-{C_EARLY}'),
          'FWL-VAL':('PRE',f'FWL-{selection["FWL_VAL"]}'),'FWL-10-REFIT':('POST','FWL-10'),
          'FWL-REFIT-VAL':('POST',f'FWL-{chosen}'),'FWL-REFIT-ORACLE':('POST',f'FWL-{oracle}'),
          'FWL-SELECTED-PRE':('PRE',f'FWL-{chosen}')}
    return dict(anchors=list(rows.values()),arms=[dict(rows[index],method=method) for method,index in arms.items()],
                oracle=oracle,selected=chosen,pre_selected=selection['FWL_VAL'])


def preflight(root,cfg,digest,guard,progress):
    seed=cfg['development_seeds'][0]
    item=dict(seed=seed,rho=.95,start=0,scope='DEV',penalty=.012)
    train,val=observations(root,cfg,digest,item,guard); obs=train[0]
    checks={}
    for arm in ('C','FWL'):
        name=token(dict(item,arm=arm))
        cp=historical(cfg,label(name,10));next_cp=historical(cfg,label(name,11))
        posterior=smooth(obs,cp['param'],guard)
        start=time.perf_counter()
        param,updated,_,_=legacy.engine.full_sweep(obs,cp['param'],posterior,arm,cfg['numerical'],guard)
        errors={k:dx.relative(param[k],next_cp['param'][k]) for k in param}
        assert max(errors.values())<1e-8
        checks[arm]=dict(relative_difference=errors,seconds=time.perf_counter()-start)
    cp=historical(cfg,label(name,10))
    new,post=fixed_A_update(obs,cp['param'],smooth(obs,cp['param'],guard),guard)
    archived=historical(cfg,f'{name}_REFINE_001')
    for k in new:
        np.testing.assert_allclose(new[k],archived['param'][k],rtol=1e-8,atol=1e-10)
    np.testing.assert_array_equal(new['A'],cp['param']['A'])
    phi=[features(v) for v in val]
    probe=dict(param=cp['param'],anchor=10)
    start=time.perf_counter()
    pilot=refit(root,dict(cfg,nuisance_limit=5),digest,'FIXED_A_PILOT',probe,obs,val,phi,guard,progress)
    resumed=refit(root,dict(cfg,nuisance_limit=5),digest,'FIXED_A_PILOT',probe,obs,val,phi,guard,progress)
    assert resumed['score']==pilot['score']
    for k in pilot['param']:
        np.testing.assert_array_equal(pilot['param'][k],resumed['param'][k])
    dx_score=dx.validation(val[0],pilot['param'],phi[0],guard)
    old=score(val[0],pilot['param'],phi[0],guard)
    for k in ('likelihood_per_time','whiteness'):
        np.testing.assert_allclose(dx_score[k],old[k],rtol=1e-12,atol=1e-12)
    assert select_anchor({r:0. for r in ANCHORS})==5
    try:
        trials(root,cfg,digest,item,'test',guard)
    except ValueError as error:
        assert 'Test access' in str(error)
    else:
        raise ValueError('40F test gate opened early')
    fresh=unit(root,digest,'NETWORKS')['seeds']
    assert not set(fresh)&set(cfg['development_seeds'])
    return dict(passed=True,replay=checks,fixed_A_update_matches_40E=True,A_unchanged=True,
                resume_verified=True,test_gate=True,selection_tie_verified=True,
                prospective_seeds=fresh,pilot_seconds=time.perf_counter()-start)
