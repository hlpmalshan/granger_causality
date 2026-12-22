"""Independent context evidence with the historical target-only Full VB model."""
from time import perf_counter

import numpy as np
from scipy.stats import rankdata, spearmanr

from src.stats import relevance41l as l
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.utils.qshrink38_io import unit

k,j=l.k,l.j
OFF=k.off_diagonal(20)
SCENARIOS=('S0','S1-MODERATE','S1-SUBSTANTIAL','S2-04','S2-08')
COUNTS=(1,2,5)
ALPHAS=(0.,.25,.5,.75,1.)


def context_set(bundle,config,item,scenario):
    truth=bundle['truth']
    active=truth['mask']&OFF
    metadata=[]
    if scenario=='S0':
        return bundle['trials'][1:6],active,metadata
    altered=[]
    index=SCENARIOS.index(scenario)
    for c in range(1,6):
        for attempt in range(50):
            entropy=[411301,item['seed'],index,0 if scenario.startswith('S2') else c,attempt]
            seed=int(np.random.SeedSequence(entropy).generate_state(1)[0])
            rng=np.random.default_rng(seed)
            A=truth['A'].copy()
            mask=active.copy()
            if scenario.startswith('S1'):
                width=.25 if index==1 else .5
                factors=rng.uniform(1-width,1+width,active.sum())
                A[:,active]*=factors
            else:
                n=int(scenario[-2:])
                drop,add=k.nested(active,seed)
                old,new=tuple(drop[:n].T),tuple(add[:n].T)
                A[:,new[0],new[1]]=A[:,old[0],old[1]]
                A[:,old[0],old[1]]=0.
                mask[old]=False
                mask[new]=True
            radius=var_companion_spectral_radius(A)
            if radius<1:
                break
        else:
            raise ValueError(f'No stable {scenario} context at {j.g.label(item)}')
        assert np.array_equal(np.linalg.norm(A,axis=0)[OFF]>0,mask[OFF])
        model=dict(truth,A=A,mask=mask)
        trial=j.g.sim_trial(model,config['initializer'],item,c+1,411310+index)
        obs=j.g.A.observed_inputs(trial['data'])
        trial.update(observed=obs,phi=j.g.A.features(obs))
        trial['manifest'].update(y_sha256=j.array_hash(obs['y']),A_sha256=j.array_hash(A))
        altered.append(trial)
        metadata.append(dict(item,scenario=scenario,trial=c+1,dynamics_seed=seed,rejected_attempts=attempt,
                             spectral_radius=radius,overlap=int((mask&active).sum()),
                             relative_coefficient_change=j.g.previous.relative(A,truth['A']),
                             active_groups=int(mask.sum()),A_sha256=j.array_hash(A)))
    return altered,mask,metadata


def context_initial(trial,config):
    """Inputs here contain only the context window and shared observation model."""
    began=perf_counter()
    param=j.sweep10(trial['observed'],config,lambda _:None)
    a=np.hstack(param['A'])
    b=param['Theta'].reshape(20,-1)
    q=np.diag(param['Q'])
    post=j.g.state_list([trial],b,a,q,None,False)[0]
    prior=np.tile(j.uniform(20,100),(1,5))
    _,cov,_=j.vb.update(post,b,q,prior)
    uq,_,_=l.uncertainty_norm(a,cov)
    gram=post['stats']['S_XX']
    columns=l.greedy.columns(5,20)
    inverse=np.linalg.solve(gram,np.eye(len(gram)))
    conditional=np.array([np.linalg.eigvalsh(np.linalg.solve(inverse[np.ix_(ids,ids)],np.eye(5)))[0]
                          for ids in columns])
    coherence,_=l.geom.block_pairs(gram,columns,l.greedy.TOL)
    return dict(param=param,MAG=np.linalg.norm(j.groups(a),axis=-1)[OFF],UQ=uq[OFF],cov=cov,
                information=np.diag(gram).reshape(5,20).mean(axis=0),conditional=conditional,coherence=coherence,
                seconds=perf_counter()-began)


class ContextFit(j.h.Fit):
    def recovery(self,a):
        return {}


def pooled(root,digest,config,item,scenario,trials,truth,param,n,budget):
    model=ContextFit(config,dict(trials=trials,truth=truth,param=param),n,'estimated','P1-FIXED')
    model.prior=np.tile(j.uniform(20,600),(1,5))
    model.spec={'precision_sha256':j.array_hash(model.prior)}
    name=f'{j.g.label(item)}_{scenario}_POOL{n}'
    state,rows,seconds=k.rolling_fit(root,digest,model,name,budget,lambda _:None,config['block'])
    uq,_,_=l.uncertainty_norm(state['a'],state['cov'])
    return dict(MAG=np.linalg.norm(j.groups(state['a']),axis=-1)[OFF],UQ=uq[OFF],
                a=state['a'],cov=state['cov'],seconds=seconds,iteration=rows[-1]['iteration'],
                termination='CONVERGED' if state['converged'] else 'BUDGET_LIMIT')


def context_job(root,digest,config,item,scenario,smoke=False,prospective=False):
    j.g.A.verify_threads()
    bundle=j.load_data(root,digest,config,item)
    name=f'{j.g.label(item)}_{scenario}'
    trials,mask,network=unit(root,digest,name+'_DATA_CONTEXT',lambda:context_set(bundle,config,item,scenario))
    excluded={bundle['trials'][i]['manifest']['y_sha256'] for i in (0,6)}
    hashes=[trial['manifest']['y_sha256'] for trial in trials]
    if set(hashes)&excluded or len(set(hashes))!=5:
        raise ValueError('Context, target and held-out observations must be independent.')
    early=[unit(root,digest,f'{name}_INIT{i}',lambda:context_initial(trial,config))
           for i,trial in enumerate(trials[:2] if smoke else trials,1)]
    counts=(2,) if smoke else (2,5) if scenario=='S0' or prospective else (5,) if item['seed']==370121 else ()
    shared={}
    for n in counts:
        shared[n]=unit(root,digest,f'{name}_POOL{n}_DONE',
                        lambda:pooled(root,digest,config,item,scenario,trials,bundle['truth'],
                                      early[0]['param'],n,2 if smoke else config['budget']))
    return dict(item=item,scenario=scenario,mask=mask,network=network,early=early,pooled=shared,
                trials=[trial['manifest'] for trial in trials])


def context_unit(root,digest,config,item,scenario,smoke):
    return unit(root,digest,f'{j.g.label(item)}_{scenario}_EVIDENCE',
                lambda:context_job(root,digest,config,item,scenario,smoke))


def rank(values):
    return (rankdata(values,method='average')-1)/(len(values)-1)


def reserve(context,local,quota,local_first=False):
    ctx,loc=l.order(context),l.order(local)
    first,second,n=(loc,ctx,20-quota) if local_first else (ctx,loc,quota)
    selected=list(first[:n])
    chosen=set(selected)
    selected.extend([i for i in second if i not in chosen][:20-n])
    chosen=set(selected)
    selected.extend(i for i in l.order((context+local)/2) if i not in chosen)
    result=np.empty(len(local))
    result[selected]=np.arange(len(local),0,-1)
    return result


def evidence(local,record,n,mismatch,item,scenario):
    early=record['early'][:n]
    mag=np.stack([rank(x['MAG']) for x in early])
    uq=np.stack([rank(x['UQ']) for x in early])
    avg=mag.mean(axis=0)
    out={'CONTEXT-MAG-MEAN':avg,'CONTEXT-UQ-MEAN':uq.mean(axis=0)}
    for budget in (10,20,40):
        hits=np.zeros_like(mag)
        for i,row in enumerate(mag):
            hits[i,l.order(row)[:budget]]=1
        out[f'CONTEXT-PERSISTENCE-B{budget}']=hits.mean(axis=0)+avg/(2*n)
    pooled_result=record['pooled'].get(n)
    if pooled_result and pooled_result['termination']=='CONVERGED':
        out.update({f'POOLED-CONTEXT-{channel}':rank(pooled_result[channel]) for channel in ('MAG','UQ')})
    for alpha in ALPHAS:
        for label in ('MAG','UQ') if scenario=='S0' else ('MAG',):
            out[f'{label}-FUSION-{int(100*alpha):03d}']=(1-alpha)*rank(local[label])+alpha*out[f'CONTEXT-{label}-MEAN']
    for quota in (5,10,15):
        out[f'RESERVE-C{quota}-L{20-quota}']=reserve(avg,local['MAG'],quota)
    out['LOCAL-FIRST-C10-L10']=reserve(avg,local['MAG'],10,True)
    rng=np.random.default_rng(np.random.SeedSequence([411330,item['seed'],n]))
    reshuffled=np.zeros((20,20))
    reshuffled[OFF]=avg
    for i,row in enumerate(OFF):
        reshuffled[i,row]=rng.permutation(reshuffled[i,row])
    out['SHUFFLED-CONTEXT']=reshuffled[OFF]
    out['MISMATCHED-CONTEXT']=np.mean([rank(x['MAG']) for x in mismatch['early'][:n]],axis=0)
    return out,mag


def allocate(values,b,arch,name):
    score=np.zeros((20,20))
    score[OFF]=values
    return k.registered_spec(name,k.allocation(score,b,300,arch),'budgeted',300,budget=b,
                             reference=f'MAG-{arch}-B20-L300')


def evaluate(bundle,item,local,record,mismatch):
    scenario=record['scenario']
    target=bundle['truth']['mask'][OFF]
    context=record['mask'][OFF]
    classes={'persistent':target&context,'emerging':target&~context,'obsolete':~target&context,
             'inactive':~target&~context}
    group=l.j.strength_quartiles(bundle['truth']['A'],bundle['truth']['mask']&OFF)[OFF]
    true_norm=np.linalg.norm(bundle['truth']['A'],axis=0)[OFF]
    local_norm=np.linalg.norm(bundle['param']['A'],axis=0)[OFF]
    rows,pools,edges,relief,assign,geometry,maps=[],[],[],[],[],[],{}
    for n in ((0,1,2,5) if scenario=='S0' else (2,5)):
        if n>len(record['early']):
            continue
        local_scores={f'LOCAL-{name}':value for name,value in local.items()}
        scores=dict(local_scores,**{'ORACLE-TARGET':target.astype(float),'ORACLE-HISTORICAL':context.astype(float)})
        if n:
            extra,ranks=evidence(local,record,n,mismatch,item,scenario)
            scores.update(extra)
            for i,(a,b) in enumerate(np.argwhere(OFF)):
                neighbors=np.flatnonzero(bundle['truth']['mask'][a]&OFF[a]&(np.arange(20)!=b))
                geometry.append(dict(item,scenario=scenario,K_context=n,target=a,source=b,
                                     rank_SD=ranks[:,i].std(),target_strength_quartile=group[i],
                                     local_attenuation=local_norm[i]/true_norm[i] if true_norm[i] else np.nan,
                                     context_group_magnitude=np.mean([e['MAG'][i] for e in record['early'][:n]]),
                                     context_conditional_information=np.mean([e['conditional'][b] for e in record['early'][:n]]),
                                     active_group_coherence=(np.mean([e['coherence'][b,neighbors].max()
                                                                     for e in record['early'][:n]]) if len(neighbors) else np.nan),
                                     context_mean_SD=np.mean([j.groups(np.sqrt(np.diagonal(e['cov'],axis1=1,axis2=2)))[a,b].mean()
                                                              for e in record['early'][:n]]),
                                     context_predictor_information=np.mean([e['information'][b] for e in record['early'][:n]])))
        loc=l.order(local['MAG'])
        local20=set(loc[:20])
        for name,values in scores.items():
            meta=dict(item,nuisance='estimated',scenario=scenario,K_context=n,method=name)
            ranking=l.order(values)
            ap,auc,_,_=l.precision_recall(target,values)
            for b in l.SUPPORT_BUDGETS:
                chosen=set(ranking[:b])
                miss=chosen-set(loc[:b])
                gone=set(loc[:b])-chosen
                true=int(target[ranking[:b]].sum())
                part={f'{label}_protected':int(mask[ranking[:b]].sum()) for label,mask in classes.items()}
                rows.append(dict(meta,b=b,AUPRC=ap,AUROC=auc,TP=true,FP=b-true,FN=int(target.sum())-true,
                                 precision=true/b,recall=true/target.sum(),F1=2*true/(b+target.sum()),
                                 genuine_rescued=int(target[list(miss)].sum()),genuine_lost=int(target[list(gone)].sum()),
                                 gain=true-int(target[loc[:b]].sum()),
                                 **part,emerging_total=int(classes['emerging'].sum())))
            if name.startswith(('RESERVE','LOCAL-FIRST')):
                budgets=(20,)
            else:
                budgets=(10,20,40)
            for b in budgets:
                for arch in ('BINARY','TAPER'):
                    spec=allocate(values,b,arch,name)
                    record_meta=dict(meta,b=b,architecture=arch,precision_sha256=spec['precision_sha256'])
                    info,assignment=k.relief_audit(bundle,spec,record_meta)
                    delta=600.-spec['map'][OFF]
                    info.update({label+'_relief':delta[mask].sum() for label,mask in classes.items()})
                    baseline=allocate(local['MAG'],b,arch,'LOCAL-MAG')['map'][OFF]
                    retained=target&(baseline<600)&(spec['map'][OFF]<600)
                    info.update(kappa_gain=(delta[target]-(600.-baseline[target])).sum()/(target.sum()*300.),
                                retained_relief_gain=(delta[retained]-(600.-baseline[retained])).sum())
                    relief.append(info)
                    if b==20 and n in (0,2,5) and (name in ('LOCAL-MAG','LOCAL-UQ','MAG-FUSION-050',
                                                         'RESERVE-C10-L10','CONTEXT-MAG-MEAN','ORACLE-HISTORICAL')):
                        assign.extend(assignment)
                    if b==20:
                        maps[scenario,n,name,arch]=spec
            union=local20|set(ranking[:20])
            comparison=set(loc[:len(union)])
            extra=union-local20
            local_extra=comparison-local20
            pools.append(dict(meta,pool_size=len(union),genuine=int(target[list(union)].sum()),
                              genuine_MAG_false_negatives=int(target[list(extra)].sum()),
                              size_matched_local=int(target[list(comparison)].sum()),
                              size_matched_local_false_negatives=int(target[list(local_extra)].sum()),
                              attainable=min(20,int(target[list(union)].sum()))))
            if n in (0,2,5):
                edges.extend(dict(meta,target=i,source=s,score=values[z],active=target[z],strength_quartile=group[z])
                             for z,(i,s) in enumerate(np.argwhere(OFF)))
    return dict(rows=rows,pools=pools,edges=edges,relief=relief,assign=assign,geometry=geometry,maps=maps)
