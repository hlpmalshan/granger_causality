"""Chronological VARX simulation and causal structural-memory decisions."""
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.signal.windows import dpss
from scipy.stats import spearmanr

from src.stats import shared_relevance41m as m
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius as radius
from src.ssm.trajectory40_diagnostics import filter_predictions
from src.utils.qshrink38_io import unit

j,k,l=m.j,m.k,m.l
W,HORIZON,HISTORY=1000,11,5
OFF=m.OFF
CORE=('N0','N1-SUBSTANTIAL','N2-04','N2-08')
SCENARIOS=('N0','N1-MODERATE','N1-SUBSTANTIAL','N2-02','N2-04','N2-08','N3-GRADUAL','N4-RETURN',
           'INPUT-AMPLITUDE','NUISANCE-B','NUISANCE-Q','NUISANCE-R')
PRACTICAL=('EDGE-ADAPT','EDGE-ADAPT-RESERVE','SPEC-EDGE-ADAPT-RESERVE')
VARIANTS=(*PRACTICAL,'GLOBAL-RESET','RANK-ASSISTED','ENERGY-ASSISTED')


def dynamics(truth,item,scenario):
    base=truth['A']
    target=truth['mask']&OFF
    for attempt in range(100):
        seed=int(np.random.SeedSequence([411901,item['seed'],SCENARIOS.index(scenario),attempt]).generate_state(1)[0])
        rng=np.random.default_rng(seed)
        post=base.copy()
        if scenario.startswith('N1'):
            span=.25 if scenario.endswith('MODERATE') else .5
            post[:,target]*=rng.uniform(1-span,1+span,target.sum())
        elif scenario.startswith(('N2','N3','N4')):
            count=int(scenario[-2:]) if scenario.startswith('N2') else 4
            removed,added=k.nested(target,seed)
            old,new=tuple(removed[:count].T),tuple(added[:count].T)
            post[:,new[0],new[1]]=post[:,old[0],old[1]]
            post[:,old[0],old[1]]=0.
        if scenario=='N3-GRADUAL':
            levels=np.arange(1,1001)/1000
            radii=np.array([radius(base+x*(post-base)) for x in np.r_[0.,levels]])
        else:
            radii=np.array([radius(base),radius(post)])
        if radii.max()<1:
            return base,post,dict(item,scenario=scenario,dynamics_seed=seed,rejected_attempts=attempt,
                                  maximum_radius=radii.max(),incoming=int(((np.linalg.norm(post,axis=0)>0)&OFF&~target).sum()))
    raise ValueError(f'Failed stable scenario {scenario} for {item["seed"]}')


def simulate(truth,item,scenario,initializer):
    base,post,meta=dynamics(truth,item,scenario)
    n=W*HORIZON
    burn=initializer['burn_in']
    epochs=np.zeros(n,dtype=int)
    if scenario!='N0':
        epochs[HISTORY*W:]=1
    if scenario=='N4-RETURN':
        epochs[8*W:]=0
    blend=epochs.astype(float)
    if scenario=='N3-GRADUAL':
        blend[5*W:6*W]=np.arange(1,W+1)/W
    seeds=np.random.SeedSequence([411902,item['seed'],round(item['rho']*100)]).generate_state(3)
    u=j.g.A.paired_input(n+burn,item['rho'],initializer['stimulus_variance'],int(seeds[0]))
    if scenario=='INPUT-AMPLITUDE':
        u[burn+5*W:]*=1.5
    phi=j.g.A.features(dict(u=u[20:],input_prehistory=u[:20]))
    theta=truth['Theta_true'].reshape(20,-1)
    drive=np.vstack((np.zeros((20,20)),phi@theta.T))
    if scenario=='NUISANCE-B':
        drive[burn+5*W:]*=1.5
    noise=np.random.default_rng(seeds[1]).multivariate_normal(np.zeros(20),truth['Q'],n+burn)
    error=np.random.default_rng(seeds[2]).multivariate_normal(np.zeros(40),truth['R'],n)
    if scenario=='NUISANCE-Q':
        noise[burn+5*W:]*=np.sqrt(1.5)
    if scenario=='NUISANCE-R':
        error[5*W:]*=np.sqrt(1.5)
    x=np.zeros((n+burn,20))
    fixed=np.hstack(base)
    changed=np.hstack(post)-fixed
    for t in range(len(x)):
        history=x[max(0,t-5):t][::-1].ravel()
        alpha=blend[t-burn] if t>=burn else 0.
        x[t]=drive[t]+noise[t]+(fixed[:,:len(history)]+alpha*changed[:,:len(history)])@history
    x=x[burn:]
    y=x@truth['C'].T+error
    return dict(y=y,x=x,u=u[burn:],prehistory=u[burn-20:burn],C=truth['C'],R=truth['R'],
                base=base,post=post,blend=blend,meta=meta,truth=truth)


def window(stream,start,stop):
    observed={key:stream[key] for key in ('C','R')}
    observed.update(y=stream['y'][start:stop],u=stream['u'][start:stop],
                    input_prehistory=np.vstack((stream['prehistory'],stream['u'][:start]))[-20:])
    return dict(observed=observed,phi=j.g.A.features(observed),data={'x':stream['x'][start:stop]})


def multitaper(y,nw=3,tapers=5):
    centered=y-y.mean(axis=0)
    weights=dpss(len(y),nw,Kmax=tapers,norm=2)
    np.testing.assert_allclose(np.sum(weights**2,axis=1),1.,atol=1e-12)
    transforms=np.fft.rfft(weights[:,:,None]*centered[None,:,:],axis=1)
    full=np.einsum('kfi,kfj->fij',transforms,transforms.conj())/tapers
    # One-sided PSD at unit sample rate, with DC and Nyquist counted once.
    full[1:len(full)-(len(y)%2==0)]*=2.
    actual=np.trace(full,axis1=1,axis2=2).real.sum()/len(y)
    expected=np.mean(np.sum((weights[:,:,None]*centered)**2,axis=(1,2)))
    np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-12)
    frequencies=np.linspace(0,len(full)-1,128).round().astype(int)
    raw=full[frequencies]
    power=np.trace(raw,axis1=1,axis2=2).real/y.shape[1]
    cov=.8*raw+(.2*power+1e-10)[:,None,None]*np.eye(y.shape[1])
    eig=np.linalg.eigvalsh(cov)
    assert eig.min()>0
    return cov,dict(minimum_eigenvalue=eig.min(),maximum_condition=np.max(eig[:,-1]/eig[:,0]),
                    hermitian_error=np.max(abs(cov-cov.conj().transpose(0,2,1))),
                    parseval_error=abs(actual-expected),NW=nw,tapers=tapers,shrinkage=.2)


def contrast(reference,current):
    lower=np.linalg.cholesky(reference)
    a=np.linalg.solve(lower,current)
    whitened=np.linalg.solve(lower,a.conj().transpose(0,2,1)).conj().transpose(0,2,1)
    return np.mean(np.sum(abs(whitened-np.eye(current.shape[-1]))**2,axis=(1,2))/current.shape[-1])


def features(root,digest,config,stream,scenario,item,posterior=True,overlap=False):
    first=window(stream,0,W)
    tag=f'{j.g.label(item)}_{scenario}'
    reference=unit(root,digest,tag+'_PROBE00000',lambda:m.context_initial(first,config))
    param=reference['param']
    rows=[]
    for stop in range(W,W*HORIZON+1,500 if overlap else W):
        start=stop-W
        trial=window(stream,start,stop)
        def calculate():
            o=trial['observed']
            z=filter_predictions(o['y'],trial['phi']@param['Theta'].reshape(20,-1).T,param['A'],
                                 o['C'],param['Q'],o['R'],j.g.A.resource_guard)[2]
            spectra,diag={},[]
            for name,signal in (('SPEC-Y',o['y']),('SPEC-INNOV',z)):
                spectra[name],q=multitaper(signal)
                diag.append(dict(representation=name,**q))
            return dict(spectra=spectra,diagnostics=diag,energy=np.mean(z*z),
                        covariance=np.cov(o['y'],rowvar=False))
        info=calculate()
        probe=unit(root,digest,f'{tag}_PROBE{start:05d}',lambda:m.context_initial(trial,config)) if posterior else None
        rows.append(dict(info,start=start,stop=stop,probe=probe))
    return rows


def baseline_evidence(rows):
    history=[row for row in rows if row['stop']<=5*W and row['stop']%W==0]
    frozen={name:np.mean([r['spectra'][name] for r in history[1:]],axis=0) for name in ('SPEC-Y','SPEC-INNOV')}
    cov=np.mean([r['covariance'] for r in history[1:]],axis=0)
    energy=np.mean([r['energy'] for r in history[1:]])
    rank=np.mean([m.rank(r['probe']['MAG']) for r in history],axis=0) if history[0]['probe'] else None
    return history,frozen,cov,energy,rank


def discrepancies(rows):
    _,frozen,cov,energy,rank=baseline_evidence(rows)
    output=[]
    for row in rows:
        if row['stop']<=5*W:
            continue
        score={}
        for name,reference in frozen.items():
            current=row['spectra'][name]
            score[name]=contrast(reference,current)
            for band,ids in zip(('low','mid','high'),np.array_split(np.arange(len(current)),3)):
                score[f'{name}-{band}']=contrast(reference[ids],current[ids])
        score['energy']=abs(np.log(row['energy']/energy))
        score['covariance']=contrast(cov[None]+1e-8*np.eye(len(cov)),row['covariance'][None]+1e-8*np.eye(len(cov)))
        if rank is not None:
            local=m.rank(row['probe']['MAG'])
            score.update(rank_disagreement=1-len(set(l.order(local)[:20])&set(l.order(rank)[:20]))/20,
                         edge_difference=local-rank,historical_rank=rank)
        output.append(dict(score,start=row['start'],stop=row['stop']))
    return output


def cusum(values,mean,sd):
    path=[]
    level=0.
    for v in values:
        level=max(0.,level+(v-mean)/sd-.5)
        path.append(level)
    return np.asarray(path)


def calibrate(streams):
    detectors={}
    records=[]
    for metric in ('SPEC-Y','SPEC-INNOV','energy','covariance','rank_disagreement'):
        streams_with_metric=[(meta,[r[metric] for r in rows]) for meta,rows in streams if metric in rows[0]]
        values=np.asarray([r for _,r in streams_with_metric])
        mean=float(values.mean())
        sd=max(float(values.std()),1e-12)
        scores=np.stack([cusum(row,mean,sd) for row in values])
        maxima=scores.max(axis=1)
        threshold=float(np.quantile(maxima,.95,method='higher'))
        detectors[metric]=dict(mean=mean,sd=sd,threshold=threshold,streams=len(values),
                               empirical_rate=float(np.mean(maxima>threshold)))
        for (meta,_),trace in zip(streams_with_metric,scores):
            crossing=np.flatnonzero(trace>threshold)
            records.append(dict(meta,detector=metric,maximum=float(trace.max()),alarms=int(len(crossing)),
                                run_length=int(crossing[0]+1) if len(crossing) else len(trace),
                                right_censored=not len(crossing),horizon=len(trace)))
    edge=[]
    for index in range(4):
        diffs=np.concatenate([row['edge_difference'][(row['historical_rank']>=index/4)&
                              (row['historical_rank']<=1 if index==3 else row['historical_rank']<(index+1)/4)]
                              for _,rows in streams for row in rows if 'edge_difference' in row])
        edge.append(dict(band=index,count=len(diffs),lower=np.quantile(diffs,.05),
                         upper=np.quantile(diffs,.95),strong=np.quantile(diffs,.99)))
    return dict(detectors=detectors,edge=edge),records


def practical_step(local,mem,counts,thresholds,alarm,name):
    """Only current ranks, prior memory and disjoint-block counters enter this decision."""
    bands=np.minimum((mem*4).astype(int),3)
    difference=local-mem
    strong=np.array([thresholds[x]['strong'] for x in bands])
    upper=np.array([thresholds[x]['upper'] for x in bands])
    lower=np.array([thresholds[x]['lower'] for x in bands])
    top=l.order(local)[:40]
    historical=l.order(mem)[:20]
    births=np.isin(np.arange(len(mem)),top)&(difference>upper)&~np.isin(np.arange(len(mem)),historical)
    death=np.isin(np.arange(len(mem)),historical)&(difference<lower)
    rising=np.where(births,counts[0]+1,0)
    falling=np.where(death,counts[1]+1,0)
    provisional=births&(difference>strong)&alarm
    accepted=(rising>=2)|provisional
    obsolete=falling>=2
    relevant=accepted|obsolete
    if alarm and name in ('SPEC-EDGE-ADAPT-RESERVE','ENERGY-ASSISTED','RANK-ASSISTED'):
        relevant|=births|death
    retention=np.where(relevant,.5,.95)
    score=retention*mem+(1-retention)*local
    if name!='EDGE-ADAPT':
        rescued=[i for i in l.order(local) if accepted[i]][:10]
        ordered=l.order(score)
        preferred=[i for i in reversed(ordered) if obsolete[i] and i in historical][:len(rescued)]
        moved=set(rescued)|set(preferred)
        ranking=rescued+[i for i in ordered if i not in moved]+list(reversed(preferred))
        evidence=np.empty(len(mem))
        evidence[ranking]=np.arange(len(mem),0,-1)
    else:
        rescued=[]
        evidence=score
    return dict(score=evidence,memory=score,retention=retention,counts=(rising,falling),
                birth=accepted,obsolete=obsolete,provisional=provisional,rescue=rescued)


def evaluate(stream,rows,thresholds,item,scenario,overlap):
    history,_,_,_,initial=baseline_evidence(rows)
    core=[m.rank(x['probe']['MAG']) for x in history]
    rolling=core.copy()
    memory={name:initial.copy() for name in (*VARIANTS,'EWMA-050','EWMA-080','EWMA-095','ORACLE-CHANGE-TIME')}
    counts={name:(np.zeros(380,dtype=int),np.zeros(380,dtype=int)) for name in VARIANTS}
    before=(np.linalg.norm(stream['base'],axis=0)>0)[OFF]
    past_maps={}
    levels={name:0. for name in thresholds['detectors']}
    diagnostics,edges,structure,events,assignments,maps,window_rows=[],[],[],[],[],{},[]
    history_means=np.stack([j.groups(np.hstack(x['probe']['param']['A']))[OFF] for x in history])
    covs=np.mean([x['probe']['cov'] for x in history],axis=0)/len(history)
    evidence=discrepancies(rows)
    for row,detector in zip((x for x in rows if x['stop']>5*W),evidence):
        start,stop=row['start'],row['stop']
        disjoint=stop%W==0
        key=dict(item,nuisance='estimated',scenario=scenario,window_start=start,window_end=stop,overlap=overlap)
        phase=stream['blend'][start:stop]
        alpha=phase[-1]
        truth=(np.linalg.norm((1-alpha)*stream['base']+alpha*stream['post'],axis=0)>0)[OFF]
        groups={'persistent':truth&before,'emerging':truth&~before,'obsolete':~truth&before,
                'inactive':~truth&~before}
        classification='mixed' if np.ptp(phase)>0 else 'pure-post' if alpha==1 else 'pure-pre' if stop<=5*W or scenario=='N0' else 'return'
        window_rows.append(dict(key,window_center=(start+stop)/2,classification=classification,
                                pre_fraction=np.mean(phase==0),post_fraction=np.mean(phase==1),
                                mixed_fraction=np.mean((phase>0)&(phase<1)),memory_updated=disjoint))
        alarms={}
        for name,registration in thresholds['detectors'].items():
            score=detector[name]
            level=max(0.,levels[name]+(score-registration['mean'])/registration['sd']-.5)
            alarms[name]=level>registration['threshold']
            if disjoint:
                levels[name]=level
            diagnostics.append(dict(key,detector=name,statistic=score,CUSUM=level,alarm=alarms[name],
                                    threshold=registration['threshold'],classification=classification,
                                    elapsed_from_change=max(0,stop-5*W),beyond_first_pure=max(0,stop-6*W)))
        diagnostics.extend(dict(key,detector=name,statistic=value,classification=classification)
                           for name,value in detector.items() if '-' in name and name not in alarms)
        p=row['probe']
        local=m.rank(p['MAG'])
        top=set(l.order(local)[:20])
        fixed=set(l.order(initial)[:20])
        rolling_avg=np.mean(rolling[-5:],axis=0)
        scores={'LOCAL-MAG':local,'CONTEXT-FIXED-K5':initial,'CONTEXT-ROLLING-K5':rolling_avg,
                'FIXED-FUSION-050':(local+initial)/2,
                'RESERVE-C15-L5':m.reserve(initial,local,15),'RESERVE-C10-L10':m.reserve(initial,local,10),
                'ORACLE-TARGET-B20':truth.astype(float)}
        compatible=[
            score for score,t in zip(core,range(1,len(core)+1)) if stream['blend'][t*W-1]==alpha]
        scores['ORACLE-COMPATIBLE-CONTEXT']=np.mean(compatible[-5:],axis=0) if compatible else local
        scores['SHUFFLED-STRUCTURE']=np.random.default_rng(np.random.SeedSequence(
            [411903,item['seed'],stop])).permutation(initial)
        for name,factor in (('EWMA-050',.5),('EWMA-080',.8),('EWMA-095',.95)):
            scores[name]=factor*memory[name]+(1-factor)*local
            if disjoint:
                memory[name]=scores[name]
        reset=local if alarms['SPEC-INNOV'] else (memory['GLOBAL-RESET']*.95+local*.05)
        scores['GLOBAL-RESET']=reset
        if disjoint:
            memory['GLOBAL-RESET']=reset
        oracle=local if (start in (5*W,8*W) and scenario.startswith(('N2','N3','N4'))) else (
            .95*memory['ORACLE-CHANGE-TIME']+.05*local)
        scores['ORACLE-CHANGE-TIME']=oracle
        if disjoint:
            memory['ORACLE-CHANGE-TIME']=oracle
        pairs=np.argwhere(OFF)
        local_a=j.groups(np.hstack(p['param']['A']))[OFF]
        for z,(i,q) in enumerate(pairs):
            ix=np.arange(5)*20+q
            block=(p['cov'][i]+covs[i])[np.ix_(ix,ix)]
            difference=local_a[z]-history_means[:,z].mean(axis=0)
            adj=block+max(np.trace(block)*1e-10,1e-12)*np.eye(5)
            label=next(name for name,values in groups.items() if values[z])
            edges.append(dict(key,target=i,source=q,edge_class=label,local_rank=local[z],historical_rank=initial[z],
                              MAG=p['MAG'][z],UQ=p['UQ'][z],rank_delta=local[z]-initial[z],
                              full_UQ_discrepancy=difference@np.linalg.solve(adj,difference),
                              diagonal_UQ_discrepancy=np.sum(difference**2/np.diag(adj)),
                              condition=np.linalg.cond(adj),local_top20=z in top,historical_top20=z in fixed))
        for name in VARIANTS:
            if name=='GLOBAL-RESET':
                continue
            alarm={'SPEC-EDGE-ADAPT-RESERVE':alarms['SPEC-INNOV'],'RANK-ASSISTED':alarms['rank_disagreement'],
                   'ENERGY-ASSISTED':alarms['energy']}.get(name,False)
            old=memory[name].copy()
            result=practical_step(local,old,counts[name],thresholds['edge'],alarm,name)
            scores[name]=result['score']
            if disjoint:
                memory[name]=result['memory']
                counts[name]=result['counts']
            events.extend(dict(key,method=name,target=i,source=q,retention=result['retention'][z],
                               memory_before=old[z],memory_after=result['memory'][z],
                               birth=bool(result['birth'][z]),obsolete=bool(result['obsolete'][z]),
                               provisional=bool(result['provisional'][z]),rescued=z in result['rescue'])
                          for z,(i,q) in enumerate(pairs))
        for name,score in scores.items():
            ranking=l.order(score)
            chosen=set(ranking[:20])
            prior=past_maps.get(name,fixed)
            ap,auc,_,_=l.precision_recall(truth,score)
            count=int(truth[list(chosen)].sum())
            selected=np.zeros(380,dtype=bool)
            selected[list(chosen)]=True
            spec=m.allocate(score,20,'BINARY',name)
            matrix=spec['map']
            meta=dict(key,method=name,classification=classification)
            structure.append(dict(meta,TP=count,FP=20-count,FN=int(truth.sum())-count,precision=count/20,
                                  recall=count/truth.sum(),AUPRC=ap,AUROC=auc,
                                  local_gain=count-int(truth[list(top)].sum()),fixed_gain=count-int(truth[list(fixed)].sum()),
                                  turnover=len(chosen-prior),false_add=int((~truth[list(chosen-prior)]).sum()),
                                  persistent_removed=int(groups['persistent'][list(prior-chosen)].sum()),
                                  overlap_local=len(chosen&top),local_historical_jaccard=len(top&fixed)/len(top|fixed),
                                  local_historical_spearman=spearmanr(local,initial).statistic,D=spec['D'],
                                  oracle_compatible_windows=len(compatible),
                                  **{label:int(np.sum(mask&selected)) for label,mask in groups.items()},
                                  **{label+'_relief':float((600-matrix[OFF][mask]).sum()) for label,mask in groups.items()}))
            if disjoint:
                past_maps[name]=chosen
            for z,(i,q) in enumerate(pairs):
                if selected[z] or z in prior or groups['emerging'][z] or groups['obsolete'][z]:
                    assignments.append(dict(meta,target=i,source=q,precision=float(matrix[i,q]),
                                            added=z in chosen-prior,removed=z in prior-chosen,
                                            active=truth[z],edge_class=next(label for label,mask in groups.items() if mask[z])))
            if stop in (6*W,8*W,11*W) or overlap and stop==5500:
                maps[stop,name]=spec
        if disjoint:
            rolling.append(local)
            core.append(local)
    return dict(structure=structure,diagnostics=diagnostics,edges=edges,events=events,assignments=assignments,
                window_rows=window_rows,maps=maps,reference=initial)


def archive_model(config,item,fresh=False):
    if fresh:
        from src.stats.fwl40_data import generated
        anchor=j.h.bundle(config,dict(seed=370121,rho=0.))['truth']
        return generated(item['seed'],anchor)[0]
    return j.h.bundle(config,item)['truth']


def stream_task(root,digest,config,item,scenario,thresholds=None,posterior=True,overlap=False,fresh=False):
    j.g.A.verify_threads()
    label=f'{j.g.label(item)}_{scenario}'
    if thresholds is None:
        return unit(root,digest,label+'_CALIBRATION',lambda:calibration_case(
            root,digest,config,item,scenario,posterior,fresh))
    suffix='_OVERLAP' if overlap else ''
    def run():
        stream=unit(root,digest,label+'_STREAM',lambda:simulate(archive_model(config,item,fresh),
                                                               item,scenario,config['initializer']))
        rows=features(root,digest,config,stream,scenario,item,True,overlap)
        result=evaluate(stream,rows,thresholds,item,scenario,overlap)
        result['network']=stream['meta']
        result['diagnostics_spectral']=[dict(item,scenario=scenario,window_start=r['start'],
                                             window_end=r['stop'],**diag)
                                        for r in rows for diag in r['diagnostics']]
        result['hashes']=[dict(item,scenario=scenario,window_start=r['start'],window_end=r['stop'],
                               observation_sha256=j.array_hash(stream['y'][r['start']:r['stop']]),
                               available_through=r['stop'],reference_available_through=W,
                               decision_history_through=min(r['start'],(r['stop']-1)//W*W))
                          for r in rows if r['stop']>HISTORY*W]
        # The final pre-change diagnostic uses only the preceding four windows.
        first=next(r for r in rows if r['stop']==HISTORY*W)
        early=[m.rank(r['probe']['MAG']) for r in rows if r['stop']<HISTORY*W and r['stop']%W==0]
        context=np.mean(early,axis=0)
        local=m.rank(first['probe']['MAG'])
        for name,score in [('LOCAL-MAG',local),('CONTEXT-FIXED-K5',context),
                           ('RESERVE-C10-L10',m.reserve(context,local,10)),
                           *((name,weight*context+(1-weight)*local)
                             for name,weight in (('EWMA-050',.5),('EWMA-080',.8),('EWMA-095',.95))),
                           *((candidate,practical_step(local,context,(np.zeros(380),np.zeros(380)),
                             thresholds['edge'],False,candidate)['score']) for candidate in PRACTICAL)]:
            result['maps'][HISTORY*W,name]=m.allocate(score,20,'BINARY',name)
        return result
    saved=unit(root,digest,label+suffix+'_STRUCTURE',run)
    return dict(item,scenario=scenario,overlap=overlap,status='COMPLETED',windows=len(saved['window_rows']))


def calibration_case(root,digest,config,item,scenario,posterior,fresh):
    stream=simulate(archive_model(config,item,fresh),item,scenario,config['initializer'])
    rows=features(root,digest,config,stream,scenario,item,posterior)
    return discrepancies(rows)


def fit_window(root,digest,config,item,scenario,stop,spec,overlap,fresh=False):
    j.g.A.verify_threads()
    label=f'{j.g.label(item)}_{scenario}'
    stream=j.i41.required(root,digest,label+'_STREAM')
    start=stop-W
    trial=window(stream,start,stop)
    probe=j.i41.required(root,digest,f'{label}_PROBE{start:05d}')
    param=probe['param']
    alpha=stream['blend'][stop-1]
    A=(1-alpha)*stream['base']+alpha*stream['post']
    truth=dict(stream['truth'],A=A,mask=(np.linalg.norm(A,axis=0)>0)&OFF)
    truth['x']=trial['data']['x']
    # A stationary synthetic test trial is independent of the chronological stream.
    held=j.g.sim_trial(truth,config['initializer'],item,7,411940+SCENARIOS.index(scenario))
    obs=j.g.A.observed_inputs(held['data'])
    held.update(phi=j.g.A.features(obs),observed=obs)
    trial['manifest']=dict(y_sha256=j.array_hash(trial['observed']['y']))
    data=dict(trials=[trial,*([None]*5),held],truth=truth,param=param,true_gc=j.g.A.spectra(truth,config))
    model=j.Fit(config,data,'estimated',spec)
    name=f'{label}_T{stop:05d}_{spec["precision_sha256"][:20]}'
    def calculate():
        initialized=model.initial()
        immediate,_,_=j.vb.update(j.g.joint(initialized['posts']),model.b,model.q,model.prior)
        original=j.h.CHECKPOINTS
        j.h.CHECKPOINTS=original|{250}
        try:
            state,history,elapsed=k.rolling_fit(root,digest,model,name,config['sweep_budget'],lambda _:None,config['block'])
            out=j.finish(model,item,state,history,elapsed)
        finally:
            j.h.CHECKPOINTS=original
        out['fixed']=model.recovery(immediate)
        old=(np.linalg.norm(stream['base'],axis=0)>0)&OFF
        final=spectral=out['arrays']['GC']
        arr=j.vb.unpack(state['a'],5)
        classes={'persistent':old&truth['mask'],'emerging':~old&truth['mask'],
                 'obsolete':old&~truth['mask'],'inactive':~old&~truth['mask']&OFF}
        out['arrays']['edge_class_masks']=classes
        out['class_metrics']=[dict(group=label,edges=int(mask.sum()),
                                   A_RMSE=np.sqrt(np.mean((arr[:,mask]-A[:,mask])**2)),
                                   GC_RMSE=np.sqrt(np.mean((spectral[:,mask]-data['true_gc'][:,mask])**2)) if final is not None else np.nan,
                                   GC_energy=np.sum(spectral[:,mask]**2) if final is not None else np.nan,
                                   precision_relief=np.sum(600-spec['map'][mask]))
                              for label,mask in classes.items() if mask.any()]
        out['truth_comparisons']=[]
        if np.ptp(stream['blend'][start:stop])>0:
            for role,matrix in [('pre',stream['base']),('post',stream['post'])]:
                reference=j.g.A.spectra(dict(truth,A=matrix),config)
                out['truth_comparisons'].append(dict(truth_reference=role,A_RMSE=np.sqrt(np.mean((arr-matrix)**2)),
                    GC_NRMSE=j.g.previous.relative(spectral[:,OFF],reference[:,OFF]) if spectral is not None else np.nan))
        return out
    out=unit(root,digest,name+'_FIT',calculate)
    meta=dict(item,scenario=scenario,window_start=start,window_end=stop,method=spec['method'],
              target_y_sha256=trial['manifest']['y_sha256'],initial_A_sha256=j.array_hash(param['A']),
              B_sha256=j.array_hash(param['Theta']),Q_sha256=j.array_hash(param['Q']),
              truth_reference='endpoint frozen A')
    return dict(meta=meta,artifact=name+'_FIT',terminal=dict(out['recovery'][0],**meta))
