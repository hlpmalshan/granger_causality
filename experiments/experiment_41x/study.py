"""Archived projected fusion, matched risk and bounded posterior interventions."""
from time import perf_counter

import numpy as np
import psutil

from experiments.experiment_41w import study as w, reporting as wr
from experiments.experiment_41w.__main__ import ROOT as WROOT
from src.stats import subspace_fusion41x as f
from src.utils.qshrink38_io import unit

v,u,r,s,d,n,p,qrun=w.v,w.u,w.r,w.s,w.d,w.n,w.p,w.qrun
POST,GLS=wr.POST,wr.GLS
GRID=(0.,.10,.20,.35,.50)
KINDS=('SCORE-FUSE-FIXED','CURVATURE-FUSE','SCORE-CURVATURE-FUSE','PROJECTED-JOINT-PSD',
       'DELTA-FUSE','SEPARATELY-PROFILED-SCORE')
ADAPT=('SCORE-FUSE-VARIANCE','SCORE-FUSE-SUPPORT-GATED','SCORE-FUSE-RELIABILITY',
       'SCORE-FUSE-SUPPORT-RELIABILITY')
TEMP=('PROJECTED-LOCAL','PROJECTED-EWMA-FIXED','PROJECTED-EWMA-CHANGE-AWARE','PROJECTED-UNCERTAINTY-AWARE',
      'PROJECTED-41W-CHANGE-AWARE')
ORACLES=('ORACLE-ACTIVE-ONLY','ORACLE-EDGE-WEIGHT','ORACLE-AMPLITUDE-RISK','SCORE-FUSE-ORACLE')
REF={'BASE':'BASE',POST:POST,GLS:GLS,'OBS-CHANGE-AWARE':'OBS-CHANGE-AWARE','FUSE-FIXED-41W':'FUSE-FIXED',
     'FUSE-JOINT-PSD-0.20':'FUSE-JOINT-PSD-0.20','FUSE-JOINT-PSD-0.35':'FUSE-JOINT-PSD-0.35'}
POLICIES=tuple(f'{kind}-{alpha:.2f}' for kind in KINDS for alpha in GRID if alpha)+ADAPT+TEMP
MECHANISTIC='SCORE-FUSE-FIXED-0.20'


def saved(config,meta,suffix):
    return r.s.j.i41.required(WROOT,config['ref_w'],qrun.token(meta)+suffix)


def support_history(config,meta,c):
    item=qrun.item_for(meta)
    label=f'{r.s.g.label(item)}_{meta["scenario"]}'
    archive=w.structure.archive_unit(config,label+'_STRUCTURE')
    name=r.s.BASELINES['RANK-EWMA-080']
    maps=[spec['map'] for (stop,tag),spec in archive['maps'].items() if stop<meta['window_end'] and tag==name]
    # Fallback for the first principal window is neutral, not zero evidence.
    selection=np.mean(np.asarray(maps)<600,axis=0) if maps else np.full_like(c['protected'],.5,dtype=float)
    return selection,len(maps)


def projects(c,post,obs,post_res,obs_res,mem,confidence):
    G,h=w.pair(post)
    GO,hO=w.pair(obs)
    O41W,ess41W=w.pools(mem,obs)['OBS-CHANGE-AWARE']
    ZP,XP=post_res[:,:100],post_res[:,100:]
    ZO,XO=obs_res[:,:100],obs_res[:,100:]
    rows={}
    for target,(sources,D,old) in c['dirs'].items():
        a=c['a'][target]
        N,_=n.nuisance_basis(c['a'],c['protected'],target,'N1')
        L,system=f.basis(G,h[:,target],a,D,N)
        P=f.reduced(post,L,a,target)
        O=f.reduced(obs,L,a,target)
        _,osys=f.basis(GO,hO[:,target],a,D,N)
        p_series=(ZP@L)*(XP[:,target]-ZP@a)[:,None]
        o_series=(ZO@L)*(XO[:,target]-ZO@a)[:,None]
        pv,ov,cov=f.block_statistics(p_series,o_series)
        history=[f.reduced(mat,L,a,target) for mat,_ in mem['history']]
        pools,details=temporal(P,O,history,ov)
        pools['PROJECTED-41W-CHANGE-AWARE']=(f.reduced(O41W,L,a,target),ess41W)
        pooled=pools['PROJECTED-EWMA-CHANGE-AWARE'][0][:-1,-1]
        sp,so=P[:-1,-1],O[:-1,-1]
        delta=so-sp
        std=995/np.sqrt(10)*np.sqrt(np.maximum(pv+ov-2*cov,0.))
        snr=np.abs(delta)/np.maximum(std,1e-15)
        consistent=np.mean(np.sign(np.array([x[:-1,-1]-sp for x in history[-3:]]))==np.sign(delta),axis=0) if history else np.zeros_like(delta)
        curvature=np.diag(P[:-1,:-1])
        information=np.clip(curvature/max(np.median(curvature),1e-30),0.,1.)
        strength=np.clip(old/(old+np.sqrt(np.maximum(ov,0.))*995/np.sqrt(10)/np.maximum(curvature,1e-15)),0.,1.)
        positive=np.sign(sp)==np.sign(so)
        supported=.35*confidence[target,sources]*strength*positive
        # Persistent, resolved disagreement can activate fusion even with zero variance-optimal weight.
        resolved=np.clip((snr-.5)/1.5,0.,1.)
        compatibility=1./(1.+np.abs(so-pooled)/np.maximum(std,1e-15))
        reliable=.35*resolved*consistent*information*compatibility
        weights={ADAPT[0]:np.clip((pv-cov)/np.maximum(pv+ov-2*cov,1e-30),0.,.5),
                 ADAPT[1]:supported,ADAPT[2]:reliable,ADAPT[3]:np.minimum(supported,reliable)}
        issues=([system['reason']] if system['reason'] else [])+d.eligibility(d.geometry(P[:-1,:-1]),0.,False)
        rows[target]=dict(P=P,O=O,L=L,separate=None if osys['reason'] else osys['score'],sources=sources,D=D,old=old,
             issues=issues,weights=weights,pools=pools,temporal=details,pv=pv,ov=ov,cov=cov,snr=snr,
             confidence=confidence[target,sources],direction_consistency=consistent,compatibility=compatibility,
             strength=strength,leakage=float(np.linalg.norm(L.T@GO@N)),posterior_leakage=float(np.linalg.norm(L.T@G@N)))
    return rows


def temporal(P,O,history,variance):
    matrices=[*history,O]
    scores=np.stack([x[:-1,-1] for x in matrices])
    history_noise=995/np.sqrt(10)*np.sqrt(max(float(np.mean(variance)),1e-30))
    anchor=max(np.linalg.norm(P[:-1,-1]),history_noise,1e-15)
    previous=np.linalg.norm(scores[:-1],axis=1)
    following=np.linalg.norm(scores[1:],axis=1)
    denominators=np.maximum((previous+following)/2,1e-15)
    displacements=np.linalg.norm(np.diff(scores,axis=0),axis=1)/denominators
    changes=[]
    for index,shift in enumerate(displacements):
        limit=max(.35,2*np.median(displacements[:index])) if index else .35
        changes.append((float(shift),float(limit),min(1.,limit/max(shift,1e-30))**2))
    fixed=.8**np.arange(len(matrices)-1,-1,-1)
    adaptive=fixed*np.array([np.prod([x[2] for x in changes[i:]]) for i in range(len(matrices))])
    distances=np.linalg.norm(scores-scores[-1],axis=1)/anchor
    # Heterogeneity shrinks effective historical information without bias labels.
    uncertainty=adaptive/(1+distances**2)
    result={'PROJECTED-LOCAL':(O,995.)}
    for name,weights in zip(TEMP[1:4],(fixed,adaptive,uncertainty)):
        weights=weights/weights.sum()
        result[name]=(np.einsum('i,ijk->jk',weights,np.asarray(matrices)),995/np.sum(weights**2))
    return result,changes


def options(include_zero=True):
    for kind in KINDS:
        for alpha in GRID if include_zero else GRID[1:]:
            yield f'{kind}-{alpha:.2f}',kind,alpha
    for name in (*ADAPT,*TEMP):
        yield name,'SCORE-FUSE-FIXED',.20


def update(c,rows,name,kind,alpha,oracle=None):
    proposal=c['a'].copy()
    edges,geometry=[],[]
    for i,row in rows.items():
        P,O=row['P'],row['O']
        ess=np.nan
        if name in TEMP:
            O,ess=row['pools'][name]
        weights=row['weights'][name] if name in ADAPT else np.full(len(row['old']),alpha)
        if oracle is not None:
            weights=oracle[i]
        H,score,repair=P[:-1,:-1],P[:-1,-1],0.
        raw=np.full(len(score),np.nan)
        step=np.zeros(len(score))
        issues=list(row['issues'])
        residual=np.nan
        if not issues:
            H,score,repair=f.equation(P,O,weights,kind,row['separate'])
            issues=d.eligibility(d.geometry(H),0.,False)
            if kind=='SEPARATELY-PROFILED-SCORE' and row['separate'] is None and np.any(weights):
                issues.append('observation_nuisance_unidentified')
            if not issues:
                raw=np.linalg.solve(H,score)
                step,solver=d.bounded(H,score,row['old'])
                residual=solver['KKT']
                proposal[i]+=row['D']@step
        diag=d.geometry(H)
        geometry.append(dict(target=i,minimum=diag['minimum'],rank=diag['rank'],condition=diag['condition'],
            eigenvalues=diag['eigenvalues'].tolist(),regularization=repair,trace_anchor=.05*np.trace(H)/len(score),
            KKT=residual,eligible=not issues,nuisance_leakage=row['leakage'],posterior_leakage=row['posterior_leakage'],
            effective_transitions=ess,why=';'.join(issues)))
        for j,source in enumerate(row['sources']):
            edges.append(dict(target=i,source=source,baseline=row['old'][j],score=score[j],raw_delta=raw[j],
               bounded_delta=step[j],eligible=not issues,alpha=weights[j],sP=P[j,-1],sO=O[j,-1],
               observation_variance=row['ov'][j],posterior_variance=row['pv'][j],paired_score_covariance=row['cov'][j],
               disagreement_snr=row['snr'][j],selection_frequency=row['confidence'][j],
               directional_consistency=row['direction_consistency'][j],compatibility=row['compatibility'][j],
               relative_strength=row['strength'][j]))
    arr,gamma,radius=w.u.t.accepted(c['A'],proposal)
    np.testing.assert_array_equal(arr[:,~c['protected']],c['A'][:,~c['protected']])
    amp=np.linalg.norm(arr,axis=0)
    for row in edges:
        row['accepted_delta']=amp[row['target'],row['source']]-row['baseline']
    return arr,edges,geometry,gamma,radius


def risk_endpoints(rows):
    result={}
    for target,row in rows.items():
        H=row['P'][:-1,:-1]
        if row['issues']:
            result[target]=np.full((len(H),2),np.nan)
        else:
            result[target]=np.linalg.solve(H+.05*np.trace(H)/len(H)*np.eye(len(H)),
                                          np.column_stack((row['P'][:-1,-1],row['O'][:-1,-1])))
    return result


def inputs(c,config):
    meta=c['meta']
    prep=saved(config,meta,'_A')
    mem=saved(config,meta,'_temporal')
    confidence,count=support_history(config,meta,c)
    return prep,mem,confidence,count


def nominal(c,config):
    started=perf_counter()
    prep,mem,confidence,count=inputs(c,config)
    archive=saved(config,c['meta'],'_BCD')
    trueA=c['data']['truth']['A']
    true_mag=np.linalg.norm(trueA,axis=0)
    ideal={(x['target'],x['source']):x for x in w.correct(c,prep['reps']['TRUE'])[1]}
    post,obs=(prep['reps'][name] for name in ('POST-EXPECTED','GLS-NC'))
    geometry=projects(c,post,obs,prep['post_res'],prep['obs_res'],mem,confidence)
    archived={(row['method'],row['target'],row['source']):row for row in archive['rows']['edge']}
    expected={row['method']:row for row in archive['rows']['recovery']}
    output={key:[] for key in ('reproduction','metrics','edges','score','curvature','change','support','frequency')}
    meta=c['meta']
    arrays={}
    spectra={}
    checks=[]
    def evaluate(name,A,edge,geom,gamma,seconds):
        began=perf_counter()
        key=A.tobytes()
        if key not in spectra:
            spectra[key]=evaluate_A(c,A,config)
        metric,gc=spectra[key]
        ident=dict(meta,method=name)
        metric=dict(ident,**metric,gamma=gamma,seconds=seconds+perf_counter()-began,
                    covered_dimensions=sum(x['eligible'] for x in edge))
        arrays[name]=A
        output['metrics'].append(metric)
        if gc is not None:
            output['frequency'].extend(r.spectra_rows(meta,name,gc,c['data']['true_gc']))
        for row in geom:
            output['curvature'].append(dict(ident,**row))
        group={}
        for row in edge:
            i,j=row['target'],row['source']
            reference=ideal[i,j]
            group.setdefault(i,[]).append((row['score'],reference['score']))
            output['edges'].append(dict(ident,**row,true_magnitude=true_mag[i,j],oracle_score=reference['score'],
                                        oracle_raw=reference['raw_delta'],oracle_accepted=reference['accepted_delta'],
                                        support_windows=count))
        for target,items in group.items():
            values,truth=np.asarray(items).T
            norm=max(np.linalg.norm(truth),1e-30)
            projection=values@truth/norm**2
            output['score'].append(dict(ident,target=target,scalar=len(values)==1,norm_ratio=np.linalg.norm(values)/norm,
                normalized_error=u.relative(values,truth),cosine=values@truth/max(norm*np.linalg.norm(values),1e-30),
                signed_projection=projection,orthogonal_error=np.linalg.norm(values-projection*truth)/norm,
                sign_agreement=np.mean(np.sign(values)==np.sign(truth))))
        for label,mask in support_masks(c,true_mag>0):
            if not mask.any():
                continue
            a=A[:,mask]
            truth=trueA[:,mask]
            mag=np.linalg.norm(a,axis=0)
            tmag=true_mag[mask]
            valid=(tmag>0)&(mag>0)
            shape=(a[:,valid]/mag[valid]-truth[:,valid]/tmag[valid]) if valid.any() else np.empty(0)
            output['support'].append(dict(ident,category=label,groups=int(mask.sum()),
                    amplitude_rmse=np.sqrt(np.mean((mag-tmag)**2)),lag_RMSE=np.sqrt(np.mean((a-truth)**2)),
                    lag_direction_rmse=np.sqrt(np.mean(shape**2)) if shape.size else np.nan,
                    GC_magnitude_RMSE=np.sqrt(np.mean((gc[:,mask]-c['data']['true_gc'][:,mask])**2)),
                    inactive_GC_amplification=float(np.sum(gc[:,mask]**2)) if label in ('unprotected-inactive','false-protected') else np.nan))
    for name,source in REF.items():
        if name=='BASE':
            A=c['A']; edges=[]
        else:
            A,spec,mat=archive['saved'][source]
            robust=w.robust_obs(obs,prep) if source==GLS else None
            reproduced,edges,_,_=w.correct(c,mat,robust)
            s.check(checks,name+' accepted array',reproduced,A,atol=1e-10)
            for field in ('score','raw_delta','bounded_delta','accepted_delta'):
                s.check(checks,name+' '+field,[x[field] for x in edges],
                        [archived[source,x['target'],x['source']][field] for x in edges],atol=1e-8)
        evaluate(name,A,edges,[],expected[source].get('gamma',1.),0.)
        for field in ('GC_NRMSE','GC_AUPRC','RelErr_A','protected_amplitude_RMSE'):
            s.check(checks,name+' '+field,output['metrics'][-1][field],expected[source][field],atol=1e-9)
    for name,kind,weight in options():
        began=perf_counter()
        A,edges,diag,gamma,_=update(c,geometry,name,kind,weight)
        if weight==0.:
            s.check(checks,name+' posterior-only array',A,arrays[POST],atol=1e-10)
            s.check(checks,name+' posterior-only score',[x['score'] for x in edges],
                    [archived[POST,x['target'],x['source']]['score'] for x in edges],atol=1e-8)
        evaluate(name,A,edges,diag,gamma,perf_counter()-began)
    base=output['support']
    look={x['category']:x['inactive_GC_amplification'] for x in base if x['method']=='BASE'}
    for row in base:
        row['inactive_GC_amplification']-=look[row['category']]
    for i,row in geometry.items():
        for k,(shift,limit,keep) in enumerate(row['temporal'],start=2):
            output['change'].append(dict(meta,target=i,history_end=k*1000,contrast=shift,threshold=limit,
                                        alarm=keep<1,compatibility=keep,coordinate_system='TARGET-FIXED'))
    output['reproduction'].extend(dict(meta,**x) for x in checks)
    return dict(rows=output,arrays=arrays,seconds=perf_counter()-started,peak_RSS=memory_use())


def evaluate_A(c,A,config):
    metrics,gc=r.evaluate(A,c['data'],c['protected'],config)
    truth=c['data']['truth']['A']
    active=(np.linalg.norm(truth,axis=0)>0)&d.q.OFF
    magnitude=np.linalg.norm(A[:,active],axis=0)
    reference=np.linalg.norm(truth[:,active],axis=0)
    valid=magnitude>1e-12
    lag=A[:,active][:,valid]/magnitude[valid]-truth[:,active][:,valid]/reference[valid]
    metrics['active_lag_direction_RMSE']=np.sqrt(np.mean(lag**2)) if lag.size else np.nan
    metrics['active_GC_RMSE']=np.sqrt(np.mean((gc[:,active]-c['data']['true_gc'][:,active])**2)) if gc is not None else np.nan
    return metrics,gc


def support_masks(c,active):
    off=d.q.OFF
    protected=c['protected']&off
    return [('protected-active',protected&active),('false-protected',protected&~active),
            ('missed-active',off&active&~protected),('unprotected-inactive',off&~active&~protected)]


def memory_use():
    info=psutil.Process().memory_info()
    return getattr(info,'peak_wset',info.rss)


def draw_projects(root,digest,c,config,prep,mem,confidence,index,cache,y):
    token=qrun.token(c['meta'])
    def build():
        F=prep['F']
        post_res=n.residualize(F,w.f.lag_response(cache['means'][:,:20,index]))
        post=d.sym(post_res.T@post_res+prep['posterior_covariance_correction'])
        obs,_,obs_res=w.f.observed_scatter(cache['z'][:,:,index],F,prep['gls']['V'])
        current=mem
        if mem['changes']:
            contrast=u.relative(np.cov(y,rowvar=False),mem['previous_covariance'])
            keep=min(1.,mem['rows'][-1]['threshold']/max(contrast,1e-30))**2
            current=dict(mem,changes=[*mem['changes'][:-1],keep])
        return projects(c,post,obs,post_res,obs_res,current,confidence)
    return unit(root,digest,f'{token}_projected_{index:02d}',build)


def draw_references(config,meta,index):
    old=saved(config,meta,f'_DRAW{index:02d}')
    inverse={source:name for name,source in REF.items()}
    rows=[dict(x,method=inverse[x['method']]) for x in old['edges'] if x['method'] in inverse]
    gc=[dict(x,method=inverse[x['method']]) for x in old['recovery'] if x['method'] in inverse]
    truth={(x['target'],x['source']):x for x in rows if x['method']==POST}
    return truth,rows,gc


def conditional_case(root,digest,c,config,oracle_only=False):
    started=perf_counter()
    prep,mem,confidence,_=inputs(c,config)
    meta=c['meta']
    token=qrun.token(meta)
    cache=saved(config,meta,'_noise_moments')
    if cache['means'].shape[2]!=32 or cache['z'].shape[2]!=32:
        raise ValueError('Expected 32 archived paired draws per conditional target')
    tr=c['data']['trials'][0]
    obs=tr['observed']
    rng=np.random.default_rng(np.random.SeedSequence([41056,round(100*meta['rho']),meta['window_end']]))
    L=np.linalg.cholesky(c['data']['truth']['R'])
    expected=r.s.j.i41.required(u.ROOT,config['ref_u'],token+'_NOISE_32')['manifest']
    all_rows=[]
    for i in range(32):
        y=tr['data']['x']@obs['C'].T+rng.standard_normal(obs['y'].shape)@L.T
        if r.s.j.array_hash(y)!=expected[i]['noise_sha256']:
            raise ValueError('Conditional measurement-noise archive mismatch')
        all_rows.append(draw_projects(root,digest,c,config,prep,mem,confidence,i,cache,y))
    archived=[draw_references(config,meta,i) for i in range(32)]
    if oracle_only:
        training=[risk_endpoints(row) for row in all_rows[:16]]
        weights={name:{} for name in ORACLES}
        for target,row in all_rows[0].items():
            ends=np.stack([value[target] for value in training])
            refs=np.array([[archived[i][0][target,j]['oracle_accepted'] for j in row['sources']] for i in range(16)])
            magnitude=np.array([archived[0][0][target,j]['true_amplitude'] for j in row['sources']])
            weight=f.risk_weights(ends[:,:,0],ends[:,:,1],refs)
            weights[ORACLES[0]][target]=.20*(magnitude>0)
            weights[ORACLES[1]][target]=weight
            weights[ORACLES[2]][target]=f.risk_weights(ends[:,:,0],ends[:,:,1],magnitude-row['old'])
            weights[ORACLES[3]][target]=weight
        indices=range(16,32)
    else:
        weights={}
        indices=range(32)
    def calculate(i):
        truth,reference_rows,reference_gc=archived[i]
        use=([ (name,'SCORE-FUSE-FIXED' if name==ORACLES[3] else 'DELTA-FUSE',0.) for name in ORACLES]
             if oracle_only else list(options(False)))
        rows,gc=list(reference_rows),list(reference_gc)
        spectral={}
        for name,kind,alpha in use:
            began=perf_counter()
            arr,details,_,gamma,_=update(c,all_rows[i],name,kind,alpha,weights.get(name))
            for detail in details:
                ref=truth[detail['target'],detail['source']]
                rows.append(dict(meta,method=name,draw=i,gamma=gamma,**detail,
                                 **{key:ref[key] for key in ('oracle_raw','oracle_bounded','oracle_accepted','oracle_score','true_amplitude')}))
            key=arr.tobytes()
            if key not in spectral:
                spectral[key]=evaluate_A(c,arr,config)[0]
            gc.append(dict(meta,method=name,draw=i,gamma=gamma,**spectral[key],coverage=sum(x['eligible'] for x in details),
                           seconds=perf_counter()-began))
        return dict(edges=rows,recovery=gc)
    stage='oracle' if oracle_only else 'conditional'
    units=[unit(root,digest,f'{token}_{stage}_{i:02d}',lambda:calculate(i)) for i in indices]
    return dict(edges=[x for a in units for x in a['edges']],recovery=[x for a in units for x in a['recovery']],
                seconds=perf_counter()-started,peak_RSS=memory_use(),smoother_calls=0)


def posterior(c,A):
    _,b,q,R,zero=v.models(c)['POST-RTS']
    state,local,contraction,_,_=v.posterior(c,(A,b,q,R,zero))
    means=state[:,:,0]
    matrix=p.moment_sets(means,c['F'],local,contraction,5,20)[0]['POST-EXPECTED']
    return means,matrix


def recenter(c,A):
    dirs={i:(sources,D,np.linalg.norm(A[:,i,sources],axis=0)) for i,(sources,D,_) in c['dirs'].items()}
    return dict(c,A=A,a=np.hstack(A),dirs=dirs)


def observation_metrics(c,A):
    trial=c['data']['trials'][0]
    # This is the same baseline training window. Likelihood is an in-sample safeguard.
    ll=float(v.observed_objective(c,trial['observed']['y'])(np.hstack(A))[0])
    hold=c['data']['trials'][6]
    if hold is None:
        return ll,np.nan
    o=hold['observed']
    q=np.diag(c['data']['param']['Q'])
    held=float(v.v.likelihood(o['y'],hold['phi']@c['b'].T,np.hstack(A),o['C'],q,o['R'])[0])
    return ll,held/len(o['y'])


def one_step(root,digest,c,config,nomination,arrays):
    started=perf_counter()
    prep=saved(config,c['meta'],'_A')
    A=c['A']
    post=arrays[POST]-A
    change=arrays[nomination]-A
    ratio=np.linalg.norm(change)/max(np.linalg.norm(post),1e-30)
    amp=np.linalg.norm(A,axis=0)[c['protected']]
    pd=np.linalg.norm(arrays[POST],axis=0)[c['protected']]-amp
    bounds=np.full_like(pd,np.inf)
    np.divide(np.where(pd>=0,2*amp,.75*amp),abs(pd),out=bounds,where=pd!=0)
    factor=min(ratio,float(np.min(bounds)))
    equal=w.u.t.accepted(A,np.hstack(A+factor*post))[0]
    controlled={'RESPONSE-BASE':A,'RESPONSE-POST':arrays[POST],'RESPONSE-FUSE-41W':arrays['FUSE-FIXED-41W'],
                'RESPONSE-SCORE-FUSE':arrays[nomination],'RESPONSE-EQUAL-NORM':equal,
                'RESPONSE-ORACLE':v.models(c)['POST-TRUE-MAG'][0]}
    rows=[]
    token=qrun.token(c['meta'])
    for name,arr in controlled.items():
        def calculate():
            radius=d.q.var_companion_spectral_radius(arr)
            if radius>=d.q.RADIUS:
                return [dict(c['meta'],method=name,status='UNSTABLE_GENERATOR',spectral_radius=radius)]
            means,mat=posterior(c,arr)
            truth=prep['reps']['TRUE']
            metrics,_=evaluate_A(c,arr,config)
            loglik,predictive=observation_metrics(c,arr)
            output=[]
            for anchor,context in [('original',c),('updated',recenter(c,arr))]:
                score,geometry=w.diagnostics(context,mat,truth)
                combined=dict(c['meta'],method=name,anchor=anchor,oracle=name=='RESPONSE-ORACLE',
                              equal_norm_error=np.linalg.norm(arr-A)-np.linalg.norm(change),update_norm=np.linalg.norm(arr-A),
                              state_NRMSE=u.relative(means[:,:20],c['data']['trials'][0]['data']['x']),
                              joint_error=u.relative(mat,truth),loglik=loglik,held_predictive_loglik_per_t=predictive,
                              **metrics)
                for sc,geo in zip(score,geometry):
                    output.append(dict(combined,**sc,curvature_error=geo['schur_error'],curvature_minimum=geo['minimum'],
                                       curvature_eigenvalues=geo['eigenvalues']))
            return output
        key=f'{token}_{nomination}_{name}'
        rows.extend(unit(root,digest,key,calculate))
    return dict(rows=rows,seconds=perf_counter()-started,smoother_calls=len(controlled),peak_RSS=memory_use())


def feedback(root,digest,c,config,nomination):
    prep,mem,confidence,_=inputs(c,config)
    modes={'POST-RECURRENT':(3,False),'FUSE-ONE-SHOT':(1,True),'FUSE-POST-REFINE':(3,True),'FUSE-RECURRENT':(3,True)}
    specs={name:(kind,alpha) for name,kind,alpha in options()}
    initial=c['A']
    base_amp=np.linalg.norm(initial,axis=0)[c['protected']]
    base_ll,_=observation_metrics(c,initial)
    token=qrun.token(c['meta'])
    started=perf_counter()
    rows=[]
    calls=0
    for name,(budget,fusion) in modes.items():
        current=initial
        previous=None
        ll=base_ll
        for iteration in range(1,budget+1):
            def step():
                means,post=posterior(c,current)
                mutable=recenter(c,current)
                obs=prep['reps']['GLS-NC']
                res=n.residualize(prep['F'],w.f.lag_response(means[:,:20]))
                design=projects(mutable,post,obs,res,prep['obs_res'],mem,confidence)
                branch=nomination if fusion and (iteration==1 or name=='FUSE-RECURRENT') else POST
                kind,alpha=specs.get(branch,('SCORE-FUSE-FIXED',0.))
                proposal,edge,_,_,_=update(mutable,design,branch,kind,alpha)
                increment=proposal-current
                observed_score=np.concatenate([x['O'][:-1,-1] for x in design.values()])
                posterior_score=np.concatenate([x['P'][:-1,-1] for x in design.values()])
                accepted=current
                now=ll
                scale=0.
                reason='SAFEGUARD_REJECTED'
                if sum(x['eligible'] for x in edge)<14:
                    reason='INSUFFICIENT_COVERAGE'
                elif np.linalg.norm(increment)<=1e-6*(1+np.linalg.norm(current)):
                    reason='SMALL_UPDATE'
                elif previous is not None and np.vdot(previous,increment)<-.5*np.linalg.norm(previous)*np.linalg.norm(increment):
                    reason='OSCILLATION'
                else:
                    G,h=w.pair(obs)
                    for gamma in (1.,.50,.25):
                        candidate=current+gamma*increment
                        mag=np.linalg.norm(candidate,axis=0)[c['protected']]
                        if np.any(mag<.25*base_amp) or np.any(mag>3*base_amp) or d.q.var_companion_spectral_radius(candidate)>=d.q.RADIUS:
                            continue
                        flat=np.hstack(candidate)
                        projected=np.concatenate([row['L'].T@(h[:,i]-G@flat[i]) for i,row in design.items()])
                        if np.linalg.norm(projected)>1.05*np.linalg.norm(observed_score)+1e-12:
                            continue
                        val=float(v.observed_objective(c,c['data']['trials'][0]['observed']['y'])(flat)[0])
                        if val>=ll-1e-8:
                            accepted,now,scale,reason=candidate,val,gamma,'ACCEPTED'
                            break
                metrics,_=evaluate_A(c,accepted,config)
                _,predictive=observation_metrics(c,accepted)
                values=dict(c['meta'],method=name,iteration=iteration,branch=branch,step_size=scale,reason=reason,
                            relative_update=u.relative(accepted,current),loglik=now,held_predictive_loglik_per_t=predictive,
                            projected_score_norm=np.linalg.norm([x['score'] for x in edge]),
                            disagreement=u.relative(observed_score,posterior_score),weights=[x['alpha'] for x in edge],
                            stability_margin=d.q.RADIUS-metrics['spectral_radius'],**metrics)
                return dict(A=accepted,row=values)
            result=unit(root,digest,f'{token}_{nomination}_{name}_{iteration}',step)
            calls+=1
            row=result['row']
            rows.append(row)
            if row['step_size']==0:
                break
            previous=result['A']-current
            current=result['A']
            ll=row['loglik']
    return dict(rows=rows,seconds=perf_counter()-started,smoother_calls=calls,peak_RSS=memory_use())
