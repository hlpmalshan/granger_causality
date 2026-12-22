"""Frozen target replay, joint fusion, and conditional evaluations for 41W."""
from time import perf_counter

import numpy as np
import psutil
from scipy.linalg import cho_solve

from experiments.experiment_41o import structure
from experiments.experiment_41v import __main__ as v
from src.stats import moment_fusion41w as f
from src.utils.qshrink38_io import unit

u,s,d,n,r,p,qrun=v.u,v.s,v.d,v.n,v.r,v.p,v.qrun
GRID=(0.,.05,.10,.20,.35,.50,.75,1.)
KINDS=('FUSE-RAW','FUSE-PSD-CAP','FUSE-JOINT-PSD','FUSE-SHRINK')
POLICIES=('FUSE-FIXED','FUSE-VARIANCE-WEIGHTED','FUSE-AGREEMENT-WEIGHTED',
          'FUSE-TEMPORAL-RELIABILITY','FUSE-PROJECTED-RELIABILITY')
POOL={'OBS-LOCAL':0.,'OBS-STATIC-POOL':1.,'OBS-EWMA-050':.5,'OBS-EWMA-080':.8,
      'OBS-EWMA-095':.95,'OBS-CHANGE-AWARE':.8}


def pair(matrix):
    width=matrix.shape[0]*5//6
    return matrix[:width,:width],matrix[:width,width:]


def validate():
    checks=u.validate()
    rng=np.random.default_rng(41081)
    F=np.linalg.qr(rng.normal(size=(35,3)))[0]
    V=np.array([[.7,.1],[.1,.4]])
    M=np.eye(len(F))-F@F.T
    ix=np.arange(len(F))[:,None]-np.array([1,2,3,4,5,0])
    direct=np.array([[M[ix[:,j,None]==ix[:,k]].sum() for k in range(6)] for j in range(6)])
    omega=f.projected_noise(F,V)
    s.check(checks,'full temporal noise correction vs dense projection',omega,np.kron(direct,V))
    draws=rng.normal(size=(8000,40,2))@np.linalg.cholesky(V).T
    average=np.mean([f.observed_scatter(y,F,V)[0] for y in draws],axis=0)
    s.check(checks,'zero-signal noise-corrected scatter Monte Carlo',average,np.zeros_like(omega),atol=.16)
    post=np.eye(3)
    obs=np.diag((-2.,1.,4.))
    cap=f.psd_cap(post,obs,0.)
    s.check(checks,'PSD cap analytic crossing',cap,1/3,atol=1e-7)
    for kind in KINDS:
        s.check(checks,kind+' zero endpoint',f.fused(post,obs,0.,kind,cap)[0],post)
    s.check(checks,'raw observation endpoint',f.fused(post,obs,1.,KINDS[0])[0],obs)
    s.check(checks,'equal-length static pooling',f.memory([(post,10)],obs,10,1)[0],(obs+post)/2)
    return checks


def prepare(root,digest,c,config):
    trial=c['data']['trials'][0]
    observed=trial['observed']
    F=c['F']
    checks=[]
    began=perf_counter()
    gls=d.gls_projection(observed['y'],observed['C'],observed['R'])
    obs,naive,res=f.observed_scatter(gls['z'],F,gls['V'])
    gls_seconds=perf_counter()-began
    s.check(checks,'GLS WC identity',gls['W']@observed['C'],np.eye(20))
    checks.append(dict(check='GLS numerical geometry',status='PASS',rank_C=gls['row']['rank_C'],
                       condition=gls['row']['cond_CtRinvC'],projected_noise_minimum=gls['row']['V_min_eig']))
    s.check(checks,'FWL exogenous annihilation',n.residualize(F,trial['phi'][5:]),np.zeros_like(trial['phi'][5:]))
    s.check(checks,'complete temporal correction block identity',np.column_stack(pair(obs)),
            np.column_stack(n.corrected_residualized(F,*pair_from_series(gls['z']),gls['V'])),atol=1e-8)
    began=perf_counter()
    plan,state,local,contracted,_=u.frozen(c['data'],c['fit'],c['a'],F,observed['R'])
    matrices,_=p.moment_sets(state,F,local,contracted,5,20)
    post=matrices['POST-EXPECTED']
    mean=matrices['POST-MEAN']
    post_res=n.residualize(F,f.lag_response(state[:,:20]))
    s.check(checks,'companion order',np.column_stack((state[4:-1],state[5:,:20])),f.lag_response(state[:,:20]))
    posterior_seconds=perf_counter()-began
    del plan
    true_aug=n.residualize(F,f.lag_response(trial['data']['x']))
    truth=true_aug.T@true_aug
    archive=c['archive']
    reps={'POST-EXPECTED':post,'POST-MEAN':mean,'GLS-NAIVE':naive,'GLS-NC':obs,'TRUE':truth}
    for name,matrix in reps.items():
        s.check(checks,name+' complete symmetry',matrix,matrix.T,atol=1e-8)
        for now,old in zip(pair(matrix),archive['moments'][name]):
            s.check(checks,name+' archived moment block',now,old,rtol=1e-9,atol=1e-7)
    ref=v.r.s.j.i41.required(v.ROOT,config['ref_v'],qrun.token(c['meta'])+'_POST-BASE')
    _,details,_,_=correct(c,post)
    for field in ('score','raw_delta','bounded_delta','accepted_delta'):
        s.check(checks,'41V reproduced '+field,[row[field] for row in details],
                [row[field] for row in ref['edges']],atol=1e-8)
    return dict(reps=reps,gls={key:gls[key] for key in ('W','V')},post_res=post_res,obs_res=res,
                F=F,dirs=c['dirs'],posterior_covariance_correction=local-contracted,checks=checks,
                state_NRMSE=u.relative(state[:,:20],trial['data']['x']),
                GLS_state_NRMSE=u.relative(gls['z'],trial['data']['x']),
                gls_seconds=gls_seconds,posterior_seconds=posterior_seconds)


def pair_from_series(z):
    aug=f.lag_response(z)
    return aug[:,:-z.shape[1]],aug[:,-z.shape[1]:]


def history(config,c,prep):
    meta=c['meta']
    stop=meta['window_end']
    item=qrun.item_for(meta)
    stream=structure.archive_unit(config,f'{r.s.g.label(item)}_{meta["scenario"]}_STREAM')
    values,changes,rows=[],[],[]
    prior_cov=None
    contrasts=[]
    for start in range(0,stop,1000):
        trial=r.s.n.window(stream,start,start+1000)
        y=trial['observed']['y']
        stated=c['data']['trials'][0]['observed']['y']
        if start==stop-1000:
            np.testing.assert_array_equal(y,stated)
            corrected=prep['reps']['GLS-NC']
        else:
            F,_=n.exogenous_basis(trial['phi'][5:])
            corrected,_,_=f.observed_scatter(y@prep['gls']['W'].T,F,prep['gls']['V'])
        cov=np.cov(y,rowvar=False)
        contrast=u.relative(cov,prior_cov) if prior_cov is not None else np.nan
        # Static reset is calibrated only on prior contrasts, with an absolute floor.
        limit=max(.20, 2*np.median(contrasts)) if contrasts else .20
        keep=1. if not np.isfinite(contrast) else min(1.,limit/max(contrast,1e-30))**2
        rows.append(dict(c['meta'],history_end=start+1000,contrast=contrast,threshold=limit,
                         detected=bool(keep<1),compatibility=keep))
        if values:
            changes.append(keep)
            contrasts.append(contrast)
        values.append((corrected,len(y)-5))
        prior_cov=cov
    previous=r.s.n.window(stream,stop-2000,stop-1000)['observed']['y'] if len(values)>1 else None
    return dict(history=values[:-1],changes=changes,rows=rows,
                previous_covariance=None if previous is None else np.cov(previous,rowvar=False))


def pools(mem,obs):
    flags=np.asarray(mem['changes'])<1.
    last=np.flatnonzero(flags)
    start=int(last[-1]+1) if len(last) else 0
    history=mem['history']
    return {name:f.memory(history[start:] if name=='OBS-STATIC-POOL' else history,
                          obs,995,rate,mem['changes'] if name=='OBS-CHANGE-AWARE' else None)
            for name,rate in POOL.items()}


def correct(c,matrix,robust=None):
    return u.corrected(c['data'],c['A'],c['a'],c['protected'],c['dirs'],pair(matrix),
                       robust=None if robust is None else [pair(x) for x in robust])


def weights(c,post,obs,post_res,obs_res,compatibility):
    directions,ps,os,strength=[],[],[],[]
    G,h=pair(post)
    J,k=pair(obs)
    for i,(_,D,_) in c['dirs'].items():
        N,_=n.nuisance_basis(c['a'],c['protected'],i,'N1')
        system=n.orthogonal(G,h[:,i]-G@c['a'][i],D,N)
        L=D
        if system.get('chol') is not None and system['basis'].shape[1]:
            L=D-system['basis']@cho_solve(system['chol'],system['K'].T)
        directions.append((i,L))
        ps.extend(L.T@(h[:,i]-G@c['a'][i]))
        os.extend(L.T@(k[:,i]-J@c['a'][i]))
        strength.extend(np.maximum(np.diag(system['H']),0.))
    return f.reliability(post_res,obs_res,c['a'],directions,np.asarray(ps),np.asarray(os),compatibility,np.asarray(strength))


def candidates(c,post,obs,post_res,obs_res,mem,full=True):
    tolerance=1e-10*max(1.,np.linalg.norm(post,2))
    cap=f.psd_cap(post,obs,tolerance)
    for kind in KINDS:
        for alpha in GRID:
            began=perf_counter()
            mat,used,change=f.fused(post,obs,alpha,kind,cap)
            yield dict(method=f'{kind}-{alpha:.2f}',family=kind,alpha=alpha,alpha_used=used,
                       regularization=change,fusion_seconds=perf_counter()-began,cap=cap),mat
    pool=pools(mem,obs)
    if full:
        for name,(mat,ess) in pool.items():
            yield dict(method=name,family='temporal',effective_transitions=ess),mat
    W,diag=weights(c,post,obs,post_res,obs_res,mem['changes'][-1] if mem['changes'] else 1.)
    for name,alpha in W.items():
        estimate=pool['OBS-CHANGE-AWARE'][0] if name=='FUSE-TEMPORAL-RELIABILITY' else obs
        began=perf_counter()
        max_weight=cap if estimate is obs else f.psd_cap(post,estimate,tolerance)
        mat,used,change=f.fused(post,estimate,alpha,'FUSE-PSD-CAP',max_weight)
        yield dict(method=name,family='policy',alpha=alpha,alpha_used=used,regularization=change,
                   cap=max_weight,fusion_seconds=perf_counter()-began,**diag),mat


def diagnostics(c,mat,truth):
    G,h=pair(mat)
    trueG,trueH=pair(truth)
    scores,information=[],[]
    for target,(sources,D,_) in c['dirs'].items():
        N,_=n.nuisance_basis(c['a'],c['protected'],target,'N1')
        sample,diag,_,_=u.raw_row(G,h,c['a'],target,D,N)
        ref,_,_,_=u.raw_row(trueG,trueH,c['a'],target,D,N)
        obs,want=sample['score'],ref['score']
        norm=max(np.linalg.norm(want),1e-30)
        proj=obs@want/norm**2
        meta=dict(target=target,dimensions=len(sources),scalar=len(sources)==1)
        scores.append(dict(meta,norm_ratio=np.linalg.norm(obs)/norm,signed_projection=proj,
                           normalized_error=u.relative(obs,want),orthogonal_error=np.linalg.norm(obs-proj*want)/norm,
                           cosine=obs@want/max(np.linalg.norm(obs)*norm,1e-30),sign_agreement=np.mean(np.sign(obs)==np.sign(want))))
        information.append(dict(meta,minimum=diag['minimum'],condition=diag['condition'],
                                 eigenvalues=diag['eigenvalues'].tolist(),schur_error=u.relative(sample['H'],ref['H']),
                                 projected_error=u.relative(D.T@G@D,D.T@trueG@D)))
    return scores,information


def robust_obs(obs, prep):
    noise=f.projected_noise(prep['F'],prep['gls']['V'])
    return [obs+(1-scale)*noise for scale in (.9,1.1)]


def reproduce(c,config,prep):
    checks=[]
    archive={row['method']:row for row in c['archive']['recovery']}
    obs=prep['reps']['GLS-NC']
    post=prep['reps']['POST-EXPECTED']
    values={'BASE':c['A'],u.PRIMARY:correct(c,post)[0],
            'SELF-AMP-GLS-NC':correct(c,obs,robust_obs(obs,prep))[0],
            'SELF-AMP-POST-MEAN':correct(c,prep['reps']['POST-MEAN'])[0]}
    for method,arr in values.items():
        row,_=r.evaluate(arr,c['data'],c['protected'],config)
        old=archive[method]
        for field in ('GC_NRMSE','GC_AUPRC','RelErr_A','protected_amplitude_RMSE'):
            s.check(checks,method+' '+field,row[field],old[field],atol=1e-8)
    s.check(checks,'accepted posterior estimate',values[u.PRIMARY],c['archive']['accepted'][u.PRIMARY],atol=1e-9)
    return checks


def nominal(root,digest,c,config,prep,mem):
    reps=prep['reps']
    post,obs,truth=(reps[name] for name in ('POST-EXPECTED','GLS-NC','TRUE'))
    truth_mag=np.linalg.norm(c['data']['truth']['A'],axis=0)
    reference={(row['target'],row['source']):row for row in correct(c,truth)[1]}
    baseline,base_gc=r.evaluate(c['A'],c['data'],c['protected'],config)
    meta=c['meta']
    archive=c['archive']
    checks=[]
    metrics=('GC_NRMSE','GC_AUPRC','RelErr_A','protected_amplitude_RMSE')
    old={row['method']:row for row in archive['recovery']}
    for field in metrics:
        s.check(checks,'BASE '+field,baseline[field],old['BASE'][field],atol=1e-9)
    output={key:[] for key in ('moment','psd','weights','temporal','score','information','edge','support',
                               'recovery','frequency','runtime','reproduction')}
    output['recovery'].append(dict(meta,method='BASE',**baseline))
    output['frequency'].extend(r.spectra_rows(meta,'BASE',base_gc,c['data']['true_gc']))
    rts=v.r.s.j.i41.required(v.ROOT,config['ref_v'],qrun.token(meta)+'_POST-RTS')
    output['recovery'].append(dict(rts['recovery'],method='RTS-EM-CORR'))
    output['frequency'].extend(dict(row,method='RTS-EM-CORR') for row in rts['frequency'])
    saved={}
    spectral={c['A'].tobytes():(baseline,base_gc)}
    controls=[(dict(method=name,family='baseline'),reps[rep]) for name,rep in
              [(u.PRIMARY,'POST-EXPECTED'),('SELF-AMP-GLS-NC','GLS-NC'),('SELF-AMP-POST-MEAN','POST-MEAN'),
               ('SELF-AMP-GLS-NAIVE','GLS-NAIVE')]]
    options=list(candidates(c,post,obs,prep['post_res'],prep['obs_res'],mem))
    for spec,mat in [*controls,*options]:
        began=perf_counter()
        method=spec['method']
        info=dict(meta,**spec)
        robust=robust_obs(obs,prep) if method in ('SELF-AMP-GLS-NC','FUSE-RAW-1.00','OBS-LOCAL') else None
        arr,rows,gamma,radius=correct(c,mat,robust)
        elapsed=perf_counter()-began
        began=perf_counter()
        key=arr.tobytes()
        if key not in spectral:
            spectral[key]=r.evaluate(arr,c['data'],c['protected'],config)
        metrics_row,gc=spectral[key]
        saved[method]=(arr,spec,mat)
        output['recovery'].append(dict(info,**metrics_row,gamma=gamma,covered_dimensions=sum(row['eligible'] for row in rows),
                                       seconds=elapsed+perf_counter()-began+spec.get('fusion_seconds',0.)))
        if method in (u.PRIMARY,'SELF-AMP-GLS-NC','SELF-AMP-POST-MEAN'):
            for field in metrics:
                s.check(checks,method+' '+field,metrics_row[field],old[method][field],atol=1e-8)
        output['frequency'].extend(r.spectra_rows(meta,method,gc,c['data']['true_gc']))
        eig=np.linalg.eigvalsh(mat)
        tol=1e-10*max(1.,abs(eig).max())
        output['psd'].append(dict(info,minimum=eig[0],negative_count=int(sum(eig<-tol)),
                                  rank=int(sum(abs(eig)>tol)),condition=max(abs(eig))/max(tol,min(abs(eig))),
                                  tolerance=tol))
        G,h=pair(mat)
        tG,tH=pair(truth)
        geometry=dict(info,joint_error=u.relative(mat,truth),gram_error=u.relative(G,tG),cross_error=u.relative(h,tH),
                      posterior_distance=u.relative(mat,post),observed_distance=u.relative(mat,obs),
                      state_NRMSE=(prep['state_NRMSE'] if 'POST' in method else prep['GLS_state_NRMSE']
                                   if method.startswith('SELF-AMP-GLS') else np.nan))
        output['moment'].append(geometry)
        if spec['family']=='temporal':
            output['temporal'].append(dict(geometry,**metrics_row))
        if spec['family']=='policy':
            output['weights'].append(dict(info,oracle=False))
        scores,information=diagnostics(c,mat,truth)
        output['score'].extend(dict(info,**row) for row in scores)
        output['information'].extend(dict(info,**row) for row in information)
        for row in rows:
            i,j=row['target'],row['source']
            oracle=reference[i,j]
            output['edge'].append(dict(info,**row,true_magnitude=truth_mag[i,j],true_score=oracle['score'],
                                       true_raw=oracle['raw_delta'],true_accepted=oracle['accepted_delta']))
        active=truth_mag>0
        for category,mask in [('protected-active',active&c['protected']),('false-protected',~active&c['protected']),
                              ('missed-active',active&d.q.OFF&~c['protected'])]:
            if mask.any():
                output['support'].append(dict(info,category=category,groups=int(mask.sum()),
                    amplitude_rmse=np.sqrt(np.mean((np.linalg.norm(arr,axis=0)[mask]-truth_mag[mask])**2)),
                    lag_rmse=np.sqrt(np.mean((arr[:,mask]-c['data']['truth']['A'][:,mask])**2))))
        output['runtime'].append(dict(meta,method=method,correction_seconds=elapsed,
                                      fusion_seconds=spec.get('fusion_seconds',0.),evaluation_seconds=perf_counter()-began,
                                      peak_RSS=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)))
    grid=[row for row in output['recovery'] if row['method'].startswith('FUSE-RAW-')]
    for field in ('protected_amplitude_RMSE','GC_NRMSE'):
        winner=min(grid,key=lambda row:row[field])
        output['weights'].append(dict(meta,method='ORACLE-GRID-'+field,oracle=True,alpha=winner['alpha'],value=winner[field]))
    output['reproduction'].extend(dict(meta,**row) for row in checks)
    return dict(rows=output,saved=saved)


def conditional(root,digest,c,config,prep,mem,draws):
    token=qrun.token(c['meta'])
    trial=c['data']['trials'][0]
    obs=trial['observed']
    x=trial['data']['x']
    rng=np.random.default_rng(np.random.SeedSequence([41056,round(100*c['meta']['rho']),c['meta']['window_end']]))
    chol=np.linalg.cholesky(c['data']['truth']['R'])
    y=np.stack([x@obs['C'].T+rng.standard_normal(obs['y'].shape)@chol.T for _ in range(draws)],axis=2)
    archive=r.s.j.i41.required(u.ROOT,config['ref_u'],token+'_NOISE_32')
    for row in archive['manifest'][:draws]:
        if r.s.j.array_hash(y[:,:,row['draw']])!=row['noise_sha256']:
            raise ValueError(f'{token}: measurement-noise schedule mismatch')
    def representations():
        started=perf_counter()
        A,b,q,R,delta=v.models(c)['POST-BASE']
        plan=p.covariance_plan(c['a'],q,obs['C'],R,delta,len(y))
        means=p.means(plan,y,trial['phi']@b.T)
        z=np.stack([y[:,:,i]@prep['gls']['W'].T for i in range(draws)],axis=2)
        return dict(means=means,z=z,seconds=perf_counter()-started)
    cache=unit(root,digest,token+'_noise_moments',representations)
    by_draw={i:{} for i in range(draws)}
    for row in archive['rows']:
        if row['draw']<draws and row['representation'] in ('GLS-NC','POST-EXPECTED'):
            by_draw[row['draw']][row['representation'],row['target'],row['source']]=row
    results=[]
    for i in range(draws):
        results.append(unit(root,digest,f'{token}_DRAW{i:02d}',lambda:noise_draw(
            c,config,prep,mem,i,cache['means'][:,:,i],cache['z'][:,:,i],y[:,:,i],by_draw[i])))
    return dict(edges=[row for result in results for row in result['edges']],
                recovery=[row for result in results for row in result['recovery']],
                seconds=cache['seconds']+sum(result['seconds'] for result in results))


def noise_draw(c,config,prep,mem,index,mean,z,y,saved):
    started=perf_counter()
    F=prep['F']
    obs,_,obs_res=f.observed_scatter(z,F,prep['gls']['V'])
    post_res=n.residualize(F,f.lag_response(mean[:,:20]))
    post=d.sym(post_res.T@post_res+prep['posterior_covariance_correction'])
    if mem['changes']:
        contrast=u.relative(np.cov(y,rowvar=False),mem['previous_covariance'])
        keep=min(1.,mem['rows'][-1]['threshold']/max(contrast,1e-30))**2
        mem=dict(mem,changes=[*mem['changes'][:-1],keep])
    if np.linalg.eigvalsh(post)[0] < -1e-10*max(1.,np.linalg.norm(post,2)):
        raise ArithmeticError('Conditional posterior scatter lost PSD')
    current=[(dict(method=u.PRIMARY),post),(dict(method='SELF-AMP-GLS-NC'),obs),
             (dict(method='OBS-CHANGE-AWARE'),pools(mem,obs)['OBS-CHANGE-AWARE'][0]),
             *candidates(c,post,obs,post_res,obs_res,mem,False)]
    edges,recovery=[],[]
    spectral={}
    for spec,mat in current:
        name=spec['method']
        rob=robust_obs(obs,prep) if name in ('SELF-AMP-GLS-NC','FUSE-RAW-1.00') else None
        arr,steps,gamma,radius=correct(c,mat,rob)
        meta=dict(c['meta'],**spec,draw=index,gamma=gamma)
        for row in steps:
            key=(row['target'],row['source'])
            original=saved['GLS-NC',*key]
            if name in (u.PRIMARY,'SELF-AMP-GLS-NC'):
                reference=saved['POST-EXPECTED' if name==u.PRIMARY else 'GLS-NC',*key]
                np.testing.assert_allclose([row['score'],row['accepted_delta']],
                    [reference['score'],reference['accepted_delta']],rtol=1e-9,atol=1e-7)
            edges.append(dict(meta,**row,**{key:original[key] for key in ('oracle_raw','oracle_bounded',
                                'oracle_accepted','oracle_score','true_amplitude')}))
        if name in (*POLICIES,u.PRIMARY,'SELF-AMP-GLS-NC','OBS-CHANGE-AWARE'):
            key=arr.tobytes()
            if key not in spectral:
                spectral[key]=r.evaluate(arr,c['data'],c['protected'],config)[0]
            recovery.append(dict(meta,**spectral[key],coverage=sum(row['eligible'] for row in steps)))
    return dict(edges=edges,recovery=recovery,seconds=perf_counter()-started)


def response(root,digest,c,config,prep,nomination,saved):
    A=c['A']
    truth=c['data']['truth']['A']
    mag=np.linalg.norm(truth,axis=0)
    oracle=A.copy()
    for target,(sources,D,_) in c['dirs'].items():
        for source,axis in zip(sources,D.T):
            oracle[:,target,source]=axis.reshape(5,20)[:,source]*mag[target,source]
    _,b,q,R,delta=v.models(c)['POST-BASE']
    keys={'POST-EXPECTED':saved[u.PRIMARY][0],'GLS-NC':saved['SELF-AMP-GLS-NC'][0],
          nomination:saved[nomination][0],'ORACLE-MAGNITUDE':oracle}
    rows=[]
    token=qrun.token(c['meta'])
    for name,endpoint in keys.items():
        for gamma in (0.,.25,.50,1.):
            key=f'{token}_response_{name}_{gamma:.2f}' if gamma else token+'_response_zero'
            generated=A+gamma*(endpoint-A)
            def measure():
                began=perf_counter()
                radius=d.q.var_companion_spectral_radius(generated)
                if radius>=d.q.RADIUS:
                    return dict(status='UNSTABLE_GENERATOR',generator_radius=radius,seconds=perf_counter()-began)
                analysis=v.analyze(c,'41W-RESPONSE',(generated,b,q,R,delta),config)
                scores=analysis['scores']
                fidelity={k:x for k,x in analysis['fidelity'].items() if k not in (*u.KEY,'method')}
                recovery={k:x for k,x in analysis['recovery'].items() if k not in (*u.KEY,'method')}
                evaluation,_=r.evaluate(generated,c['data'],c['protected'],config)
                return dict(**fidelity,**recovery,generator_radius=radius,
                    GC_NRMSE_generating=evaluation['GC_NRMSE'],generator_protected_RMSE=evaluation['protected_amplitude_RMSE'],
                    seconds=perf_counter()-began,**{field:np.nanmedian([row[field] for row in scores]) for field in
                        ('normalized_error','norm_ratio','cosine','orthogonal_error','correction_error')})
            row=unit(root,digest,key,measure)
            rows.append(dict(c['meta'],method=name,generating_gamma=gamma,oracle=name.startswith('ORACLE'),
                             anchor='ARCHIVED-A',uncertainty='FROZEN',**row))
    return rows


def refinement(root,digest,c,config,prep,mem,nomination,saved):
    trial=c['data']['trials'][0]
    y=trial['observed']['y']
    ll=v.observed_objective(c,y)
    _,b,q,R,delta=v.models(c)['POST-BASE']
    baseline=c['A']
    base_mag=np.linalg.norm(baseline,axis=0)
    post0,obs=prep['reps']['POST-EXPECTED'],prep['reps']['GLS-NC']
    pool_mat=pools(mem,obs)['OBS-CHANGE-AWARE'][0]
    token=qrun.token(c['meta'])
    methods={'POST-ONE-SHOT':(False,1),'POST-RECURRENT':(False,3),'FUSE-ONE-SHOT':(True,1),
             'FUSE-POST-REFINE':(True,3),'FUSE-RECURRENT':(True,3)}
    def row_scores(A,mat):
        G,h=pair(mat)
        result=[]
        a=np.hstack(A)
        for i,(_,D,_) in c['dirs'].items():
            N,_=n.nuisance_basis(a,c['protected'],i,'N1')
            sys=n.orthogonal(G,h[:,i]-G@a[i],D,N)
            result.extend(sys['score'])
        return np.asarray(result)
    first_ll=float(ll(c['a'])[0])
    rows,edges,frequency,geometry=[],[],[],[]
    for method,(fusion,budget) in methods.items():
        current=baseline
        prior_change=None
        likelihood=first_ll
        for step in range(1,budget+1):
            def update():
                began=perf_counter()
                flat=np.hstack(current)
                dirs={i:(src,D,np.linalg.norm(current[:,i,src],axis=0)) for i,(src,D,_) in c['dirs'].items()}
                recentered=dict(c,A=current,a=flat,dirs=dirs)
                anchored=obs
                if step==1:
                    post=post0
                    state_error=prep['state_NRMSE']
                else:
                    state,local,contraction,_,_=v.posterior(c,(current,b,q,R,delta))
                    post=p.moment_sets(state[:,:,0],c['F'],local,contraction,5,20)[0]['POST-EXPECTED']
                    state_error=u.relative(state[:,:20,0],trial['data']['x'])
                if fusion and step==1:
                    mat=saved[nomination][2]
                    if nomination=='FUSE-TEMPORAL-RELIABILITY':
                        anchored=pool_mat
                elif fusion and method=='FUSE-RECURRENT':
                    mix=saved[nomination][1]['alpha_used']
                    anchored=pool_mat if nomination=='FUSE-TEMPORAL-RELIABILITY' else obs
                    cap=f.psd_cap(post,anchored,1e-10*max(1.,np.linalg.norm(post,2)))
                    mat=f.fused(post,anchored,mix,'FUSE-PSD-CAP',cap)[0]
                else:
                    mat=post
                proposal,detail,_,_=correct(recentered,mat)
                accepted=current
                P,O,M=(row_scores(current,x) for x in (post,anchored,mat))
                change=proposal-current
                reason='REJECTED_TRUST_LIKELIHOOD_OR_OBSERVATION'
                latest=likelihood
                gamma=0.
                if sum(row['eligible'] for row in detail)<14:
                    reason='INSUFFICIENT_INFORMATION'
                elif prior_change is not None and np.vdot(prior_change,change)<-.5*np.linalg.norm(prior_change)*np.linalg.norm(change):
                    reason='OSCILLATION'
                elif np.linalg.norm(change)<=1e-6*(1+np.linalg.norm(current)):
                    reason='SMALL_CHANGE'
                else:
                    for scale in (1.,.5,.25,.125):
                        candidate=current+scale*change
                        mag=np.linalg.norm(candidate,axis=0)
                        if (np.any(mag[c['protected']]<.25*base_mag[c['protected']]) or
                            np.any(mag[c['protected']]>3*base_mag[c['protected']]) or
                            d.q.var_companion_spectral_radius(candidate)>=d.q.RADIUS):
                            continue
                        if np.linalg.norm(row_scores(candidate,anchored))>1.05*np.linalg.norm(O)+1e-10:
                            continue
                        new_ll=float(ll(np.hstack(candidate))[0])
                        if new_ll>=likelihood-1e-8:
                            accepted,latest,gamma=candidate,new_ll,scale
                            reason='ACCEPTED'
                            break
                metrics,gc=r.evaluate(accepted,c['data'],c['protected'],config)
                meta=dict(c['meta'],method=method,step=step)
                row=dict(meta,**metrics,update_status=reason,accepted=bool(gamma),observed_loglik=latest,
                         predictive_validation='UNASSESSED_NO_INDEPENDENT_TRAINING_FIT',state_NRMSE=state_error,
                         gamma=gamma,relative_update=u.relative(accepted,current),posterior_score_norm=np.linalg.norm(P),
                         observation_score_norm=np.linalg.norm(O),fused_score_norm=np.linalg.norm(M),
                         score_disagreement=u.relative(P,O),covered_dimensions=sum(x['eligible'] for x in detail),
                         seconds=perf_counter()-began)
                mag=np.linalg.norm(accepted,axis=0)
                truth=np.linalg.norm(c['data']['truth']['A'],axis=0)
                _,geom=diagnostics(recentered,mat,prep['reps']['TRUE'])
                edge=[dict(meta,**x,actual_delta=mag[x['target'],x['source']]-x['baseline'],
                           amplitude=mag[x['target'],x['source']],true_magnitude=truth[x['target'],x['source']])
                      for x in detail]
                return dict(row=row,A=accepted,edge=edge,geom=[dict(meta,**x) for x in geom],
                            frequency=r.spectra_rows(c['meta'],method,gc,c['data']['true_gc']))
            result=unit(root,digest,f'{token}_{nomination}_{method}_{step}',update)
            rows.append(result['row'])
            edges.extend(result['edge'])
            geometry.extend(result['geom'])
            frequency.extend(dict(x,step=step) for x in result['frequency'])
            if not result['row']['accepted']:
                break
            prior_change=result['A']-current
            current=result['A']
            likelihood=result['row']['observed_loglik']
    return dict(rows=rows,edge=edges,frequency=frequency,geometry=geometry)
