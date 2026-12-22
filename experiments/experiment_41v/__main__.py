"""Posterior score attribution and restricted observed-information diagnostics."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41o.__main__ import dispatch
from experiments.experiment_41o_reduced import historical
from experiments.experiment_41u import __main__ as u
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.stats import observed_amplitude41v as v
from src.stats.attribution_report41v import interpretation, runtime_comparison
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

s,t,d,n,r,p,qrun=u.s,u.t,u.d,u.n,u.r,u.p,u.qrun
ROOT=Path('results/experiment_41v_posterior_score_attribution')
KEY=u.KEY
STAGES=('validation','attribution','observed-information','conditional-noise','covariance-pilot')
THRESHOLD=.10
STEP=.0001


def validate():
    rows=u.validate()
    rng=np.random.default_rng(41073)
    y=rng.normal(size=(32,3))
    C=rng.normal(size=(3,2))
    a=np.array([[.3,.04],[-.09,.2]])
    q=np.array([.3,.55])
    R=np.diag([.8,.6,1.1])
    drive=rng.normal(scale=.1,size=(len(y),2))
    fun=lambda a:v.likelihood(y,drive,a,C,q,R)
    directional=np.zeros_like(a)
    directional[0,1]=1.
    _,gradient,curvature=v.directional(fun,a,[directional],step=1e-4)
    history=p.covariance_plan(a,q,C,R,np.zeros((2,2)),len(y))
    state=p.means(history,y,drive)[:,:,0]
    local=p.local_covariances(history['P'],history['J'],1,2)
    G=state[:-1].T@state[:-1]+local[:2,:2]
    h=state[:-1].T@(state[1:]-drive[1:])+local[:2,2:]
    fisher=((h.T-a@G)/q[:,None])[0,1]
    s.check(rows,'synthetic Fisher identity',gradient[0,0],fisher,atol=1e-6)
    s.check(rows,'batch innovation likelihood',v.likelihood(np.stack((y,y),axis=2),drive,a,C,q,R),
            np.repeat(fun(a),2),atol=1e-10)
    legacy=observed_loglikelihood(y,drive,a[None],C,np.diag(q),R)
    s.check(rows,'historical likelihood jitter comparison',fun(a)[0],legacy,atol=1e-6)
    assert np.isfinite(curvature).all()
    return rows


def context(root,digest,config,meta,entry):
    began=perf_counter()
    data,fit,A,protected,geom,pilot,ref,checks,_,raw,_,_=u.load(root,digest,config,meta,entry)
    Z,X,U,F,a,truth,b,btrue=raw
    saved=r.s.j.i41.required(u.ROOT,config['ref_u'],qrun.token(meta)+'_FIDELITY')
    return dict(meta=meta,data=data,fit=fit,A=A,protected=protected,dirs=geom['arrays']['dirs'],
                ref=ref,F=F,a=a,truth=truth,b=b,btrue=btrue,archive=saved,
                archive_seconds=perf_counter()-began)


def models(c):
    A,truth,data=c['A'],c['data']['truth']['A'],c['data']
    obs=data['trials'][0]['observed']
    q=np.diag(data['param']['Q'])
    true_q=np.diag(data['truth']['Q'])
    R=obs['R']
    true_R=data['truth']['R']
    delta=u.vb.correction(c['fit']['arrays']['cov'],q)
    true_delta=u.vb.correction(c['fit']['arrays']['cov'],true_q)
    mag=A.copy()
    info=d.q.polar(A,truth)
    valid=info['valid']&c['protected']
    mag[:,valid]*=info['true_magnitude'][valid]/info['estimated_magnitude'][valid]
    cross=A.copy()
    cross[:,d.q.OFF]=truth[:,d.q.OFF]
    self_only=A.copy()
    self_only[:,~d.q.OFF]=truth[:,~d.q.OFF]
    return {
        'POST-BASE':(A,c['b'],q,R,delta),
        'POST-TRUE-Q':(A,c['b'],true_q,R,true_delta),
        'POST-TRUE-Q-FIXED-PSEUDO':(A,c['b'],true_q,R,delta),
        'POST-TRUE-R':(A,c['b'],q,true_R,delta),
        'POST-TRUE-QR':(A,c['b'],true_q,true_R,true_delta),
        'POST-TRUE-B':(A,c['btrue'],q,R,delta),
        'POST-PSEUDO-050':(A,c['b'],q,R,.5*delta),
        'POST-PSEUDO-025':(A,c['b'],q,R,.25*delta),
        'POST-RTS':(A,c['b'],q,R,np.zeros_like(delta)),
        'POST-TRUE-MAG':(mag,c['b'],q,R,delta),
        'POST-TRUE-CROSS':(cross,c['b'],q,R,delta),
        'POST-TRUE-SELF':(self_only,c['b'],q,R,delta),
        'POST-TRUE-A':(truth,c['b'],q,R,delta),
        'POST-TRUE-A-QR':(truth,c['b'],true_q,true_R,true_delta),
        'POST-TRUE-ALL':(truth,c['btrue'],true_q,true_R,np.zeros_like(delta)),
    }


def posterior(c,parameters,y=None,keep_plan=False):
    A,b,q,R,delta=parameters
    trial=c['data']['trials'][0]
    obs=trial['observed']
    if y is None:
        y=obs['y']
    started=perf_counter()
    plan=p.covariance_plan(np.hstack(A),q,obs['C'],R,delta,len(y))
    cov_seconds=perf_counter()-started
    started=perf_counter()
    local=p.local_covariances(plan['P'],plan['J'],5,20)
    contracted=p.contraction(plan['P'],plan['J'],c['F'],5,20,deterministic_shift=True)
    contraction_seconds=perf_counter()-started
    started=perf_counter()
    means=p.means(plan,y,trial['phi']@b.T)
    seconds=dict(covariance_plan=cov_seconds,covariance_contraction=contraction_seconds,mean_pass=perf_counter()-started)
    return means,local,contracted,seconds,plan if keep_plan else None


def covariance_id(c):
    data=c['data']
    obs=data['trials'][0]['observed']
    error=float(np.linalg.norm(obs['R']-data['truth']['R']))
    qdiag=np.diag(np.diag(data['truth']['Q']))
    return dict(c['meta'],R_identical=bool(np.array_equal(obs['R'],data['truth']['R'])),R_difference=error,
                Q_identical=bool(np.array_equal(data['param']['Q'],qdiag)),
                Q_difference=np.linalg.norm(data['param']['Q']-qdiag),
                true_Q_off_diagonal=np.linalg.norm(data['truth']['Q']-qdiag))


def analyze(c,name,parameters,config):
    state,local,contracted,cost,plan=posterior(c,parameters,keep_plan=name in ('POST-BASE','POST-RTS'))
    mean=state[:,:,0]
    reps,ordinary=p.moment_sets(mean,c['F'],local,contracted,5,20)
    estimate=reps['POST-EXPECTED']
    plain=ordinary+local
    reference=c['ref']['TRUE'][1.]
    trial=c['data']['trials'][0]
    _,_,Z,X=d.moments(trial['data']['x'],trial['phi'],0*c['b'])
    meta=dict(c['meta'],method=name)
    fidelity=dict(meta,state_NRMSE=u.relative(mean[:,:20],trial['data']['x']),
                  unprojected_gram_error=u.relative(plain[:100,:100],Z.T@Z),
                  unprojected_cross_error=u.relative(plain[:100,100:],Z.T@X),
                  residualized_gram_error=u.relative(estimate[:100,:100],reference[0]),
                  residualized_cross_error=u.relative(estimate[:100,100:],reference[1]),
                  covariance_fraction=np.linalg.norm(local-contracted)/np.linalg.norm(estimate),
                  projected_covariance_norm=np.linalg.norm(contracted),
                  minimum_augmented_eigenvalue=np.linalg.eigvalsh(estimate)[0])
    G,h=estimate[:100,:100],estimate[:100,100:]
    scores,info=[],[]
    for i,(sources,D,old) in c['dirs'].items():
        N,_=n.nuisance_basis(c['a'],c['protected'],i,'N1')
        truth,_,_,delta=u.raw_row(*reference,c['a'],i,D,N)
        value,diag,issues,proposal=u.raw_row(G,h,c['a'],i,D,N)
        ref=truth['score']
        score=value['score']
        norm=max(np.linalg.norm(ref),1e-30)
        align=score@ref/norm**2
        observed=np.linalg.norm(score)
        item=dict(meta,target=i,dimensions=len(sources),scalar=len(sources)==1)
        retained=n.retained(value['H'],truth['H'])
        info.append(dict(item,projected_error=u.relative(D.T@G@D,D.T@reference[0]@D),
                         schur_error=u.relative(value['H'],truth['H']),minimum=diag['minimum'],
                         condition=diag['condition'],retained=retained.tolist(),eigenvalues=diag['eigenvalues'].tolist()))
        for j,source in enumerate(sources):
            scores.append(dict(item,source=source,score=score[j],true_score=ref[j],normalized_error=u.relative(score,ref),
                 cosine=score@ref/max(norm*observed,1e-30),signed_projection=align,orthogonal_error=
                 np.linalg.norm(score-align*ref)/norm,norm_ratio=observed/norm,sign_match=np.sign(score[j])==np.sign(ref[j]),
                 raw_delta=proposal[j],true_delta=delta[j],correction_error=abs(proposal[j]-delta[j])))
    started=perf_counter()
    array,details,gamma,radius=u.corrected(c['data'],c['A'],c['a'],c['protected'],c['dirs'],(G,h))
    correction=perf_counter()-started
    started=perf_counter()
    metric,gc=r.evaluate(array,c['data'],c['protected'],config)
    recovery=dict(meta,**metric,gamma=gamma,coverage=sum(row['eligible'] for row in details))
    runtime=dict(meta,**cost,correction=correction,GC_seconds=perf_counter()-started,
                 archive_seconds=c['archive_seconds'],RSS=getattr(psutil.Process().memory_info(),'peak_wset',
                 psutil.Process().memory_info().rss))
    checks=[]
    if name in ('POST-BASE','POST-RTS'):
        A,b,q,R,delta=parameters
        trial=c['data']['trials'][0]
        obs=trial['observed']
        direct=u.vb.smooth(obs['y'],trial['phi'],b,np.hstack(A),q,obs['C'],R,delta)
        s.check(checks,'direct frozen smoother means',mean[:,:20],direct['mean'],atol=1e-8)
        s.check(checks,'direct frozen smoother variance',np.diagonal(plan['P'],axis1=1,axis2=2)[:,:20],direct['var'],atol=1e-8)
        s.check(checks,'local expected Gram',plain[:100,:100],direct['window']['S_XX'],atol=1e-7)
        s.check(checks,'local expected cross moment',plain[:100,100:],direct['window']['S_Xx'],atol=1e-7)
    if name=='POST-BASE':
        G0,h0=c['archive']['moments']['POST-EXPECTED']
        s.check(checks,'41U residualized expected Gram',G,G0,atol=1e-7)
        s.check(checks,'41U residualized expected cross moment',h,h0,atol=1e-7)
        s.check(checks,'41U accepted amplitudes',array,c['archive']['accepted'][u.PRIMARY],atol=1e-9)
        base=next(row for row in c['archive']['recovery'] if row['method']==u.PRIMARY)
        for key in ('RelErr_A','GC_NRMSE','GC_AUPRC','protected_amplitude_RMSE'):
            s.check(checks,'41U '+key,metric[key],base[key],atol=1e-9)
        rows=[row for row in c['archive']['rows']['edges'] if row['method']==u.PRIMARY]
        by={(row['target'],row['source']):row for row in rows}
        for key in ('raw_delta','bounded_delta','accepted_delta'):
            s.check(checks,'41U '+key,[row[key] for row in details],
                    [by[row['target'],row['source']][key] for row in details],atol=1e-9)
    if plan:
        del plan
    return dict(fidelity=fidelity,scores=scores,information=info,recovery=recovery,runtime=runtime,
                edges=[dict(meta,**row) for row in details],frequency=r.spectra_rows(c['meta'],name,gc,c['data']['true_gc']),
                validation=[dict(meta,**row) for row in checks],moments=(G,h),accepted=array,ordinary=plain)


def attribution(root,digest,config,meta,entry,reproduction=False):
    c=context(root,digest,config,meta,entry)
    definitions=models(c)
    identities=covariance_id(c)
    aliases={}
    if identities['R_identical']:
        aliases.update({'POST-TRUE-R':'POST-BASE','POST-TRUE-QR':'POST-TRUE-Q','POST-TRUE-A-QR':'POST-TRUE-A'})
    if identities['Q_identical']:
        aliases.update({'POST-TRUE-Q':'POST-BASE','POST-TRUE-Q-FIXED-PSEUDO':'POST-BASE'})
    names=('POST-BASE','POST-RTS') if reproduction else tuple(definitions)
    output={}
    statuses=[]
    for name in names:
        if name in aliases:
            statuses.append(dict(meta,method=name,status='IDENTICAL_COVARIANCE_CONTROL',source=aliases[name]))
            continue
        parameters=definitions[name]
        radius=d.q.var_companion_spectral_radius(parameters[0])
        if radius>=d.q.RADIUS:
            statuses.append(dict(meta,method=name,status='UNSTABLE_POSTERIOR_MODEL',radius=radius))
            continue
        key=qrun.token(meta)+'_'+name
        output[name]=unit(root,digest,key,lambda:analyze(c,name,parameters,config))
        statuses.append(dict(meta,method=name,status='COMPLETE',radius=radius))
    return dict(keys=list(output),statuses=statuses,identity=identities)


def observed_design(c):
    vectors,edges=[],[]
    for target,(sources,D,old) in c['dirs'].items():
        for j,source in enumerate(sources):
            vector=np.zeros_like(c['a'])
            vector[target]=D[:,j]
            vectors.append(vector)
            edges.append((int(target),int(source),float(old[j])))
    return np.stack(vectors),edges


def observed_objective(c,y):
    data=c['data']
    trial=data['trials'][0]
    obs=trial['observed']
    drive=trial['phi']@c['b'].T
    q=np.diag(data['param']['Q'])
    return lambda a:v.likelihood(y,drive,a,obs['C'],q,obs['R'])


def candidate(c,name,score,observed,complete,edges,vectors,objective,base,do_search=True):
    delta=np.zeros(len(edges))
    raw=np.full(len(edges),np.nan)
    covered=np.zeros(len(edges),bool)
    rows=[]
    for target,(_,D,_) in c['dirs'].items():
        idx=np.array([j for j,edge in enumerate(edges) if edge[0]==target])
        if not len(idx):
            continue
        ref=complete[np.ix_(idx,idx)]
        H=ref if name=='OBS-SCORE-CORR' else observed[np.ix_(idx,idx)]
        minimum=np.linalg.eigvalsh(H)[0]
        ridge=0.
        if name=='OBS-DAMPED-CORR':
            ridge=max(0.,-minimum)+.05*np.trace(ref)/len(idx)
        adjusted=H+ridge*np.eye(len(idx))
        issue=d.eligibility(d.geometry(adjusted),0.,False)
        if not issue:
            raw[idx]=np.linalg.solve(adjusted,score[idx])
            old=np.array([edges[j][2] for j in idx])
            delta[idx],solver=d.bounded(adjusted,score[idx],old)
            covered[idx]=True
        for j in idx:
            rows.append(dict(target=target,source=edges[j][1],baseline=edges[j][2],raw_delta=raw[j],
                             bounded_delta=delta[j],eligible=covered[j],score=score[j],information=H[j-idx[0],j-idx[0]],
                             minimum_information=minimum,damping=ridge,guard=';'.join(issue)))
    proposal=c['a']+np.einsum('i,ijk->jk',delta,vectors)
    gamma=0.
    array=c['A']
    likelihood=base
    for scale in (1.,.5,.25,.125):
        changed=c['a']+scale*(proposal-c['a'])
        candidate_A=r.s.vb.unpack(changed,5)
        if d.q.var_companion_spectral_radius(candidate_A)>=d.q.RADIUS:
            continue
        final=float(objective(changed)[0]) if do_search and np.any(delta) else base
        if final>=base-1e-8:
            array,gamma,likelihood=candidate_A,scale,final
            break
    for row in rows:
        row['accepted_delta']=gamma*row['bounded_delta']
    return array,rows,gamma,likelihood


def observed_curvature(c,objective,vectors,edges,rich):
    pairs=[(i,j) for i,j in combinations(range(len(edges)),2) if edges[i][0]==edges[j][0]] if rich else []
    return v.directional(objective,c['a'],vectors,STEP,pairs)


def complete_geometry(c,ordinary,vectors,edges):
    G=ordinary[0]
    Q=np.diag(c['data']['param']['Q'])
    return np.array([[vectors[i,target]@G@vectors[j,target]/Q[target] if other[0]==target else 0.
                      for j,other in enumerate(edges)] for i,(target,_,_) in enumerate(edges)])


def observed_case(root,digest,config,meta,entry,rich):
    c=context(root,digest,config,meta,entry)
    trial=c['data']['trials'][0]
    obs=trial['observed']
    definitions=models(c)
    _,_,_,_,plan=posterior(c,definitions['POST-RTS'],keep_plan=True)
    mean=p.means(plan,obs['y'],trial['phi']@c['b'].T)[:,:,0]
    ordinary=u.ordinary(mean,plan['P'],plan['J'],c['data'],1)
    window=u.ordinary(mean,plan['P'],plan['J'],c['data'],5)
    del plan
    vectors,edges=observed_design(c)
    objective=observed_objective(c,obs['y'])
    begin=perf_counter()
    base,score,info=observed_curvature(c,objective,vectors,edges,rich)
    seconds=perf_counter()-begin
    score_fd,info,base=score[:,0],info[0],float(base[0])
    q=np.diag(c['data']['param']['Q'])
    fisher=(ordinary[2].T-c['a']@ordinary[0])/q[:,None]
    score=np.einsum('ijk,jk->i',vectors,fisher)
    checks=[]
    s.check(checks,'archived target Fisher identity',score_fd,score,atol=.008,rtol=.0008)
    prior=observed_loglikelihood(obs['y'],trial['phi']@c['b'].T,c['A'],obs['C'],np.diag(q),obs['R'])
    s.check(checks,'historical innovations likelihood with jitter',base,prior,atol=.002)
    calc=complete_geometry(c,ordinary,vectors,edges)
    vf=p.covariance_plan(c['a'],q,obs['C'],obs['R'],definitions['POST-BASE'][-1],len(obs['y']))
    variational=p.means(vf,obs['y'],trial['phi']@c['b'].T)[:,:,0]
    gv,hv,hv_adjust=u.ordinary(variational,vf['P'],vf['J'],c['data'],1)
    del vf
    true_G,true_h=c['ref']['TRUE'][1.]
    trial_b=c['b']
    _,_,lag,response=d.moments(trial['data']['x'],trial['phi'],trial_b)
    true_score=(lag.T@(response-trial['phi'][5:]@trial_b.T)).T-c['a']@(lag.T@lag)
    conditioned=c['archive']['moments']['POST-EXPECTED']
    diagnostics=[]
    for i,(target,source,old) in enumerate(edges):
        direction=vectors[i,target]
        nuisance,_=n.nuisance_basis(c['a'],c['protected'],target,'N1')
        sources,D,_=c['dirs'][target]
        k=int(np.flatnonzero(sources==source)[0])
        prof=n.orthogonal(conditioned[0],conditioned[1][:,target]-conditioned[0]@c['a'][target],D,nuisance)
        diagnostics.append(dict(meta,target=target,source=source,observed_score=score[i],
             finite_difference_score=score_fd[i],exact_posterior_score_999=score[i],exact_posterior_score_995=
             direction@(window[2][:,target]-window[0]@c['a'][target])/q[target],
             variational_score_999=direction@(hv_adjust[:,target]-gv@c['a'][target])/q[target],
             true_score_995=direction@true_score[target]/q[target],orthogonal_variational_score_995=prof['score'][k]/q[target],
             observed_diagonal=info[i,i],complete_diagonal=calc[i,i],
             missing_information_diagonal=calc[i,i]-info[i,i],
             curvature='row_block_restricted' if rich else 'diagonal_restricted'))
    recover=[]
    for old in c['archive']['recovery']:
        if old['method'] in ('BASE',u.PRIMARY):
            recover.append(dict(old,method='EM-CORR' if old['method']==u.PRIMARY else 'BASE'))
    results,frequency,amplitude,arrays=[],[],[],{}
    rts=r.s.j.i41.required(root,digest,qrun.token(meta)+'_POST-RTS')
    recover.append(dict(rts['recovery'],method='RTS-EM-CORR'))
    for name in ('OBS-SCORE-CORR','OBS-INFO-CORR','OBS-DAMPED-CORR'):
        started=perf_counter()
        arr,rows,gamma,loglik=candidate(c,name,score,info,calc,edges,vectors,objective,base)
        metrics,gc=r.evaluate(arr,c['data'],c['protected'],config)
        result=dict(meta,method=name,**metrics,gamma=gamma,covered_dimensions=sum(row['eligible'] for row in rows),
                    observed_loglik_gain=loglik-base,seconds=seconds+perf_counter()-started)
        recover.append(result)
        frequency.extend(r.spectra_rows(meta,name,gc,c['data']['true_gc']))
        amplitude.extend(dict(meta,method=name,**row) for row in rows)
        arrays[name]=arr
    if rich:
        result,profile_edges,arr=profile(c,objective,edges,vectors,fisher,config)
        recover.append(result)
        amplitude.extend(profile_edges)
        if arr is not None:
            arrays['OBS-PROFILE-CORR']=arr
    eigen=[]
    for target,(_,D,_) in c['dirs'].items():
        ix=[i for i,edge in enumerate(edges) if edge[0]==target]
        for name,mat in [('observed',info),('complete',calc)]:
            eigen.extend(dict(meta,target=target,kind=name,index=i,value=value) for i,value in
                         enumerate(np.linalg.eigvalsh(mat[np.ix_(ix,ix)])))
    return dict(diagnostics=diagnostics,recovery=recover,frequency=frequency,amplitude=amplitude,arrays=arrays,
                eigen=eigen,checks=[dict(meta,**row) for row in checks],seconds=seconds,rich=rich)


def profile(c,objective,edges,vectors,fisher,config):
    # One registered largest protected row, breaking ties by target index.
    target=min(c['dirs'],key=lambda i:(-len(c['dirs'][i][0]),i))
    ix=[j for j,e in enumerate(edges) if e[0]==target]
    D=vectors[ix]
    N,_=n.nuisance_basis(c['a'],c['protected'],target,'N1')
    extra=np.zeros((N.shape[1],*c['a'].shape))
    extra[:,target]=N.T
    axis=np.concatenate((D,extra),axis=0)
    started=perf_counter()
    base,g,H=v.directional(objective,c['a'],axis,STEP,list(combinations(range(len(axis)),2)))
    H=H[0]
    exact=np.einsum('ijk,jk->i',axis,fisher)
    np.testing.assert_allclose(g[:,0],exact,atol=.008,rtol=.0008,err_msg='profiled score Fisher check')
    g=exact
    K=H[:len(ix),len(ix):]
    J=H[len(ix):,len(ix):]
    from scipy.linalg import cho_factor,cho_solve
    meta=dict(c['meta'],method='OBS-PROFILE-CORR',target=target)
    if d.eligibility(d.geometry(J),0.,False):
        return dict(meta,status='INDEFINITE_NUISANCE',seconds=perf_counter()-started),[],None
    factor=cho_factor(J,lower=True)
    reduced=d.sym(H[:len(ix),:len(ix)]-K@cho_solve(factor,K.T))
    score=g[:len(ix)]-K@cho_solve(factor,g[len(ix):])
    if d.eligibility(d.geometry(reduced),0.,False):
        return dict(meta,status='INVALID_PROFILED_INFORMATION',seconds=perf_counter()-started),[],None
    all_edges=[edges[i] for i in ix]
    # A single row in the full model, with B, Q, R and self updates fixed at
    # baseline for this AMP diagnostic. Profiling affects score/curvature only.
    arr,rows,gamma,ll=candidate(c,'OBS-INFO-CORR',score,reduced,reduced,all_edges,D,objective,float(base[0]))
    metrics,_=r.evaluate(arr,c['data'],c['protected'],config)
    return dict(meta,**metrics,gamma=gamma,observed_loglik_gain=ll-float(base[0]),
                seconds=perf_counter()-started),[dict(meta,**{k:v for k,v in row.items() if k!='target'}) for row in rows],arr


def noise_case(root,digest,config,meta,entry,nominated):
    started=perf_counter()
    c=context(root,digest,config,meta,entry)
    trial=c['data']['trials'][0]
    obs=trial['observed']
    x=trial['data']['x']
    rng=np.random.default_rng(np.random.SeedSequence([41056,round(100*meta['rho']),meta['window_end']]))
    scale=np.linalg.cholesky(c['data']['truth']['R'])
    y=np.stack([x@obs['C'].T+rng.standard_normal(obs['y'].shape)@scale.T for _ in range(32)],axis=2)
    reference=r.s.j.i41.required(u.ROOT,config['ref_u'],qrun.token(meta)+'_NOISE_32')
    for row in reference['manifest']:
        if r.s.j.array_hash(y[:,:,row['draw']])!=row['noise_sha256']:
            raise ValueError('41U conditional draw checksum mismatch')
    original=reference['rows']
    output=[dict(row,method=row['representation'],oracle_model=False) for row in original]
    saved_truth={(row['target'],row['source'],row['draw']):row for row in original if row['representation']=='GLS-NC'}
    definitions=models(c)
    recover=[]
    post_methods=tuple(dict.fromkeys(('POST-RTS',*nominated)))
    for name in post_methods:
        parameters=definitions[name]
        if d.q.var_companion_spectral_radius(parameters[0])>=d.q.RADIUS:
            continue
        state,local,contraction,_,_=posterior(c,parameters,y)
        for draw in range(y.shape[2]):
            moments,_=p.moment_sets(state[:,:,draw],c['F'],local,contraction,5,20)
            matrix=moments['POST-EXPECTED']
            arr,edges,gamma,_=u.corrected(c['data'],c['A'],c['a'],c['protected'],c['dirs'],(matrix[:100,:100],matrix[:100,100:]))
            append_noise(c,name,draw,arr,edges,gamma,saved_truth,output,recover,config,name.startswith('POST-TRUE'))
    vectors,edges=observed_design(c)
    objective=observed_objective(c,y)
    base,score,info=observed_curvature(c,objective,vectors,edges,False)
    A,b,q,R,delta=definitions['POST-RTS']
    plan=p.covariance_plan(np.hstack(A),q,obs['C'],R,delta,len(y))
    means=p.means(plan,y,trial['phi']@b.T)
    for i in range(y.shape[2]):
        ordinary=u.ordinary(means[:,:,i],plan['P'],plan['J'],c['data'],1)
        fisher=(ordinary[2].T-c['a']@ordinary[0])/q[:,None]
        exact=np.einsum('ijk,jk->i',vectors,fisher)
        np.testing.assert_allclose(score[:,i],exact,atol=.008,rtol=.0008,err_msg='conditional score Fisher check')
        complete=complete_geometry(c,ordinary,vectors,edges)
        each=observed_objective(c,y[:,:,i])
        for name in ('OBS-SCORE-CORR','OBS-INFO-CORR','OBS-DAMPED-CORR'):
            arr,details,gamma,_=candidate(c,name,exact,info[i],complete,edges,vectors,each,float(base[i]))
            append_noise(c,name,i,arr,details,gamma,saved_truth,output,recover,config)
    # Regenerate 41U's accepted arrays in the same frozen observation condition
    # for a matched downstream noise comparison.
    gls=d.gls_projection(obs['y'],obs['C'],obs['R'])
    state,local,contraction,_,_=posterior(c,definitions['POST-BASE'],y)
    for i in range(y.shape[2]):
        matrices,_=p.moment_sets(state[:,:,i],c['F'],local,contraction,5,20)
        reps={name:(matrix[:100,:100],matrix[:100,100:]) for name,matrix in matrices.items() if name!='POST-LOCAL'}
        z=y[:,:,i]@gls['W'].T
        _,_,lag,response=d.moments(z,trial['phi'],c['b'])
        reps['GLS-NC']=n.corrected_residualized(c['F'],lag,response,gls['V'])
        robust=[n.corrected_residualized(c['F'],lag,response,m*gls['V']) for m in (.9,1.1)]
        for name,pair in reps.items():
            arr,_,gamma,_=u.corrected(c['data'],c['A'],c['a'],c['protected'],c['dirs'],pair,
                                      robust=robust if name=='GLS-NC' else None)
            m,_=r.evaluate(arr,c['data'],c['protected'],config)
            recover.append(dict(meta,method=name,draw=i,gamma=gamma,oracle_model=False,**m))
    return dict(edges=output,recovery=recover,seconds=perf_counter()-started)


def append_noise(c,name,draw,A,edges,gamma,saved,output,recover,config,oracle=False):
    metric,_=r.evaluate(A,c['data'],c['protected'],config)
    recover.append(dict(c['meta'],method=name,draw=draw,gamma=gamma,oracle_model=oracle,**metric))
    for row in edges:
        key=(row['target'],row['source'],draw)
        truth=saved[key]
        output.append(dict(c['meta'],method=name,draw=draw,gamma=gamma,oracle_model=oracle,**row,
               oracle_raw=truth['oracle_raw'],oracle_bounded=truth['oracle_bounded'],oracle_accepted=truth['oracle_accepted'],
               oracle_score=truth['oracle_score'],true_amplitude=truth['true_amplitude']))


def noise_summaries(root,records):
    frame=pd.DataFrame([row for result in records for row in result['edges']])
    atomic_csv(frame,root/'conditional_noise_draw_results.csv')
    atomic_csv([row for result in records for row in result['recovery']],root/'conditional_noise_GC.csv')
    comparisons=[]
    keys=[*KEY,'target','source']
    reference=frame[frame.method=='POST-EXPECTED'].set_index(keys+['draw'])
    oracle=frame[frame.method=='GLS-NC'].set_index(keys+['draw'])
    for axis,data in frame.groupby([*keys,'method']):
        item=dict(zip([*keys,'method'],axis))
        a=data.set_index(keys+['draw'])
        peer=reference.reindex(a.index)
        naive=oracle.reindex(a.index)
        for field,truth in [('raw_delta','oracle_raw'),('bounded_delta','oracle_bounded'),('accepted_delta','oracle_accepted')]:
            keep=a[field].notna()&peer[field].notna()&naive[field].notna()&a[truth].notna()
            if not keep.any():
                continue
            value=a.loc[keep,field]
            expected=a.loc[keep,truth]
            error=value-expected
            bias=error.mean()
            variance=value.var(ddof=0)
            mse=np.mean(error**2)
            np.testing.assert_allclose(mse,bias**2+variance,atol=1e-10)
            comparable=a.loc[keep]
            comparisons.append(dict(item,stage=field,oracle_model=bool(data.oracle_model.iloc[0]),draws=int(keep.sum()),
                 correction_bias=bias,correction_variance=variance,correction_MSE=mse,
                 POST_EXPECTED_MSE=np.mean((peer.loc[keep,field]-expected)**2),
                 GLS_NC_MSE=np.mean((naive.loc[keep,field]-expected)**2),
                 score_bias=np.mean(comparable.score-comparable.oracle_score),
                 score_variance=comparable.score.var(ddof=0),acceptance=comparable.eligible.mean(),
                 sign_reversal=np.mean(value+comparable.baseline<0),
                 inactive_amplification=np.mean(value[comparable.true_amplitude.eq(0)]>0),
                 true_magnitude_MSE=np.mean((abs(value+comparable.baseline)-comparable.true_amplitude)**2)))
    result=pd.DataFrame(comparisons)
    atomic_csv(result,root/'conditional_bias_variance.csv')
    return result


def covariance_gate(frame):
    rows=[]
    summary=frame.groupby([*KEY,'method'])[['normalized_error','correction_error']].median().reset_index()
    baseline=summary[summary.method=='POST-BASE'].set_index(KEY)
    for method in ('POST-TRUE-Q','POST-TRUE-R','POST-TRUE-QR'):
        candidate=summary[summary.method==method].set_index(KEY)
        for rho in (0.,.95):
            left=candidate[candidate.index.get_level_values('rho')==rho]
            b=baseline.reindex(left.index)
            gains=1-left.normalized_error/b.normalized_error.clip(lower=1e-30)
            improve=left.correction_error.lt(b.correction_error)
            rows.append(dict(method=method,rho=rho,count=len(left),median_error_reduction=gains.median(),
                             fraction_correction_improved=improve.mean(),
                             passes=bool(len(left)==6 and gains.median()>=THRESHOLD and improve.mean()>=2/3)))
    return dict(details=rows,eligible=[method for method in dict.fromkeys(row['method'] for row in rows)
                       if all(row['passes'] for row in rows if row['method']==method)])


def expected_scatter(data,fit,a,b,q,R,C,y,phi):
    delta=u.vb.correction(fit['arrays']['cov'],q)
    plan=p.covariance_plan(a,q,C,R,delta,len(y))
    state=p.means(plan,y,phi@b.T)[:,:,0]
    loc=p.local_covariances(plan['P'],plan['J'],5,20)
    error=state[5:,:20]-state[4:-1]@a.T-phi[5:]@b.T
    total=error.T@error+loc[100:,100:]+a@loc[:100,:100]@a.T-a@loc[:100,100:]-loc[100:,:100]@a.T
    measurement=y-state[:,:20]@C.T
    R_scatter=measurement.T@measurement+C@plan['P'][:,:20,:20].sum(axis=0)@C.T
    return len(error),np.diag(total),R_scatter


def covariance_case(root,digest,config,meta,entry):
    from experiments.experiment_41o import structure
    c=context(root,digest,config,meta,entry)
    trial=c['data']['trials'][0]
    obs=trial['observed']
    q=np.diag(c['data']['param']['Q'])
    count,current,R_scatter=expected_scatter(c['data'],c['fit'],c['a'],c['b'],q,obs['R'],obs['C'],obs['y'],trial['phi'])
    label=f'{r.s.g.label(qrun.item_for(meta))}_{meta["scenario"]}'
    stream=structure.archive_unit(config,label+'_STREAM')
    history=[]
    future=[]
    for start in range(int(meta['window_end'])-3000,min(len(stream['y']),int(meta['window_end'])+2000),1000):
        if start==meta['window_end']-1000:
            continue
        tr=r.s.n.window(stream,start,start+1000)
        o=tr['observed']
        probe=structure.archive_unit(config,f'{label}_PROBE{start:05d}')
        param=probe['param']
        N,S,_=expected_scatter(c['data'],{'arrays':{'cov':probe['cov']}},np.hstack(param['A']),
             param['Theta'].reshape(20,-1),np.diag(param['Q']),o['R'],o['C'],o['y'],tr['phi'])
        (history if start<meta['window_end'] else future).append((N,S))
    estimates=v.diagonal_covariance_estimates([*history,(count,current)],q)
    if future:
        weights=.8**np.arange(1,len(future)+1)
        prev=.8**np.arange(len(history),-1,-1)
        pcounts=np.array([item[0] for item in [*history,(count,current)]])
        pscatter=np.array([item[1] for item in [*history,(count,current)]])
        estimates['COV-VI-SMOOTH']=(100*q+prev@pscatter+weights@np.array([row[1] for row in future]))/(
                100+prev@pcounts+weights@np.array([row[0] for row in future]))
    rows=[]
    for name,estimate in estimates.items():
        if np.any(estimate<=0):
            rows.append(dict(meta,method=name,status='INVALID_Q'))
            continue
        record=analyze(c,name,(c['A'],c['b'],estimate,obs['R'],u.vb.correction(c['fit']['arrays']['cov'],estimate)),config)
        true=np.diag(c['data']['truth']['Q'])
        rows.append(dict(record['recovery'],Q_relative_error=u.relative(estimate,true),
                         Q_diagonal=estimate.tolist(),R_fixed=True,
                         expected_measurement_scatter_diagnostic=np.trace(R_scatter)/len(obs['y']),
                         nonoverlap_prior_windows=len(history),nonoverlap_future_windows=len(future) if name=='COV-VI-SMOOTH' else 0,
                         retrospective=name=='COV-VI-SMOOTH'))
    return rows


def setup(root):
    config,ref=historical(u.ROOT)
    archived=json.loads((u.ROOT/'terminal_status.json').read_text())
    if archived.get('digest')!=ref or archived.get('status')!='COMPLETED':
        raise ValueError('Completed 41U archive required')
    for archive in (u.ROOT,t.ROOT,s.ROOT,r.ROOT,qrun.ROOT,qrun.SOURCE_P,qrun.SOURCE_O,
                    Path(config['source_n']),Path(config['source_m'])):
        if root.resolve()==archive.resolve() or archive.resolve() in root.resolve().parents:
            raise ValueError('Use an isolated 41V results directory')
    manifest=pd.read_csv(qrun.SOURCE_P/'cache_reuse_manifest.csv').query("method=='RANK-EWMA-080' and status=='COMPLETE'")
    selection=pd.read_csv(u.ROOT/'artifact_reuse_manifest.csv')
    if len(manifest)!=12 or len(manifest.merge(selection,on=KEY,validate='one_to_one'))!=12 or set(manifest.seed)!={370121}:
        raise ValueError('Expected the same twelve 41U checkpoints')
    cohort=[(dict(zip(KEY,(int(row['seed']),float(row['rho']),row['scenario'],int(row['window_end'])))),row)
            for row in manifest.to_dict('records')]
    paths=[u.ROOT/'experiment_config.json',u.ROOT/'terminal_status.json',u.ROOT/'artifact_reuse_manifest.csv',
           *sorted((u.ROOT/'artifacts').glob('*.sha256.json'))]
    signatures={**config['history_41u'],**{str(path):r.s.g.A.file_hash(path) for path in paths}}
    code=[*Path('experiments/experiment_41v').glob('*.py'),Path('src/stats/observed_amplitude41v.py')]
    return dict(config,ref_u=ref,signatures_41v=signatures,threshold_attribution=.10,finite_difference_step=STEP,
                implementation_41v={str(path):r.s.g.A.file_hash(path) for path in code}),cohort


def task(root,digest,config,meta,entry,phase,extra):
    key=f'{qrun.token(meta)}_{phase}'
    functions={'attribution':lambda:attribution(root,digest,config,meta,entry),
               'observed':lambda:observed_case(root,digest,config,meta,entry,extra),
               'conditional':lambda:noise_case(root,digest,config,meta,entry,extra),
               'covariance':lambda:covariance_case(root,digest,config,meta,entry)}
    unit(root,digest,key,functions[phase])
    return key


def panel(root,digest,config,cohort,phase,workers,extra=None):
    from experiments.experiment_41v.__main__ import task as worker

    jobs={qrun.token(meta):(root,digest,config,meta,entry,phase,
          extra(meta) if callable(extra) else extra) for meta,entry in cohort}
    outputs=dispatch(root,phase,worker,jobs,workers)
    return [r.s.j.i41.required(root,digest,outputs[key]) for key in jobs]


def attribution_tables(root,digest,records):
    all_results=[]
    for record in records:
        for name in record['keys']:
            all_results.append(r.s.j.i41.required(root,digest,qrun.token(record['identity'])+'_'+name))
    mapping=dict(fidelity='moment_fidelity',scores='score_fidelity',information='information_fidelity',
                 validation='posterior_reproduction',runtime='attribution_runtime',edges='attribution_amplitudes',
                 frequency='attribution_frequency',recovery='posterior_attribution_results')
    tables={}
    for key,name in mapping.items():
        values=[value for record in all_results for value in (record[key] if isinstance(record[key],list) else [record[key]])]
        tables[key]=pd.DataFrame(values)
        atomic_csv(tables[key] if len(tables[key]) else [dict(status='UNASSESSED')],root/f'{name}.csv')
    atomic_csv([row for rec in records for row in rec['statuses']],root/'attribution_status.csv')
    atomic_csv([rec['identity'] for rec in records],root/'covariance_identity.csv')
    return tables


def deployment(root,recovery,conditional):
    changes=[]
    for label in ('BASE','EM-CORR'):
        baseline=recovery[recovery.method==label].set_index(KEY)
        for row in recovery.to_dict('records'):
            key=tuple(row[x] for x in KEY)
            if key not in baseline.index or row['method']==label or row['status']!='VALID':
                continue
            old=baseline.loc[key]
            out=dict({k:row[k] for k in KEY},method=row['method'],baseline=label)
            for field in r.METRICS:
                if field in row and field in old:
                    out[field]=row[field]-old[field]
                    out[field+'_relative']=out[field]/max(abs(old[field]),1e-30)
            changes.append(out)
    frame=pd.DataFrame(changes)
    atomic_csv(frame,root/'practical_paired_effects.csv')
    results=[]
    for name in ('RTS-EM-CORR','OBS-SCORE-CORR','OBS-INFO-CORR','OBS-DAMPED-CORR','OBS-PROFILE-CORR'):
        cells=[]
        for rho in (0.,.95):
            block=frame.query("method==@name and rho==@rho and baseline=='BASE'") if len(frame) else frame
            against_post=frame.query("method==@name and rho==@rho and baseline=='EM-CORR'") if len(frame) else frame
            ready=len(block)==6 and len(against_post)==6
            values=block.median(numeric_only=True)
            method=recovery.query('method==@name and rho==@rho')
            noise_name='POST-RTS' if name=='RTS-EM-CORR' else name
            comparison=conditional.query("method==@noise_name and rho==@rho and stage=='accepted_delta'") if len(conditional) else conditional
            ratio=np.nan if comparison.empty else comparison.correction_MSE.mean()/max(comparison.POST_EXPECTED_MSE.mean(),1e-30)
            gls_ratio=np.nan if comparison.empty else comparison.correction_MSE.mean()/max(comparison.GLS_NC_MSE.mean(),1e-30)
            check=dict(complete=ready,GC_NRMSE=bool(ready and values.GC_NRMSE_relative<=-.05),
               GC_AUPRC=bool(ready and values.GC_AUPRC>=0),
               protected=bool(ready and values.protected_amplitude_RMSE_relative<=-.10),
               amplitude=bool(ready and values.amplitude_RMSE_relative<=-.05),
               A_error=bool(ready and values.RelErr_A_relative<=0),
               active_A=bool(ready and values.active_A_RMSE_relative<=.02),
               inactive=bool(ready and values.inactive_direct_GC_SSE_relative<=.05),
               bands=bool(ready and values[['GC_RMSE_mid_relative','GC_RMSE_high_relative']].le(.05).all()),
               consistency=bool(ready and block.GC_NRMSE_relative.lt(0).mean()>=2/3),
               stable=bool(ready and method.spectral_radius.lt(d.q.RADIUS).all()),
               coverage=bool(ready and method.get('coverage',method.get('covered_dimensions',pd.Series(dtype=float))).fillna(
                        method.get('covered_dimensions',0)).sum()>=80),
               post_recovery=bool(ready and against_post.GC_NRMSE_relative.median()<=0),
               conditional_MSE=bool(np.isfinite(ratio) and ratio<=1 and gls_ratio<=.9))
            cells.append(dict(rho=rho,n=len(block),checks=check,conditional_ratio_POST_EXPECTED=ratio,
                              conditional_ratio_GLS_NC=gls_ratio,passes=all(check.values())))
        dynamic=frame.query("method==@name and baseline=='BASE' and scenario!='N0'") if len(frame) else frame
        runtime=np.nan if 'seconds' not in recovery else recovery.loc[recovery.method==name,'seconds'].median()
        limit=.10*pd.read_csv(qrun.SOURCE_P/'downstream_runtime.csv').seconds.median()
        runtime_pass=bool(np.isfinite(runtime) and runtime<=limit)
        results.append(dict(method=name,conditions=cells,dynamic=bool(len(dynamic) and dynamic.GC_NRMSE_relative.median()<0),
            seconds=runtime,passes=all(row['passes'] for row in cells) and bool(len(dynamic) and dynamic.GC_NRMSE_relative.median()<0)
            and runtime_pass,runtime_pass=runtime_pass))
    return results


def document(root):
    qrun.save_text(root/'README.md','Run python -u -m experiments.experiment_41v --through-stage observed-information --workers 3 --resume. '
                   'The conditional-noise and covariance-pilot entry points extend the staged run. The covariance stage honors its attribution gate.\n')
    qrun.save_text(root/'historical_method_audit.md',"""# Historical method audit

41D–41F separated nuisance uncertainty from variational state fidelity. The archived state factor adds a covariance-dependent Gaussian pseudo-observation to the companion model. 41Q localized magnitude error. 41R–41T introduced constrained rays, noise correction, nuisance orthogonalization and uncertainty guards. 41U first used exact global posterior contractions, finding that lower variance did not remove score attenuation.

The 41V baseline A and B come from the same archived coefficient and initializer artifacts. Archived Q is a frozen diagonal initializer estimate. Coefficient covariance is the converged variational row covariance and enters the state factor through inverse-Q weighting. R is the supplied simulator observation covariance where its identity checks pass. 41V verifies R and Q separately per target. Oracle generating parameters never enter the downstream GC model.

The Abeysekara–Simon–Babadi paper was reviewed in the authors' public archive because the repository PDF search did not find it. It models time-evolving SPD precisions, with Wishart filtering and a product-Wishart variational smoother. The first-order log-determinant expansion permits reduced-cost backward updates. Its closed-form filters and covariance/precision estimators are relevant design precedents, but uncertain latent VARX innovations are not independent observed scatter samples. The gated 41V diagonal Gamma pilot is a fractional-scatter adaptation, and does not implement that full Wishart smoother.

[Abeysekara, Simon and Babadi, Variational Covariance Smoothing for Dynamic Functional Connectivity Analysis](https://cansl.isr.umd.edu/simonlab/pubs/AbeysekaraEtAlACSSC2024.pdf)
""")
    qrun.save_text(root/'methodology.md',"""# 41V methodology

The primary expected residualized moments use the exact 995-transition posterior low-rank contraction of 41U. Changing Q recomputes the variational pseudo-observation, with a separate fixed-pseudo intervention. Changing its multiplier to zero yields the conventional Gaussian RTS model. TRUE-ALL uses diagonal true Q as required by the archive. Generating A/B/Q/R vary only during inference. Corrections remain anchored at the archived A, with its protected support, estimated lag directions and SELF nuisance space. GC always uses the archived Q.

The observed likelihood is an exact Gaussian innovations likelihood for fixed diagonal Q and archived initial covariance, evaluated without the historical tiny numerical jitter. Agreement is tested with the historical filter. The corrections use the exact 999-transition Fisher score, which is checked by a separate central difference of the likelihood. The 995-transition score comparators are labeled separately. Curvature is the negative central finite-difference Hessian restricted to protected rays. The step is 1e-4. During preflight the provisional step of 1e-3 produced score truncation on a high-persistence target. Reducing it to 1e-4 reduced the error by about 100-fold on the two most affected directions, with less than 0.001% movement of their curvature estimates. The primary approximation keeps its diagonal, and the representative benchmarks retain within-target cross terms. A separate one-row benchmark profiles self-dynamics in the observed Hessian. It reports failures of nuisance or profiled positive information explicitly. Complete-data FWL is not used to profile the observed likelihood.

Observed corrections use the archive amplitude box and trace anchor. Indefinite raw information is rejected. The named damped method explicitly adds enough to offset negative curvature plus 5% of the mean complete-data curvature. Stable steps must preserve observed likelihood within 1e-8. No oracle metric determines a practical step.

The covariance gate requires at least 10% median normalized score-error reduction and improved correction error in at least two-thirds of cases in both rho conditions. The optional Gamma pilot uses transition-wise expected squared process innovations, including covariance. A prior with a=1+100/2 and b=100Q_base/2 is updated with discounted soft counts n/2 and scatters S/2; b/(a−1) is the mean covariance, distinct from b/a. The retrospective variant adds discounted future scatter to the same prior exactly once and is diagnostic. Known R remains frozen. The archived fitted covariance, not ground-truth Q, anchors the updates.
""")


def figures(root,tables,recovery,eigen,conditional,observed_times):
    scores=tables['scores']
    for rho,subset in scores.groupby('rho'):
        plot(root,f'score_attribution_{rho}',subset,'method',['norm_ratio','signed_projection','orthogonal_error'])
    plot(root,'moment_fidelity',tables['fidelity'],'method',['state_NRMSE','residualized_gram_error','residualized_cross_error'])
    plot(root,'observed_and_complete_information',eigen,'kind',['value'],'index')
    plot(root,'GC_recovery',recovery,'method',['GC_NRMSE','GC_AUPRC','inactive_direct_GC_SSE'])
    plot(root,'frequency',observed_times,'method',['GC_RMSE'],'index')
    if len(conditional):
        plot(root,'conditional_bias_variance',conditional.query("stage=='accepted_delta'"),'method',
             ['correction_bias','correction_variance','correction_MSE'])
    import matplotlib.pyplot as plt

    points=scores[scores.method.isin(('POST-BASE','POST-RTS','POST-TRUE-Q','POST-TRUE-ALL'))]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for i,(rho,block) in enumerate(points.groupby('rho')):
        for j,(x,y) in enumerate((('true_score','score'),('true_delta','raw_delta'))):
            ax=axes[i,j]
            for name,group in block.groupby('method'):
                ax.scatter(group[x],group[y],alpha=.55,label=name,s=12)
            ax.axline((0,0),slope=1,color='gray',ls=':',linewidth=1)
            ax.set(xlabel=x.replace('_',' '),ylabel=y.replace('_',' '),title=f'ρ = {rho:g}')
            ax.legend(fontsize=7)
    fig.savefig(root/'figures'/'score_and_correction_attenuation.png',dpi=220,facecolor='white')
    plt.close(fig)
    joined=tables['fidelity'].merge(scores.groupby(KEY+['method'],as_index=False).normalized_error.median(),
                                    on=KEY+['method'])
    plot(root,'state_vs_score_fidelity',joined,'method',['normalized_error'],'state_NRMSE')
    for rho,rows in recovery.groupby('rho'):
        plot(root,f'protected_vs_inactive_{rho}',rows,'method',['protected_amplitude_RMSE','inactive_direct_GC_SSE'])
    if 'seconds' in recovery:
        plot(root,'runtime_vs_accuracy',recovery.dropna(subset=['seconds']),'method',['GC_NRMSE','GC_AUPRC'],'seconds')


def report(root,tables,decision,recovery,conditional,info,benchmark,runtime):
    fidelity=tables['fidelity'].groupby(['rho','method'])[
        ['state_NRMSE','residualized_gram_error','residualized_cross_error']].median()
    scores=tables['scores'].groupby(['rho','method','scalar'])[
        ['norm_ratio','normalized_error','signed_projection','orthogonal_error']].median()
    lines=['# Experiment 41V',f'**{decision["classification"]}**',
           '## Posterior attribution',fidelity.to_string(),scores.to_string(),
           'Scalar score rows are reported separately. An oracle posterior conditions on the noisy observations, so it averages over unobserved trajectory information. '
           'All correction and GC evaluations keep the archived baseline anchor and Q.',
           '## Covariance attribution and optional estimation',json.dumps(decision['covariance'],indent=2,default=str),
           'The covariance-domain paper motivates regularizing innovation covariance if Q attribution warrants it. The optional Gamma experiment differs from its Wishart covariance model.']
    if len(info):
        scalar=info.groupby('rho')[['observed_diagonal','complete_diagonal','missing_information_diagonal']].median()
        lines+=['## Observed information and runtime',scalar.to_string(),json.dumps(benchmark,indent=2,default=str),
                 'The finite-difference observed Hessian can be indefinite. A smaller curvature is relevant only when its corresponding likelihood score and guarded updates preserve recovery.',
                 recovery.groupby(['rho','method'])[['GC_NRMSE','GC_AUPRC','protected_amplitude_RMSE']].median().to_string()]
    if len(conditional):
        lines+=['## Conditional bias and variance',conditional.query("stage=='accepted_delta'").groupby(['rho','method'])[
                 ['correction_bias','correction_variance','correction_MSE','true_magnitude_MSE']].median().to_string(),
                 'Noise draws condition on the four archived trajectories and treatment definitions. They are not independent network replications.']
    else:
        lines+=['## Conditional bias and variance',decision['conditional_status']]
    lines+=interpretation(tables,recovery,conditional,info,decision,KEY)
    lines+=['## Runtime compared with 41U',
            '```text\n'+runtime.groupby('method')[['method_seconds','reference_41U_seconds','incremental_seconds']]
            .median().round(3).to_string()+'\n```',
            f'Largest recorded attribution-worker memory was {runtime.RSS.max()/2**30:.2f} GiB. '
            'The archive is loaded once per target and reported separately. Method timings reuse archived fits and '
            'compare with the time to reconstruct and evaluate 41U’s primary posterior correction.',
            '## Practical decision',json.dumps(decision['practical'],indent=2,default=str)]
    qrun.save_text(root/'scientific_report.md','\n\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='observed-information')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use a positive worker count')
    root=r.s.g.A.native(args.results_dir)
    config,cohort=setup(root)
    digest=r.s.g.A.configuration_digest(config)
    workers=min(args.workers,3,psutil.cpu_count(logical=False) or 1,
                max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.8)))
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        path=root/'experiment_config.json'
        if path.exists() and (not args.resume or json.loads(path.read_text())!=config):
            parser.error('Use --resume with the frozen 41V configuration')
        atomic_json(config,path)
        atomic_json(config['implementation_41v'],root/'implementation_manifest.json')
        document(root)
        stage='validation'
        try:
            def status(state,**extras):
                atomic_json(dict(status=state,stage=stage,digest=digest,**extras),root/'terminal_status.json')
            status('RUNNING')
            checks=validate()
            meta,entry=cohort[0]
            reproduced=unit(root,digest,'REPRODUCTION',lambda:attribution(root,digest,config,meta,entry,True))
            atomic_csv(checks,root/'numerical_validation.csv')
            atomic_csv([row for name in reproduced['keys'] for row in r.s.j.i41.required(root,digest,
                       qrun.token(meta)+'_'+name)['validation']],root/'posterior_reproduction.csv')
            atomic_csv([dict(m,baseline=e['artifact'],posterior_checkpoint=qrun.token(m)+'_FIDELITY',
                             precision_sha256=e['precision_sha256']) for m,e in cohort],root/'artifact_reuse_manifest.csv')
            if args.through_stage!='validation':
                stage='attribution'
                status('RUNNING')
                records=panel(root,digest,config,cohort,'attribution',workers)
                tables=attribution_tables(root,digest,records)
                covariance=covariance_gate(tables['scores'])
                covariance['status']='AVAILABLE_IF_REQUESTED' if covariance['eligible'] else 'DEFERRED_BY_ATTRIBUTION_GATE'
                atomic_json(covariance,root/'covariance_attribution_gate.json')
                recovery=pd.DataFrame()
                info,eigen,frequency,conditional=pd.DataFrame(),pd.DataFrame(),tables['frequency'],pd.DataFrame()
                benchmark={}
                practical=[]
                conditional_status='NOT_REQUESTED'
                if STAGES.index(args.through_stage)>=STAGES.index('observed-information'):
                    stage='observed-information'
                    status('RUNNING')
                    m,e=cohort[0]
                    c=context(root,digest,config,m,e)
                    vectors,edges=observed_design(c)
                    began=perf_counter()
                    def time_likelihood():
                        value=float(observed_objective(c,c['data']['trials'][0]['observed']['y'])(c['a'])[0])
                        return dict(log_likelihood=value,seconds=perf_counter()-began)
                    timing=unit(root,digest,'LIKELIHOOD_BENCHMARK',time_likelihood)
                    elapsed=timing['seconds']
                    upper=max(elapsed,.4)
                    benchmark=dict(single_likelihood_seconds=elapsed,diagonal_calls_per_target=1+2*len(edges),
                                   diagonal_Panel_estimated_seconds=12*(1+2*len(edges))*upper/workers,
                                   rich_scope='N0 early, both rho; within-row Hessian and one observed-profile row')
                    atomic_json(benchmark,root/'computational_resource_plan.json')
                    observed=panel(root,digest,config,cohort,'observed',
                                workers,lambda m:m['scenario']=='N0' and m['window_end']==6000)
                    info=pd.DataFrame([row for result in observed for row in result['diagnostics']])
                    eigen=pd.DataFrame([row for result in observed for row in result['eigen']])
                    recovery=pd.DataFrame([row for result in observed for row in result['recovery']])
                    rts_cost=tables['runtime'].loc[tables['runtime'].method.eq('POST-RTS')].set_index(KEY)
                    rts_keys=recovery.method.eq('RTS-EM-CORR')
                    rts_index=pd.MultiIndex.from_frame(recovery.loc[rts_keys,KEY])
                    recovery.loc[rts_keys,'seconds']=rts_cost.reindex(rts_index)[
                        ['covariance_plan','covariance_contraction','mean_pass','correction','GC_seconds']].sum(axis=1).to_numpy()
                    frequency=pd.concat([frequency,pd.DataFrame([row for result in observed for row in result['frequency']])])
                    atomic_csv(info,root/'observed_information_diagnostics.csv')
                    atomic_csv(eigen,root/'observed_information_spectra.csv')
                    atomic_csv(recovery,root/'practical_recovery.csv')
                    atomic_csv([row for result in observed for row in result['checks']],root/'observed_numerical_validation.csv')
                    atomic_csv(pd.concat([tables['edges'],pd.DataFrame([row for result in observed for row in result['amplitude']])]),
                               root/'edgewise_amplitude_corrections.csv')
                    nomination=tuple(dict.fromkeys([*(covariance['eligible'][:1] or ['POST-TRUE-Q']),'POST-TRUE-MAG','POST-TRUE-ALL']))
                    gc_seconds=tables['runtime'].GC_seconds.median()
                    plan_seconds=tables['runtime'].covariance_plan.median()
                    benchmark.update(conditional_noise_rough_seconds=float(
                        4*(max(row['seconds'] for row in observed)+32*(12*upper+10*gc_seconds))/workers),
                        covariance_pilot_rough_seconds=float(4*(7*plan_seconds+6*(plan_seconds+gc_seconds))/workers))
                    atomic_json(benchmark,root/'computational_resource_plan.json')
                    if STAGES.index(args.through_stage)>=STAGES.index('conditional-noise'):
                        stage='conditional-noise'
                        status('RUNNING')
                        print(f"41V conditional-noise estimate {benchmark['conditional_noise_rough_seconds']/60:.1f} min",flush=True)
                        subset=[(m,e) for m,e in cohort if (m['scenario'],m['window_end']) in (('N0',6000),('N2-08',11000))]
                        noise=panel(root,digest,config,subset,'conditional',workers,nomination)
                        conditional=noise_summaries(root,noise)
                        atomic_csv([dict(m,seconds=record['seconds']) for (m,_),record in zip(subset,noise)],
                                   root/'conditional_runtime.csv')
                        conditional_status='Completed 32 matched draws on each of four targets; observed profile is a nominal-only diagnostic.'
                    practical=deployment(root,recovery,conditional)
                    figures(root,tables,recovery,eigen,conditional,frequency)
                else:
                    atomic_csv(tables['edges'],root/'edgewise_amplitude_corrections.csv')
                    atomic_csv([dict(status='NOT_REQUESTED')],root/'observed_information_diagnostics.csv')
                    atomic_csv([dict(status='NOT_REQUESTED')],root/'practical_recovery.csv')
                if conditional.empty:
                    atomic_csv([dict(status=conditional_status)],root/'conditional_bias_variance.csv')
                if args.through_stage=='covariance-pilot' and covariance['eligible']:
                    stage='covariance-pilot'
                    status('RUNNING')
                    print(f"41V covariance-pilot estimate {benchmark['covariance_pilot_rough_seconds']/60:.1f} min",flush=True)
                    subset=[(m,e) for m,e in cohort if (m['scenario'],m['window_end']) in (('N0',6000),('N2-08',11000))]
                    fitted=panel(root,digest,config,subset,'covariance',workers)
                    cov=pd.DataFrame([row for result in fitted for row in result])
                    atomic_csv(cov,root/'covariance_pilot_results.csv')
                    plot(root,'covariance_recovery',cov,'method',['Q_relative_error','GC_NRMSE','GC_AUPRC'])
                    covariance['status']='COMPLETE'
                if covariance['status']!='COMPLETE':
                    atomic_csv([dict(status=covariance['status'])],root/'covariance_pilot_results.csv')
                atomic_csv(frequency,root/'frequency_resolved_gc_errors.csv')
                runtime=runtime_comparison(tables['runtime'],recovery,pd.read_csv(u.ROOT/'runtime_breakdown.csv'),
                                           u.PRIMARY,KEY)
                atomic_csv(runtime,root/'runtime_breakdown.csv')
                label='OBSERVED-INFORMATION-REFINEMENT-PROMISING' if any(row['passes'] for row in practical) else (
                     'NO-PRACTICAL-IMPROVEMENT' if len(conditional) else 'ATTRIBUTION-AND-NOMINAL-DIAGNOSTICS')
                decision=dict(classification=label,covariance=covariance,conditional_status=conditional_status,
                              practical=practical,independent_confirmation='NOT_RUN')
                atomic_json(decision,root/'decision_summary.json')
                report(root,tables,decision,recovery,conditional,info,benchmark,runtime)
                manifests=[pd.read_csv(path).assign(stage=path.parent.name) for path in root.glob('*/run_manifest.csv')]
                atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
            verified=all(r.s.g.A.file_hash(Path(path))==expected for path,expected in config['signatures_41v'].items())
            atomic_json(dict(unchanged=verified,files=len(config['signatures_41v'])),root/'historical_noninterference.json')
            if not verified:
                raise ValueError('Historical inputs changed during 41V')
            status('COMPLETED',requested_stage=args.through_stage)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


if __name__=='__main__':
    main()
