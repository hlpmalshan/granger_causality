"""Exact expected residualized moments under the archived variational state factor."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41o.__main__ import dispatch
from experiments.experiment_41o_reduced import historical
from experiments.experiment_41t import __main__ as t
from src.ssm import variational41 as vb
from src.stats import posterior_moments41u as p
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

s,d,n,r,qrun=t.s,t.d,t.n,t.r,t.qrun
ROOT=Path('results/experiment_41u_posterior_moment_fidelity')
KEY=t.KEY
START=5
REP=('TRUE','GLS-NAIVE','GLS-NC','POST-MEAN','POST-EXPECTED','POST-LOCAL')
PRIMARY='SELF-AMP-POST-EXPECTED'
NOISE_REP=('GLS-NC','POST-MEAN','POST-EXPECTED')
FILES=dict(state='state_reconstruction_fidelity',unprojected='unprojected_moment_fidelity',
           residualized='residualized_moment_fidelity',information='projected_information_fidelity',
           scores='nuisance_adjusted_score_fidelity',attenuation='posterior_score_attenuation',
           raw='raw_amplitude_correction_fidelity',stationarity='posterior_stationarity_diagnostics',
           edges='edgewise_amplitude_corrections',support='support_conditioned_recovery',
           nuisance='nuisance_correction_estimates',frequency='frequency_resolved_gc_errors',
           stability='stability_diagnostics',runtime='runtime_breakdown',reproduction='posterior_reproduction',
           sensitivity='measurement_covariance_sensitivity')


def validate():
    rng=np.random.default_rng(41072)
    checks=[]
    T,m,width,start=10,2,4,2
    J=np.tile(.27*np.eye(width),(T-1,1,1))
    P=np.tile(np.eye(width),(T,1,1))
    for i in range(T-2,-1,-1):
        P[i]=.6*np.eye(width)+J[i]@P[i+1]@J[i].T
    dense=np.zeros((T*width,T*width))
    for i in range(T):
        dense[i*width:(i+1)*width,i*width:(i+1)*width]=P[i]
        product=np.eye(width)
        for j in range(i+1,T):
            product=product@J[j-1]
            cov=product@P[j]
            dense[i*width:(i+1)*width,j*width:(j+1)*width]=cov
            dense[j*width:(j+1)*width,i*width:(i+1)*width]=cov.T
    F,_=n.exogenous_basis(rng.normal(size=(T-start,2)))
    means=rng.normal(size=(T,width))
    local=p.local_covariances(P,J,start,m)
    contracted=p.contraction(P,J,F,start,m)
    covariance=np.zeros_like(contracted)
    L=np.zeros((T-start,width+m,T*width))
    for i in range(T-start):
        L[i,:width,(start+i-1)*width:(start+i)*width]=np.eye(width)
        L[i,width:,(start+i)*width:(start+i)*width+m]=np.eye(m)
    for f in F.T:
        weighted=np.einsum('t,tij->ij',f,L)
        covariance+=weighted@dense@weighted.T
    s.check(checks,'weighted Markov contraction vs dense posterior',contracted,covariance)
    M=np.eye(T-start)-F@F.T
    explicit=np.einsum('ts,tik,kl,sjl->ij',M,L,dense,L,optimize=True)
    s.check(checks,'residualized joint Gram and cross covariance',local-contracted,explicit)
    reps,ordinary=p.moment_sets(means,F,local,contracted,start,m)
    noiseless,_=p.moment_sets(means,F,0*local,0*contracted,start,m)
    s.check(checks,'zero covariance returns POST-MEAN',noiseless['POST-EXPECTED'],reps['POST-MEAN'])
    unprojected,_=p.moment_sets(means,np.empty((len(F),0)),local,0*contracted,start,m)
    s.check(checks,'empty exogenous span returns ordinary posterior statistics',unprojected['POST-EXPECTED'],ordinary+local)
    draws=rng.multivariate_normal(means.ravel(),dense,24000)
    sample=np.einsum('tij,bj->bti',L,draws)
    projected=sample-np.einsum('ti,bik->btk',F,np.einsum('ti,btk->bik',F,sample))
    monte=np.einsum('bti,btj->ij',projected,projected)/len(draws)
    s.check(checks,'expected residualized moment Monte Carlo relative error',
            np.linalg.norm(monte-reps['POST-EXPECTED'])/np.linalg.norm(reps['POST-EXPECTED']),0.,atol=.025)
    noise=np.random.SeedSequence([41056,95,11000])
    one=np.random.default_rng(noise).normal(size=(8,4))
    two=np.random.default_rng(np.random.SeedSequence([41056,95,11000])).normal(size=(8,4))
    s.check(checks,'conditional measurement noise seed reproducibility',one,two,atol=0.,rtol=0.)
    return checks


def frozen(data,fit,a,F,R):
    began=perf_counter()
    trial=data['trials'][0]
    obs=trial['observed']
    b=data['param']['Theta'].reshape(20,-1)
    q=np.diag(data['param']['Q'])
    delta=vb.correction(fit['arrays']['cov'],q)
    plan=p.covariance_plan(a,q,obs['C'],R,delta,len(obs['y']))
    cov_seconds=perf_counter()-began
    began=perf_counter()
    local=p.local_covariances(plan['P'],plan['J'],START,20)
    # Companion shifts are deterministic in the archived VAR transition. Check
    # before using the rank-20 form of the backward conditional innovations.
    predicted=np.arange(80)
    np.testing.assert_allclose(plan['J'][:,predicted,20+predicted],1.,atol=1e-8)
    top=plan['J'][:,:80].copy()
    top[:,predicted,20+predicted]-=1.
    if np.max(abs(top))>1e-8:
        raise ValueError('Expected deterministic companion-state backward shifts')
    cross=p.contraction(plan['P'],plan['J'],F,START,20,deterministic_shift=True)
    contraction_seconds=perf_counter()-began
    began=perf_counter()
    state=p.means(plan,obs['y'],trial['phi']@b.T)[:,:,0]
    mean_seconds=perf_counter()-began
    return plan,state,local,cross,dict(covariance_plan_seconds=cov_seconds,
                                      covariance_contraction_seconds=contraction_seconds,mean_pass_seconds=mean_seconds)


def ordinary(state,P,J,data,start):
    A=state[start-1:-1]
    X=state[start:,:20]
    U=data['trials'][0]['phi'][start:]
    local=p.local_covariances(P,J,start,20)
    b=data['param']['Theta'].reshape(20,-1)
    G=A.T@A+local[:100,:100]
    cross=A.T@X+local[:100,100:]
    return vb.sym(G),cross,cross-(A.T@U)@b.T


def raw_row(G,h,a,target,D,N):
    sys=n.orthogonal(G,h[:,target]-G@a[target],D,N)
    info=d.geometry(sys['H'])
    issues=([sys['reason']] if sys['reason'] else [])+d.eligibility(info,0.,False)
    delta=np.linalg.solve(sys['H'],sys['score']) if not issues else np.full(D.shape[1],np.nan)
    return sys,info,issues,delta


def corrected(data,base,a,protected,dirs,moment,mode='N1',joint=False,robust=None):
    G,h=moment
    proposal=a.copy()
    details=[]
    for target,(sources,D,old) in dirs.items():
        N,_=n.nuisance_basis(a,protected,target,mode)
        np.testing.assert_allclose(D.T@N,0.,atol=1e-12)
        sys,info,issues,raw=raw_row(G,h,a,target,D,N)
        if robust:
            for Galt,halt in robust:
                perturbed,_,problem,_=raw_row(Galt,halt,a,target,D,N)
                if problem:
                    issues.append('R_robustness')
                    break
        step=np.zeros(len(old))
        nuisance=np.zeros(100)
        kkt=np.nan
        nominal=None
        if not issues:
            step,solver=d.bounded(sys['H'],sys['score'],old)
            kkt=solver['KKT']
            if joint:
                nuisance,valid=t.joint_change(a,protected,target,sys,step)
                if not valid:
                    issues.append('joint_bound')
                if sys['basis'].shape[1]:
                    from scipy.linalg import cho_solve
                    eta=cho_solve(sys['chol'],sys['score_n']-sys['K'].T@step)
                    nominal=system_coordinates(sys,eta)
        if not issues:
            proposal[target]+=D@step+nuisance
        for j,source in enumerate(sources):
            details.append(dict(target=target,source=source,baseline=old[j],score=sys['score'][j],
                 information=sys['H'][j,j],raw_delta=raw[j],bounded_delta=step[j],eligible=not issues,
                 rejection=';'.join(issues),KKT=kkt,nuisance_coordinates=nominal))
    array,gamma,radius=t.accepted(base,proposal)
    magnitude=np.linalg.norm(array,axis=0)
    for row in details:
        row['accepted_delta']=magnitude[row['target'],row['source']]-row['baseline']
    np.testing.assert_allclose(d.q.polar(array,base)['cosine'][protected&(np.linalg.norm(base,axis=0)>d.q.ZERO)],1.,atol=1e-12)
    if not joint:
        np.testing.assert_array_equal(array[:,~protected],base[:,~protected])
    return array,details,gamma,radius


def system_coordinates(sys,value):
    return (sys['rotation']@value).tolist()


def relative(value,reference):
    return np.linalg.norm(value-reference)/max(np.linalg.norm(reference),1e-30)


def fidelity(meta,moments,dirs,a,protected,rows):
    true_G,true_h=moments['TRUE']
    for mode in ('N1','N2'):
        for target,(sources,D,old) in dirs.items():
            N,_=n.nuisance_basis(a,protected,target,mode)
            ref,_,_,ref_delta=raw_row(true_G,true_h,a,target,D,N)
            for representation,(G,h) in moments.items():
                system,info,issues,delta=raw_row(G,h,a,target,D,N)
                base_score=D.T@(h[:,target]-G@a[target])
                expected=ref['score']
                actual=system['score']
                denom=max(np.linalg.norm(expected),1e-30)
                item=dict(meta,representation=representation,nuisance=mode,target=target,dimensions=len(sources))
                rows['information'].append(dict(item,projected_error=relative(D.T@G@D,D.T@true_G@D),
                    nuisance_error=relative(N.T@G@N,N.T@true_G@N),
                    schur_error=relative(system['H'],ref['H']),minimum=info['minimum'],rank=info['rank'],
                    condition=info['condition'],eigenvalues=info['eigenvalues'].tolist()))
                score_norm=np.linalg.norm(actual)
                along=actual@expected/denom**2
                rows['scores'].append(dict(item,normalized_error=relative(actual,expected),
                     cosine=actual@expected/max(denom*score_norm,1e-30),score_norm_ratio=score_norm/denom,
                     signed_projection=along,orthogonal_error=np.linalg.norm(actual-along*expected)/denom,
                     fraction_sign_disagree=np.mean(np.sign(actual)!=np.sign(expected)),issues=';'.join(issues)))
                for j,source in enumerate(sources):
                    rows['raw'].append(dict(item,source=source,raw_delta=delta[j],true_state_delta=ref_delta[j],
                         raw_delta_error=delta[j]-ref_delta[j],score=actual[j],true_state_score=expected[j]))
                    rows['attenuation'].append(dict(item,source=source,unadjusted_score=base_score[j],
                        adjusted_score=actual[j],desired_score=expected[j],sign_agreement=np.sign(actual[j])==np.sign(expected[j]),
                        raw_delta=delta[j],desired_raw_delta=ref_delta[j]))


def load(root,digest,config,meta,entry):
    data,fit,A,protected,geometry,pilot,moments,checks,timing,raw=s.prepare(root,digest,config,meta,entry,True)
    history=r.s.j.i41.required(t.ROOT,config['ref_t'],qrun.token(meta)+'_OBS')
    truth=r.s.j.i41.required(t.ROOT,config['ref_t'],qrun.token(meta)+'_TRUE')
    return data,fit,A,protected,geometry,pilot,moments,checks,timing,raw,history,truth


def spectral_result(meta,method,array,details,gamma,radius,data,protected,config,rows,elapsed):
    began=perf_counter()
    metric,gc=r.evaluate(array,data,protected,config)
    rows['frequency'].extend(r.spectra_rows(meta,method,gc,data['true_gc']))
    rows['runtime'].append(dict(meta,method=method,correction_seconds=elapsed,GC_evaluation_seconds=perf_counter()-began))
    rows['stability'].append(dict(meta,method=method,gamma=gamma,radius=radius,status=metric['status']))
    truth=data['truth']['A']
    true=np.linalg.norm(truth,axis=0)
    active=(true>0)&d.q.OFF
    value=np.linalg.norm(array,axis=0)
    for edge in details:
        i,j=edge['target'],edge['source']
        rows['edges'].append(dict(meta,method=method,true=true[i,j],active=active[i,j],
             estimated=value[i,j],absolute_error=abs(value[i,j]-true[i,j]),
             lag_RMSE=np.sqrt(np.mean((array[:,i,j]-truth[:,i,j])**2)),**edge))
        if edge['nuisance_coordinates'] is not None:
            for k,delta in enumerate(edge['nuisance_coordinates']):
                rows['nuisance'].append(dict(meta,method=method,target=i,source=j,coordinate=k,delta=delta,
                                              eligible=edge['eligible']))
    for label,mask in [('protected_active',protected&active),('false_protected',protected&~active),
                       ('missed_active',active&~protected),('unprotected_inactive',d.q.OFF&~active&~protected),
                       ('self',~d.q.OFF)]:
        if mask.any():
            rows['support'].append(dict(meta,method=method,category=label,groups=int(mask.sum()),
                amplitude_RMSE=np.sqrt(np.mean((value[mask]-true[mask])**2)),
                descriptive_signed_error=np.mean(value[mask]-true[mask]),
                lag_RMSE=np.sqrt(np.mean((array-truth)[:,mask]**2))))
    return dict(meta,method=method,covered_dimensions=sum(row['eligible'] for row in details),
                correction_seconds=elapsed,**metric)


def case(root,digest,config,meta,entry):
    started=perf_counter()
    data,fit,A,protected,geo,pilot,reference,checks,prep,raw,obs_stage,true_stage=load(root,digest,config,meta,entry)
    loading=perf_counter()-started
    Z,X,U,F,a,truth,b,btrue=raw
    trial=data['trials'][0]
    obs=trial['observed']
    q=np.diag(data['param']['Q'])
    R=obs['R']
    plan,state,local,contraction,timing=frozen(data,fit,a,F,R)
    begin=perf_counter()
    reps,point=p.moment_sets(state,F,local,contraction,START,20)
    unprojected=ordinary(state,plan['P'],plan['J'],data,START)
    obs_ref=geo['arrays']['moments']['POST-MOMENTS']
    s.check(checks,'archive 41R posterior lag Gram',unprojected[0],obs_ref[0],atol=1e-7,rtol=1e-8)
    s.check(checks,'archive 41R posterior adjusted cross moments',unprojected[2],obs_ref[1],atol=1e-7,rtol=1e-8)
    expanded=ordinary(state,plan['P'],plan['J'],data,1)
    precision=prior_precision(protected)
    score=expanded[2].T-a@expanded[0]
    gradient=q[:,None]*precision*a
    rows={key:[] for key in FILES}
    rows['stationarity'].append(dict(meta,score_norm=np.linalg.norm(score),
        prior_gradient_norm=np.linalg.norm(gradient),relative_stationarity_residual=relative(score,gradient),
        regularized_score_residual=np.linalg.norm(score-gradient)))
    raw_moments={name:(matrix[:100,:100],matrix[:100,100:]) for name,matrix in reps.items()}
    raw_moments.update({'TRUE':reference['TRUE'][1.],'GLS-NAIVE':reference['NAIVE'][1.],'GLS-NC':reference['NC'][1.]})
    truth_un=(Z.T@Z,Z.T@X)
    gls=d.gls_projection(obs['y'],obs['C'],R)
    Gn,Hn,_,_=d.moments(gls['z'],trial['phi'],0*b)
    Gc,Hc,_,_=d.moments(gls['z'],trial['phi'],0*b,gls['V'])
    state_sources={'TRUE':trial['data']['x'],'GLS-NAIVE':gls['z'],'GLS-NC':gls['z'],
                   **{key:state[:,:20] for key in reps}}
    ordinary_pairs={'TRUE':truth_un,'GLS-NAIVE':(Gn,Hn),'GLS-NC':(Gc,Hc),
        'POST-MEAN':(point[:100,:100],point[:100,100:]),'POST-EXPECTED':unprojected[:2],
        'POST-LOCAL':unprojected[:2]}
    for name in REP:
        rows['state'].append(dict(meta,representation=name,NRMSE=relative(state_sources[name],state_sources['TRUE'])))
        G,h=ordinary_pairs[name]
        rows['unprojected'].append(dict(meta,representation=name,gram_error=relative(G,truth_un[0]),
                                        cross_error=relative(h,truth_un[1])))
        G,h=raw_moments[name]
        rows['residualized'].append(dict(meta,representation=name,gram_error=relative(G,raw_moments['TRUE'][0]),
                                        cross_error=relative(h,raw_moments['TRUE'][1]),
                                        projection_covariance_norm=np.linalg.norm(contraction) if name=='POST-EXPECTED' else np.nan))
    rows['runtime'].append(dict(meta,method='POSTERIOR-PREPARATION',archive_loading_seconds=loading,
                      ordinary_moment_seconds=perf_counter()-begin,TRF_rank=F.shape[1],**timing,peak_RSS=getattr(
                          psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)))
    dirs=geo['arrays']['dirs']
    fidelity(meta,raw_moments,dirs,a,protected,rows)
    recover=[]
    for name in ('BASE','DC-POST','DC-NC-GUARDED'):
        recover.append(next(dict(row) for row in pilot['rows']['practical'] if row['method']==name))
    for source,method,label in [(true_stage,'ORTH-B-SELF-AMP-NO-REL','SELF-AMP-TRUE'),
                                (obs_stage,'ORTH-B-SELF-AMP-NO-REL','SELF-AMP-GLS-NC')]:
        record=next(row for row in source['recovery'] if row['method']==method)
        recover.append(dict(record,method=label))
        rows['frequency'].extend(dict(row,method=label) for row in source['rows']['frequency'] if row['method']==method)
    old=next(row for row in recover if row['method']=='DC-POST')
    verify,details,_,_=corrected(data,A,a,protected,dirs,(unprojected[0],unprojected[2]),mode='N0')
    evaluated,_=r.evaluate(verify,data,protected,config)
    for field in ('GC_NRMSE','GC_AUPRC','RelErr_A'):
        s.check(checks,'41R DC-POST '+field,evaluated[field],old[field],atol=2e-8,rtol=1e-8)
    checks.extend(dict(check='archive 41T '+label,residual=0.,status='REUSED_CHECKSUM') for label in
                  ('SELF-AMP-TRUE','SELF-AMP-GLS-NC'))
    candidates=[('SELF-AMP-POST-MEAN','N1',False,'POST-MEAN'),
                (PRIMARY,'N1',False,'POST-EXPECTED'),('SELF-JOINT-POST-EXPECTED','N1',True,'POST-EXPECTED'),
                ('SELF-U-AMP-POST-EXPECTED','N2',False,'POST-EXPECTED'),('SELF-U-JOINT-POST-EXPECTED','N2',True,'POST-EXPECTED')]
    saved={}
    rows['frequency'].extend(r.spectra_rows(meta,'BASE',fit['arrays']['GC'],data['true_gc']))
    base=next(row for row in recover if row['method']=='BASE')
    for name,mode,joint,representation in candidates:
        began=perf_counter()
        array,details,gamma,radius=corrected(data,A,a,protected,dirs,raw_moments[representation],mode,joint)
        recover.append(spectral_result(meta,name,array,details,gamma,radius,data,protected,config,rows,
                                       perf_counter()-began))
        saved[name]=array
    # Fix the family and the R multipliers; compute sensitivity only at targets
    # where the primary correction helps, with all other parameters unchanged.
    proposed=next(row for row in recover if row['method']==PRIMARY)
    if proposed['GC_NRMSE']<base['GC_NRMSE']:
        for factor in (.9,1.1):
            other,means,loc,con,tt=frozen(data,fit,a,F,R*factor)
            alternative,_=p.moment_sets(means,F,loc,con,START,20)
            matrix=alternative['POST-EXPECTED']
            array,details,gamma,radius=corrected(data,A,a,protected,dirs,(matrix[:100,:100],matrix[:100,100:]))
            measure,_=r.evaluate(array,data,protected,config)
            rows['sensitivity'].append(dict(meta,method=PRIMARY,R_scale=factor,gamma=gamma,
                 covered_dimensions=sum(row['eligible'] for row in details),**measure,**tt))
            del other
    rows['reproduction'].extend(dict(meta,**item) for item in checks)
    return dict(rows=rows,recovery=recover,moments=raw_moments,accepted=saved)


def prior_precision(protected):
    matrix=np.full((20,20),600.)
    matrix[protected]=300.
    np.fill_diagonal(matrix,1.)
    return np.tile(matrix,(1,5))


def noise(root,digest,config,meta,entry,draws):
    started=perf_counter()
    data,fit,A,protected,geo,pilot,reference,checks,prep,raw,obs_stage,true_stage=load(root,digest,config,meta,entry)
    Z,X,U,F,a,truth,b,btrue=raw
    trial=data['trials'][0]
    obs=trial['observed']
    x=trial['data']['x']
    cov=data['truth']['R']
    R=obs['R']
    plan,original,local,contraction,profile=frozen(data,fit,a,F,R)
    B=trial['phi']@b.T
    seed=[41056,round(100*meta['rho']),meta['window_end']]
    rng=np.random.default_rng(np.random.SeedSequence(seed))
    factor=np.linalg.cholesky(cov)
    y=np.stack([x@obs['C'].T+rng.standard_normal(obs['y'].shape)@factor.T for _ in range(draws)],axis=2)
    all_means=p.means(plan,y,B)
    np.testing.assert_allclose(p.means(plan,y[:,:,0],B)[:,:,0],all_means[:,:,0],rtol=1e-10,atol=1e-10)
    projection=d.gls_projection(obs['y'],obs['C'],R)
    dirs=geo['arrays']['dirs']
    G,h=reference['TRUE'][1.]
    ref={}
    truth_state,truth_edges,_,_=corrected(data,A,a,protected,dirs,(G,h))
    by_edge={(row['target'],row['source']):row for row in truth_edges}
    for target,(sources,D,old) in dirs.items():
        N,_=n.nuisance_basis(a,protected,target,'N1')
        system,_,_,delta=raw_row(G,h,a,target,D,N)
        ref[target]=(delta,system['score'],system['H'])
    output=[]
    for index in range(draws):
        variants,_=p.moment_sets(all_means[:,:,index],F,local,contraction,START,20)
        moments={name:(matrix[:100,:100],matrix[:100,100:]) for name,matrix in variants.items() if name in NOISE_REP}
        z=y[:,:,index]@projection['W'].T
        _,_,lag,response=d.moments(z,trial['phi'],b)
        moments['GLS-NC']=n.corrected_residualized(F,lag,response,projection['V'])
        robust=[n.corrected_residualized(F,lag,response,scale*projection['V']) for scale in (.9,1.1)]
        for name in NOISE_REP:
            array,rows,gamma,_=corrected(data,A,a,protected,dirs,moments[name],robust=robust if name=='GLS-NC' else None)
            for row in rows:
                i,j=row['target'],row['source']
                sources,D,old=dirs[i]
                k=int(np.flatnonzero(sources==j)[0])
                delta,score,H=ref[i]
                tr=by_edge[i,j]
                actual=data['truth']['A'][:,i,j]
                value=np.linalg.norm(actual)
                lag_error=np.mean((array[:,i,j]-actual)**2)
                output.append(dict(meta,representation=name,draw=index,gamma=gamma,**row,oracle_raw=delta[k],
                     oracle_bounded=tr['bounded_delta'],oracle_accepted=tr['accepted_delta'],oracle_score=score[k],
                     oracle_information=H[k,k],true_amplitude=value,true_signed_projection=D[:,k]@np.hstack(data['truth']['A'])[i],
                     lag_MSE=lag_error))
    return dict(rows=output,manifest=[dict(meta,draw=i,seed_words=seed,
                 noise_sha256=r.s.j.array_hash(y[:,:,i]),covariance_invariant=True) for i in range(draws)],
                elapsed=perf_counter()-started,profile=profile)


def work(root,digest,config,meta,entry,phase,draws=0):
    key=qrun.token(meta)+('_FIDELITY' if phase=='fidelity' else f'_NOISE_{draws}')
    result=unit(root,digest,key,lambda:case(root,digest,config,meta,entry) if phase=='fidelity'
                else noise(root,digest,config,meta,entry,draws))
    return key


def panel(root,digest,config,cohort,phase,workers,draws=0):
    from experiments.experiment_41u.__main__ import work as worker

    tasks={qrun.token(meta):(root,digest,config,meta,entry,phase,draws) for meta,entry in cohort}
    paths=dispatch(root,phase,worker,tasks,workers)
    return [r.s.j.i41.required(root,digest,paths[key]) for key in tasks]


def setup(root):
    config,ref=historical(t.ROOT)
    status=json.loads((t.ROOT/'terminal_status.json').read_text())
    if status['digest']!=ref or status['status']!='COMPLETED':
        raise ValueError('Completed 41T archive required')
    for path in (t.ROOT,s.ROOT,r.ROOT,qrun.ROOT,qrun.SOURCE_P,qrun.SOURCE_O,
                 Path(config['source_n']),Path(config['source_m'])):
        if root.resolve()==path.resolve() or path.resolve() in root.resolve().parents:
            raise ValueError('Use an isolated 41U directory')
    frame=pd.read_csv(qrun.SOURCE_P/'cache_reuse_manifest.csv').query("method=='RANK-EWMA-080' and status=='COMPLETE'")
    inventory=pd.read_csv(t.ROOT/'artifact_reuse_manifest.csv')
    if (len(frame)!=12 or frame.duplicated(KEY).any() or len(frame.merge(inventory,on=KEY,validate='one_to_one'))!=12
            or set(frame.seed)!={370121} or set(frame.window_end)!={6000,11000} or set(frame.rho)!={0.,.95}):
        raise ValueError('Unexpected archived cohort')
    if config['budget']!=1500 or config['n_frequencies']!=128 or config['transitions']!=995:
        raise ValueError('Unexpected archived settings')
    files=[t.ROOT/'experiment_config.json',t.ROOT/'terminal_status.json',t.ROOT/'artifact_reuse_manifest.csv',
           *sorted((t.ROOT/'artifacts').glob('*.sha256.json'))]
    hashes={**config['history_41t'],**{str(path):r.s.g.A.file_hash(path) for path in files}}
    code=[*Path('experiments/experiment_41u').glob('*.py'),Path('src/stats/posterior_moments41u.py')]
    return dict(config,ref_t=ref,history_41u=hashes,minimum_conditional_MSE_reduction=.10,
            implementation_41u={str(path):r.s.g.A.file_hash(path) for path in code}),[
                (dict(zip(KEY,(int(row['seed']),float(row['rho']),row['scenario'],int(row['window_end'])))),row)
                for row in frame.to_dict('records')]


def bias_variance(root,records):
    draws=pd.DataFrame([row for record in records for row in record['rows']])
    atomic_csv([row for record in records for row in record['manifest']],root/'conditional_noise_draw_manifest.csv')
    atomic_csv(draws,root/'conditional_noise_perturbation_results.csv')
    keys=[*KEY,'target','source','draw']
    reference=['oracle_raw','oracle_bounded','oracle_accepted','oracle_score','oracle_information','true_amplitude',
               'true_signed_projection','baseline']
    measurements=['raw_delta','bounded_delta','accepted_delta','score','information','lag_MSE','eligible']
    base=draws[draws.representation=='GLS-NC'][keys+reference].set_index(keys)
    comparison=draws.pivot(index=keys,columns='representation',values=measurements)
    amplitude=[]
    scores=[]
    info=[]
    amp_stages=[('raw_delta','oracle_raw'),('bounded_delta','oracle_bounded'),('accepted_delta','oracle_accepted')]
    for name in NOISE_REP:
        part=pd.DataFrame({field:comparison[field][name].astype(float) for field in measurements}).join(base)
        part['matched_raw']=comparison['raw_delta'].notna().all(axis=1)
        for index,group in part.groupby(level=keys[:-1]):
            meta=dict(zip(keys[:-1],index),representation=name)
            for estimate,target in amp_stages:
                used=group[group.matched_raw] if estimate=='raw_delta' else group
                if not len(used):
                    continue
                x=used[estimate]
                truth=used[target]
                bias=(x-truth).mean()
                variance=x.var(ddof=0)
                mse=np.mean((x-truth)**2)
                np.testing.assert_allclose(mse,bias*bias+variance,atol=1e-11)
                amplitude.append(dict(meta,stage=estimate,draws=len(used),bias=bias,bias_squared=bias*bias,variance=variance,
                         MSE=mse,true_magnitude_MSE=np.mean((abs(x+used.baseline)-used.true_amplitude)**2),
                         true_ray_projection_MSE=np.mean((x+used.baseline-used.true_signed_projection)**2),
                         raw_available=group.raw_delta.notna().mean(),acceptance=used.eligible.mean(),
                         fraction_sign_reversed=np.mean(x+used.baseline<0),accepted_lag_MSE=used.lag_MSE.mean()))
            bias=(group.score-group.oracle_score).mean()
            scores.append(dict(meta,bias=bias,variance=group.score.var(ddof=0),
                MSE=np.mean((group.score-group.oracle_score)**2),
                fraction_wrong_sign=np.mean(np.sign(group.score)!=np.sign(group.oracle_score))))
            info.append(dict(meta,mean=group.information.mean(),variance=group.information.var(ddof=0),
                 relative_bias=(group.information.mean()-group.oracle_information.iloc[0])/
                 max(abs(group.oracle_information.iloc[0]),1e-30)))
    for rows,name in [(amplitude,'conditional_amplitude_bias_variance'),(scores,'conditional_score_bias_variance'),
                      (info,'conditional_information_variability')]:
        atomic_csv(rows,root/f'{name}.csv')
    amp=pd.DataFrame(amplitude)
    summary=amp.groupby(['rho','representation','stage'])[['bias_squared','variance','MSE',
                            'true_magnitude_MSE','accepted_lag_MSE','acceptance']].median().reset_index()
    atomic_csv(summary,root/'conditional_noise_summary.csv')
    return amp,summary


def practical_gate(recovery,conditional):
    base=recovery.query("method=='BASE'").set_index(KEY)
    comparisons=[]
    metrics=(*r.METRICS,'true_GC_RMSE')
    for row in recovery.query("method!='BASE' and status=='VALID'").to_dict('records'):
        m=tuple(row[key] for key in KEY)
        ref=base.loc[m]
        comparisons.append(dict({key:row[key] for key in KEY},method=row['method'],**{
             field:row[field]-ref[field] for field in metrics},**{
             field+'_relative':(row[field]-ref[field])/max(1e-30,abs(ref[field])) for field in metrics}))
    paired=pd.DataFrame(comparisons)
    selected={}
    for method in recovery.method.unique():
        if 'POST-EXPECTED' not in method and method!='SELF-AMP-POST-MEAN':
            continue
        rows=[]
        for rho in (0.,.95):
            block=paired.query('method==@method and rho==@rho')
            data=recovery.query("method==@method and rho==@rho and status=='VALID'")
            sufficient=len(data)==6 and len(block)==6
            med=block.median(numeric_only=True)
            checks=dict(coverage=sufficient and data.covered_dimensions.sum()>=80,
                GC_NRMSE=sufficient and med.GC_NRMSE_relative<=-.05,GC_AUPRC=sufficient and med.GC_AUPRC>=0.,
                protected_amplitude=sufficient and med.protected_amplitude_RMSE_relative<=-.10,
                amplitude=sufficient and med.amplitude_RMSE_relative<=-.05,
                relative_A=sufficient and med.RelErr_A_relative<=0.,
                active_A=sufficient and med.active_A_RMSE_relative<=.02,
                inactive=sufficient and med.inactive_direct_GC_SSE_relative<=.05,
                bands=sufficient and med[['GC_RMSE_mid_relative','GC_RMSE_high_relative']].le(.05).all(),
                consistency=sufficient and block.GC_NRMSE_relative.lt(0).mean()>=2/3,
                stable=sufficient and data.spectral_radius.lt(d.q.RADIUS).all())
            # Conditional study is registered for the primary SELF amplitude
            # family. Its results cannot qualify JOINT or SELF-U for deployment.
            rep='POST-MEAN' if method.endswith('POST-MEAN') else 'POST-EXPECTED'
            ratio=np.nan
            if len(conditional) and method in (PRIMARY,'SELF-AMP-POST-MEAN'):
                selected_draws=conditional.query("rho==@rho and stage=='accepted_delta'").pivot(
                      index=KEY+['target','source'],columns='representation',values='MSE').dropna()
                ratio=selected_draws[rep].mean()/max(selected_draws['GLS-NC'].mean(),1e-30)
            checks['conditional_MSE']=bool(np.isfinite(ratio) and ratio<=.9)
            rows.append(dict(rho=rho,checks={k:bool(v) for k,v in checks.items()},MSE_ratio=ratio,passes=all(checks.values())))
        dynamic=paired.query("method==@method and scenario!='N0'").GC_NRMSE_relative.median()<0.
        selected[method]=dict(rows=rows,dynamic=bool(dynamic),passes=bool(dynamic and all(r['passes'] for r in rows)))
    return selected,paired


def figures(root,tables,recovery,summary,noise_draws):
    merged=tables['state'].merge(tables['residualized'],on=KEY+['representation'])
    plot(root,'state_and_moment_fidelity',merged,'representation',['NRMSE','gram_error','cross_error'])
    for rho,block in tables['scores'].query("nuisance=='N1'").groupby('rho'):
        plot(root,f'score_fidelity_{rho}',block,'representation',['cosine','score_norm_ratio','normalized_error'])
    for rho,block in tables['information'].query("nuisance=='N1'").groupby('rho'):
        plot(root,f'information_fidelity_{rho}',block,'representation',['schur_error','projected_error','minimum'])
    plot(root,'practical_GC',recovery,'method',['GC_NRMSE','GC_AUPRC','inactive_direct_GC_SSE'])
    plot(root,'protected_recovery',tables['support'].query("category in ['protected_active','false_protected']"),
         'method',['amplitude_RMSE','lag_RMSE'])
    plot(root,'GC_frequency',tables['frequency'],'method',['GC_RMSE'],'index')
    plot(root,'accuracy_vs_incremental_cost',recovery.dropna(subset=['correction_seconds']),'method',
         ['GC_NRMSE','GC_AUPRC'],'correction_seconds')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    points=tables['raw'].query("nuisance=='N1' and representation in ['GLS-NC','POST-MEAN','POST-EXPECTED']")
    for ax,(rho,block) in zip(axes,points.groupby('rho')):
        for name,data in block.groupby('representation'):
            ax.scatter(data.true_state_delta,data.raw_delta,alpha=.5,s=12,label=name)
        ax.axline((0,0),slope=1,color='gray',ls=':',linewidth=1)
        ax.set(title=f'ρ = {rho:g}',xlabel='True-moment correction',ylabel='Estimated raw correction')
        ax.legend(fontsize=7)
    fig.savefig(root/'figures'/'raw_correction_attenuation.png',dpi=220,facecolor='white')
    plt.close(fig)
    if len(summary):
        for rho,block in summary.groupby('rho'):
            plot(root,f'conditional_bias_variance_{rho}',block.query("stage=='accepted_delta'"),'representation',
                 ['bias_squared','variance','MSE'])
        for rho,block in noise_draws.groupby('rho'):
            plot(root,f'conditional_corrections_{rho}',block,'representation',['raw_delta','bounded_delta','accepted_delta'])


def report(root,tables,recovery,paired,summary,gates,noise_status):
    sc=tables['scores'].query("nuisance=='N1'").groupby(['rho','representation'])[
                             ['cosine','score_norm_ratio','normalized_error']].median()
    stat=tables['stationarity'][['relative_stationarity_residual','score_norm','regularized_score_residual']].median()
    moment=tables['residualized'].groupby(['rho','representation'])[['gram_error','cross_error']].median()
    metrics=['protected_amplitude_RMSE_relative','GC_NRMSE_relative','GC_AUPRC','inactive_direct_GC_SSE_relative']
    recovery_effect=paired.groupby(['rho','method'])[metrics].median()
    preferred=[name for name,value in gates.items() if value['passes']]
    label='PILOT-PROMISING-INDEPENDENT-CONFIRMATION-REQUIRED' if preferred else 'NO-PRACTICAL-IMPROVEMENT'
    lines=['# Experiment 41U',f'**{label}**',
           '## State and task-specific fidelity',
           tables['state'].groupby(['rho','representation']).NRMSE.median().to_string(),moment.to_string(),sc.to_string(),
           'POST-LOCAL omits the covariance of the complete exogenous projection. It is a diagnostic. '
           'The weighted cross-time covariance norm and posterior-expected fidelity quantify the size and consequences of this omission.',
           '## Score preservation and posterior self-consistency',stat.to_string(),
           'The regularized objective comparison uses all 999 archived variational transitions. The fidelity study uses the common 995 transitions. '
           'A small score or a small regularized stationarity residual alone does not establish a true amplitude signal.',
           '## Conditional noise and amplitude bias',noise_status]
    if len(summary):
        lines.append(summary.to_string(index=False))
    lines+=['Conditional variation holds one latent trajectory, mask, directions and frozen parameters fixed. '
             'Raw MSE uses common valid draw-edge instances; accepted MSE includes zero updates for rejection. '
             'The true-state moment correction is an oracle reference with its own estimation error, so true-amplitude errors are separate.',
             '## Practical paired recovery',recovery_effect.to_string(),
             'Protected, false-protected, missed, inactive and self-dynamics errors are tabulated separately. '
             'JOINT and SELF-U are secondary fixed-space comparisons.',
             '## Runtime and decision',
             tables['runtime'].select_dtypes('number').drop(columns=['seed','rho','window_end'],errors='ignore').median().to_string(),
             json.dumps(gates,indent=2,default=str),
             'There is one underlying network. Independent confirmation requires a separate compatible cohort. '
             'Retain Rank-EWMA-080 unless an observation-based posterior correction clears the practical gate. '
             'Use the score attenuation and conditional bias–variance results to decide whether improving posterior score fidelity is warranted.']
    qrun.save_text(root/'scientific_report.md','\n\n'.join(lines)+'\n')


def documentation(root):
    qrun.save_text(root/'README.md','Run python -u -m experiments.experiment_41u --through-stage replication --workers 3 --resume. '
                   'The mandatory primary and conditional stages use only frozen archived estimates.\n')
    qrun.save_text(root/'historical_method_audit.md',"""# Historical method audit

38I–38J used observation GLS and analytical noise correction with historical FWL. 38K–38P used frozen posterior statistics and nuisance geometry. 40F–40H profiled nuisance and updated recurrent parameters. 41A–41C used posterior-aware sparse and anchored full-vector refits. 41D–41F compared nuisance-informed or variational state posteriors. These expected-moment updates use local posterior covariance and did not compute the covariance of the full low-rank temporal exogenous projection for these amplitude rays.

41P used immutable expected transition moments for structural ranking. 41Q localized protected magnitude error. 41R's DC-POST already uses complete local covariance without exogenous residualization. 41S–41T used FWL and exact temporal GLS measurement correction plus conditional reliability tests. 41U reproduces 41R DC-POST as a control and reuses 41T true and observation-based SELF-AMP outcomes. The new contribution is exact expectation of the global residualized moments under the existing fixed variational posterior, with conditional bias–variance evidence. It performs no new full-model inference optimization.
""")
    qrun.save_text(root/'methodology.md',"""# 41U methodology

The archived variational state factor includes the covariance-dependent pseudo-observation from variational41.smooth, omitted at the terminal state. Frozen covariance, filtering and backward gains are calculated once per R and checkpoint, with ordinary transition moments checked against 41R. This is the variational state factor at fixed archived coefficient factors, not the conventional RTS posterior with the pseudo-observation omitted.

For each F column, lag selectors take the full companion at t−1 and the response selector takes its first 20 coordinates at t. The weighted state is propagated forward through the backward conditional gains to accumulate its marginal covariance. Deterministic companion shifts reduce the backward innovation to the last block. Both covariance and mean components are subtracted from the global exogenous projection. The resulting expected augmented moment must be PSD within roundoff; no flooring is used.

The 995-transition conditional correction uses the 41S nuisance bases and the 41T NO-REL rules. A fixed conditional MSE reduction of at least 10% vs GLS-NC in each rho is required as one deployment criterion. The conditional study directly validates SELF-AMP policies; JOINT and SELF-U remain diagnostic. No GLS HAC approximation is used for expected posterior moments.

The four conditional targets reuse the 41T seed schedule. The batch mean pass uses shared observation-independent filtering and smoothing gains; replay of the first draw verifies batch invariance. The resource rule extends to 32 only if a profiled draw × 128 fits below 45 minutes, conservatively charging full reconstruction time for each draw. Otherwise 16 balanced draws per target are used.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=('validation','fidelity','pilot','conditional-noise','replication'),default='replication')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--resume',action='store_true')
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
        manifest=root/'experiment_config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())!=config):
            parser.error('Use --resume with the frozen 41U configuration')
        atomic_json(config,manifest)
        atomic_json(config['implementation_41u'],root/'implementation_manifest.json')
        documentation(root)
        stage='validation'
        try:
            def status(state,**extra):
                atomic_json(dict(status=state,stage=stage,digest=digest,**extra),root/'terminal_status.json')
            status('RUNNING')
            checks=validate()
            meta,entry=cohort[0]
            work(root,digest,config,meta,entry,'fidelity')
            atomic_csv(checks,root/'numerical_validation.csv')
            atomic_csv([row for row in checks if 'covariance' in row['check'] or 'contraction' in row['check']],
                       root/'posterior_covariance_contraction_validation.csv')
            atomic_csv([row for row in checks if 'moment' in row['check'] or 'Gram' in row['check'] or
                        'statistics' in row['check']],root/'posterior_expected_moment_validation.csv')
            atomic_csv([dict(meta,baseline=entry['artifact'],precision_sha256=entry['precision_sha256'],
                            state_source='fixed archived variational factors; reconstructed') for meta,entry in cohort],
                       root/'artifact_reuse_manifest.csv')
            if args.through_stage!='validation':
                stage='fidelity'
                status('RUNNING')
                records=panel(root,digest,config,cohort,'fidelity',workers)
                tables={key:pd.DataFrame([row for record in records for row in record['rows'][key]]) for key in FILES}
                for key,name in FILES.items():
                    atomic_csv(tables[key] if len(tables[key]) else [dict(status='UNASSESSED_NO_APPLICABLE_TARGET')],
                               root/f'{name}.csv')
                atomic_csv(tables['runtime'].query("method=='POSTERIOR-PREPARATION'"),root/'posterior_representation_diagnostics.csv')
                edges=tables['edges'].query('not active').assign(amplified=lambda f:f.estimated>f.baseline)
                atomic_csv(edges,root/'false_protected_amplification.csv')
                atomic_csv(tables['scores'].groupby(['rho','representation','nuisance'])[
                          ['cosine','normalized_error','score_norm_ratio','fraction_sign_disagree']].median().reset_index(),
                          root/'moment_fidelity_summary.csv')
                recovery=pd.DataFrame([row for record in records for row in record['recovery']])
                atomic_csv(recovery,root/'practical_recovery_results.csv')
                plan=tables['runtime'].query("method=='POSTERIOR-PREPARATION'").set_index(KEY)
                total=recovery.merge(plan[['archive_loading_seconds','covariance_plan_seconds','covariance_contraction_seconds',
                    'mean_pass_seconds','ordinary_moment_seconds']],on=KEY,how='left',validate='many_to_one')
                total['given_posterior_seconds']=total.correction_seconds+total.covariance_contraction_seconds+total.ordinary_moment_seconds
                total['total_if_reconstructed_seconds']=total.given_posterior_seconds+total.covariance_plan_seconds+total.mean_pass_seconds
                atomic_csv(total,root/'accuracy_runtime_pareto.csv')
                conditional,summary,draw_frame=pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
                noise_status='DEFERRED_BY_REQUESTED_STAGE'
                if args.through_stage in ('conditional-noise','replication'):
                    stage='conditional-noise'
                    status('RUNNING')
                    selected=[(m,e) for m,e in cohort if (m['scenario'],m['window_end']) in (('N0',6000),('N2-08',11000))]
                    m,e=selected[0]
                    benchmark=unit(root,digest,'NOISE_BENCHMARK',lambda:noise(root,digest,config,m,e,1))
                    draws=32 if benchmark['elapsed']*128<=45*60 else 16
                    atomic_json(dict(benchmarked_single_draw_seconds=benchmark['elapsed'],draws_per_checkpoint=draws,
                                     checkpoints=len(selected),new_model_fits=0,workers=workers),root/'computational_resource_plan.json')
                    results=panel(root,digest,config,selected,'noise',workers,draws)
                    conditional,summary=bias_variance(root,results)
                    draw_frame=pd.read_csv(root/'conditional_noise_perturbation_results.csv')
                    atomic_csv([dict(m,stage='conditional-noise',total_seconds=item['elapsed'],**item['profile'])
                                for (m,_),item in zip(selected,results)],root/'conditional_runtime.csv')
                    noise_status=f'Completed {draws} independent noise draws on each of four archived targets.'
                else:
                    for name in ('conditional_noise_draw_manifest','conditional_noise_perturbation_results',
                                 'conditional_amplitude_bias_variance','conditional_score_bias_variance',
                                 'conditional_information_variability','conditional_noise_summary'):
                        atomic_csv([dict(status=noise_status)],root/f'{name}.csv')
                gates,paired=practical_gate(recovery,conditional)
                atomic_csv(paired,root/'practical_paired_effects.csv')
                atomic_json(gates,root/'practical_gate_decision.json')
                qualified=[name for name,value in gates.items() if value['passes']]
                atomic_json(dict(status='INDEPENDENT_CONFIRMATION_REQUIRED' if qualified else 'DEFERRED_BY_GATE',
                                 qualified=qualified),root/'replication_status.json')
                figures(root,tables,recovery,summary,draw_frame)
                report(root,tables,recovery,paired,summary,gates,noise_status)
                manifests=[pd.read_csv(p).assign(stage=p.parent.name) for p in root.glob('*/run_manifest.csv')]
                atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
            unchanged=all(r.s.g.A.file_hash(Path(path))==fingerprint for path,fingerprint in config['history_41u'].items())
            atomic_json(dict(unchanged=unchanged,files=len(config['history_41u'])),root/'historical_noninterference.json')
            if not unchanged:
                raise ValueError('Historical inputs changed during 41U')
            status('COMPLETED',requested_stage=args.through_stage)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


if __name__=='__main__':
    main()
