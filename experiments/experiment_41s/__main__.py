"""Nuisance-orthogonalized scalar amplitudes on the twelve archived targets."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy.linalg import cho_solve

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41o.__main__ import dispatch
from experiments.experiment_41o_reduced import historical
from experiments.experiment_41q import __main__ as qrun
from experiments.experiment_41r import __main__ as r
from src.stats import directional_amplitude41r as d, nuisance_amplitude41s as n
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41s_nuisance_orthogonal_amplitude')
KEY=r.KEY
MODES={'ORTH-B':('N0',False),'ORTH-B-SELF-AMP':('N1',False),'ORTH-B-SELF-JOINT':('N1',True),
       'ORTH-B-SELF-U-AMP':('N2',False),'ORTH-B-SELF-U-JOINT':('N2',True),
       'ORTH-B-ORACLE-BACKGROUND':('ORACLE',True)}
FIELDS=dict(information='information_retention',spectra='projected_information_spectra',
            basis='nuisance_basis_diagnostics',validation='schur_complement_validation',
            covariance='measurement_covariance_sensitivity',components='orthogonalized_score_decomposition',
            implied='implied_coefficient_error_components',alignment='score_alignment_and_cancellation',
            nuisance='nuisance_correction_estimates',edges='edgewise_amplitude_corrections',
            categories='support_conditioned_recovery',stability='stability_diagnostics',
            frequency='frequency_resolved_gc_errors',runtime='runtime_breakdown')
METRICS=(*r.METRICS,'inactive_A_RMSE','true_GC_RMSE')


def check(rows,name,a,b,atol=1e-9,rtol=1e-9):
    a,b=np.asarray(a),np.asarray(b)
    np.testing.assert_allclose(a,b,atol=atol,rtol=rtol,err_msg=name)
    rows.append(dict(check=name,residual=float(np.linalg.norm(a-b)),atol=atol,rtol=rtol,status='PASS'))


def validate():
    rng=np.random.default_rng(41054)
    rows=[]
    size=24
    U=rng.normal(size=(size,4))
    F,sv=n.exogenous_basis(U)
    M=np.eye(size)-F@F.T
    X=rng.normal(size=(size,3))
    check(rows,'implicit projection',n.residualize(F,X),M@X)
    check(rows,'annihilate U',n.residualize(F,U),np.zeros_like(U))
    Z=rng.normal(size=(size,6))
    for scale in (.1,1.,10.):
        perturb=U@rng.normal(size=(4,3))*scale
        check(rows,f'B-perturbation {scale:g}',Z.T@n.residualize(F,X+perturb),Z.T@n.residualize(F,X))
    c=n.lag_overlap(F,2)
    index=np.arange(size)
    dense=np.array([[np.sum(M*((index[:,None]-lag)==(index[None,:]-k)))
                     for k in range(3)] for lag in (1,2)])
    check(rows,'dense lag Gram noise correction',c[:,1:],dense[:,1:])
    check(rows,'dense lag-response noise correction',c[:,:1],dense[:,:1])
    check(rows,'41R white-noise limit Gram',n.lag_overlap(np.empty((size,0)),2)[:,1:],size*np.eye(2))
    check(rows,'41R white-noise limit lag response',n.lag_overlap(np.empty((size,0)),2)[:,0],np.zeros(2))
    # Correlated sources and time-white rows, using the same temporal mask.
    V=np.array([[1.,.4],[.4,.8]])
    error=rng.normal(size=(40000,size+2,2))@np.linalg.cholesky(V).T
    L=np.concatenate((error[:,1:-1],error[:,:-2]),axis=2)
    Y=error[:,2:]
    LG=L-np.einsum('ti,bik->btk',F,np.einsum('ti,btk->bik',F,L))
    h=np.einsum('bti,btj->ij',LG,Y)/len(error)
    G=np.einsum('bti,btj->ij',LG,L)/len(error)
    check(rows,'Monte Carlo lag Gram',G,np.kron(c[:,1:],V),.15,0.)
    check(rows,'Monte Carlo lag response',h,np.kron(c[:,:1],V),.15,0.)
    B=rng.normal(size=(36,7))
    G=B.T@B
    D=np.eye(7)[:,:2]
    N=np.eye(7)[:,2:5]
    score=rng.normal(size=7)
    out=n.orthogonal(G,score,D,N)
    x=np.linalg.solve(out['H'],out['score'])
    joined=np.column_stack((D,N))
    check(rows,'Schur versus joint',x,np.linalg.solve(joined.T@G@joined,joined.T@score)[:2])
    contam=n.orthogonal(G,G@N@rng.normal(size=3),D,N)
    check(rows,'nuisance score annihilation',contam['score'],np.zeros(2))
    check(rows,'true state Schur PSD ordering',min(0,np.linalg.eigvalsh(D.T@G@D-out['H'])[0]),0.)
    return rows


def prepare(root,digest,config,meta,entry,observed):
    began=perf_counter()
    data,fit,A,protected=r.load(root,digest,config,meta,entry)
    origin=qrun.token(meta)
    geo=r.s.j.i41.required(r.ROOT,config['ref_r'],origin+'_GEOMETRY')
    prior=r.s.j.i41.required(r.ROOT,config['ref_r'],origin+'_PILOT')
    arrays=geo['arrays']
    np.testing.assert_array_equal(A,arrays['A'])
    np.testing.assert_array_equal(protected,arrays['protected'])
    trial=data['trials'][0]
    obs=trial['observed']
    phi=trial['phi']
    np.testing.assert_allclose(phi,d.q.o.g.A.features(obs),rtol=0,atol=0)
    assert len(phi)==1000 and len(obs['input_prehistory'])==20
    flat=np.hstack(A)
    truth=np.hstack(data['truth']['A'])
    b=data['param']['Theta'].reshape(20,-1)
    btrue=data['truth']['Theta_true'].reshape(20,-1)
    x=trial['data']['x']
    G0,_,Z,Y=d.moments(x,phi,b)
    np.testing.assert_array_equal(Z[0],x[4::-1].ravel())
    np.testing.assert_allclose(G0,arrays['moments']['TRUE-MOMENTS'][0],rtol=1e-10)
    timings=dict(artifact_loading=perf_counter()-began)
    time=perf_counter()
    U=phi[5:]
    F,values=n.exogenous_basis(U)
    timings['exogenous_factorization']=perf_counter()-time
    checks=[]
    base=next(row for row in prior['rows']['practical'] if row['method']=='BASE')
    for field in ('GC_NRMSE','GC_AUPRC','RelErr_A'):
        check(checks,'archived baseline '+field,fit['recovery'][0][field],base[field])
    check(checks,'archived TRF annihilation',n.residualize(F,U),np.zeros_like(U))
    cut=n.residualize(F,Z)
    target=n.residualize(F,Y)
    gtrue=d.sym(cut.T@cut)
    htrue=cut.T@target
    check(checks,'archived B-perturbation invariance',cut.T@n.residualize(F,Y+U@(3*b-btrue).T),htrue)
    np.testing.assert_allclose(gtrue,gtrue.T,atol=1e-9)
    assert np.linalg.eigvalsh(G0-gtrue)[0]>=-1e-7
    moments={'TRUE':{1.:(gtrue,htrue)}}
    if observed:
        time=perf_counter()
        proxies={scale:d.gls_projection(obs['y'],obs['C'],scale*obs['R']) for scale in r.R_SCALE}
        timings['GLS_projection']=perf_counter()-time
        for scale,proxy in proxies.items():
            check(checks,f'WC identity R={scale:g}',proxy['W']@obs['C'],np.eye(20))
            check(checks,f'V reconstruction R={scale:g}',proxy['V'],proxy['W']@(scale*obs['R'])@proxy['W'].T)
            check(checks,f'W scalar-R invariance R={scale:g}',proxy['W'],proxies[1.]['W'])
        time=perf_counter()
        _,_,proxy_lag,proxy_y=d.moments(proxies[1.]['z'],phi,b)
        lag_res,resp_res=n.residualize(F,proxy_lag),n.residualize(F,proxy_y)
        gn,hn=d.sym(lag_res.T@lag_res),lag_res.T@resp_res
        timings['residualized_moments']=perf_counter()-time
        time=perf_counter()
        coeff=n.lag_overlap(F,5)
        # Reuse residual products and the temporal overlap table across all R multipliers.
        moments['NC']={scale:(d.sym(gn-np.kron(coeff[:,1:],pr['V'])),hn-np.kron(coeff[:,:1],pr['V']))
                       for scale,pr in proxies.items()}
        moments['NAIVE']={1.:(gn,hn)}
        timings['noise_correction']=perf_counter()-time
        original_g,original_h=arrays['moments']['GLS-NC']
        # Add B back to the archived cross moment for diagnostic unrestricted profiling.
        simple_g=d.sym(original_g-(proxy_lag.T@F)@(F.T@proxy_lag))
        simple_h=original_h+proxy_lag.T@(U@b.T)-(proxy_lag.T@F)@(F.T@proxy_y)
        moments['SIMPLE']={1.:(simple_g,simple_h)}
    timing=dict(timings,TRF_rank=F.shape[1],TRF_singular_values=values.tolist())
    return data,fit,A,protected,geo,prior,moments,checks,timing,(Z,Y,U,F,flat,truth,b,btrue)


def full_score_components(Z,Y,U,F,flat,truth,b,btrue,protected,target,D,sources):
    error=(truth[target]-flat[target]).reshape(5,20)
    active=np.linalg.norm(truth[target].reshape(5,20),axis=0)>0
    self_mask=np.arange(20)==target
    select=protected[target]
    entries={}
    entries['protected_active_amplitude']=D@(D.T@error.ravel()*active[sources])
    entries['protected_active_direction']=(error*(select&active)[None]).ravel()-entries['protected_active_amplitude']
    for name,mask in [('false_protected',select&~active),
                      ('missed_active',active&~select&~self_mask),
                      ('unprotected_inactive',~active&~select&~self_mask),('self',self_mask)]:
        entries[name]=(error*mask[None]).ravel()
    np.testing.assert_allclose(sum(entries.values()),error.ravel(),atol=1e-12)
    innovation=Y[:,target]-Z@truth[target]-U@btrue[target]
    series={name:Z@value for name,value in entries.items()}
    series['exogenous']=U@(btrue[target]-b[target])
    series['innovation']=innovation
    ordinary={name:Z.T@value for name,value in series.items()}
    orth={name:Z.T@n.residualize(F,value) for name,value in series.items()}
    np.testing.assert_allclose(sum(ordinary.values()),Z.T@(Y[:,target]-U@b[target]-Z@flat[target]),atol=1e-8)
    np.testing.assert_allclose(sum(orth.values()),Z.T@n.residualize(F,Y[:,target]-Z@flat[target]),atol=1e-8)
    return ordinary,orth


def method_estimate(meta,name,mode,joint,rep,moments,Gref,control_gram,data,A,protected,dirs,raw_data,rows,config):
    began=perf_counter()
    Z,Y,U,F,flat,truth,b,btrue=raw_data
    proposal=flat.copy()
    raw=flat.copy()
    covered=0
    costs=dict(nuisance_basis=0.,Schur_complement=0.,amplitude_solve=0.,joint_correction=0.)
    component_summaries={}
    for target,(sources,D,old) in dirs.items():
        started=perf_counter()
        N,labels=n.nuisance_basis(flat,protected,target,mode,truth if mode=='ORACLE' else None)
        np.testing.assert_allclose(D.T@N,np.zeros((len(old),N.shape[1])),atol=1e-12)
        if mode!='ORACLE':
            np.testing.assert_array_equal(N[np.tile(protected[target],5)],0.)
        costs['nuisance_basis']+=perf_counter()-started
        row=dict(meta,method=name,target=target,dimensions=len(old))
        rows['basis'].append(dict(row,nuisance_dimensions=N.shape[1],labels=';'.join(labels),
                                  aggregate_omitted=mode=='N2' and len(labels)==5))
        results={}
        failures=[]
        started=perf_counter()
        for scale,(G,h) in moments.items():
            system=n.orthogonal(G,h[:,target]-G@flat[target],D,N)
            info=d.geometry(system['H'])
            eigen=info.pop('eigenvalues')
            retained=n.retained(system['H'],D.T@Gref@D)
            relative=float(retained.min())
            issues=([system['reason']] if system['reason'] else [])+d.eligibility(info,relative)
            results[scale]=(system,issues)
            diag=dict(row,R_scale=scale,nuisance_condition=system['condition_n'],dropped=system['dropped'],
                      retained_min=relative,retained_median=np.median(retained),eligible=not issues,
                      rejection=';'.join(issues),original_minimum=np.linalg.eigvalsh(D.T@Gref@D)[0],
                      exogenous_only_minimum=np.linalg.eigvalsh(D.T@control_gram@D)[0],**info)
            rows['information'].append(diag)
            rows['spectra'].extend(dict(row,R_scale=scale,index=k,eigenvalue=v,relative_eigenvalue=retained[k])
                                   for k,v in enumerate(eigen))
            if rep=='NC':
                rows['covariance'].append(diag)
            if scale==1.:
                rows['validation'].append(dict(row,orthogonality_residual=system['orthogonality'],
                     status='UNASSESSED_NUISANCE' if system['reason'] else 'PASS'))
            failures.extend(issues)
        costs['Schur_complement']+=perf_counter()-started
        system,issues=results[1.]
        if rep in ('TRUE','DC') and not system['reason']:
            original,orth=full_score_components(Z,Y,U,F,flat,truth,b,btrue,protected,target,D,sources)
            active_components=original if rep=='DC' else orth
            basis=system['basis']
            comp={}
            for component,vector in active_components.items():
                score=D.T@vector
                if basis.shape[1]:
                    score-=system['K']@cho_solve(system['chol'],basis.T@vector)
                comp[component]=score
            np.testing.assert_allclose(sum(comp.values()),system['score'],rtol=1e-8,atol=1e-7)
            desired=comp['protected_active_amplitude']
            for component,score in comp.items():
                norm=np.linalg.norm(score)
                alignment=score@desired/max(norm*np.linalg.norm(desired),1e-30)
                if len(old) and not issues:
                    delta=np.linalg.solve(system['H'],score)
                    rows['implied'].extend(dict(row,source=source,component=component,delta=value)
                                           for source,value in zip(sources,delta))
                rows['components'].extend(dict(row,source=source,component=component,score=value,alignment=alignment)
                                          for source,value in zip(sources,score))
                component_summaries.setdefault(component,[]).append(score)
            if rep=='TRUE':
                difference=D.T@control_gram@D-system['H']
                assert np.linalg.eigvalsh(d.sym(difference))[0]>=-1e-7
        if not system['reason'] and not issues:
            raw_delta=np.linalg.solve(system['H'],system['score'])
            raw[target]+=D@raw_delta
            if joint and system['basis'].shape[1]:
                raw_eta=cho_solve(system['chol'],system['score_n']-system['K'].T@raw_delta)
                raw[target]+=system['basis']@raw_eta
        if failures:
            continue
        started=perf_counter()
        delta,solver=d.bounded(system['H'],system['score'],old)
        costs['amplitude_solve']+=perf_counter()-started
        candidate=D@delta
        if joint and system['basis'].shape[1]:
            started=perf_counter()
            eta=cho_solve(system['chol'],system['score_n']-system['K'].T@delta)
            original_eta=system['rotation']@eta
            norm=np.linalg.norm(original_eta[:5])
            self_bound=max(.1,.5*np.linalg.norm(flat[target,target::20]))
            cross_norm=np.linalg.norm(flat[target,np.tile(d.q.OFF[target]&~protected[target],5)])
            permitted=norm<=self_bound and (len(original_eta)==5 or abs(original_eta[-1])<=.75*cross_norm)
            rows['nuisance'].extend(dict(row,coordinate=labeln,delta=value,accepted=permitted,
                    self_bound=self_bound,aggregate_bound=.75*cross_norm) for labeln,value in zip(labels,original_eta))
            costs['joint_correction']+=perf_counter()-started
            if not permitted:
                rows['basis'][-1]['rejection']='conditional_joint_bound'
                continue
            candidate+=system['basis']@eta
        rows['basis'][-1].update(solver_KKT=solver['KKT'],solver_primal=solver['primal'])
        covered+=len(old)
        proposal[target]+=candidate
    if component_summaries:
        components={key:np.concatenate(values) for key,values in component_summaries.items()}
        desired=components['protected_active_amplitude']
        total=sum(components.values())
        for component,value in components.items():
            size=np.linalg.norm(value)
            rows['alignment'].append(dict(meta,method=name,component=component,
                         norm=size,alignment_to_desired=value@desired/max(size*np.linalg.norm(desired),1e-30),
                         signed_overlap_with_rest=value@(total-value)))
    started=perf_counter()
    change=r.s.vb.unpack(proposal,5)-A
    gamma=0.
    accepted=A
    for scale in (1.,.5,.25,.125):
        candidate=A+scale*change
        radius=d.q.var_companion_spectral_radius(candidate)
        rows['stability'].append(dict(meta,method=name,gamma=scale,radius=radius,accepted=radius<d.q.RADIUS))
        if radius<d.q.RADIUS:
            gamma,accepted=scale,candidate
            break
    correction_seconds=perf_counter()-began
    nuisance_seconds=perf_counter()-started
    if not joint:
        np.testing.assert_array_equal(accepted[:,~protected],A[:,~protected])
    active=data['truth']['mask']&d.q.OFF
    truth_A=data['truth']['A']
    a0=np.linalg.norm(A,axis=0)
    a1=np.linalg.norm(accepted,axis=0)
    prop=np.linalg.norm(r.s.vb.unpack(proposal,5),axis=0)
    atruth=np.linalg.norm(truth_A,axis=0)
    cos=d.q.polar(accepted,A)['cosine']
    np.testing.assert_allclose(cos[protected&(a0>d.q.ZERO)],1.,atol=1e-12)
    for group,mask in [('protected_active',active&protected),('false_protected',protected&~active),
                       ('missed_active',active&~protected),('unprotected_inactive',d.q.OFF&~active&~protected),
                       ('self',~d.q.OFF)]:
        before=np.abs(a0-atruth)[mask]
        after=np.abs(a1-atruth)[mask]
        if not len(before):
            continue
        rows['categories'].append(dict(meta,method=name,category=group,groups=len(before),
            magnitude_RMSE=np.sqrt(np.mean(after**2)),baseline_magnitude_RMSE=np.sqrt(np.mean(before**2)),
            lag_RMSE=np.sqrt(np.mean((accepted-truth_A)[:,mask]**2)),magnitude_bias=(a1-atruth)[mask].mean(),
            fraction_amplified=np.mean(a1[mask]>a0[mask]),fraction_error_increased=np.mean(after>before),
            fraction_error_decreased=np.mean(after<before),median_amplitude_ratio=np.median(a1[mask]/np.maximum(a0[mask],1e-30))))
        rows['edges'].extend(dict(meta,method=name,target=i,source=j,category=group,true=atruth[i,j],
                         baseline=a0[i,j],proposed=prop[i,j],accepted=a1[i,j]) for i,j in np.argwhere(mask))
    started=perf_counter()
    result,gc=r.evaluate(accepted,data,protected,config)
    rows['runtime'].append(dict(meta,method=name,
                **costs,stability_seconds=nuisance_seconds,correction_seconds=correction_seconds,
                GC_seconds=perf_counter()-started,peak_RSS=getattr(psutil.Process().memory_info(),'peak_wset',
                psutil.Process().memory_info().rss)))
    rows['frequency'].extend(r.spectra_rows(meta,name,gc,data['true_gc']))
    return dict(result,method=name,covered_dimensions=covered,gamma=gamma,
                correction_seconds=correction_seconds,raw_spectral_radius=d.q.var_companion_spectral_radius(r.s.vb.unpack(raw,5))),dict(
                proposed=r.s.vb.unpack(proposal,5),raw=r.s.vb.unpack(raw,5),accepted=accepted)


def calculate(root,digest,config,meta,entry,phase,eligible):
    data,fit,A,protected,geo,prior,moments,checks,timing,raw_data=prepare(
        root,digest,config,meta,entry,phase in ('OBSERVED','VALIDATION'))
    if phase=='VALIDATION':
        G,h=moments['NC'][1.]
        Gs,hs=moments['SIMPLE'][1.]
        return dict(checks=checks,timing=timing,finite_sample_gram_difference=np.linalg.norm(G-Gs),
                    finite_sample_cross_difference=np.linalg.norm(h-hs))
    rows={key:[] for key in FIELDS}
    rows['validation'].extend(dict(meta,**row) for row in checks)
    rows['runtime'].append(dict(meta,method='DATA-PREPARATION',**timing))
    raw_gram=geo['arrays']['moments']
    dirs=geo['arrays']['dirs']
    baseline=[dict(row) for row in prior['rows']['practical'] if row['method'] in ('BASE','DC-POST','DC-NAIVE','DC-NC-GUARDED')]
    # The archived controls retain the exact 41R outcomes, precision and nuisance values.
    recovery=baseline
    estimate_arrays={}
    if phase=='TRUE':
        methods=[('DC-TRUE','N0',False,'DC',{1.:raw_gram['TRUE-MOMENTS']},raw_gram['TRUE-MOMENTS'][0])]
        methods.extend((name+'-TRUE',mode,joint,'TRUE',moments['TRUE'],raw_gram['TRUE-MOMENTS'][0])
                       for name,(mode,joint) in MODES.items())
        for row in geo['rows']['background']:
            if row['representation']=='TRUE-MOMENTS' and row['method'] in ('TRUE-B','TRUE-BACKGROUND'):
                recovery.append(dict(row,method='41R-'+row['method']))
    else:
        methods=[('ORTH-B-NAIVE','N0',False,'NAIVE',moments['NAIVE'],raw_gram['GLS-NAIVE'][0])]
        methods.extend((name+'-NC',*MODES[name], 'NC',moments['NC'],raw_gram['GLS-NAIVE'][0]) for name in eligible)
        G,h=moments['NC'][1.]
        Gsimple,hsimple=moments['SIMPLE'][1.]
        rows['covariance'].append(dict(meta,method='SIMPLE_UNRESTRICTED_THEN_PROFILE',
             gram_difference=np.linalg.norm(G-Gsimple),cross_difference=np.linalg.norm(h-hsimple)))
        methods.append(('ORTH-B-SIMPLE-DIAGNOSTIC','N0',False,'SIMPLE',moments['SIMPLE'],raw_gram['GLS-NAIVE'][0]))
    phases=dict(pooled=phase)
    for name,mode,joint,rep,systems,reference in methods:
        def run():
            local={key:[] for key in FIELDS}
            values,arr=method_estimate(meta,name,mode,joint,rep,systems,reference,systems[1.][0],
                 data,A,protected,dirs,raw_data,local,config)
            return dict(rows=local,metrics=values,arrays=arr)
        # Each method is independently committed before the next method starts.
        result=unit(root,digest,f'{qrun.token(meta)}_{name}',run)
        for key in FIELDS:
            rows[key].extend(result['rows'][key])
        extra=sum(timing.get(key,0.) for key in ('exogenous_factorization','GLS_projection',
                                                'residualized_moments','noise_correction'))
        recovery.append(dict(meta,**result['metrics'],incremental_seconds=result['metrics']['correction_seconds']+extra))
        estimate_arrays[name]=dict(artifact=f'{qrun.token(meta)}_{name}',**phases)
    rows['frequency'].extend(r.spectra_rows(meta,'BASE',fit['arrays']['GC'],data['true_gc']))
    return dict(rows=rows,recovery=recovery,references=estimate_arrays)


def work(root,digest,config,meta,entry,phase,eligible):
    key=qrun.token(meta)+'_'+phase
    unit(root,digest,key,lambda:calculate(root,digest,config,meta,entry,phase,eligible))
    return key


def paired(frame,baseline='BASE'):
    reference=frame[frame.method==baseline].set_index(KEY)
    rows=[]
    for row in frame.to_dict('records'):
        coordinates=tuple(row[k] for k in KEY)
        if row['method']==baseline or row['status']!='VALID' or coordinates not in reference.index:
            continue
        old=reference.loc[coordinates]
        if old['status']!='VALID':
            continue
        out=dict({k:row[k] for k in KEY},method=row['method'],comparison=baseline)
        for field in METRICS:
            if field in row and field in old:
                out[field]=row[field]-old[field]
                out[field+'_relative']=out[field]/max(1e-30,abs(old[field]))
        rows.append(out)
    return pd.DataFrame(rows)


def feasibility(frame):
    base=paired(frame)
    dc=paired(frame,'DC-TRUE')
    rows=[]
    for method in MODES:
        label=method+'-TRUE'
        for rho in (0.,.95):
            estimates=frame.query("method==@label and rho==@rho and status=='VALID'")
            matched=dc.query('method==@label and rho==@rho')
            effects=base.query('method==@label and rho==@rho')
            dimensions=int(estimates.covered_dimensions.sum())
            n_valid=int(estimates.covered_dimensions.gt(0).sum())
            magnitude=matched.protected_amplitude_RMSE_relative.median() if len(matched) else np.nan
            gc=effects.GC_AUPRC.median() if len(effects) else np.nan
            inactive=effects.inactive_direct_GC_SSE_relative.median() if len(effects) else np.nan
            rows.append(dict(method=method,rho=rho,valid_checkpoints=n_valid,retained_dimensions=dimensions,
                        magnitude_change_vs_DC_TRUE=magnitude,GC_AUPRC_change=gc,inactive_GC_SSE_change=inactive,
                        passes=bool(len(matched)>=4 and n_valid>=4 and dimensions>=80 and magnitude<=-.10
                                    and inactive<=.05 and gc>=-.01)))
    qualified=[method for method in MODES if method!='ORTH-B-ORACLE-BACKGROUND'
               and all(x['passes'] for x in rows if x['method']==method)]
    return dict(qualified=qualified,details=rows,oracle_qualified=all(
                x['passes'] for x in rows if x['method']=='ORTH-B-ORACLE-BACKGROUND'))


def practical_gate(frame,eligible,reference_runtime):
    effects=paired(frame)
    gates={}
    for method in eligible:
        label=method+'-NC'
        data=effects.query('method==@label')
        original=frame.query('method==@label')
        checks=[]
        for rho in (0.,.95):
            subset=data[data.rho==rho]
            metrics=subset.median(numeric_only=True)
            ready=len(subset)==6
            checks.append(dict(rho=rho,coverage=ready,
                GC_NRMSE=bool(ready and metrics.GC_NRMSE_relative<=-.05),
                GC_AUPRC=bool(ready and metrics.GC_AUPRC>=0),
                protected_amplitude=bool(ready and metrics.protected_amplitude_RMSE_relative<=-.10),
                amplitude=bool(ready and metrics.amplitude_RMSE_relative<=-.05),
                relative_A=bool(ready and metrics.RelErr_A_relative<=0),
                active_A=bool(ready and metrics.active_A_RMSE_relative<=.02),
                inactive_GC=bool(ready and metrics.inactive_direct_GC_SSE_relative<=.05),
                bands=bool(ready and metrics[['GC_RMSE_mid_relative','GC_RMSE_high_relative']].le(.05).all()),
                consistency=bool(ready and subset.GC_NRMSE_relative.lt(0).mean()>=2/3),
                numerical=bool(ready and original.loc[original.rho==rho,'covered_dimensions'].sum()>=80)))
        dynamic=bool(len(data) and data.query("scenario!='N0'").GC_NRMSE_relative.median()<0)
        runtime=float(original.incremental_seconds.median()) if len(original) else np.nan
        gates[method]=dict(rows=checks,dynamic=dynamic,median_incremental_seconds=runtime,one_second_target=runtime<1.,
          passes=bool(dynamic and runtime<.10*reference_runtime and all(v for row in checks for key,v in row.items() if key!='rho')))
    return gates,effects


def setup(root):
    config,parent=historical(r.ROOT)
    state=json.loads((r.ROOT/'terminal_status.json').read_text())
    if state['digest']!=parent:
        raise ValueError('41R configuration checksum mismatch')
    if state['status']!='COMPLETED':
        # An interrupted reporting rerun can leave a stale status despite a full,
        # verified pilot. Require a free writer lock and independent evidence.
        with exclusive_run(r.ROOT/'_RUNNING.lock'):
            prior_run=pd.read_csv(r.ROOT/'geometry'/'run_manifest.csv')
            verified=json.loads((r.ROOT/'historical_noninterference.json').read_text())
            outputs=json.loads((r.ROOT/'practical_gate_decision.json').read_text())
            if (not verified['unchanged'] or 'passes' not in outputs or len(prior_run)!=12
                    or not prior_run.status.eq('COMPLETED').all()
                    or len(list((r.ROOT/'artifacts').glob('*_PILOT.pkl')))!=12):
                raise ValueError('Complete 41R primary diagnostics and pilot are required')
    if config['budget']!=1500 or config['n_frequencies']!=128:
        raise ValueError('Unexpected archived model settings')
    for path in (r.ROOT,qrun.ROOT,qrun.SOURCE_P,qrun.SOURCE_O,Path(config['source_n']),Path(config['source_m'])):
        if root.resolve()==path.resolve() or path.resolve() in root.resolve().parents:
            raise ValueError('Use a dedicated 41S directory')
    cohort=pd.read_csv(qrun.SOURCE_P/'cache_reuse_manifest.csv').query("method=='RANK-EWMA-080' and status=='COMPLETE'")
    if (len(cohort)!=12 or cohort.duplicated(KEY).any() or set(cohort.seed)!={370121}
            or set(cohort.rho)!={0.,.95} or set(cohort.window_end)!={6000,11000}
            or set(cohort.scenario)!=set(qrun.SCENARIOS)):
        raise ValueError('41R cohort identifiers differ from the registered 41S scope')
    paths=[r.ROOT/'experiment_config.json',r.ROOT/'terminal_status.json',r.ROOT/'artifact_reuse_manifest.csv',
           *sorted((r.ROOT/'artifacts').glob('*.sha256.json'))]
    hashes={**config['hash_source_41r'],**{str(p):r.s.g.A.file_hash(p) for p in paths}}
    files=[*Path('experiments/experiment_41s').glob('*.py'),Path('src/stats/nuisance_amplitude41s.py')]
    return (dict(config,ref_r=parent,hash_source_41s=hashes,transitions=995,primary='ORTH-B-SELF-U-AMP',
                 max_self_correction='max(.1,.5*||self||)',aggregate_change_bound=.75,
                 ranks='SVD eps-relative for U; 1e-10 relative nuisance eigenspace',
                 implementation_41s={str(p):r.s.g.A.file_hash(p) for p in files}),
            [(dict(zip(KEY,(int(row['seed']),float(row['rho']),row['scenario'],int(row['window_end'])))),row)
             for row in cohort.to_dict('records')])


def panel(root,digest,config,cohort,phase,eligible,workers):
    from experiments.experiment_41s.__main__ import work as worker

    tasks={qrun.token(m):(root,digest,config,m,e,phase,eligible) for m,e in cohort}
    outputs=dispatch(root,phase.lower(),worker,tasks,workers)
    return [r.s.j.i41.required(root,digest,outputs[key]) for key in tasks]


def save_diagnostics(root,records):
    tables={}
    for key,name in FIELDS.items():
        frame=pd.DataFrame([row for record in records for row in record['rows'][key]])
        tables[key]=frame
        atomic_csv(frame if len(frame) else [dict(status='UNASSESSED_GATED_OR_NO_VALID_ROWS')],root/f'{name}.csv')
    edges=tables['edges']
    atomic_csv(edges.query("category=='false_protected'").assign(amplified=lambda x:x.accepted>x.baseline),
               root/'false_protected_amplification.csv')
    source=pd.read_csv(r.ROOT/'projected_score_decomposition.csv')
    atomic_csv(source,root/'projected_score_decomposition.csv')
    return tables


def figures(root,tables,true,practical):
    use=tables['information']
    for rho,block in use.groupby('rho'):
        plot(root,f'information_retention_{rho}',block,'method',['retained_min','minimum','condition'])
    plot(root,'contamination_norms',tables['alignment'],'component',['norm','signed_overlap_with_rest'])
    implied=tables['implied'].assign(magnitude=lambda f:f.delta.abs())
    plot(root,'induced_component_correction',implied,'component',['magnitude'])
    plot(root,'true_state_recovery',true,'method',['protected_amplitude_RMSE','GC_NRMSE','GC_AUPRC'])
    plot(root,'joint_and_amplitude_controls',true,'method',['inactive_A_RMSE','inactive_direct_GC_SSE','GC_NRMSE'])
    for rho,rows in tables['frequency'].groupby('rho'):
        plot(root,f'frequency_recovery_{rho}',rows,'method',['GC_RMSE'],'index')
    import matplotlib.pyplot as plt
    edges=tables['edges'].query("category in ['protected_active','false_protected']")
    select='ORTH-B-SELF-U-AMP-NC' if (edges.method=='ORTH-B-SELF-U-AMP-NC').any() else 'ORTH-B-SELF-U-AMP-TRUE'
    edges=edges[edges.method==select]
    fig,axes=plt.subplots(1,2,figsize=(8,4),layout='constrained')
    for ax,(category,group) in zip(axes,edges.groupby('category')):
        ax.scatter(group.true,group.baseline,label='Baseline',s=12,alpha=.55)
        ax.scatter(group.true,group.accepted,label='Corrected',s=12,alpha=.55)
        high=max(group.true.max(),group.accepted.max(),group.baseline.max())
        ax.plot([0,high],[0,high],color='gray',linewidth=1)
        ax.set(xlabel='True amplitude',ylabel='Estimated amplitude',title=category.replace('_',' '))
        ax.legend()
    fig.savefig(root/'figures'/'amplitude_recovery.png',dpi=220,facecolor='white')
    plt.close(fig)
    if len(practical):
        plot(root,'accuracy_runtime',practical.dropna(subset=['incremental_seconds']),'method',
             ['GC_NRMSE','GC_AUPRC'],'incremental_seconds')
    else:
        plot(root,'true_state_runtime',true.dropna(subset=['incremental_seconds']),'method',
             ['GC_NRMSE','GC_AUPRC'],'incremental_seconds')


def report(root,gate,decisions,true,practical,tables,classification):
    frame=pd.DataFrame(gate['details'])
    controls=true.groupby(['rho','method'])[['protected_amplitude_RMSE','GC_NRMSE','GC_AUPRC',
                                             'inactive_direct_GC_SSE']].median()
    info=tables['information'].query("R_scale==1").groupby(['rho','method'])[['minimum','retained_min','retained_median']].median()
    comp=tables['alignment'].groupby(['method','component']).norm.median().unstack()
    cats=tables['categories'].groupby(['method','category'])[
        ['magnitude_RMSE','lag_RMSE','fraction_amplified','fraction_error_increased']].median()
    lines=['# Experiment 41S',f'**{classification}**',
           '## True-state feasibility and practical screening',frame.to_string(index=False),controls.to_string(),
           'The feasibility test compares the same protected rays and bounded estimator with and without orthogonalization. '
           'Oracle nuisance directions are diagnostic. An open observation stage is contingent on practical true-state feasibility.',
           '## Information and contamination',info.to_string(),comp.to_string(),
           'Exogenous annihilation and Schur-complement checks verify algebraic invariance at the constructed design. '
           'The signed score audit separates true amplitude, direction, leakage, missed edges, self-dynamics, B and innovation terms. '
           'Their norms are descriptive, with cancellation captured separately.',
           '## AMP, JOINT and support-conditioned recovery',cats.to_string(),
           'AMP leaves missed coefficients fixed. JOINT can change only self-dynamics and a bounded scaling of existing unprotected dynamics.',
           '## Practical decision and cost',json.dumps(decisions,indent=2,default=str)]
    if len(practical):
        table=practical.groupby(['rho','method'])[['GC_AUPRC','GC_NRMSE','protected_amplitude_RMSE',
                        'inactive_direct_GC_SSE','incremental_seconds']].median()
        lines.append(table.to_string())
    else:
        lines.append('Observation-based practical accuracy, noise sensitivity and deployment runtime are unassessed because the true-state gate stayed closed.')
    lines.append('The twelve targets share one network realization. Retain Rank-EWMA-080 unless a practical method clears the full gate. '
                 'Compare the lowest-dimensional valid nuisance directions with the oracle space to locate the remaining limitation before another estimator is added.')
    qrun.save_text(root/'scientific_report.md','\n\n'.join(lines)+'\n')


def documentation(root):
    qrun.save_text(root/'README.md','From the project root run python -u -m experiments.experiment_41s --workers 3 --resume. '
                   'Stages are validation, feasibility, pilot and replication. The default respects both gates.\n')
    qrun.save_text(root/'historical_method_audit.md',"""# Historical method audit

38I–38J implemented GLS, covariance subtraction, FWL profiling and PSD repair. The simpler Schur profile here is algebraically the same unrestricted correction followed by exogenous profiling. The primary correction instead computes the finite-sample noise contribution after projection, including the lag-response term.

38K–38P studied frozen sparse M-steps and nuisance likelihood geometry. 40F–40H evaluated nuisance-refitted recurrent anchors. 41A–41C addressed sparse geometry, greedy proposals and anchored full-vector refits. 41D–41F explored nuisance-informed posteriors. 41J–41M evaluated selective regularization and information reuse. None of these stages supplies a matched test of the exact temporal noise correction on frozen protected rays with restricted self and aggregate background directions.

41P–41Q preserve Rank-EWMA-080 and local Full VB; 41R evaluated direction-constrained corrected moments, found positive projected information, and failed the practical recovery gate. 41S reuses the exact 41R arrays and controls. FWL and Schur elimination themselves are established operations. The new comparison is their application to the compatible restricted amplitude objective with exact finite-sample temporal correction, separate AMP/JOINT policies and information-retention accounting.
""")
    qrun.save_text(root/'methodology.md',"""# 41S methodology

Use the exact 995 target transitions and archived TRF prehistory. Factor the exogenous design once by SVD. The low-rank projection supplies each shifted overlap sum; subtract its Kronecker product with V from the corresponding Gram or lag-response block. A diagnostic simpler profile skips the finite-sample correction after projection. No dense projector is constructed in scientific runs.

Rows use the inherited 41R amplitude box, trace-normalized anchor, 0.05 retained-curvature floor, 1e4 conditioning ceiling and amplitude-only stability interpolation at radius 0.995. The nuisance basis contains five self lag coordinates and optionally one unprotected aggregate direction. JOINT rejects the row if the conditional nuisance correction exceeds max(0.1, half the baseline self norm) or 75% of the baseline unprotected norm. These bounds preserve unprotected directions and support. Conditional nuisances are recomputed after bounding the amplitude. Q weighting cancels in an unpenalized row equation; the per-row trace anchor is defined in each row's moment units. There is no global penalized Q-weighted refit.

Feasibility uses a matched bounded DC-TRUE comparator alongside archived 41R raw and deployable controls. All screened methods use stable coefficient arrays. The two-rho gates are applied to within-checkpoint effects. The primary practical candidate remains SELF-U-AMP; other qualifying families are comparators. No new fits, repooled structure or posterior reconstruction are performed.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    stages=('validation','feasibility','pilot','replication')
    parser.add_argument('--through-stage',choices=stages,default='replication')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use at least one worker')
    root=r.s.g.A.native(args.results_dir)
    config,cohort=setup(root)
    digest=r.s.g.A.configuration_digest(config)
    workers=min(args.workers,3,psutil.cpu_count(logical=False) or 1,
                max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.5)))
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())!=config):
            parser.error('Use --resume with the frozen 41S configuration')
        atomic_json(config,manifest)
        atomic_json(config['implementation_41s'],root/'implementation_manifest.json')
        (root/'_PAUSE_REQUESTED').unlink(missing_ok=True)
        documentation(root)
        stage='validation'
        try:
            def status(state,**extras):
                atomic_json(dict(status=state,stage=stage,digest=digest,**extras),root/'terminal_status.json')
            status('RUNNING')
            synthetic=validate()
            meta,entry=cohort[0]
            started=perf_counter()
            bench=unit(root,digest,'VALIDATION',lambda:calculate(root,digest,config,meta,entry,'VALIDATION',[]))
            checks=synthetic+[dict(meta,**row) for row in bench['checks']]
            atomic_csv(checks,root/'numerical_validation.csv')
            atomic_csv([row for row in checks if any(x in row['check'] for x in ('projection','TRF','B-perturbation','annihilat'))],
                       root/'exogenous_orthogonalization_validation.csv')
            atomic_csv([row for row in checks if any(x in row['check'] for x in ('lag','noise','Monte Carlo'))],
                       root/'residualized_noise_correction_validation.csv')
            atomic_csv([dict(meta,baseline=entry['artifact'],moments=qrun.token(meta)+'_GEOMETRY',
                             controls=qrun.token(meta)+'_PILOT',precision_sha256=entry['precision_sha256'])
                        for meta,entry in cohort],root/'artifact_reuse_manifest.csv')
            atomic_json(dict(workers=workers,primary_targets=12,new_fits=0,benchmark_seconds=perf_counter()-started,
                             finite_sample_vs_simple_gram=bench['finite_sample_gram_difference'],
                             finite_sample_vs_simple_cross=bench['finite_sample_cross_difference']),
                        root/'computational_resource_plan.json')
            if args.through_stage!='validation':
                stage='feasibility'
                status('RUNNING')
                records=panel(root,digest,config,cohort,'TRUE',[],workers)
                truth=pd.DataFrame([row for result in records for row in result['recovery']])
                atomic_csv(truth,root/'true_state_feasibility_results.csv')
                atomic_csv(truth.query("method=='ORTH-B-ORACLE-BACKGROUND-TRUE'"),root/'oracle_nuisance_space_results.csv')
                atomic_csv(pd.concat([paired(truth),paired(truth,'DC-TRUE')],ignore_index=True),
                           root/'true_state_paired_effects.csv')
                gate=feasibility(truth)
                atomic_json(gate,root/'feasibility_gate_decision.json')
                practical=pd.DataFrame()
                decisions=dict(status='DEFERRED_BY_TRUE_STATE_GATE')
                replication=dict(status='DEFERRED_BY_GATE')
                label=('PRACTICAL-NUISANCE-SPACE-INSUFFICIENT' if gate['oracle_qualified']
                       else 'NO-PRACTICAL-IMPROVEMENT')
                if gate['qualified'] and args.through_stage in ('pilot','replication'):
                    stage='pilot'
                    status('RUNNING')
                    observed=panel(root,digest,config,cohort,'OBSERVED',gate['qualified'],workers)
                    records.extend(observed)
                    practical=pd.DataFrame([row for result in observed for row in result['recovery']])
                    reference=pd.read_csv(qrun.SOURCE_P/'downstream_runtime.csv').seconds.median()
                    gates,pairs=practical_gate(practical,gate['qualified'],reference)
                    decisions=dict(status='COMPLETE',methods=gates)
                    atomic_csv(practical,root/'practical_recovery_results.csv')
                    atomic_csv(practical.dropna(subset=['incremental_seconds']),root/'accuracy_runtime_pareto.csv')
                    atomic_csv(pairs,root/'practical_paired_effects.csv')
                    effects=[row for group in (['method','rho'],['method','scenario'],['method','window_end'])
                             for row in qrun.summarize(pairs,group,[*METRICS,*[m+'_relative' for m in METRICS]])]
                    atomic_csv(effects,root/'practical_summary.csv')
                    if any(info['passes'] for info in gates.values()):
                        label='PILOT-PROMISING-INDEPENDENT-CONFIRMATION-REQUIRED'
                        stage='replication'
                        replication=dict(status='UNASSESSED_NO_COMPATIBLE_INDEPENDENT_ARCHIVE',
                                         reason='Completed 41R and 41Q matched artifacts contain only seed 370121.')
                elif gate['qualified']:
                    decisions=dict(status='NOT_REQUESTED')
                    replication=dict(status='NOT_REQUESTED')
                atomic_json(decisions,root/'practical_gate_decision.json')
                atomic_json(replication,root/'replication_status.json')
                for name in ('practical_recovery_results','practical_paired_effects','accuracy_runtime_pareto'):
                    if practical.empty:
                        atomic_csv([dict(status=decisions['status'])],root/f'{name}.csv')
                tables=save_diagnostics(root,records)
                figures(root,tables,truth,practical)
                report(root,gate,decisions,truth,practical,tables,label)
                atomic_json(dict(classification=label,feasibility=gate['qualified'],practical=decisions,
                                 replication=replication),root/'decision_details.json')
                manifests=[pd.read_csv(p).assign(stage=p.parent.name) for p in root.glob('*/run_manifest.csv')]
                atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
            unchanged=all(r.s.g.A.file_hash(Path(path))==value for path,value in config['hash_source_41s'].items())
            atomic_json(dict(unchanged=unchanged,files=len(config['hash_source_41s'])),root/'historical_noninterference.json')
            if not unchanged:
                raise ValueError('Historical inputs changed during 41S')
            status('COMPLETED',requested_stage=args.through_stage)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


if __name__=='__main__':
    main()
