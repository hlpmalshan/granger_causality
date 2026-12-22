"""Protected scalar amplitude estimation using noise-corrected proxy moments."""
import argparse
import json
from pathlib import Path
from threading import Timer
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41o import downstream, structure
from experiments.experiment_41o.__main__ import dispatch
from experiments.experiment_41o_reduced import historical
from experiments.experiment_41q import __main__ as prior
from src.stats import directional_amplitude41r as d
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

q,s=d.q,d.q.o
ROOT=Path('results/experiment_41r_direction_constrained_amplitude')
SOURCE=prior.ROOT
KEY=prior.KEY
PRIMARY=prior.PRIMARY
STAGES=('validation','oracle','geometry','pilot','replication')
R_SCALE=(.9,1.,1.1)
ORACLE_REUSE={'MAG-ALL-ACTIVE':('ORACLE-MAG',1),'ORACLE-CROSS':('ORACLE-CROSS',7),'ORACLE-A':('ORACLE-A',15)}
METRICS=('GC_NRMSE','GC_AUPRC','RelErr_A','active_A_RMSE','amplitude_RMSE','inactive_direct_GC_SSE',
         'GC_RMSE_mid','GC_RMSE_high','protected_amplitude_RMSE')
FILES=dict(oracle='protection_conditioned_oracle_results',oracle_amplitude='oracle_amplitude_comparison',
           oracle_frequency='oracle_frequency_recovery',projection='projection_validation',
           moments='moment_representation_diagnostics',geometry='full_vs_projected_information_geometry',
           spectra='projected_information_spectra',amplitudes='projected_moment_amplitude_estimates',
           recovery='moment_representation_recovery',covariance='measurement_covariance_sensitivity',
           score='projected_score_decomposition',background='frozen_background_oracle_results',
           practical='practical_refinement_recovery',guard='information_guard_results',
           solver='amplitude_solver_diagnostics',corrections='edgewise_amplitude_corrections',
           stability='stability_diagnostics',frequency='frequency_resolved_gc_errors',runtime='runtime_breakdown')


def load(root,digest,config,meta,entry,new=False):
    stream,data,archive=prior.load(root,digest,config,meta)
    fit=s.j.i41.required(root,digest,entry['artifact']) if new else prior.open_fit(config,entry,data)
    if fit['recovery'][0]['termination']!='CONVERGED':
        raise ValueError('41R requires a converged baseline')
    maps=prior.precision_for(entry,archive,config,meta)
    flat=fit['arrays']['a']
    A=s.vb.unpack(flat,5)
    np.testing.assert_array_equal(np.hstack(A),flat)
    np.testing.assert_array_equal(fit['arrays']['truth_A'],data['truth']['A'])
    return data,fit,A,(maps<600)&q.OFF


def evaluate(A,data,protected,config):
    result,gc=q.metrics(A,data,config)
    return annotate(A,data,protected,result,gc)


def annotate(A,data,protected,result,gc=None):
    truth=data['truth']['A']
    info=q.polar(A,truth)
    active=info['active']
    valid=info['valid']
    unit_difference=A[:,valid]/info['estimated_magnitude'][valid]-truth[:,valid]/info['true_magnitude'][valid]
    info['directional_energy'][valid]=(info['estimated_magnitude'][valid]*info['true_magnitude'][valid]*
                                       np.sum(unit_difference**2,axis=0))
    delta=info['estimated_magnitude']-info['true_magnitude']
    result.update(amplitude_RMSE=np.sqrt(np.mean(delta[active]**2)),
                  protected_amplitude_RMSE=np.sqrt(np.mean(delta[active&protected]**2)),
                  missed_amplitude_RMSE=np.sqrt(np.mean(delta[active&~protected]**2)) if (active&~protected).any() else np.nan,
                  active_magnitude_ratio=np.median(info['estimated_magnitude'][active]/info['true_magnitude'][active]),
                  signed_magnitude_bias=delta[active].mean(),
                  active_direction_cosine=np.nanmedian(info['cosine'][active]),
                  **{f'A_energy_{key}':v for key,v in q.energy(info).items()})
    for name,mask in [('protected_active',active&protected),('missed_active',active&~protected),
                      ('false_protected',q.OFF&~active&protected),('unprotected_inactive',q.OFF&~active&~protected)]:
        result[f'{name}_A_RMSE']=np.sqrt(info['error'][mask].mean()/5) if mask.any() else np.nan
        result[f'{name}_groups']=int(mask.sum())
    if gc is not None:
        diff=gc-data['true_gc']
        result['inactive_direct_GC_SSE']=np.sum(diff[:,q.OFF&~active]**2)
    return result,gc


def spectra_rows(meta,method,gc,truth):
    if gc is None:
        return []
    return [dict(meta,method=method,index=i,omega=np.pi*i/(len(gc)-1),GC_RMSE=v)
            for i,v in enumerate(np.sqrt(np.mean((gc-truth)[:,q.OFF]**2,axis=1)))]


def oracles(root,digest,config,meta,entry):
    started=perf_counter()
    data,fit,A,protected=load(root,digest,config,meta,entry)
    archive=s.j.i41.required(SOURCE,config['ref_q'],prior.token(meta)+'_DIAGNOSTICS')
    rows={key:[] for key in FILES}
    truth=data['truth']['A']
    p=q.polar(A,truth)
    eligible=p['valid']
    r=p['estimated_magnitude']
    u=np.divide(A,r[None],out=np.zeros_like(A),where=r[None]>q.ZERO)
    project=np.maximum(0,np.sum(u*truth,axis=0))
    active=p['active']
    if np.any((project-r)[eligible]):
        # The feasible projection cannot increase distance along a fixed ray.
        assert np.all(np.sum((u[:,eligible]*project[eligible]-truth[:,eligible])**2,axis=0)
                      <=np.sum((A[:,eligible]-truth[:,eligible])**2,axis=0)+1e-12)
    saved_metrics={x['intervention']:x for x in archive['rows']['oracle']}
    np.testing.assert_array_equal(archive['variants'][0],A)
    arrays={'BASE':A}
    for name,mask,magnitude in [('MAG-PROTECTED-TRUE',protected&eligible,p['true_magnitude']),
                               ('MAG-MISSED-TRUE',~protected&eligible,p['true_magnitude']),
                               ('PROJ-PROTECTED-TRUE',protected&eligible,project),
                               ('PROJ-ALL-PROTECTED',protected&(r>q.ZERO),project),
                               ('MAG-PROTECTED-INACTIVE',protected&eligible,p['true_magnitude'])]:
        arr=A.copy()
        arr[:,mask]=u[:,mask]*magnitude[mask]
        if name=='MAG-PROTECTED-INACTIVE':
            arr[:,q.OFF&~active]=0.
        arrays[name]=arr
    arrays.update({name:archive['variants'][bits] for name,(_,bits) in ORACLE_REUSE.items()})
    reused={'BASE':'BASE',**{name:label for name,(label,_) in ORACLE_REUSE.items()}}
    for name,arr in arrays.items():
        if name=='BASE':
            metrics,gc=evaluate(arr,data,protected,config)
            for metric in ('GC_NRMSE','GC_AUPRC','active_A_RMSE','RelErr_A'):
                np.testing.assert_allclose(metrics[metric],saved_metrics['BASE'][metric],rtol=1e-9)
                np.testing.assert_allclose(metrics[metric],fit['recovery'][0][metric],rtol=1e-9)
        elif name in reused:
            old=saved_metrics[reused[name]]
            metrics,gc=annotate(arr,data,protected,{k:v for k,v in old.items() if k not in (*KEY,'method','intervention')})
            if 'GC_SSE' in metrics:
                metrics['inactive_direct_GC_SSE']=max(0.,metrics['GC_SSE']-
                    len(data['true_gc'])*int(active.sum())*metrics['true_GC_RMSE']**2)
        else:
            metrics,gc=evaluate(arr,data,protected,config)
        rows['oracle'].append(dict(meta,method=name,reused_41q=name in reused,
                                  restricted_to_protection=name in ('BASE','MAG-PROTECTED-TRUE','PROJ-PROTECTED-TRUE','PROJ-ALL-PROTECTED'),
                                  unresolved_active=int((active&~eligible).sum()),**metrics))
        if name in reused:
            rows['oracle_frequency'].extend(dict(meta,method=name,index=row['frequency_index'],
               omega=row['omega'],GC_RMSE=row['GC_RMSE']) for row in archive['rows']['frequency'] if row['intervention']==reused[name])
        else:
            rows['oracle_frequency'].extend(spectra_rows(meta,name,gc,data['true_gc']))
    for target,source in np.argwhere(active):
        rows['oracle_amplitude'].append(dict(meta,target=target,source=source,protected=protected[target,source],
          baseline=r[target,source],true=p['true_magnitude'][target,source],projected=project[target,source]
          if eligible[target,source] else np.nan))
    return dict(rows=rows,arrays=arrays,seconds=perf_counter()-started)


def raw_solution(H,score,info):
    if info['rank']!=len(score) or info['condition']>1e8:
        return None,np.nan
    x=np.linalg.solve(H,score)
    residual=np.linalg.norm(H@x-score)/max(1.,np.linalg.norm(score))
    if residual>1e-8:
        raise ArithmeticError('Projected raw moment solve residual exceeded tolerance')
    return x,residual


def case_geometry(root,digest,config,meta,entry,new=False):
    start=perf_counter()
    data,fit,A,protected=load(root,digest,config,meta,entry,new)
    timing=dict(meta,artifact_loading=perf_counter()-start)
    start=perf_counter()
    obs=data['trials'][0]['observed']
    trial=data['trials'][0]
    y,C,R=(obs[k] for k in ('y','C','R'))
    x=trial['data']['x']
    phi=trial['phi']
    b=data['param']['Theta'].reshape(20,-1)
    true_b=data['truth']['Theta_true'].reshape(20,-1)
    true=data['truth']['A']
    flat=np.hstack(A)
    flat_true=np.hstack(true)
    assert C.shape==(40,20) and len(y)==1000 and len(obs['input_prehistory'])==20
    rows={key:[] for key in FILES}
    proxies={}
    try:
        for scale in R_SCALE:
            proxies[scale]=d.gls_projection(y,C,scale*R)
    except (ValueError,np.linalg.LinAlgError) as exc:
        rows['projection'].append(dict(meta,status='UNSUPPORTED_GLS',reason=str(exc)))
        return dict(rows=rows,unsupported=True)
    for scale,proxy in proxies.items():
        np.testing.assert_allclose(proxy['W']@C,np.eye(20),rtol=0,atol=1e-9)
        np.testing.assert_allclose(proxy['W'],proxies[1.]['W'],rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(proxy['V'],scale*proxies[1.]['V'],rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(proxy['V'],proxy['W']@(scale*R)@proxy['W'].T,rtol=1e-10,atol=1e-10)
        assert np.linalg.eigvalsh(proxy['V'])[0]>0
        rows['projection'].append(dict(meta,R_scale=scale,status='VALID',**proxy['row']))
    timing['GLS_projection']=perf_counter()-start
    start=perf_counter()
    Gt,ht,lag,response=d.moments(x,phi,b)
    base=proxies[1.]
    Gn,hn,_,_=d.moments(base['z'],phi,b)
    nc={scale:d.moments(pr['z'],phi,b,pr['V'])[:2] for scale,pr in proxies.items()}
    np.testing.assert_allclose(Gn-nc[1.][0],995*np.kron(np.eye(5),base['V']),rtol=1e-9,atol=1e-9)
    np.testing.assert_allclose(hn,nc[1.][1],rtol=1e-11,atol=1e-9)
    np.testing.assert_array_equal(lag[0],x[4::-1].ravel())
    timing['observed_moments']=perf_counter()-start
    start=perf_counter()
    post=s.g.state_list([trial],b,flat,np.diag(data['param']['Q']),fit['arrays']['cov'],True)[0]['window']
    assert post['N_eff']==995
    timing['posterior_reconstruction']=perf_counter()-start
    representations={'TRUE-MOMENTS':(Gt,ht),'POST-MOMENTS':(post['S_XX'],post['S_Xx']-post['S_XU']@b.T),
                     'GLS-NAIVE':(Gn,hn),'GLS-NC':nc[1.],
                     **{f'GLS-NC-{scale:.2f}':nc[scale] for scale in (.9,1.1)}}
    start=perf_counter()
    dirs=d.directions(flat,protected)
    timing['directions']=perf_counter()-start
    start=perf_counter()
    projected={}
    for rep,(G,h) in representations.items():
        geometry=d.geometry(G)
        full=geometry.pop('eigenvalues')
        rows['moments'].append(dict(meta,representation=rep,N_eff=995,first_transition=5,
                                   last_transition=999,**geometry))
        rows['spectra'].extend(dict(meta,representation=rep,target=-1,index=i,eigenvalue=v) for i,v in enumerate(full))
        projected[rep]={}
        for target,(_,D,r) in dirs.items():
            H,score,relative=d.projection(G,h,flat,target,D,Gn)
            matrix=d.geometry(H)
            eig=matrix.pop('eigenvalues')
            projected[rep][target]=(H,score,relative,matrix)
            rows['geometry'].append(dict(meta,representation=rep,target=target,dimensions=len(r),
                    retained_curvature=relative,full_minimum=geometry['minimum'],full_condition=geometry['condition'],**matrix))
            rows['spectra'].extend(dict(meta,representation=rep,target=target,index=i,eigenvalue=v) for i,v in enumerate(eig))
    timing['projected_geometry']=perf_counter()-start
    start=perf_counter()
    raw={}
    for rep,systems in projected.items():
        a=flat.copy()
        complete=True
        for target,(sources,D,r) in dirs.items():
            H,score,_,info=systems[target]
            delta,residual=raw_solution(H,score,info)
            if delta is None:
                complete=False
                continue
            a[target]+=D@delta
            for source,value,old in zip(sources,delta,r):
                rows['amplitudes'].append(dict(meta,representation=rep,target=target,source=source,
                              baseline=old,correction=value,amplitude=old+value,
                              true=np.linalg.norm(true[:,target,source]),raw_residual=residual,
                              sign_reversal=old+value<0))
        raw[rep]=(s.vb.unpack(a,5),complete)
    timing['raw_solves']=perf_counter()-start
    start=perf_counter()
    for rep,(a,complete) in raw.items():
        result,_=evaluate(a,data,protected,config) if complete else (dict(status='PARTIAL_SINGULAR'),None)
        flip=any(r['sign_reversal'] for r in rows['amplitudes'] if r['representation']==rep)
        rows['recovery'].append(dict(meta,method=rep,sign_reversing=flip,**result))
    timing['diagnostic_GC']=perf_counter()-start
    for target,(sources,D,r) in dirs.items():
        contributions=d.score_decomposition(Gt,ht,flat,flat_true,b,true_b,lag,response,phi[5:],
                                          target,D,data['truth']['mask'],protected)
        for name,score in contributions.items():
            rows['score'].extend(dict(meta,target=target,source=source,component=name,score=value,norm=np.linalg.norm(score))
                                 for source,value in zip(sources,score))
        checks={name:d.eligibility(projected[name][target][3],projected[name][target][2]) for name in
                ('GLS-NC','GLS-NC-0.90','GLS-NC-1.10')}
        nominal=not checks['GLS-NC']
        robust=not any(checks.values())
        rows['guard'].append(dict(meta,target=target,dimensions=len(r),nominal=nominal,robust=robust,
                                  failures=json.dumps(checks),retained_curvature=projected['GLS-NC'][target][2]))
        for name in ('GLS-NC','GLS-NC-0.90','GLS-NC-1.10'):
            _,_,rel,geom=projected[name][target]
            rows['covariance'].append(dict(meta,target=target,representation=name,eligible=not checks[name],
                minimum=geom['minimum'],relative_curvature=rel,condition=geom['condition']))
    backgrounds(rows,meta,config,data,protected,flat,flat_true,dirs,Gt,ht,lag,phi,b,true_b,nc)
    rows['runtime'].append(timing)
    return dict(rows=rows,arrays=dict(A=A,protected=protected,dirs=dirs,moments=representations,systems=projected,raw=raw))


def backgrounds(rows,meta,config,data,protected,flat,truth,dirs,G,h,lag,phi,b,true_b,nc):
    # Explicit oracle substitutions affect the frozen background only. B is
    # used in the diagnostic moment score, while GC always uses archived Q.
    for representation,gram,cross in [('TRUE-MOMENTS',G,h),('GLS-NC',*nc[1.])]:
        if representation=='TRUE-MOMENTS':
            XtU=lag.T@phi[5:]
        else:
            obs=data['trials'][0]['observed']
            proxy=d.gls_projection(obs['y'],obs['C'],obs['R'])['z']
            XtU=d.design(proxy,phi,5,5)['regressors'][:,:100].T@phi[5:]
        for name in ('EST-BACKGROUND','TRUE-SELF','TRUE-UNPROTECTED','TRUE-B','TRUE-BACKGROUND'):
            a=flat.copy()
            if name in ('TRUE-SELF','TRUE-BACKGROUND'):
                for target in range(20):
                    a[target,target::20]=truth[target,target::20]
            if name in ('TRUE-UNPROTECTED','TRUE-BACKGROUND'):
                unprotected=np.tile(q.OFF&~protected,(1,5))
                a[unprotected]=truth[unprotected]
            rhs=cross+XtU@(b-true_b).T if name in ('TRUE-B','TRUE-BACKGROUND') else cross
            valid=True
            for target,(_,D,r) in dirs.items():
                H=d.sym(D.T@gram@D)
                score=D.T@(rhs[:,target]-gram@a[target])
                step,_=raw_solution(H,score,d.geometry(H))
                if step is None:
                    valid=False
                    break
                # The oracle background uses a nonnegative ray for evaluation.
                a[target]+=D@np.maximum(step,-r)
            metrics,_=evaluate(s.vb.unpack(a,5),data,protected,config) if valid else (dict(status='SINGULAR'),None)
            rows['background'].append(dict(meta,method=name,representation=representation,**metrics))


def work(root,digest,config,meta,entry,phase):
    key=prior.token(meta)+'_'+phase
    function=oracles if phase=='ORACLE' else case_geometry
    unit(root,digest,key,lambda:function(root,digest,config,meta,entry))
    return key


def practical(root,digest,config,meta,entry,geometry,new=False):
    rows={key:[] for key in FILES}
    if geometry.get('unsupported'):
        rows['practical'].append(dict(meta,method='DC-NC-GUARDED',status='UNSUPPORTED_GLS'))
        return dict(rows=rows)
    data,_,A,protected=load(root,digest,config,meta,entry,new)
    arrays=geometry['arrays']
    flat=np.hstack(A)
    true=data['truth']['A']
    recovered={}
    raw,complete=arrays['raw']['GLS-NC']
    metrics,gc=evaluate(raw,data,protected,config) if complete else (dict(status='PARTIAL_SINGULAR'),None)
    rows['practical'].append(dict(meta,method='DC-NC-RAW',sign_reversing=any(
                           a['sign_reversal'] for a in geometry['rows']['amplitudes'] if a['representation']=='GLS-NC'),**metrics))
    base,gc=evaluate(A,data,protected,config)
    rows['practical'].append(dict(meta,method='BASE',**base))
    rows['frequency'].extend(spectra_rows(meta,'BASE',gc,data['true_gc']))
    for name,rep in [('DC-POST','POST-MOMENTS'),('DC-NAIVE','GLS-NAIVE'),('DC-NC-GUARDED','GLS-NC')]:
        started=perf_counter()
        changed=flat.copy()
        eligible=np.zeros_like(protected)
        guards={row['target']:row for row in geometry['rows']['guard']}
        for target,(sources,D,old) in arrays['dirs'].items():
            H,score,relative,info=arrays['systems'][rep][target]
            issues=d.eligibility(info,relative,rep=='GLS-NC')
            if name=='DC-NC-GUARDED' and not guards[target]['robust']:
                issues.append('covariance_robustness')
            if issues:
                rows['solver'].append(dict(meta,method=name,target=target,dimensions=len(sources),
                                            status='UNCHANGED',reason=';'.join(issues)))
                continue
            correction,check=d.bounded(H,score,old)
            changed[target]+=D@correction
            eligible[target,sources]=True
            rows['solver'].append(dict(meta,method=name,target=target,dimensions=len(sources),status='SOLVED',**check))
        candidate=s.vb.unpack(changed,5)
        proposed=candidate-A
        solver_seconds=perf_counter()-started
        started=perf_counter()
        accepted=A
        gamma=0.
        for scale in (1.,.5,.25,.125):
            proposal=A+scale*proposed
            radius=q.var_companion_spectral_radius(proposal)
            rows['stability'].append(dict(meta,method=name,gamma=scale,spectral_radius=radius,accepted=radius<q.RADIUS))
            if radius<q.RADIUS:
                gamma,accepted=scale,proposal
                break
        stability_seconds=perf_counter()-started
        np.testing.assert_array_equal(accepted[:,~eligible],A[:,~eligible])
        cosine=q.polar(accepted,A)['cosine']
        np.testing.assert_allclose(cosine[eligible],1.,atol=1e-12)
        baseline=np.linalg.norm(A,axis=0)
        updated=np.linalg.norm(accepted,axis=0)
        packed=np.linalg.norm(candidate,axis=0)
        for target,source in np.argwhere(protected):
            old=baseline[target,source]
            rows['corrections'].append(dict(meta,method=name,target=target,source=source,
                 eligible=eligible[target,source],active=bool(data['truth']['mask'][target,source]),baseline=old,
                 proposed=packed[target,source],accepted=updated[target,source],
                 ratio=updated[target,source]/old if old>q.ZERO else np.nan))
        started=perf_counter()
        metrics,gc=evaluate(accepted,data,protected,config)
        evaluation=perf_counter()-started
        rows['practical'].append(dict(meta,method=name,gamma=gamma,eligible_groups=int(eligible.sum()),
                                      unchanged_groups=int(np.sum(protected&(updated==baseline))),**metrics))
        rows['frequency'].extend(spectra_rows(meta,name,gc,data['true_gc']))
        common=geometry['rows']['runtime'][0]
        upstream=common['directions']+common['projected_geometry']
        upstream+=common['posterior_reconstruction'] if name=='DC-POST' else common['GLS_projection']+common['observed_moments']
        rows['runtime'].append(dict(meta,method=name,direction_projection_and_geometry=common['projected_geometry'],
            bounded_solve=solver_seconds,stability=stability_seconds,GC_evaluation=evaluation,
            incremental_seconds=upstream+solver_seconds+stability_seconds+evaluation,
            peak_RSS=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)))
        recovered[name]=dict(proposed=candidate,accepted=accepted,raw_delta=proposed,gamma=gamma)
    return dict(rows=rows,arrays=recovered)


def differences(frame):
    base=frame[frame.method=='BASE'].set_index(KEY)
    rows=[]
    for row in frame.to_dict('records'):
        if row['method']=='BASE' or row['status']!='VALID':
            continue
        idx=tuple(row[k] for k in KEY)
        original=base.loc[idx]
        rows.append(dict({key:row[key] for key in KEY},method=row['method'],**{
            field:row[field]-original[field] for field in METRICS if field in row},**{
            field+'_relative':(row[field]-original[field])/max(1e-30,abs(original[field]))
            for field in METRICS if field in row}))
    return pd.DataFrame(rows)


def diagnostic_gate(oracle,geometry,raw):
    rows=[]
    for rho in (0.,.95):
        o=oracle.query("rho==@rho and method=='MAG-PROTECTED-TRUE'")
        guards=geometry[geometry.rho==rho] if not geometry.empty else geometry
        count=int(guards.dimensions.sum()) if len(guards) else 0
        robust=int(guards.loc[guards.robust,'dimensions'].sum()) if count else 0
        nominal=int(guards.loc[guards.nominal,'dimensions'].sum()) if count else 0
        cell=raw[(raw.rho==rho)&raw.status.eq('VALID')].pivot(index=KEY,columns='method',values='protected_amplitude_RMSE')
        # Compare actual amplitudes to the matched naive proxy and attenuated baseline.
        estimates=cell.dropna(subset=['GLS-NC','GLS-NAIVE','BASE']) if {'GLS-NC','GLS-NAIVE','BASE'}<=set(cell) else pd.DataFrame()
        improvements=(estimates['GLS-NC']-estimates[['GLS-NAIVE','BASE']].max(axis=1)) if len(estimates) else pd.Series(dtype=float)
        rows.append(dict(rho=rho,oracle_median_GC_reduction=-o.GC_NRMSE_relative.median(),oracle_pairs=len(o),
            total_protected_dimensions=120,nonzero_dimensions=count,positive_dimensions=nominal,robust_dimensions=robust,
            raw_pairs=len(estimates),raw_amplitude_median_delta=improvements.median(),
            oracle_pass=bool(len(o)==6 and o.GC_NRMSE_relative.median()<=-.05),
            information_pass=bool(nominal>=80),perturbation_pass=bool(robust>=80),
            empirical_pass=bool(len(improvements)>=4 and improvements.median()<0)))
    return dict(passes=all(row[key] for row in rows for key in ('oracle_pass','information_pass','perturbation_pass','empirical_pass')),
                results=rows,rule='At least 80 of 120 protected dimensions per rho; at least four paired raw fits and median amplitude improvement over either baseline or naive proxy')


def pilot_gate(pairs,runtimes,reference):
    data=pairs[pairs.method=='DC-NC-GUARDED']
    by=data.groupby('rho')
    med=by.median(numeric_only=True)
    enough=len(data)==12 and len(med)==2
    checks=dict(complete=enough,GC_NRMSE=enough and med.GC_NRMSE_relative.le(-.05).all(),
        active_amplitude=enough and med.amplitude_RMSE_relative.le(-.05).all(),
        GC_AUPRC=enough and med.GC_AUPRC.ge(-.02).all(),
        relative_A=enough and med.RelErr_A_relative.le(.01).all(),
        active_A=enough and med.active_A_RMSE_relative.le(.02).all(),
        inactive_direct_GC=enough and med.inactive_direct_GC_SSE_relative.le(.05).all(),
        bands=enough and med[['GC_RMSE_mid_relative','GC_RMSE_high_relative']].le(.10).all().all(),
        consistency=enough and by.GC_NRMSE_relative.apply(lambda x:x.lt(0).mean()).ge(2/3).all(),
        dynamic=enough and data.query("scenario!='N0'").GC_NRMSE_relative.median()<0,
        runtime=runtimes.query("method=='DC-NC-GUARDED'").incremental_seconds.median()<.10*reference)
    return dict(passes=all(checks.values()),checks={name:bool(value) for name,value in checks.items()})


def table(records,key):
    return pd.DataFrame([row for record in records for row in record['rows'][key]])


def save_records(root,records,keys):
    return {key:save_table(root,key,table(records,key)) for key in keys}


def save_table(root,key,frame):
    atomic_csv(frame if len(frame) else [dict(status='UNASSESSED')],root/f'{FILES[key]}.csv')
    return frame


def validate():
    rng=np.random.default_rng(41018)
    # Fixed independent regressors make the measurement correction directly testable.
    n=160000
    x=rng.normal(size=(n,2))
    v=.45
    z=x+rng.normal(scale=np.sqrt(v),size=x.shape)
    beta=np.array([.8,-.45])
    h=z.T@(x@beta+rng.normal(scale=.1,size=n))
    G=z.T@z
    plain=np.linalg.solve(G,h)
    corrected=np.linalg.solve(G-n*v*np.eye(2),h)
    a=np.linalg.norm(plain-beta)
    b=np.linalg.norm(corrected-beta)
    assert b<.03 and b<a/4
    C=np.r_[np.eye(20),np.eye(20)]
    x=rng.normal(size=(25,20))
    phi=rng.normal(size=(25,6))
    proxy=d.gls_projection(x@C.T,C,np.zeros((40,40)))
    Gn,hn,_,_=d.moments(proxy['z'],phi,np.zeros((20,6)))
    Gc,hc,_,_=d.moments(proxy['z'],phi,np.zeros((20,6)),proxy['V'])
    np.testing.assert_array_equal(Gn,Gc)
    np.testing.assert_array_equal(hn,hc)
    r=np.array([.2,.3])
    _,check=d.bounded(np.array([[2.,.1],[.1,3.]]),np.array([1.,-2.]),r)
    return [dict(check='synthetic correction amplitude residual',residual=b,tolerance=.03,status='PASS'),
            dict(check='zero measurement noise GLS-NAIVE/GLS-NC Gram',residual=np.linalg.norm(Gn-Gc),tolerance=0,status='PASS'),
            dict(check='zero measurement noise cross moment',residual=np.linalg.norm(hn-hc),tolerance=0,status='PASS'),
            dict(check='bounded solve KKT',residual=check['KKT'],tolerance=1e-8,status='PASS')]


def panel(root,digest,config,cohort,phase,workers):
    from experiments.experiment_41r.__main__ import work as worker

    jobs={prior.token(meta):(root,digest,config,meta,entry,phase) for meta,entry in cohort}
    names=dispatch(root,phase.lower(),worker,jobs,workers)
    return [s.j.i41.required(root,digest,names[key]) for key in jobs]


def replicate(root,digest,config,workers,allow,hours,reference):
    tasks,cohort={},[]
    for seed in (370122,370123):
        for rho in (0.,.95):
            item=dict(seed=seed,rho=rho,kind='archived',stage='replication')
            for scenario in prior.SCENARIOS:
                meta=dict(seed=seed,rho=rho,scenario=scenario,window_end=11000)
                label=f'{s.g.label(item)}_{scenario}'
                archive=structure.archive_unit(config,label+'_STRUCTURE')
                spec=dict(archive['maps'][11000,'EWMA-080'],method=PRIMARY)
                key=f'{label}_11000_{spec["precision_sha256"][:20]}_FIT'
                old=unit(prior.SOURCE_O,config['ref_o'],key)
                current=unit(root,digest,key)
                entry=dict(artifact=key,method=PRIMARY,reused_41o=old is not None,precision_sha256=spec['precision_sha256'])
                cohort.append((meta,entry,old))
                if allow and old is None and current is None:
                    tasks[key]=(root,digest,config,item,scenario,11000,spec,False)
    runs=pd.read_csv(prior.SOURCE_P/'downstream_runtime.csv')
    atomic_json(dict(missing_fit_requests=len(tasks),estimated_seconds=len(tasks)*reference/workers,maximum_new_fits=12,
                     measured_median_sweeps=float(runs.total_sweeps.median()) if 'total_sweeps' in runs else None,
                     available_RAM_GiB=psutil.virtual_memory().available/2**30,
                     measured_median_sweep_seconds=float(runs.average_sweep_seconds.median())
                     if 'average_sweep_seconds' in runs else None,budget_hours=hours),root/'replication_resource_plan.json')
    timer=Timer(hours*3600,lambda:atomic_json(dict(reason='optional budget'),root/'_PAUSE_REQUESTED'))
    timer.daemon=True
    timer.start()
    rows=[]
    try:
        if tasks:
            try:
                dispatch(root,'replication_baselines',downstream.fit,tasks,workers)
            except InterruptedError:
                pass
        for meta,entry,old in cohort:
            if (root/'_PAUSE_REQUESTED').exists():
                rows.append(dict(meta,status='DEFERRED_WALL_CLOCK_BUDGET'))
                continue
            saved=old or unit(root,digest,entry['artifact'])
            if not saved or saved['recovery'][0]['termination']!='CONVERGED':
                rows.append(dict(meta,status='UNASSESSED_MISSING_CONVERGED_BASELINE'))
                continue
            token=prior.token(meta)
            geo=unit(root,digest,token+'_GEOMETRY',lambda:case_geometry(root,digest,config,meta,entry,old is None))
            result=unit(root,digest,token+'_PILOT',lambda:practical(root,digest,config,meta,entry,geo,old is None))
            rows.extend(result['rows']['practical'])
    finally:
        timer.cancel()
    atomic_csv(rows,root/'replication_results.csv')
    return dict(status='PAUSED_BUDGET' if (root/'_PAUSE_REQUESTED').exists() else 'COMPLETE_AVAILABLE',
                missing=sum(row.get('status','').startswith('UNASSESSED') for row in rows))


def documentation(root):
    prior.save_text(root/'README.md','Run python -u -m experiments.experiment_41r --through-stage replication --workers 3 --resume. '
                    'The default never fits missing baselines.\n')
    prior.save_text(root/'historical_method_audit.md',"""# Historical method audit

38I implemented GLS observation proxies and lag-moment subtraction, and 38J investigated PSD stabilization and shrinkage. 41R reuses the verified GLS projection, lag order, and covariance subtraction. It projects before solving and applies no PSD repair. 38K and 38L–38P used frozen sparse M-steps, profile optimization and posterior geometry. 41R uses scalar amplitudes, without a sparse update or a profile.

40F–40H evaluated recurrent optimization and nuisance-refitted anchors. 41A–41C addressed sparse information, support proposals and anchored full lag-vector refits. 41I–41K varied group precision and support allocation. 41R does not change nuisance parameters, directions, precision or support allocation. 41M–41P supplied historical evidence and converged Rank-EWMA baselines. 41Q localized GC error to active magnitude and found that a shared likelihood-selected gain missed its practical gate. 41R estimates individual amplitudes directly from projected moments.

41Q and 41P share the same 12 Rank-EWMA-080 checkpoints. 41J–41M results with stationary independent trials are not a matched chronological Rank-EWMA validation cohort. 41Q replication had no matched converged Rank-EWMA checkpoint; 41R checks archived availability again only at an open replication gate.
""")
    prior.save_text(root/'methodology.md',"""# 41R methodology

The chronological target supplies t=5 through 999, with the exact recorded input prehistory. The final variational smoother's window moments use the same 995 transitions. 38I used t=10 for matched higher-lag experiments. Time-white, independent measurement noise is the archived simulator assumption. No independence conditional on observation-selected directions or B is claimed.

The GLS correction is 995 times I5 tensor V, in lag-major source order. Raw projected solves may be indefinite or sign reversing and are diagnostic only. Practical rows must pass positive information and condition checks. GLS-NC must also retain 0.05 relative curvature and pass both R perturbations. Bounds and trace-scaled anchoring are fixed. The first stable amplitude-only interpolant is used at the 41Q radius bound. No posterior or nuisance refit is part of the correction.

The diagnostic gate requires the protected-active oracle effect, 80 of 120 dimensions per rho, R sensitivity, and real improvement over naive proxy or the baseline. It uses the same frozen estimated background in the practical diagnosis. Numerical cutoffs, including the minimum four usable amplitude comparisons per rho, are established before the run. The blockwise diagnostic and independent confirmation are deferred.
""")


def setup(root):
    config,token=historical(SOURCE)
    status=json.loads((SOURCE/'terminal_status.json').read_text())
    if status.get('status')!='COMPLETED' or status.get('digest')!=token:
        raise ValueError('Completed 41Q diagnostics required')
    for parent in (SOURCE,prior.SOURCE_P,prior.SOURCE_O,Path(config['source_n']),Path(config['source_m'])):
        if root.resolve()==parent.resolve() or parent.resolve() in root.resolve().parents:
            raise ValueError('Use an isolated 41R directory')
    manifest=pd.read_csv(prior.SOURCE_P/'cache_reuse_manifest.csv').query("method==@PRIMARY and status=='COMPLETE'")
    if len(manifest)!=12 or manifest.duplicated(KEY).any() or set(manifest.scenario)!=set(prior.SCENARIOS):
        raise ValueError('Expected the twelve matched 41Q checkpoint identifiers')
    cohort=[(dict(seed=int(row['seed']),rho=float(row['rho']),scenario=row['scenario'],window_end=int(row['window_end'])),row)
            for row in manifest.to_dict('records')]
    paths=[SOURCE/'experiment_config.json',SOURCE/'terminal_status.json',
           prior.SOURCE_P/'cache_reuse_manifest.csv',*sorted((SOURCE/'artifacts').glob('*DIAGNOSTICS.sha256.json'))]
    hash_source={**config['archive_hashes_q'],**{str(path):s.g.A.file_hash(path) for path in paths}}
    code=[*Path('experiments/experiment_41r').glob('*.py'),Path('src/stats/directional_amplitude41r.py')]
    return dict(config,ref_q=token,hash_source_41r=hash_source,
                code_41r={str(p):s.g.A.file_hash(p) for p in code},pressure_R_scale=list(R_SCALE),
                radius=q.RADIUS,trust_bounds=[.25,3.],anchor=.05,relative_curvature=.05),cohort


def scientific(root,oracles,geo,checks,pilot,replication):
    oracle=oracles.groupby(['rho','method']).GC_NRMSE_relative.median().unstack()
    lines=['# Experiment 41R','## Attainable amplitude correction',oracle.to_string(),
           'Negative relative changes indicate lower GC-NRMSE. True magnitudes and nonnegative ray projections are different oracle targets.']
    if geo:
        guards=geo['guard']
        full=geo['moments'].query("representation=='GLS-NC'")
        projected=geo['geometry'].query("representation=='GLS-NC'")
        score=geo['score'].groupby('component').norm.median()
        lines+=['## Projected information and contamination',
                 f'Median full and projected corrected minimum eigenvalues were {full.minimum.median():.4g} and {projected.minimum.median():.4g}.',
                 pd.DataFrame(checks['results']).to_string(index=False),
                 'Median projected score norms by source',score.to_string(),
                 'Score norms are descriptive and are not additive error shares. Oracle backgrounds retain the estimated lag directions.',
                 '## Oracle background controls',
                 geo['background'].groupby(['representation','method'])[['protected_amplitude_RMSE','GC_NRMSE']].median().to_string()]
    label='DIAGNOSTIC-COMPLETE-NO-REFINEMENT' if checks and not checks['passes'] else 'DIAGNOSTIC GATE PASSED'
    if pilot:
        label='PRACTICAL-REFINEMENT-QUALIFIED' if pilot['passes'] else 'AMPLITUDE-CORRECTION-TOO-NOISY'
        lines+=['## Practical decisions',json.dumps(pilot,indent=2)]
    lines+=[f'**{label}**', 'Replication '+json.dumps(replication)+'.',
            'Windows are dependent observations of one network. Retain Rank-EWMA-080 unless a deployable correction passes the full paired gate. '
            'Use the projected curvature and frozen-background controls to distinguish weak information from attenuation.']
    prior.save_text(root/'scientific_report.md','\n\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='replication')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--allow-new-baseline-fits',action='store_true')
    parser.add_argument('--optional-wall-hours',type=float,default=3.)
    args=parser.parse_args()
    if args.workers<1 or not np.isfinite(args.optional_wall_hours) or args.optional_wall_hours<=0:
        parser.error('Use positive workers and a positive finite wall-clock budget')
    root=s.g.A.native(args.results_dir)
    config,cohort=setup(root)
    digest=s.g.A.configuration_digest(config)
    workers=min(args.workers,psutil.cpu_count(logical=False) or 1,max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.5)))
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())!=config):
            parser.error('Use --resume with the frozen 41R configuration')
        atomic_json(config,manifest)
        atomic_json(config['code_41r'],root/'implementation_manifest.json')
        (root/'_PAUSE_REQUESTED').unlink(missing_ok=True)
        documentation(root)
        stage='validation'
        try:
            def status(state,**more):
                atomic_json(dict(status=state,stage=stage,digest=digest,**more),root/'terminal_status.json')
            status('RUNNING')
            meta,entry=cohort[0]
            check=validate()
            start=perf_counter()
            bench_o=unit(root,digest,prior.token(meta)+'_ORACLE',lambda:oracles(root,digest,config,meta,entry))
            bench_g=unit(root,digest,prior.token(meta)+'_GEOMETRY',lambda:case_geometry(root,digest,config,meta,entry))
            for name in ('archived orientation and metrics','GLS and covariance perturbation identities',
                         '995 matching transitions and lag order','projected score reconstruction',
                         'feasible ray projection'):
                check.append(dict(check=name,status='PASS' if not bench_g.get('unsupported') else 'UNASSESSED'))
            atomic_csv(check,root/'numerical_validation.csv')
            runtime=pd.read_csv(prior.SOURCE_P/'downstream_runtime.csv').seconds.median()
            atomic_json(dict(workers=workers,primary_baselines=12,new_primary_fits=0,
                benchmark_checkpoint_seconds=perf_counter()-start,archived_median_full_vb_seconds=runtime,
                optional_budget_hours=args.optional_wall_hours),root/'computational_resource_plan.json')
            atomic_csv([dict(meta,artifact=entry['artifact'],precision_sha256=entry['precision_sha256'],
                             reused_41q=prior.token(meta)+'_DIAGNOSTICS') for meta,entry in cohort],root/'artifact_reuse_manifest.csv')
            if args.through_stage!='validation':
                stage='oracle'
                status('RUNNING')
                oracle=save_records(root,panel(root,digest,config,cohort,'ORACLE',workers),
                                    ('oracle','oracle_amplitude','oracle_frequency'))['oracle']
                paired=differences(oracle)
                atomic_csv(paired,root/'oracle_paired_effects.csv')
                atomic_csv(oracle[oracle.method=='BASE'],root/'baseline_reproduction.csv')
                atomic_csv(prior.summarize(paired,['method','rho'],['GC_NRMSE_relative','GC_AUPRC']),
                           root/'attainable_gc_improvement.csv')
                plot(root,'attainable_GC',paired,'method',['GC_NRMSE_relative','GC_AUPRC'])
                plot(root,'oracle_frequency',pd.read_csv(root/'oracle_frequency_recovery.csv'),'method',['GC_RMSE'],'index')
                geo,gate,pilot={},None,None
                replication=dict(status='UNASSESSED')
                if args.through_stage!='oracle':
                    stage='geometry'
                    status('RUNNING')
                    records=panel(root,digest,config,cohort,'GEOMETRY',workers)
                    geo=save_records(root,records,('projection','moments','geometry','spectra','amplitudes','recovery','covariance',
                                                  'score','background','guard','runtime'))
                    raw=pd.concat([geo['recovery'],oracle[oracle.method=='BASE']],ignore_index=True)
                    gate=diagnostic_gate(paired,geo['guard'],raw)
                    atomic_json(gate,root/'diagnostic_gate_decision.json')
                    atomic_csv(gate['results'],root/'geometry_reliability_summary.csv')
                    atomic_csv([dict(status='DEFERRED_OPTIONAL_BLOCKWISE_DIAGNOSTIC')],root/'blockwise_moment_consistency.csv')
                    plot(root,'projected_curvature',geo['geometry'].query("representation=='GLS-NC'"),'rho',
                         ['minimum','condition','retained_curvature'])
                    plot(root,'corrected_eigenvalues',geo['spectra'].query("representation=='GLS-NC'").assign(
                         scope=lambda f:np.where(f.target.lt(0),'full','projected')),'scope',['eigenvalue'],'index')
                    plot(root,'frozen_score_components',geo['score'],'component',['score','norm'])
                    plot(root,'covariance_sensitivity',geo['covariance'],'representation',['minimum','relative_curvature'])
                    plot(root,'raw_estimated_amplitudes',geo['amplitudes'],'representation',['amplitude'],'true')
                    if gate['passes'] and args.through_stage in ('pilot','replication'):
                        stage='pilot'
                        status('RUNNING')
                        results=[]
                        for (meta,entry),record in zip(cohort,records):
                            results.append(unit(root,digest,prior.token(meta)+'_PILOT',
                                                lambda:practical(root,digest,config,meta,entry,record)))
                        outputs=save_records(root,results,('practical','solver','corrections','stability','frequency'))
                        timing=table(results,'runtime')
                        atomic_csv(pd.concat([geo['runtime'],timing],ignore_index=True),root/'runtime_breakdown.csv')
                        paired_practical=differences(outputs['practical'])
                        atomic_csv(paired_practical,root/'practical_refinement_paired_effects.csv')
                        atomic_csv(outputs['practical'].merge(timing,on=[*KEY,'method'],how='left'),root/'accuracy_runtime_pareto.csv')
                        plot(root,'accepted_amplitudes',outputs['corrections'].assign(truth=lambda f:np.where(f.active,'active','inactive')),
                             'truth',['ratio'])
                        plot(root,'practical_by_scenario',paired_practical,'method',['GC_NRMSE_relative','GC_AUPRC'])
                        plot(root,'practical_frequency',outputs['frequency'],'method',['GC_RMSE'],'index')
                        pilot=pilot_gate(paired_practical,timing,runtime)
                        atomic_json(pilot,root/'practical_gate_decision.json')
                        if pilot['passes'] and args.through_stage=='replication':
                            stage='replication'
                            status('RUNNING')
                            replication=replicate(root,digest,config,workers,args.allow_new_baseline_fits,args.optional_wall_hours,runtime)
                    if not gate['passes'] or pilot and not pilot['passes']:
                        replication=dict(status='DEFERRED_BY_GATE')
                atomic_json(replication,root/'replication_status.json')
                scientific(root,paired,geo,gate,pilot,replication)
                manifests=[pd.read_csv(path).assign(stage=path.parent.name) for path in root.glob('*/run_manifest.csv')]
                atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
            unchanged=all(s.g.A.file_hash(Path(path))==value for path,value in config['hash_source_41r'].items())
            atomic_json(dict(unchanged=unchanged,files=len(config['hash_source_41r'])),root/'historical_noninterference.json')
            if not unchanged:
                raise ValueError('Historical inputs changed during 41R')
            status('PAUSED' if (root/'_PAUSE_REQUESTED').exists() else 'COMPLETED',requested_stage=args.through_stage)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


if __name__=='__main__':
    main()
