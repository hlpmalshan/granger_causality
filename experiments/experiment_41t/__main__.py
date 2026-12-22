"""Audit relative curvature and compare fixed-design and HAC amplitude reliability."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy.linalg import cho_solve
from scipy.stats import spearmanr

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41o.__main__ import dispatch
from experiments.experiment_41o_reduced import historical
from experiments.experiment_41s import __main__ as s
from src.stats import conditional_information41t as t
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

n,d,r,qrun=s.n,s.d,s.r,s.qrun
ROOT=Path('results/experiment_41t_conditional_information_reliability')
KEY=s.KEY
MODES={name:mode for name,mode in s.MODES.items() if 'ORACLE' not in name}
POLICIES=('NO-REL','PREC-GUARD')
PRIMARY='ORTH-B-SELF-U-AMP'
FILES=dict(geometry='information_geometry',guards='relative_curvature_guard_audit',
           model='model_based_uncertainty',sandwich='sandwich_uncertainty',bandwidth='uncertainty_bandwidth_sensitivity',
           innovation='oracle_innovation_perturbations',precision='precision_guard_decisions',
           edges='edgewise_amplitude_estimates',categories='support_conditioned_recovery',
           components='orthogonalized_score_decomposition',implied='implied_coefficient_error_components',
           frequency='frequency_resolved_gc_errors',covariance='measurement_covariance_sensitivity',
           stability='stability_diagnostics',validation='uncertainty_validation',runtime='runtime_breakdown')


def validate():
    rows=[]
    rng=np.random.default_rng(41055)
    F,_=n.exogenous_basis(rng.normal(size=(23,3)))
    M=np.eye(len(F))-F@F.T
    indexed=t.temporal_overlap(F,5)
    dense=np.array([[np.sum(M[:,np.arange(len(M)-abs(l-k))]*
                            M[:,np.arange(len(M)-abs(l-k))+abs(l-k)],axis=1)
                     for k in range(6)] for l in range(1,6)]).transpose(2,0,1)
    s.check(rows,'per-transition residualized measurement correction',indexed,dense,atol=1e-12)
    s.check(rows,'time-indexed correction sums to 41S overlap',indexed.sum(axis=0),n.lag_overlap(F,5),atol=1e-12)
    sample=250
    nuisance=rng.normal(size=(sample,2))
    X=rng.normal(size=(sample,2))+.85*nuisance
    fixed=np.column_stack((X,nuisance))
    D,N=np.eye(4)[:,:2],np.eye(4)[:,2:]
    q=.4
    noise=rng.normal(scale=np.sqrt(q),size=(sample,6000))
    gram=fixed.T@fixed
    sy=n.orthogonal(gram,fixed.T@noise[:,0],D,N)
    cone=np.linalg.solve(np.column_stack((D,N)).T@gram@np.column_stack((D,N)),fixed.T@noise)
    s.check(rows,'synthetic Schur versus joint',t.uncertainty(sy,D,np.zeros(4),fixed,noise[:,0],0,q,q)['alpha'],cone[:2,0])
    truth=q*np.linalg.solve(sy['H'],np.eye(2))
    empirical=np.cov(cone[:2])
    s.check(rows,'fixed design empirical covariance relative error',np.linalg.norm(empirical-truth)/np.linalg.norm(truth),0.,atol=.06)
    estimated=[t.uncertainty(n.orthogonal(gram,fixed.T@y,D,N),D,np.zeros(4),fixed,y,0,q,q,
                 bandwidths=(21,))['covariance'][21] for y in noise[:,:160].T]
    s.check(rows,'mean HAC covariance Monte Carlo relative error',np.linalg.norm(np.mean(estimated,axis=0)-truth)/
            np.linalg.norm(truth),0.,atol=.20)
    return rows


def accepted(A,proposed):
    adjustment=r.s.vb.unpack(proposed,5)-A
    for gamma in (1.,.5,.25,.125):
        array=A+gamma*adjustment
        radius=d.q.var_companion_spectral_radius(array)
        if radius<d.q.RADIUS:
            return array,gamma,radius
    return A,0.,d.q.var_companion_spectral_radius(A)


def joint_change(a,protected,target,system,delta):
    if not system['basis'].shape[1]:
        return np.zeros_like(a[target]),True
    eta=cho_solve(system['chol'],system['score_n']-system['K'].T@delta)
    nominal=system['rotation']@eta
    bound=max(.1,.5*np.linalg.norm(a[target,target::20]))
    cross=np.linalg.norm(a[target,np.tile(d.q.OFF[target]&~protected[target],5)])
    valid=np.linalg.norm(nominal[:5])<=bound and (len(nominal)==5 or abs(nominal[-1])<=.75*cross)
    return system['basis']@eta,bool(valid)


def case(root,digest,config,meta,entry,phase,eligible):
    data,fit,A,protected,geo,_,moments,checks,prep,raw=s.prepare(root,digest,config,meta,entry,phase=='OBS')
    Z,Y,U,F,a,truth,b,btrue=raw
    dirs=geo['arrays']['dirs']
    rows={key:[] for key in FILES}
    rows['validation'].extend(dict(meta,**row) for row in checks)
    baseline=next(row for row in r.s.j.i41.required(r.ROOT,config['ref_r'],qrun.token(meta)+'_PILOT')['rows']['practical']
                  if row['method']=='BASE')
    results=[dict(baseline,policy='BASE',family='BASE')]
    archive=r.s.j.i41.required(s.ROOT,config['ref_s'],qrun.token(meta)+'_TRUE')
    ref=r.s.j.i41.required(r.ROOT,config['ref_r'],qrun.token(meta)+'_GEOMETRY')['arrays']['moments']
    refG=ref['TRUE-MOMENTS'][0] if phase=='TRUE' else ref['GLS-NAIVE'][0]
    Zp,Yp=n.residualize(F,Z),n.residualize(F,Y)
    observed=phase=='OBS'
    if observed:
        obs=data['trials'][0]['observed']
        projection=d.gls_projection(obs['y'],obs['C'],obs['R'])
        _,_,Zz,Yz=d.moments(projection['z'],data['trials'][0]['phi'],b)
        residual_z,residual_y=n.residualize(F,Zz),n.residualize(F,Yz)
        overlaps=t.temporal_overlap(F)
        np.testing.assert_allclose(overlaps.sum(axis=0),n.lag_overlap(F,5),atol=1e-9)
        variants={scale:(G,h,residual_z,residual_y,scale*projection['V']) for scale,(G,h) in moments['NC'].items()}
    else:
        G,h=moments['TRUE'][1.]
        variants={1.:(G,h,Zp,Yp,None)}
        for record in archive['recovery']:
            method=record['method']
            if method=='DC-TRUE' or method.startswith('41R-') or 'ORACLE' in method:
                results.append(dict(record,policy='ARCHIVE',family=method))
    if observed:
        old=r.s.j.i41.required(r.ROOT,config['ref_r'],qrun.token(meta)+'_PILOT')
        results.extend(dict(row,policy='ARCHIVE',family=row['method']) for row in old['rows']['practical']
                      if row['method'] in ('DC-POST','DC-NAIVE','DC-NC-GUARDED'))
    timing_base=sum(prep.get(k,0.) for k in ('exogenous_factorization','GLS_projection',
                                            'residualized_moments','noise_correction'))
    old_geom={(row['method'],row['target']):row for row in archive['rows']['information'] if row['R_scale']==1.}
    eta_arrays={}
    solved={}
    families={**MODES,'ORTH-B-NAIVE':('N0',False),'ORTH-B-NC-CONTROL':('N0',False)} if observed else MODES
    for family,(mode,joint) in families.items():
        policies=eligible.get(family,[]) if observed else list(POLICIES)
        if observed and family in ('ORTH-B-NAIVE','ORTH-B-NC-CONTROL'):
            policies=['NO-REL']
        if observed and not policies:
            continue
        active_variants=variants if family!='ORTH-B-NAIVE' else {
            1.:(*moments['NAIVE'][1.],residual_z,residual_y,None)}
        original_name=(family if family in MODES else 'ORTH-B')+'-TRUE'
        if not observed:
            archived_result=next(row for row in archive['recovery'] if row['method']==original_name)
            archived_array=r.s.j.i41.required(s.ROOT,config['ref_s'],qrun.token(meta)+'_'+original_name)['arrays']['accepted']
            results.append(dict(archived_result,policy='REL-GUARD',family=family))
        start=perf_counter()
        corrections={policy:a.copy() for policy in policies}
        covered={policy:0 for policy in policies}
        raw_array=a.copy()
        raw_covered=0
        labels={}
        for target,(sources,D,old) in dirs.items():
            refH=D.T@refG@D
            key=(mode,target,family=='ORTH-B-NAIVE')
            if key not in solved:
                N,_=n.nuisance_basis(a,protected,target,mode)
                np.testing.assert_array_equal(N[np.tile(protected[target],5)],0.)
                all_scales={}
                for scale,(G,h,design,response,V) in active_variants.items():
                    sys=n.orthogonal(G,h[:,target]-G@a[target],D,N)
                    info=d.geometry(sys['H'])
                    retention=n.retained(sys['H'],refH)
                    issues=([sys['reason']] if sys['reason'] else [])+d.eligibility(info,0.,False)
                    error=None
                    unc=None
                    if not issues:
                        began=perf_counter()
                        try:
                            unc=t.uncertainty(sys,D,a[target],design,response[:,target],target,
                                 np.diag(data['param']['Q'])[target],
                                 np.diag(data['param']['Q'] if observed else data['truth']['Q'])[target],
                                 V,overlaps if observed else None)
                        except (np.linalg.LinAlgError,ArithmeticError) as exc:
                            error=str(exc)
                        rows['runtime'].append(dict(meta,family=mode,phase=phase,target=target,
                                                    R_scale=scale,uncertainty_seconds=perf_counter()-began))
                    all_scales[scale]=(sys,info,retention,issues,unc,error)
                solved[key]=all_scales
            all_scales=solved[key]
            sys,info,rel,issues,u,error=all_scales[1.]
            robust=not any(x[3] for x in all_scales.values())
            original=old_geom[original_name,target]
            original_valid=not issues and rel.min()>=.05
            if not observed:
                for now,field in [(info['minimum'],'minimum'),(info['maximum'],'maximum'),(rel.min(),'retained_min')]:
                    np.testing.assert_allclose(now,original[field],atol=1e-8,rtol=1e-9)
                assert original_valid==original['eligible']
            previous_pass=bool(original['eligible'])
            previous_reason=original['rejection']
            partition=('PREVIOUSLY_ACCEPTED' if previous_pass else
                       'RELATIVE_ONLY_REJECTION' if previous_reason=='relative_curvature' else 'OTHER_REJECTION')
            labels[target]=partition
            info_row=dict(meta,family=family,phase=phase,target=target,dimensions=len(old),partition=partition,
                         minimum=info['minimum'],maximum=info['maximum'],rank=info['rank'],condition=info['condition'],
                         positive=len(old)-info['nonpositive'],relative_min=rel.min(),relative_median=np.median(rel),
                         eigenvalues=info['eigenvalues'].tolist(),generalized=rel.tolist(),nuisance_condition=sys['condition_n'])
            rows['geometry'].append(info_row)
            a_ref=np.median(np.linalg.norm(A,axis=0)[protected&(np.linalg.norm(A,axis=0)>d.q.ZERO)])
            precise=u is not None and np.all(u['SE']<=.5*a_ref)
            for scale,(block,_,keep,numerical,unc,problem) in all_scales.items():
                if observed:
                    rows['covariance'].extend(dict(meta,family=family,target=target,source=source,R_scale=scale,
                         relative_min=keep.min(),valid=not numerical,SE=unc['SE'][j] if unc else np.nan,
                         raw_delta=unc['alpha'][j] if unc else np.nan,
                         precise=bool(unc and unc['SE'][j]<=.5*a_ref)) for j,source in enumerate(sources))
            for j,source in enumerate(sources):
                edge=dict(meta,family=family,phase=phase,target=target,source=source,partition=partition,
                          coordinate_curvature=sys['H'][j,j],relative_coordinate=sys['H'][j,j]/refH[j,j])
                rows['precision'].append(dict(edge,a_ref=a_ref,threshold=.5*a_ref,SE=u['SE'][j] if u else np.nan,
                                    coordinate_pass=bool(u and u['SE'][j]<=.5*a_ref),row_pass=precise,reason=error))
                if u is None:
                    continue
                rows['sandwich'].append(dict(edge,SE=u['SE'][j],score_sum_residual=u['score_residual'],
                                             score_identity_residual=u['score_identity_residual']))
                rows['bandwidth'].extend(dict(edge,bandwidth=band,SE=np.sqrt(max(cov[j,j],0.)))
                                         for band,cov in u['covariance'].items())
                if not observed:
                    rows['model'].append(dict(edge,SE_Q_est=u['SE_model'][j],SE_Q_true=u['SE_model_true_Q'][j],
                      max_linear_SE=u['SE_model_max_linear'],sum_SE=u['SE_model_sum']))
            if not observed and not issues:
                _,parts=s.full_score_components(Z,Y,U,F,a,truth,b,btrue,protected,target,D,sources)
                factor=np.linalg.cholesky(sys['H'])
                if sys['basis'].shape[1]:
                    L=D-sys['basis']@cho_solve(sys['chol'],sys['K'].T)
                else:
                    L=D
                for name,component in parts.items():
                    score=L.T@component
                    change=cho_solve((factor,True),score)
                    for j,source in enumerate(sources):
                        edge=dict(meta,family=family,target=target,source=source,component=name,
                                  partition=partition,precision_row_pass=precise)
                        rows['components'].append(dict(edge,score=score[j]))
                        rows['implied'].append(dict(edge,delta=change[j]))
                        if name=='innovation':
                            rows['innovation'].append(dict(edge,delta=change[j],SE=u['SE'][j] if u else np.nan))
            if not issues:
                raw_delta=np.linalg.solve(sys['H'],sys['score'])
                raw_array[target]+=D@raw_delta
                if joint:
                    raw_array[target]+=joint_change(a,protected,target,sys,raw_delta)[0]
                raw_covered+=len(old)
                step,solver=d.bounded(sys['H'],sys['score'],old)
                extra,valid_joint=joint_change(a,protected,target,sys,step) if joint else (np.zeros(100),True)
            else:
                step=np.zeros(len(old))
                extra=np.zeros(100)
                valid_joint=False
            for policy in policies:
                updated=robust and valid_joint and (policy!='PREC-GUARD' or precise)
                reason=';'.join(issues) if issues else 'R_robustness' if not robust else 'joint_bound' if not valid_joint else (
                        'precision' if policy=='PREC-GUARD' and not precise else '')
                rows['guards'].append(dict(info_row,policy=policy,eligible=updated,rejection=reason))
                if updated:
                    corrections[policy][target]+=D@step+extra
                    covered[policy]+=len(old)
        cost=perf_counter()-start+timing_base
        rawA=r.s.vb.unpack(raw_array,5)
        collection={'RAW':(rawA,rawA,1.,raw_covered)}
        if not observed:
            collection['REL-GUARD']=(archived_array,archived_array,archived_result['gamma'],archived_result['covered_dimensions'])
        for policy,proposed in corrections.items():
            arr,gamma,_=accepted(A,proposed)
            collection[policy]=(arr,r.s.vb.unpack(proposed,5),gamma,covered[policy])
        if not observed and family==PRIMARY:
            for partition in ('PREVIOUSLY_ACCEPTED','RELATIVE_ONLY_REJECTION'):
                hybrid=a.copy()
                for target,label in labels.items():
                    if label==partition:
                        hybrid[target]=corrections['NO-REL'][target]
                arr,gamma,_=accepted(A,hybrid)
                collection['HYBRID-'+partition]=(arr,r.s.vb.unpack(hybrid,5),gamma,
                      sum(len(dirs[target][0]) for target in labels if labels[target]==partition and
                          not np.array_equal(a[target],hybrid[target])))
        for policy,(arr,proposal,gamma,count) in collection.items():
            tag=family+'-'+policy
            began=perf_counter()
            if policy=='REL-GUARD':
                metrics={k:v for k,v in archived_result.items() if k not in
                         (*KEY,'method','covered_dimensions','gamma','incremental_seconds')}
                gc=None
                rows['frequency'].extend(dict(row,method=tag) for row in archive['rows']['frequency']
                                         if row['method']==original_name)
            else:
                metrics,gc=r.evaluate(arr,data,protected,config)
            results.append(dict(meta,**metrics,method=tag,family=family,policy=policy,
                                covered_dimensions=count,gamma=gamma,incremental_seconds=cost))
            rows['runtime'].append(dict(meta,family=family,policy=policy,phase=phase,correction_seconds=cost,
                  GC_seconds=perf_counter()-began,peak_RSS=getattr(psutil.Process().memory_info(),'peak_wset',
                                                                  psutil.Process().memory_info().rss)))
            rows['stability'].append(dict(meta,method=tag,phase=phase,status=metrics['status'],
                                          gamma=gamma,radius=metrics['spectral_radius']))
            rows['frequency'].extend(r.spectra_rows(meta,tag,gc,data['true_gc']))
            eta_arrays[tag]=dict(accepted=arr,proposal=proposal)
            groups(meta,rows,family,policy,phase,A,arr,proposal,truth,protected,dirs,labels)
    rows['frequency'].extend(r.spectra_rows(meta,'BASE',fit['arrays']['GC'],data['true_gc']))
    return dict(recovery=results,rows=rows,arrays=eta_arrays)


def groups(meta,rows,family,policy,phase,A,arr,proposal,truth,protected,dirs,labels):
    truth=r.s.vb.unpack(truth,5)
    true=np.linalg.norm(truth,axis=0)
    baseline=np.linalg.norm(A,axis=0)
    updated=np.linalg.norm(arr,axis=0)
    proposed=np.linalg.norm(proposal,axis=0)
    active=(true>0)&d.q.OFF
    dmap={(target,source):D[:,j].reshape(5,20)[:,source] for target,(sources,D,_) in dirs.items()
          for j,source in enumerate(sources)}
    common=dict(meta,family=family,policy=policy,phase=phase)
    for category,mask in [('protected_active',protected&active),('false_protected',protected&~active),
                          ('missed_active',active&~protected),('unprotected_inactive',d.q.OFF&~active&~protected)]:
        if not mask.any():
            continue
        error0=abs(baseline[mask]-true[mask])
        error1=abs(updated[mask]-true[mask])
        rows['categories'].append(dict(common,category=category,groups=int(mask.sum()),
            lag_RMSE=np.sqrt(np.mean((arr-truth)[:,mask]**2)),amplitude_RMSE=np.sqrt(np.mean(error1**2)),
            descriptive_signed_bias=np.mean(updated[mask]-true[mask]),fraction_improved=np.mean(error1<error0),
            fraction_worsened=np.mean(error1>error0),fraction_amplified=np.mean(updated[mask]>baseline[mask])))
        if not category in ('protected_active','false_protected'):
            continue
        for i,j in np.argwhere(mask):
            direction=dmap.get((i,j))
            signed=direction@arr[:,i,j] if direction is not None else np.nan
            rows['edges'].append(dict(common,category=category,target=i,source=j,partition=labels.get(i,'OTHER_REJECTION'),
                true=true[i,j],baseline=baseline[i,j],proposed=proposed[i,j],accepted=updated[i,j],
                estimated_signed_amplitude=signed,absolute_error=abs(updated[i,j]-true[i,j]),
                baseline_absolute_error=abs(baseline[i,j]-true[i,j]),sign_reversal=bool(signed<0),
                lag_RMSE=np.sqrt(np.mean((arr[:,i,j]-truth[:,i,j])**2))))


def noise_experiment(root,digest,config,meta,entry,family):
    data,fit,A,protected,geo,_,moments,_,_,raw=s.prepare(root,digest,config,meta,entry,True)
    mode,joint=MODES[family]
    Z,Y,U,F,a,truth,b,btrue=raw
    direct=data['trials'][0]
    obs=direct['observed']
    x=direct['data']['x']
    true_R=data['truth']['R']
    projection=d.gls_projection(obs['y'],obs['C'],obs['R'])
    rng=np.random.default_rng(np.random.SeedSequence([41056,round(100*meta['rho']),meta['window_end']]))
    chol=np.linalg.cholesky(true_R)
    directions=geo['arrays']['dirs']
    norms=np.linalg.norm(A,axis=0)
    threshold=.5*np.median(norms[protected&(norms>d.q.ZERO)])
    overlap=t.temporal_overlap(F)
    multiplier=n.lag_overlap(F,5)
    noise_gram=np.kron(multiplier[:,1:],projection['V'])
    noise_cross=np.kron(multiplier[:,:1],projection['V'])
    q=np.diag(data['param']['Q'])
    output=[]
    for draw in range(32):
        y=x@obs['C'].T+rng.standard_normal(obs['y'].shape)@chol.T
        z=y@projection['W'].T
        _,_,lag,response=d.moments(z,direct['phi'],b)
        G,h=n.corrected_residualized(F,lag,response,projection['V'])
        designs=n.residualize(F,lag)
        responses=n.residualize(F,response)
        proposals={policy:a.copy() for policy in POLICIES}
        details=[]
        for i,(sources,D,old) in directions.items():
            N,_=n.nuisance_basis(a,protected,i,mode)
            sy=n.orthogonal(G,h[:,i]-G@a[i],D,N)
            diagnostics=d.geometry(sy['H'])
            nominal=not sy['reason'] and not d.eligibility(diagnostics,0.,False)
            raw_delta=np.linalg.solve(sy['H'],sy['score']) if nominal else np.full(len(old),np.nan)
            robust=nominal
            for scale in (.9,1.1):
                gram=G+(1-scale)*noise_gram
                cross=h+(1-scale)*noise_cross
                other=n.orthogonal(gram,cross[:,i]-gram@a[i],D,N)
                robust=robust and not other['reason'] and not d.eligibility(d.geometry(other['H']),0.,False)
            precise=False
            if nominal:
                bounded,_=d.bounded(sy['H'],sy['score'],old)
                extra,pass_joint=joint_change(a,protected,i,sy,bounded) if joint else (np.zeros(100),True)
                if robust:
                    try:
                        se=t.uncertainty(sy,D,a[i],designs,responses[:,i],i,q[i],q[i],projection['V'],
                                         overlap,bandwidths=(21,))['SE']
                        precise=bool(np.all(se<=threshold))
                    except (ArithmeticError,np.linalg.LinAlgError):
                        pass
            else:
                bounded=np.full(len(old),np.nan)
                pass_joint=False
            for policy in POLICIES:
                allowed=robust and pass_joint and (policy!='PREC-GUARD' or precise)
                if allowed:
                    proposals[policy][i]+=D@bounded+extra
                for j,source in enumerate(sources):
                    details.append(dict(meta,family=family,policy=policy,draw=draw,target=i,source=source,
                                        raw=raw_delta[j],anchored=bounded[j],eligible=allowed,baseline=old[j],
                                        true=np.linalg.norm(data['truth']['A'][:,i,source])))
        outputs={policy:accepted(A,proposal) for policy,proposal in proposals.items()}
        for row in details:
            array,gamma,_=outputs[row['policy']]
            row['accepted']=np.linalg.norm(array[:,row['target'],row['source']])-row['baseline']
            row['gamma']=gamma
        output.extend(details)
    return output


def setup(root):
    config,token=historical(s.ROOT)
    status=json.loads((s.ROOT/'terminal_status.json').read_text())
    if status['digest']!=token or status['status']!='COMPLETED' or not (s.ROOT/'feasibility_gate_decision.json').is_file():
        raise ValueError('Completed 41S feasibility archive required')
    for p in (s.ROOT,r.ROOT,qrun.ROOT,qrun.SOURCE_P,qrun.SOURCE_O,Path(config['source_n']),Path(config['source_m'])):
        if root.resolve()==p.resolve() or p.resolve() in root.resolve().parents:
            raise ValueError('Use a separate 41T results directory')
    cohort=pd.read_csv(qrun.SOURCE_P/'cache_reuse_manifest.csv').query("method=='RANK-EWMA-080' and status=='COMPLETE'")
    if len(cohort)!=12 or cohort.duplicated(KEY).any() or set(cohort.seed)!={370121} or set(cohort.rho)!={0.,.95}:
        raise ValueError('Unexpected checkpoint cohort')
    comparison=pd.read_csv(s.ROOT/'artifact_reuse_manifest.csv')
    if len(cohort.merge(comparison,on=KEY,validate='one_to_one'))!=12:
        raise ValueError('41S artifact manifest and 41T cohort differ')
    history={**config['hash_source_41s'],**{str(p):r.s.g.A.file_hash(p) for p in
                [s.ROOT/'terminal_status.json',s.ROOT/'experiment_config.json',s.ROOT/'artifact_reuse_manifest.csv',
                 *sorted((s.ROOT/'artifacts').glob('*.sha256.json'))]}}
    files=[*Path('experiments/experiment_41t').glob('*.py'),Path('src/stats/conditional_information41t.py')]
    return (dict(config,ref_s=token,history_41t=history,bandwidths=[10,21,40],precision_scale=.5,
                 implementation_41t={str(p):r.s.g.A.file_hash(p) for p in files}),
            [(dict(zip(KEY,(int(row['seed']),float(row['rho']),row['scenario'],int(row['window_end'])))),row)
             for row in cohort.to_dict('records')])


def work(root,digest,config,meta,entry,phase,eligible):
    key=qrun.token(meta)+'_'+phase
    unit(root,digest,key,lambda:case(root,digest,config,meta,entry,phase,eligible))
    return key


def panel(root,digest,config,cohort,phase,eligible,workers):
    from experiments.experiment_41t.__main__ import work as worker

    tasks={qrun.token(m):(root,digest,config,m,e,phase,eligible) for m,e in cohort}
    output=dispatch(root,phase.lower(),worker,tasks,workers)
    return [r.s.j.i41.required(root,digest,output[key]) for key in tasks]


def gates(frame,observed=False):
    base=s.paired(frame)
    dc=s.paired(frame,'DC-TRUE') if not observed else None
    results=[]
    eligible={}
    for family in MODES:
        for policy in POLICIES:
            label=family+'-'+policy
            if label not in frame.method.values:
                continue
            conditions=[]
            for rho in (0.,.95):
                value=base.query('method==@label and rho==@rho')
                estimates=frame.query("method==@label and rho==@rho and status=='VALID'")
                magnitude=value.protected_amplitude_RMSE_relative.median() if len(value) else np.nan
                if not observed:
                    peers=dc.query('method==@label and rho==@rho')
                    magnitude=peers.protected_amplitude_RMSE_relative.median() if len(peers) else np.nan
                ready=len(value)>= (6 if observed else 4)
                dims=int(estimates.covered_dimensions.sum())
                covered=int(estimates.covered_dimensions.gt(0).sum())
                checks=dict(coverage=ready and (observed or covered>=4 and dims>=80),
                            magnitude=bool(ready and magnitude<=-.10),
                            inactive=bool(ready and value.inactive_direct_GC_SSE_relative.median()<=.05),
                            GC_AUPRC=bool(ready and value.GC_AUPRC.median()>=(0. if observed else -.01)))
                if observed:
                    checks.update(GC_NRMSE=bool(ready and value.GC_NRMSE_relative.median()<=-.05),
                      amplitude=bool(ready and value.amplitude_RMSE_relative.median()<=-.05),
                      relative_A=bool(ready and value.RelErr_A_relative.median()<=0),
                      active_A=bool(ready and value.active_A_RMSE_relative.median()<=.02),
                      bands=bool(ready and value[['GC_RMSE_mid_relative','GC_RMSE_high_relative']].median().le(.05).all()),
                      consistency=bool(ready and value.GC_NRMSE_relative.lt(0).mean()>=2/3),
                      numerical=bool(ready and estimates.spectral_radius.lt(d.q.RADIUS).all()),
                      runtime=bool(ready and estimates.incremental_seconds.median()<
                         .10*pd.read_csv(qrun.SOURCE_P/'downstream_runtime.csv').seconds.median()))
                conditions.append(dict(rho=rho,n=len(value),covered_checkpoints=covered,dimensions=dims,
                                       magnitude_change=magnitude,checks={k:bool(v) for k,v in checks.items()},
                                       passes=all(checks.values())))
            passed=all(row['passes'] for row in conditions)
            if observed:
                dynamic=base.query("method==@label and scenario!='N0'")
                passed=passed and bool(len(dynamic) and dynamic.GC_NRMSE_relative.median()<0)
            results.append(dict(family=family,policy=policy,conditions=conditions,passes=passed))
            if passed:
                eligible.setdefault(family,[]).append(policy)
    return dict(eligible=eligible,details=results),base


def reports(root,records,truth,observed,true_pairs,gate,practical):
    tables={}
    for key,name in FILES.items():
        frame=pd.DataFrame([row for case in records for row in case['rows'][key]])
        tables[key]=frame
        atomic_csv(frame if len(frame) else [dict(status='UNASSESSED_BY_GATE')],root/f'{name}.csv')
    geometry=tables['geometry']
    primary=geometry.query("phase=='TRUE' and family==@PRIMARY and rho==0.95")
    relative_only=int(primary.loc[primary.partition=='RELATIVE_ONLY_REJECTION','dimensions'].sum())
    if relative_only!=91 or int(primary.positive.sum())!=120:
        raise ArithmeticError('Expected the archived 91 relative-only rejections and 120 positive dimensions')
    edge=tables['edges']
    rejected=edge[edge.partition=='RELATIVE_ONLY_REJECTION'].copy()
    atomic_csv(rejected,root/'previously_rejected_dimension_results.csv')
    atomic_csv(edge.query("category=='false_protected'").assign(amplified=lambda x:x.accepted>x.baseline),
               root/'false_protected_amplification.csv')
    guard=tables['guards']
    grouped=guard.groupby(['phase','family','rho','partition','policy','eligible','rejection'],dropna=False).dimensions.sum()
    atomic_csv(grouped.reset_index(),root/'guard_rejection_breakdown.csv')
    summary=[]
    for cols in (['method','rho'],['method','scenario'],['method','window_end']):
        summary.extend(qrun.summarize(true_pairs,cols,['GC_NRMSE_relative','GC_AUPRC','protected_amplitude_RMSE_relative',
                          'inactive_direct_GC_SSE_relative','RelErr_A_relative']))
    atomic_csv(summary,root/'true_state_effect_summary.csv')
    joined=edge[edge.policy=='RAW'].merge(tables['sandwich'],on=[*KEY,'phase','family','target','source','partition'])
    model=tables['model']
    joined=joined.merge(model[[*KEY,'phase','family','target','source','SE_Q_est','SE_Q_true']],
                        on=[*KEY,'phase','family','target','source'],how='left')
    atomic_csv(joined,root/'information_recovery_relationship.csv')
    reliability=[]
    for (phase,rho,family,category),part in joined.groupby(['phase','rho','family','category']):
        for metric in ('SE','SE_Q_est','coordinate_curvature','relative_coordinate'):
            pair=part[[metric,'absolute_error']].dropna()
            if len(pair)>2 and pair[metric].nunique()>1:
                reliability.append(dict(phase=phase,rho=rho,family=family,category=category,measure=metric,
                                        n=len(pair),spearman=spearmanr(pair[metric],pair.absolute_error).statistic))
    atomic_csv(reliability,root/'uncertainty_reliability_analysis.csv')
    figures(root,tables,truth,observed,joined)
    report(root,gate,practical,tables,true_pairs)


def figures(root,tables,truth,observed,joined):
    plot(root,'guard_recovery',tables['edges'].query("family==@PRIMARY and category=='protected_active'"),
         'policy',['absolute_error','baseline_absolute_error'])
    plot(root,'implied_contamination',tables['implied'].query("family==@PRIMARY").assign(magnitude=lambda x:abs(x.delta)),
         'component',['magnitude'])
    selected=truth if observed.empty else observed
    for rho,rows in selected.groupby('rho'):
        plot(root,f'GC_recovery_{rho}',rows,'method',['GC_NRMSE','GC_AUPRC','inactive_direct_GC_SSE'])
    for rho,rows in tables['frequency'].groupby('rho'):
        keep=['BASE',PRIMARY+'-REL-GUARD',PRIMARY+'-NO-REL',PRIMARY+'-PREC-GUARD']
        plot(root,f'frequency_{rho}',rows[rows.method.isin(keep)],'method',['GC_RMSE'],'index')
    costs=selected.dropna(subset=['incremental_seconds']) if 'incremental_seconds' in selected else pd.DataFrame()
    if len(costs):
        plot(root,'accuracy_runtime',costs,'method',['GC_NRMSE','GC_AUPRC'],'incremental_seconds')
    import matplotlib.pyplot as plt

    def save(fig,name):
        fig.savefig(root/'figures'/f'{name}.png',dpi=220,facecolor='white')
        plt.close(fig)
    geom=tables['geometry'].query("family==@PRIMARY and phase=='TRUE'")
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,(rho,sub) in zip(axes,geom.groupby('rho')):
        for label,group in sub.groupby('partition'):
            ax.scatter(group.minimum,group.relative_min,label=label.replace('_',' ').lower(),s=17,alpha=.65)
        ax.axhline(.05,color='gray',ls=':',label='relative guard')
        ax.set(xlabel='Minimum absolute curvature',ylabel='Minimum retained curvature',title=f'ρ = {rho:g}')
        ax.legend(fontsize=7)
    save(fig,'absolute_vs_relative')
    frame=joined.query("family==@PRIMARY and phase=='TRUE'")
    fig,axes=plt.subplots(2,4,figsize=(13,6),layout='constrained')
    for i,(rho,sub) in enumerate(frame.groupby('rho')):
        for j,metric in enumerate(('relative_coordinate','coordinate_curvature','SE_Q_est','SE')):
            ax=axes[i,j]
            for label,part in sub.groupby('partition'):
                ax.scatter(part[metric],part.absolute_error,s=11,alpha=.5,label=label.replace('_',' ').lower())
            ax.set(xlabel=metric.replace('_',' '),ylabel='Raw amplitude error',title=f'ρ = {rho:g}')
    save(fig,'uncertainty_and_error')
    plot(root,'amplitude_accuracy_by_support',tables['edges'].query("family==@PRIMARY and policy=='NO-REL'"),
         'category',['absolute_error','accepted','true'])


def report(root,gate,practical,tables,pairs):
    guard=tables['geometry'].query("family==@PRIMARY and phase=='TRUE'")
    counts=guard.groupby(['rho','partition']).agg(dimensions=('dimensions','sum'),
                                                  median_minimum=('minimum','median'))
    focus=pairs[pairs.family.eq(PRIMARY)] if 'family' in pairs else pairs[pairs.method.str.startswith(PRIMARY+'-')]
    cols=['GC_NRMSE_relative','GC_AUPRC','protected_amplitude_RMSE_relative','inactive_direct_GC_SSE_relative']
    outcome=focus.groupby(['rho','method'])[cols].median()
    u=tables['model'].query("family==@PRIMARY and phase=='TRUE'").merge(
      tables['sandwich'][[*KEY,'phase','family','target','source','SE']],on=[*KEY,'phase','family','target','source'])
    uncertainty=u.groupby(['rho','partition'])[['SE_Q_est','SE_Q_true','SE']].median()
    diagnostics=pd.DataFrame([dict(family=result['family'],policy=result['policy'],**condition)
               for result in gate['details'] for condition in result['conditions']])
    label='NO-PRACTICAL-IMPROVEMENT' if not practical.get('deployment_eligible') else 'PILOT-PROMISING-INDEPENDENT-CONFIRMATION-REQUIRED'
    lines=['# Experiment 41T',f'**{label}**',
           '## Original information rejections',counts.to_string(),
           'Positive full-rank moments and low condition numbers do not establish statistical precision. Scalar rows have condition number one.',
           '## Protected recovery and inactive leakage',outcome.to_string(),
           'Negative errors indicate improvement. Hybrid effects are conditional GC comparisons and cannot be added.',
           '## Model-based and HAC standard errors',uncertainty.to_string(),
           'The model-based covariance holds the design fixed. HAC uses the unanchored profiled residual score and a fixed bandwidth of 21. '
           'Neither accounts for selection of support or directions. Oracle innovation terms are one realized perturbation, rather than sampling variability.',
           '## True-state and observation gates',diagnostics.to_string(index=False),json.dumps(practical,indent=2,default=str)]
    if not gate['eligible']:
        lines.append('The observation-based stage and 32-draw conditional noise study were deferred because no policy cleared true-state feasibility. '
                     'Numerical checks of the exact time-indexed measurement correction were completed using dense references.')
    lines.append('These windows share one simulated network. Retain Rank-EWMA-080 unless a practical estimator clears the full paired gate. '
                 'Assess whether high-error edges track score uncertainty before designing another guard.')
    qrun.save_text(root/'scientific_report.md','\n\n'.join(lines)+'\n')


def documentation(root):
    qrun.save_text(root/'README.md','Run python -u -m experiments.experiment_41t --through-stage replication --workers 3 --resume. '
                    'Stages are validation, true-state, observation and replication. No stage launches Full VB.\n')
    qrun.save_text(root/'historical_method_audit.md',"""# Historical method audit

41A–41C studied sparse geometry and posterior-aware restricted estimation. The condition number of a scalar row carries no information about its absolute precision. Earlier FWL and profile experiments established that nuisance removal can sacrifice information. 41R calibrated projected noise-corrected geometry and covariance sensitivity. 41S supplied restricted nuisance directions, exact temporal covariance correction, archived relative-guard arrays, and fixed-background score decomposition.

41T reuses the 41S objective and guards. Its comparison drops the relative-curvature floor or replaces it with HAC standard errors in amplitude units. Earlier posterior covariance and LRVB experiments targeted full-model posterior uncertainty. The low-dimensional sandwich here targets profiled moments and does not repeat a posterior covariance estimation procedure.
""")
    qrun.save_text(root/'methodology.md',"""# 41T methodology

Moments are unnormalized sums over the archived 995 transitions. Model covariance is Q times the inverse amplitude information, used via Cholesky solves. A true-Q version is diagnostic. Sandwich scores are computed at the unconstrained profiled optimum after nuisance elimination, centered in time, and evaluated with Bartlett bandwidths 10, 21 and 40. The 21-transition bandwidth is fixed for decision-making.

The temporal correction uses diag(M P M) for paired lag shifts P. It evaluates the diagonal from low-rank products. The lag-response and lag-Gram parts sum to their original 41S corrections. Actual observed noise, stochastic lag regressors and fitted support create dependence that is not covered by fixed-design conditional standard errors.

NO-REL retains all 41S guards except relative curvature. PREC-GUARD also requires finite HAC uncertainty below half the median nonzero protected amplitude, with whole-row rejection. Observed scores use estimated Q and R. Joint eta is recomputed at the bounded amplitude and follows the inherited nuisance correction bounds. A candidate with no eligible dimensions does not qualify. RAW and hybrid variants are diagnostic only.

The optional conditional measurement study uses the four registered targets and 32 deterministic independent noise draws per target. It compares raw and anchored corrections with NO-REL and PREC-GUARD acceptance, using fixed coefficients. It does not represent end-to-end uncertainty.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=('validation','true-state','observation','replication'),default='replication')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--skip-noise-perturbations',action='store_true')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use a positive worker count')
    root=r.s.g.A.native(args.results_dir)
    config,cohort=setup(root)
    digest=r.s.g.A.configuration_digest(config)
    workers=min(args.workers,3,psutil.cpu_count(logical=False) or 1,max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.5)))
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())!=config):
            parser.error('Resume requires the frozen 41T configuration')
        atomic_json(config,manifest)
        atomic_json(config['implementation_41t'],root/'implementation_manifest.json')
        documentation(root)
        stage='validation'
        try:
            def status(state,**extra):
                atomic_json(dict(status=state,stage=stage,digest=digest,**extra),root/'terminal_status.json')
            status('RUNNING')
            checks=validate()
            atomic_csv(checks,root/'numerical_validation.csv')
            atomic_csv([dict(meta,baseline=entry['artifact'],geometry_41s=qrun.token(meta)+'_TRUE',
                           precision_sha256=entry['precision_sha256']) for meta,entry in cohort],
                       root/'artifact_reuse_manifest.csv')
            if args.through_stage!='validation':
                stage='true-state'
                status('RUNNING')
                records=panel(root,digest,config,cohort,'TRUE',{},workers)
                true=pd.DataFrame([row for record in records for row in record['recovery']])
                atomic_csv(true,root/'true_state_recovery.csv')
                gate,pairs=gates(true)
                atomic_json(gate,root/'true_state_gate_decision.json')
                atomic_csv(pd.concat([pairs,s.paired(true,'DC-TRUE')],ignore_index=True),root/'true_state_paired_effects.csv')
                observed=pd.DataFrame()
                practical=dict(status='DEFERRED_BY_TRUE_STATE_GATE')
                replication=dict(status='DEFERRED_BY_GATE')
                noise_status='DEFERRED_BY_TRUE_STATE_GATE'
                if gate['eligible'] and args.through_stage in ('observation','replication'):
                    stage='observation'
                    status('RUNNING')
                    obs=panel(root,digest,config,cohort,'OBS',gate['eligible'],workers)
                    records.extend(obs)
                    observed=pd.DataFrame([row for record in obs for row in record['recovery']])
                    practical,obs_pairs=gates(observed,True)
                    practical['deployment_eligible']={family:[p for p in policies if p=='PREC-GUARD']
                           for family,policies in practical['eligible'].items() if 'PREC-GUARD' in policies}
                    practical['status']='COMPLETE'
                    atomic_csv(observed,root/'observation_based_recovery.csv')
                    atomic_csv(obs_pairs,root/'practical_paired_effects.csv')
                    atomic_csv(observed.dropna(subset=['incremental_seconds']),root/'accuracy_runtime_pareto.csv')
                    if practical['deployment_eligible']:
                        replication=dict(status='PILOT-PROMISING-INDEPENDENT-CONFIRMATION-REQUIRED')
                    if not args.skip_noise_perturbations:
                        stage='conditional-noise'
                        status('RUNNING')
                        family=PRIMARY if PRIMARY in gate['eligible'] else next(iter(gate['eligible']))
                        noise=[]
                        for m,e in cohort:
                            if (m['scenario'],m['window_end']) not in (('N0',6000),('N2-08',11000)):
                                continue
                            sample=unit(root,digest,qrun.token(m)+'_NOISE_'+family,
                                        lambda:noise_experiment(root,digest,config,m,e,family))
                            noise.extend(sample)
                        draws=pd.DataFrame(noise)
                        atomic_csv(draws,root/'measurement_noise_perturbation_results.csv')
                        summary=draws.groupby(KEY+['family','policy','target','source']).agg(
                             raw_SD=('raw','std'),anchored_SD=('anchored','std'),accepted_SD=('accepted','std'),
                             empirical_raw_mean=('raw','mean'),acceptance=('eligible','mean')).reset_index()
                        true_amp=table_true_edges(records).query("phase=='TRUE' and policy=='RAW'").copy()
                        true_amp['true_state_delta']=true_amp.estimated_signed_amplitude-true_amp.baseline
                        summary=summary.merge(true_amp[KEY+['family','target','source','true_state_delta']],
                            on=KEY+['family','target','source'],how='left',validate='many_to_one')
                        summary['noise_bias_vs_true_state']=summary.empirical_raw_mean-summary.true_state_delta
                        atomic_csv(summary,root/'conditional_noise_summary.csv')
                        plot(root,'measurement_noise_variability',summary,'rho',['raw_SD','anchored_SD','accepted_SD'])
                        noise_status='COMPLETE'
                    else:
                        noise_status='SKIPPED_BY_REQUEST'
                elif gate['eligible']:
                    practical=dict(status='NOT_REQUESTED')
                    replication=dict(status='NOT_REQUESTED')
                    noise_status='NOT_REQUESTED'
                if observed.empty:
                    for name in ('observation_based_recovery','practical_paired_effects','accuracy_runtime_pareto'):
                        atomic_csv([dict(status=practical['status'])],root/f'{name}.csv')
                if noise_status!='COMPLETE':
                    atomic_csv([dict(status=noise_status)],root/'measurement_noise_perturbation_results.csv')
                atomic_json(practical,root/'practical_gate_decision.json')
                atomic_json(replication,root/'replication_status.json')
                reports(root,records,true,observed,pairs,gate,practical)
                manifests=[pd.read_csv(path).assign(stage=path.parent.name) for path in root.glob('*/run_manifest.csv')]
                atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
            unchanged=all(r.s.g.A.file_hash(Path(p))==h for p,h in config['history_41t'].items())
            atomic_json(dict(unchanged=unchanged,files=len(config['history_41t'])),root/'historical_noninterference.json')
            if not unchanged:
                raise ValueError('Historical inputs changed')
            status('COMPLETED',requested_stage=args.through_stage)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


def table_true_edges(records):
    return pd.DataFrame([row for record in records for row in record['rows']['edges']])


if __name__=='__main__':
    main()
