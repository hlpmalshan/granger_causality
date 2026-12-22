"""Joint protected-ray updates, calibration targets and spectral diagnostics."""
from time import perf_counter

import numpy as np

from experiments.experiment_41y import panel
from experiments.experiment_41x import study as x
from src.stats import fusion_risk41y as risk
from src.utils.qshrink38_io import unit

w,u,r,d,qrun=x.w,x.u,x.r,x.d,x.qrun
REF=(x.POST,x.GLS,'FUSE-FIXED-41W','FUSE-JOINT-PSD-0.20','SCORE-FUSE-FIXED-0.10','SCORE-FUSE-FIXED-0.20',
     'SCORE-FUSE-SUPPORT-GATED','PROJECTED-EWMA-FIXED','PROJECTED-41W-CHANGE-AWARE')
COMBINED=('PROJECTED-SUPPORT-GATED','PROJECTED-SUPPORT-RELIABILITY','PROJECTED-LOCAL-POOLED-MIX','DYNAMIC-SUBSPACE-CHANGE-AWARE')
LEARNED={'RISK-DELTA-FUSE':('linear_correction','DELTA-FUSE',False),
         'RISK-SCORE-FUSE':('linear_correction','SCORE-FUSE-FIXED',False),
         'PROJECTED-BIAS-AWARE':('linear_combined','SCORE-FUSE-FIXED',False),
         'PROJECTED-BIAS-AWARE-RELIABILITY':('linear_combined','SCORE-FUSE-FIXED',True),
         'PROJECTED-AMPLITUDE-RISK':('linear_amplitude','SCORE-FUSE-FIXED',True),
         'PROJECTED-INACTIVE-RISK':('linear_inactive','SCORE-FUSE-FIXED',True),
         'PROJECTED-SPECTRAL-RISK':('linear_spectral','SCORE-FUSE-FIXED',True),
         'PROJECTED-COEFFICIENT-SPECTRAL':('linear_composite','SCORE-FUSE-FIXED',True),
         'PROJECTED-LOGISTIC':('logistic_correction','SCORE-FUSE-FIXED',True),
         'PROJECTED-PIECEWISE':('piecewise_correction','SCORE-FUSE-FIXED',True),
         'PROJECTED-RISK-FIXED-FALLBACK':('linear_combined','SCORE-FUSE-FIXED',True),
         'PROJECTED-RISK-POST-FALLBACK':('linear_combined','SCORE-FUSE-FIXED',True)}
SPEC_COLUMNS=('spectral_low','spectral_mid','spectral_high')


def pooled(rows,key='PROJECTED-41W-CHANGE-AWARE'):
    return {i:dict(row,O=row['pools'][key][0]) for i,row in rows.items()}


def feature_rows(a,rows,rank,obs_C,obs_R,input_series,sensitivity=None):
    """Observables only. No truth, ideal latent scores or partition labels enter."""
    v=a[1:]; previous=a[:-1]
    rho=float(np.vdot(v,previous)/max(np.vdot(previous,previous),1e-30))
    observable=np.diag(obs_C.T@np.linalg.solve(obs_R,obs_C))
    answer={}
    for i,row in rows.items():
        P=row['P']; O=row['O']; memory,ess=row['pools']['PROJECTED-41W-CHANGE-AWARE']
        sp,sl,sm=(M[:-1,-1] for M in (P,O,memory))
        H=P[:-1,:-1]
        old=row['old']
        curvature=np.maximum(np.diag(H),1e-12)
        scale=np.sqrt(curvature)
        delta=sm-sp
        robust=np.clip(sp/(curvature+.05*np.trace(H)/len(sp)),-.75*old,2*old)
        angle=sp@sm/max(np.linalg.norm(sp)*np.linalg.norm(sm),1e-30)
        result=[]
        for j,source in enumerate(row['sources']):
            key=(i,int(source))
            band=sensitivity[key]['norm'] if sensitivity is not None else (0.,0.,0.)
            result.append(dict(selection_frequency=row['confidence'][j],rank_memory=rank[i,source],
                relative_magnitude=old[j]/max(np.median(old),1e-30),support_entry=float(row['confidence'][j]==0),
                posterior_score=sp[j]/scale[j],local_score=sl[j]/scale[j],pooled_score=sm[j]/scale[j],
                disagreement=delta[j]/max(abs(sp[j])+abs(sm[j]),1e-12),score_agreement=float(sp[j]*sm[j]>=0),row_cosine=angle,
                posterior_variance=np.log1p(max(row['pv'][j],0.)),observation_variance=np.log1p(max(row['ov'][j],0.)),
                paired_covariance=np.arcsinh(row['cov'][j]),disagreement_snr=min(row['snr'][j],100.),
                effective_transitions=ess,curvature=np.log(curvature[j]),condition=np.log1p(min(np.linalg.cond(H),1e12)),
                nuisance_leakage=np.log1p(row['leakage']),observability=observable[source],
                persistence=row['direction_consistency'][j],compatibility=row['compatibility'][j],
                change=1-row['temporal'][-1][2] if row['temporal'] else 0.,input_persistence=rho,
                reference_delta=robust[j],stability_margin=float(input_series),**dict(zip(SPEC_COLUMNS,band))))
        answer[i]=result
    return answer


def features(bundle,rows,sensitivity=None):
    c=bundle['c']
    trial=c['data']['trials'][0]['observed']
    return feature_rows(trial['u'],rows,bundle['rank'],trial['C'],trial['R'],
                        d.q.RADIUS-d.q.var_companion_spectral_radius(c['A']),sensitivity)


def learned_update(c,rows,observable,model,kind='SCORE-FUSE-FIXED',guard=False,fallback='posterior'):
    """Reproducible inference entry point, with no evaluation labels required."""
    output={i:risk.predict(model,observable[i],guard) for i in rows}
    weights={i:values['weights'].copy() for i,values in output.items()}
    if fallback=='fixed':
        for i,values in output.items():
            weights[i][values['out_of_domain']]=.10
    return x.update(c,pooled(rows),'LEARNED',kind,0.,weights),output


def combined(c,rows,name):
    if name=='DYNAMIC-SUBSPACE-CHANGE-AWARE':
        return x.update(c,rows,'PROJECTED-EWMA-CHANGE-AWARE','SCORE-FUSE-FIXED',.20)
    projected=pooled(rows)
    weights={i:row['weights'][x.ADAPT[1]].copy() for i,row in rows.items()}
    for target,row in rows.items():
        last=row['temporal'][-1][2] if row['temporal'] else 1.
        if name=='PROJECTED-SUPPORT-RELIABILITY':
            weights[target]*=np.sqrt(row['compatibility']*last)*(.5+.5*row['direction_consistency'])
        if name=='PROJECTED-LOCAL-POOLED-MIX':
            fraction=float(last*np.median(row['compatibility']))
            projected[target]=dict(projected[target],O=(1-fraction)*row['O']+fraction*projected[target]['O'])
    return x.update(c,projected,name,'SCORE-FUSE-FIXED',0.,weights)


def archive_style(c,bundle,case,name):
    post,obs,rows=case['post'],case['obs'],case['projected']
    if name in REF[:4]:
        noise=w.f.projected_noise(c['F'],bundle['gls']['V'])
        if name==x.POST:
            matrix,robust,alpha=post,None,0.
        elif name==x.GLS:
            matrix,robust,alpha=obs,[obs+.1*noise,obs-.1*noise],1.
        elif name=='FUSE-FIXED-41W':
            cap=w.f.psd_cap(post,obs,1e-10*max(1.,np.linalg.norm(post,2)))
            matrix,alpha,_=w.f.fused(post,obs,.20,'FUSE-PSD-CAP',cap)
            robust=None
        else:
            matrix,alpha,_=w.f.fused(post,obs,.20,'FUSE-JOINT-PSD')
            robust=None
        A,edge,gamma,radius=w.correct(c,matrix,robust)
        return A,[dict(row,alpha=alpha) for row in edge],[],gamma,radius
    specs={name:(kind,alpha) for name,kind,alpha in x.options()}
    if name in specs:
        kind,alpha=specs[name]
        return x.update(c,rows,name,kind,alpha)
    return combined(c,rows,name)


def spectral(root,digest,config,bundle):
    c=bundle['c']; token=qrun.token(c['meta'])
    def calculate():
        A=c['A']; q=c['data']['param']['Q']
        spectral=lambda a:r.s.g.A.spectra(dict(A=a,Q=q),config)
        base=spectral(A)
        out={}
        for i,(sources,D,_) in c['dirs'].items():
            for j,source in enumerate(sources):
                delta=np.zeros_like(A); delta[:,i]=D[:,j].reshape(5,20)
                h=1e-5
                if any(d.q.var_companion_spectral_radius(A+sign*h*delta)>=d.q.RADIUS for sign in (-1.,1.)):
                    raise ArithmeticError('No stable symmetric spectral perturbation for protected ray')
                derivative=(spectral(A+h*delta)-spectral(A-h*delta))/(2*h)
                discrepancy=np.nan
                if not out:
                    half=(spectral(A+.5*h*delta)-spectral(A-.5*h*delta))/h
                    discrepancy=u.relative(derivative,half)
                    if discrepancy>5e-3:
                        raise ArithmeticError('Spectral GC finite differences did not agree')
                norms=[float(np.linalg.norm(part[:,d.q.OFF])) for part in np.array_split(derivative,3)]
                out[i,int(source)]=dict(derivative=derivative,norm=norms,step=h,check_error=discrepancy)
        return dict(base=base,edges=out)
    return unit(root,digest,token+'_spectral',calculate)


def correction_targets(bundle,case,sensitivity):
    c=bundle['c']; rows=case['projected']; moment=pooled(rows)
    obs=features(bundle,rows,sensitivity['edges'])
    ends=x.risk_endpoints(moment)
    ideal={(row['target'],row['source']):row for row in bundle['oracle']}
    output=[]
    if c['meta']['partition']!='TRAIN':
        raise ValueError('Risk targets may only be constructed on TRAIN networks')
    for i,row in rows.items():
        for j,source in enumerate(row['sources']):
            dp,do=ends[i][j]
            if not np.isfinite(dp+do):
                continue
            ref=ideal[i,source]['accepted_delta']
            ref_amp=np.linalg.norm(c['data']['truth']['A'][:,i,source])-row['old'][j]
            change=do-dp
            derivative=sensitivity['edges'][i,int(source)]['derivative']
            high=np.array_split(derivative,3)[-1][:,d.q.OFF]
            offset=np.array_split(sensitivity['base']-c['data']['true_gc'],3)[-1][:,d.q.OFF]+dp*high
            output.append(dict(seed=c['meta']['seed'],rho=c['meta']['rho'],scenario=c['meta']['scenario'],
                window_end=c['meta']['window_end'],draw=case.get('draw',-1),target=i,source=int(source),features=obs[i][j],
                moment=(dp-ref)*change,amplitude=(dp-ref_amp)*change,energy=change**2,
                inactive=bool(ref_amp+row['old'][j]<=1e-12),
                spectral_moment=float(np.mean(offset*high)*change),spectral_energy=float(np.mean(high**2)*change**2)))
    return output


def oracle_weights(bundle,cases):
    assert len(cases)==32
    c=bundle['c']
    training=[x.risk_endpoints(z['projected']) for z in cases[:16]]
    reference={(edge['target'],edge['source']):edge['accepted_delta'] for edge in bundle['oracle']}
    answer={name:{} for name in x.ORACLES}
    for i,(sources,_,amp) in c['dirs'].items():
        values=np.stack([row[i] for row in training])
        ideal=np.array([reference[i,s] for s in sources])
        magnitude=np.linalg.norm(c['data']['truth']['A'][:,i,sources],axis=0)
        for name,target in ((x.ORACLES[1],ideal),(x.ORACLES[2],magnitude-amp),(x.ORACLES[3],ideal)):
            answer[name][i]=x.f.risk_weights(values[:,:,0],values[:,:,1],np.broadcast_to(target,values.shape[:2]))
        answer[x.ORACLES[0]][i]=.20*(magnitude>0)
    return answer


def evaluate(config,bundle,case,methods,models=None,sensitivity=None,oracle=None):
    c=bundle['c']; truth=c['data']['truth']['A']; magni=np.linalg.norm(truth,axis=0)
    refs={(a['target'],a['source']):a for a in bundle['oracle']}
    rows=case['projected']; draw=case.get('draw',-1)
    tag=dict(c['meta'],draw=draw,phase=bundle['phase'])
    scores=[]; metrics=[]; frequency=[]; arrays={}; fitted={}; support=[]
    obs=features(bundle,rows,None if sensitivity is None else sensitivity['edges']) if models else None
    tracking={}
    if draw==-1 and 'history_blend' in bundle:
        actual=np.abs(np.diff(bundle['history_blend']))>.05
        alarms=np.array([[value[2]<1. for value in row['temporal']] for row in rows.values()])
        events=np.flatnonzero(actual)
        delays=[]
        if len(events):
            for detected in alarms:
                after=np.flatnonzero(detected & (np.arange(len(detected))>=events[0]))
                if len(after):
                    delays.append(1000*(after[0]-events[0]))
        tracking=dict(projected_false_alarms=int(np.sum(alarms&~actual)),projected_missed_changes=int(np.sum(~alarms&actual)),
                      projected_alarm_delay_samples=np.median(delays) if delays else np.nan,
                      mean_pooled_effective_transitions=np.mean([z['pools']['PROJECTED-41W-CHANGE-AWARE'][1] for z in rows.values()]),
                      scope_change='RETROSPECTIVE_TARGET_COORDINATES')
    for name in methods:
        began=perf_counter()
        predictions={}
        if name=='BASE' or name=='NO-ADDITIONAL-CORRECTION':
            A,edges,gamma=c['A'],[],0.
        elif name in x.ORACLES:
            kind='SCORE-FUSE-FIXED' if name==x.ORACLES[3] else 'DELTA-FUSE'
            A,edges,_,gamma,_=x.update(c,rows,name,kind,0.,oracle[name])
        elif models and name in models:
            model,kind,guard=models[name]
            (A,edges,_,gamma,_),predictions=learned_update(c,rows,obs,model,kind,guard,
                          'fixed' if name=='PROJECTED-RISK-FIXED-FALLBACK' else 'posterior')
        else:
            A,edges,_,gamma,_=archive_style(c,bundle,case,name)
        key=A.tobytes()
        if key not in fitted:
            fitted[key]=x.evaluate_A(c,A,config)
        result,gc=fitted[key]
        if draw==-1:
            arrays[name]=A
            frequency.extend(dict(value,partition=tag['partition']) for value in r.spectra_rows(c['meta'],name,gc,c['data']['true_gc']))
            for label,mask in x.support_masks(c,magni>0):
                if mask.any():
                    support.append(dict(tag,method=name,category=label,groups=int(mask.sum()),
                        A_RMSE=np.sqrt(np.mean((A[:,mask]-truth[:,mask])**2)),
                        GC_RMSE=np.sqrt(np.mean((gc[:,mask]-c['data']['true_gc'][:,mask])**2))))
        summary=dict(tag,method=name,gamma=gamma,coverage=sum(edge['eligible'] for edge in edges),
                     seconds=perf_counter()-began,**result)
        if draw==-1:
            summary.update(tracking)
            for label,mask in [('emerging',bundle['emerging']),('obsolete',bundle['obsolete'])]:
                summary[label+'_A_RMSE']=np.sqrt(np.mean((A[:,mask]-truth[:,mask])**2)) if mask.any() else np.nan
                summary[label+'_GC_RMSE']=np.sqrt(np.mean((gc[:,mask]-c['data']['true_gc'][:,mask])**2)) if mask.any() else np.nan
        metrics.append(summary)
        for edge in edges:
            i,j=edge['target'],edge['source']; reference=refs[i,j]
            idx=int(np.flatnonzero(rows[i]['sources']==j)[0]); pred=predictions.get(i)
            out=dict(tag,method=name,gamma=gamma,**edge,oracle_score=reference['score'],oracle_raw=reference['raw_delta'],
                     oracle_bounded=reference['bounded_delta'],oracle_accepted=reference['accepted_delta'],true_amplitude=magni[i,j],
                     active=bool(magni[i,j]>0))
            if pred is not None:
                out.update(out_of_domain=bool(pred['out_of_domain'][idx]),predicted_reduction=pred['predicted_reduction'][idx])
            scores.append(out)
    return dict(edges=scores,recovery=metrics,frequency=frequency,arrays=arrays,support=support)


def component_oracles(config,bundle,A):
    c=bundle['c']; truth=c['data']['truth']['A']; active=np.linalg.norm(truth,axis=0)>0
    protected=c['protected']; off=d.q.OFF
    mag=np.linalg.norm(A,axis=0); true_mag=np.linalg.norm(truth,axis=0)
    rays=protected&active&(mag>0)
    false=protected&off&~active
    missed=off&active&~protected
    amp=A.copy(); amp[:,rays]*=true_mag[rays]/mag[rays]
    direction=A.copy(); direction[:,rays]=truth[:,rays]*(mag[rays]/true_mag[rays])
    suppression=A.copy(); suppression[:,false]=0.
    rescue=A.copy(); rescue[:,missed]=truth[:,missed]
    support=suppression.copy(); support[:,missed]=truth[:,missed]
    both=A.copy(); both[:,protected]=truth[:,protected]
    self_truth=A.copy(); self_truth[:,~off]=truth[:,~off]
    full=support.copy(); full[:,protected]=truth[:,protected]
    candidates={'REFERENCE':A,'ORACLE-PROTECTED-AMPLITUDE':amp,'ORACLE-PROTECTED-DIRECTION':direction,
          'ORACLE-FALSE-PROTECTED-SUPPRESSION':suppression,'ORACLE-MISSED-ACTIVE-RESCUE':rescue,
          'ORACLE-SUPPORT':support,'ORACLE-PROTECTED-COEFFICIENTS':both,'ORACLE-SELF-DYNAMICS':self_truth,
          'ORACLE-COMBINED-CROSS':full}
    result=[]
    for method,arr in candidates.items():
        radius=d.q.var_companion_spectral_radius(arr)
        meta=dict(c['meta'],method=method,raw_spectral_radius=radius,generator_radius=d.q.var_companion_spectral_radius(A))
        if radius>=d.q.RADIUS:
            result.append(dict(meta,status='UNSTABLE_RAW_ORACLE'))
        else:
            row,_=x.evaluate_A(c,arr,config)
            result.append(dict(meta,**row))
    return result


def calibration(labels):
    records=labels.to_dict('records')
    feats=[row['features'] for row in records]
    network=labels.seed.to_numpy()
    m=labels.moment.to_numpy()
    amp=labels.amplitude.to_numpy()
    energy=labels.energy.to_numpy()
    inactive=labels.inactive.to_numpy(dtype=bool)
    spectral=labels.spectral_moment.to_numpy()
    spec_energy=labels.spectral_energy.to_numpy()
    scale=max(np.mean(energy),1e-12)/max(np.mean(spec_energy),1e-15)
    policies={
        'linear_correction':('linear',m,energy,risk.FULL),
        'linear_amplitude':('linear',amp,energy,risk.FULL),
        'linear_inactive':('linear',m+inactive*amp,energy*(1+inactive),risk.FULL),
        'linear_combined':('linear',.5*(m+amp)+.25*inactive*amp,energy*(1+.25*inactive),risk.FULL),
        'linear_spectral':('linear',m+.25*scale*spectral,energy+.25*scale*spec_energy,risk.FEATURES),
        'linear_composite':('linear',.5*(m+amp)+.25*inactive*amp+.25*scale*spectral,
                               energy*(1+.25*inactive)+.25*scale*spec_energy,risk.FEATURES),
        'logistic_correction':('logistic',m,energy,risk.FULL),
        'piecewise_correction':('piecewise',m,energy,risk.FULL),
    }
    policies.update({f'ablation_{name}':('linear',m,energy,cols) for name,cols in risk.ABLATIONS.items() if name!='full'})
    models={}; cv=[]
    for name,(kind,target,penalty,cols) in policies.items():
        model,folds=risk.train(feats,target,penalty,network,cols,kind)
        models[name]=model
        cv.extend(dict(row,model=name) for row in folds)
    return models,cv,dict(spectral_scale=float(scale),network_count=len(np.unique(network)),MLP='DEFERRED_SIMPLE_MODELS_PILOT')


def response(root,digest,config,bundle,arrays,nomination):
    c=bundle['c']; A=c['A']; token=qrun.token(c['meta'])
    desired=np.linalg.norm(arrays[nomination]-A)
    post=arrays[x.POST]-A
    mask=c['protected']
    amp=np.linalg.norm(A,axis=0)[mask]
    gain=np.linalg.norm(arrays[x.POST],axis=0)[mask]-amp
    limits=np.full_like(gain,np.inf)
    np.divide(np.where(gain>=0,2*amp,.75*amp),abs(gain),out=limits,where=gain!=0)
    multiplier=min(desired/max(np.linalg.norm(post),1e-30),limits.min())
    equal=u.t.accepted(A,np.hstack(A+multiplier*post))[0]
    oracle=A.copy(); truth=c['data']['truth']['A']
    true_mag=np.linalg.norm(truth,axis=0); old_mag=np.linalg.norm(A,axis=0)
    eligible=mask&(true_mag>0)&(old_mag>0)
    oracle[:,eligible]*=true_mag[eligible]/old_mag[eligible]
    arms={'RESPONSE-BASE':A,'RESPONSE-POST':arrays[x.POST],'RESPONSE-FUSE-41W':arrays['FUSE-FIXED-41W'],
          'RESPONSE-PROJECTED-41X':arrays['PROJECTED-41W-CHANGE-AWARE'],'RESPONSE-BIAS-AWARE-41Y':arrays[nomination],
          'RESPONSE-EQUAL-NORM':equal,'RESPONSE-ORACLE':oracle}
    output=[]
    for method,arr in arms.items():
        def compute():
            radius=d.q.var_companion_spectral_radius(arr)
            if radius>=d.q.RADIUS:
                return [dict(c['meta'],method=method,status='UNSTABLE_GENERATOR',spectral_radius=radius)]
            means,scatter=x.posterior(c,arr)
            ll,held=x.observation_metrics(c,arr)
            metrics,_=x.evaluate_A(c,arr,config)
            rows=[]
            for anchor,context in [('original',c),('updated',x.recenter(c,arr))]:
                scores,geometry=w.diagnostics(context,scatter,bundle['latent'])
                G,h=w.pair(bundle['latent'])
                for score,info in zip(scores,geometry):
                    i=score['target']; _,D,_=c['dirs'][i]
                    N,_=x.n.nuisance_basis(context['a'],c['protected'],i,'N1')
                    ref=u.raw_row(G,h,context['a'],i,D,N)[0]['score']
                    rows.append(dict(c['meta'],method=method,anchor=anchor,**score,**metrics,
                        absolute_score_error=score['normalized_error']*np.linalg.norm(ref),ideal_score_norm=np.linalg.norm(ref),
                        curvature_error=info['schur_error'],curvature_eigenvalues=info['eigenvalues'],
                        state_NRMSE=u.relative(means[:,:20],c['data']['trials'][0]['data']['x']),
                        joint_moment_error=u.relative(scatter,bundle['latent']),observed_loglik=ll,held_loglik_per_t=held,
                        equal_norm_error=np.linalg.norm(arr-A)-desired))
            return rows
        output.extend(unit(root,digest,f'{token}_{nomination}_{method}',compute))
    return output
