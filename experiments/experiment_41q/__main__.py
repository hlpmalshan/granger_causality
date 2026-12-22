"""Archive-based coefficient fidelity, oracle localization and gated gain calibration."""
import argparse
import json
from pathlib import Path
from threading import Timer
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy.stats import spearmanr

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41o import downstream, structure
from experiments.experiment_41o.__main__ import dispatch
from experiments.experiment_41o_reduced import historical
from experiments.experiment_41p.__main__ import ROOT as SOURCE_P, PARENT as SOURCE_O
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.stats import coefficient_fidelity41q as q
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

s=q.o
ROOT=Path('results/experiment_41q_coefficient_fidelity')
PRIMARY='RANK-EWMA-080'
KEY=['seed','rho','scenario','window_end']
SCENARIOS=('N0','N2-04','N2-08')
STAGES=('validation','diagnostics','pilot','replication')
METRICS=('GC_NRMSE','GC_AUPRC','true_GC_RMSE','RelErr_A','active_A_RMSE','inactive_A_RMSE','inactive_GC_energy')
FIELDS=dict(edges='edge_coefficient_decomposition',global_error='global_coefficient_error_decomposition',
            oracle='oracle_substitution_results',factorial='oracle_factorial_results',
            interaction='oracle_interaction_effects',attribution='gc_error_attributions',
            frequency='frequency_resolved_gc_errors',stability='oracle_stability_diagnostics',
            categories='protection_conditioned_recovery',temporal='temporal_edge_class_recovery',
            geometry='posterior_geometry_and_error',uncertainty='posterior_uncertainty_diagnostics',
            trajectory='coefficient_error_trajectory',validation='numerical_validation',
            reproduction='baseline_reproduction',reuse='artifact_reuse_manifest')


def item_for(meta):
    return dict(seed=int(meta['seed']),rho=float(meta['rho']),kind='archived',
                stage='pilot' if int(meta['seed'])==370121 else 'replication')


def load(root,digest,config,meta):
    item=item_for(meta)
    scenario,stop=meta['scenario'],int(meta['window_end'])
    stream,data=downstream.load_target(root,digest,config,item,scenario,stop)
    label=f'{s.g.label(item)}_{scenario}'
    archive=structure.archive_unit(config,label+'_STRUCTURE')
    return stream,data,archive


def open_fit(config,entry,data):
    source,token=(SOURCE_O,config['ref_o']) if entry['reused_41o'] else (SOURCE_P,config['ref_p'])
    result=s.j.i41.required(source,token,entry['artifact'])
    checks=result['checks']
    param=data['param']
    expected=dict(target_y_sha256=data['trials'][0]['manifest']['y_sha256'],target_samples=1000,
                  initial_A_sha256=s.j.array_hash(param['A']),B_sha256=s.j.array_hash(param['Theta'].reshape(20,-1)),
                  Q_sha256=s.j.array_hash(np.diag(param['Q'])))
    if checks!=expected or result['recovery'][0]['termination']!='CONVERGED':
        raise ValueError(f'Archived fit identity or convergence mismatch for {entry["artifact"]}')
    return result


def precision_for(entry,archive,config,meta):
    method=entry['method']
    stop=int(meta['window_end'])
    label=f'{s.g.label(item_for(meta))}_{meta["scenario"]}'
    if method=='UNIFORM-600':
        precision=s.j.uniform(20,600)
    elif method.startswith('FROZEN'):
        precision=s.j.i41.required(SOURCE_P,config['ref_p'],label+'_FROZEN')['maps'][stop,method]['map']
    elif method.startswith('POOL'):
        precision=s.j.i41.required(SOURCE_O,config['ref_o'],label+'_REDUCED')['maps'][stop,method]['map']
    else:
        precision=archive['maps'][stop,s.BASELINES[method]]['map']
    if s.j.array_hash(precision)!=entry['precision_sha256']:
        raise ValueError('Archived precision map hash mismatch')
    if not np.all(np.diag(precision)==1) or np.sum(600-precision[q.OFF])!=(0 if method=='UNIFORM-600' else 6000):
        raise ValueError('Invalid archived protection budget')
    return precision


def category_rows(A,truth,gc,true_gc,info,mask,meta):
    size=int(mask.sum())
    if not size:
        return None
    values=info['estimated_magnitude'][mask]
    errors=info['error'][mask]
    directional=info['cosine'][mask]
    return dict(meta,groups=size,mean_magnitude=values.mean(),median_magnitude=np.median(values),
                A_RMSE=np.sqrt(errors.mean()/5),A_SSE=errors.sum(),A_SSE_per_group=errors.mean(),
                fraction_A_SSE=errors.sum()/max(info['error'].sum(),1e-30),
                magnitude_ratio=np.median(values/np.maximum(info['true_magnitude'][mask],1e-30))
                if np.all(info['active'][mask]) else np.nan,
                cosine_median=np.nanmedian(directional) if np.isfinite(directional).any() else np.nan,
                mean_GC_strength=np.trapezoid(gc[:,mask],axis=0).mean(),
                GC_RMSE=np.sqrt(np.mean((gc[:,mask]-true_gc[:,mask])**2)),
                GC_energy=np.sum(gc[:,mask]**2))


def diagnose(root,digest,config,meta,entries,only_validation=False):
    start=perf_counter()
    stream,data,archive=load(root,digest,config,meta)
    truth=data['truth']['A']
    true_gc=data['true_gc']
    rows={key:[] for key in FIELDS}
    arrays={}
    for entry in entries:
        method=entry['method']
        if only_validation and method!=PRIMARY:
            continue
        m=dict(meta,method=method)
        saved=open_fit(config,entry,data)
        precision=precision_for(entry,archive,config,meta)
        arr=s.vb.unpack(saved['arrays']['a'],5)
        np.testing.assert_array_equal(np.hstack(arr),saved['arrays']['a'])
        np.testing.assert_allclose(saved['arrays']['truth_GC'],true_gc,rtol=1e-8,atol=1e-10)
        base,gc=q.metrics(arr,data,config)
        if gc is None:
            raise ValueError('Archived baseline exceeds requested intervention stability bound')
        for metric in ('A_AUPRC','A_AUROC','GC_AUPRC','GC_AUROC','GC_NRMSE','RelErr_A','GC_TPR_FPR05'):
            expected=saved['recovery'][0][metric]
            observed=base[metric]
            np.testing.assert_allclose(observed,expected,rtol=1e-8,atol=1e-10)
            rows['validation'].append(dict(m,check=metric,residual=abs(observed-expected),rtol=1e-8,atol=1e-10,status='PASS'))
        rows['reproduction'].append(dict(m,**base,iteration=saved['recovery'][0]['iteration']))
        rows['reuse'].append(dict(m,artifact=entry['artifact'],reused_41o=entry['reused_41o'],precision_sha256=entry['precision_sha256'],
                                  **saved['checks']))
        info=q.polar(arr,truth)
        active=info['active']
        protected=q.OFF&(precision<600)
        groups={'protected_active':active&protected,'missed_active':active&~protected,
                'falsely_protected_inactive':q.OFF&~active&protected,
                'correctly_unprotected_inactive':q.OFF&~active&~protected}
        np.testing.assert_array_equal(sum(v.astype(int) for v in groups.values()),q.OFF.astype(int))
        rows['global_error'].append(dict(m,**q.energy(info),unresolved_groups=int((active&~info['valid']).sum()),
                                          **{f'lag_{i+1}_SSE':np.sum((arr[i]-truth[i])**2) for i in range(5)}))
        errors=(arr-truth)
        pairs=np.argwhere(q.OFF)
        edge_class={}
        for label,mask in groups.items():
            row=category_rows(arr,truth,gc,true_gc,info,mask,dict(m,category=label))
            if row:
                rows['categories'].append(row)
            edge_class.update({tuple(pair):label for pair in np.argwhere(mask)})
        _,temporal=structure.truth_classes(stream,int(meta['window_end']))
        for label,mask in temporal.items():
            full=np.zeros_like(q.OFF)
            full[q.OFF]=mask
            for state in (True,False):
                row=category_rows(arr,truth,gc,true_gc,info,full&(protected==state),
                                  dict(m,edge_class=label,protected=state))
                if row:
                    rows['temporal'].append(row)
        for target,source in pairs:
            index=(target,source)
            actual=info['true_magnitude'][index]
            estimated=info['estimated_magnitude'][index]
            denominator=max(actual,1e-30)
            cosine=info['cosine'][index]
            rows['edges'].append(dict(m,target=target,source=source,category=edge_class[index],protected=protected[index],
                 true_magnitude=actual,estimated_magnitude=estimated,magnitude_ratio=estimated/denominator if actual else np.nan,
                 signed_magnitude_bias=estimated-actual,relative_magnitude_error=abs(estimated-actual)/denominator if actual else np.nan,
                 cosine=cosine,angular_error=np.arccos(cosine),magnitude_energy=info['magnitude_energy'][index],
                 directional_energy=info['directional_energy'][index],error=info['error'][index],
                 normalized_error=info['error'][index]/denominator**2 if actual else np.nan,
                 unresolved=bool(active[index] and not info['valid'][index]),
                 sign_agreement=np.mean(np.sign(arr[:,target,source])==np.sign(truth[:,target,source])) if actual else np.nan,
                 **{f'lag_{i+1}_signed_error':errors[i,target,source] for i in range(5)}))
        if method!=PRIMARY:
            continue
        factorial={}
        names={value:key for key,value in q.NAMED.items()}
        for bits in range(16):
            changed=q.substitute(arr,truth,bits,info)
            arrays[bits]=changed
            if bits==0:
                v,curve=base.copy(),gc
                np.testing.assert_array_equal(q.gain_estimate(arr,protected,1.),arr)
            else:
                v,curve=q.metrics(changed,data,config)
            if bits&3==1 and np.any(active&~info['valid']):
                v['status']='INCOMPLETE_ZERO_DIRECTION' if v['status']=='VALID' else v['status']
            factorial[bits]=v
            label=names.get(bits,f'FACTOR-{bits:02d}')
            rows['factorial'].append(dict(m,intervention=label,bits=bits,**v))
            rows['stability'].append(dict(m,intervention=label,spectral_radius=v['spectral_radius'],status=v['status']))
            if bits in names:
                rows['oracle'].append(dict(m,intervention=label,**v))
                if curve is not None:
                    for i,error in enumerate(np.sqrt(np.mean(((curve-true_gc)[:,q.OFF])**2,axis=1))):
                        rows['frequency'].append(dict(m,intervention=label,frequency_index=i,
                                                      omega=np.linspace(0,np.pi,len(curve))[i],GC_RMSE=error))
        np.testing.assert_array_equal(arrays[15],truth)
        phi=info['valid']
        np.testing.assert_allclose(arrays[1][:,phi]/info['true_magnitude'][phi],arr[:,phi]/info['estimated_magnitude'][phi])
        np.testing.assert_allclose(np.linalg.norm(arrays[2][:,active],axis=0),info['estimated_magnitude'][active])
        np.testing.assert_array_equal(arrays[4][:,active|~q.OFF],arr[:,active|~q.OFF])
        np.testing.assert_array_equal(arrays[8][:,q.OFF],arr[:,q.OFF])
        sh,inter=q.attribution(factorial)
        rows['attribution'].extend(dict(m,**r) for r in sh)
        rows['interaction'].extend(dict(m,**r) for r in inter)
        if not sh:
            rows['attribution'].append(dict(m,status='UNASSESSED_INCOMPLETE_OR_UNSTABLE_FACTORIAL'))
        geometry_data(rows,m,data,arr,saved,info,edge_class,archive,config)
    return dict(rows=rows,variants=arrays,seconds=perf_counter()-start)


def geometry_data(rows,meta,data,A,saved,info,classes,archive,config):
    cov=saved['arrays']['cov']
    trial=data['trials'][0]
    b=data['param']['Theta'].reshape(20,-1)
    qdiag=np.diag(data['param']['Q'])
    post=s.g.state_list([trial],b,np.hstack(A),qdiag,cov,True)[0]
    gram=post['stats']['S_XX']
    groups=s.m.l.greedy.columns(5,20)
    coherence,_=s.m.l.geom.block_pairs(gram,groups,s.m.l.greedy.TOL)
    conditional=np.linalg.solve(gram,np.eye(len(gram)))
    item=item_for(meta)
    label=f'{s.g.label(item)}_{meta["scenario"]}'
    stop=int(meta['window_end'])
    prior_ranks=[]
    for j in range(0,stop,1000):
        probe=structure.archive_unit(config,f'{label}_PROBE{j:05d}')
        prior_ranks.append(probe['MAG'])
    accumulated=s.rank_baselines(prior_ranks)[PRIMARY]
    history_sd=np.std([s.m.rank(r) for r in prior_ranks[:-1]],axis=0)
    local=s.m.rank(prior_ranks[-1])
    truth=data['truth']['A']
    for i,(target,source) in enumerate(np.argwhere(q.OFF)):
        ix=groups[source]
        posterior=cov[target][np.ix_(ix,ix)]
        eig=np.linalg.eigvalsh(gram[np.ix_(ix,ix)])
        cond_eigs=np.linalg.eigvalsh(conditional[np.ix_(ix,ix)])
        error=A[:,target,source]-truth[:,target,source]
        se=np.sqrt(np.diag(posterior))
        category=classes[target,source]
        edge=dict(meta,target=target,source=source,category=category,true_magnitude=info['true_magnitude'][target,source])
        rows['geometry'].append(dict(edge,conditional_curvature=1/(qdiag[target]*cond_eigs[-1]),
             min_eigenvalue=eig[0],condition=eig[-1]/eig[0],group_coherence=np.nanmax(coherence[source]),
             covariance_trace=np.trace(posterior),local_rank=local[i],historical_rank=accumulated[i],
             historical_rank_SD=history_sd[i],estimated_magnitude=info['estimated_magnitude'][target,source],
             magnitude_error=abs(info['estimated_magnitude'][target,source]-info['true_magnitude'][target,source]),
             directional_energy=info['directional_energy'][target,source],A_SSE=info['error'][target,source],
             GC_SSE=np.sum((saved['arrays']['GC'][:,target,source]-data['true_gc'][:,target,source])**2)))
        rows['uncertainty'].append(dict(edge,coverage95=np.mean(abs(error)<=1.96*se),mean_interval_width=np.mean(3.92*se),
                                       standardized_RMSE=np.sqrt(np.mean((error/se)**2))))
    for row in saved['trajectory']:
        rows['trajectory'].append(dict(row,**meta,archive='saved Full VB scalar trajectory'))
    for name,arr in [('initial',data['param']['A']),('final',A)]:
        rows['trajectory'].append(dict(meta,archive=name,**q.energy(q.polar(arr,truth))))


def job(root,digest,config,meta,entries):
    return unit(root,digest,token(meta)+'_DIAGNOSTICS',lambda:diagnose(root,digest,config,meta,entries))['seconds']


def token(meta):
    return f'{s.g.label(item_for(meta))}_{meta["scenario"]}_{int(meta["window_end"]):05d}'


def save_text(path,text):
    path.write_text(text,encoding='utf8')


def summarize(frame,group,metrics):
    records=[]
    for keys,part in frame.groupby(group):
        meta=dict(zip(group,keys if isinstance(keys,tuple) else (keys,)))
        for metric in metrics:
            if metric not in part:
                continue
            v=part[metric].dropna()
            if len(v):
                better=v.gt(0) if metric.startswith(('GC_AUPRC','reduction')) else v.lt(0)
                records.append(dict(meta,metric=metric,n=len(v),median=v.median(),IQR=v.quantile(.75)-v.quantile(.25),
                                    fraction_improved=better.mean(),min=v.min(),max=v.max()))
    return records


def effects(frame,label):
    base=frame[frame[label]=='BASE'].set_index(KEY)
    output=[]
    for row in frame.to_dict('records'):
        key=tuple(row[k] for k in KEY)
        ref=base.loc[key]
        if row.get('status')!='VALID' or row[label]=='BASE':
            continue
        result=dict({k:row[k] for k in KEY},**{label:row[label]})
        for metric in (*METRICS,'missed_active_RMSE'):
            if metric not in row:
                continue
            result[metric]=row[metric]-ref[metric]
            result[metric+'_relative']=(row[metric]-ref[metric])/max(abs(ref[metric]),1e-30)
        output.append(result)
    return pd.DataFrame(output)


def select_family(paired,global_error,edges):
    rows=[]
    for intervention in q.NAMED:
        if intervention=='BASE':
            continue
        observed=paired[paired.intervention==intervention]
        reductions=-observed.GC_NRMSE_relative
        qualify=True
        for rho in (0.,.95):
            scores=reductions[observed.rho==rho]
            passed=len(scores)==6 and scores.median()>=.05 and scores.gt(0).mean()>=2/3
            rows.append(dict(intervention=intervention,rho=rho,n=len(scores),median_reduction=scores.median(),
                             fraction_improved=scores.gt(0).mean(),passes=bool(passed)))
            qualify&=passed
        if observed.loc[reductions.gt(0),'scenario'].nunique()<2:
            qualify=False
        for row in rows[-2:]:
            row['eligible_oracle']=bool(qualify)
    primary=global_error[global_error.method==PRIMARY]
    local=edges[edges.method==PRIMARY]
    mag=primary.magnitude.median()
    direction=primary.direction.median()
    leakage=primary.inactive.median()
    attenuation=local[local.category=='protected_active'].magnitude_ratio.median()
    unprotected=local.query("category=='correctly_unprotected_inactive'").groupby(KEY).error.sum().median()
    false=local.query("category=='falsely_protected_inactive'").groupby(KEY).error.sum().median()
    scores={row['intervention']:row['eligible_oracle'] for row in rows}
    singletons=('ORACLE-MAG','ORACLE-DIR','ORACLE-INACTIVE','ORACLE-SELF')
    singleton_score=paired[paired.intervention.isin(singletons)].groupby('intervention').GC_NRMSE_relative.median()
    leading=singleton_score.idxmin() if len(singleton_score) else None
    if scores['ORACLE-MAG'] and leading=='ORACLE-MAG' and mag>direction and attenuation<1.:
        family='A'
    elif scores['ORACLE-INACTIVE'] and leakage>max(mag,direction,primary.self_dynamics.median()) and unprotected>false:
        family='B'
    else:
        family=None
    return dict(family=family,oracle_checks=rows,protected_median_magnitude_ratio=attenuation,
                correctly_unprotected_leakage=unprotected,falsely_protected_leakage=false,
                strongest_singleton=leading,
                criterion='Magnitude must lead singleton GC improvements and active A error; leakage must dominate A error. Both require the two-rho oracle gate and protection evidence.')


def gain_grid(root,digest,config,meta,entry,family,new=False):
    began=perf_counter()
    _,data,archive=load(root,digest,config,meta)
    if new:
        result=s.j.i41.required(root,digest,entry['artifact'])
        if result['recovery'][0]['termination']!='CONVERGED':
            return dict(grid=[],recovery=[],runtime=[dict(meta,status='UNASSESSED_BASELINE_BUDGET_LIMIT')])
    else:
        result=open_fit(config,entry,data)
    a=s.vb.unpack(result['arrays']['a'],5)
    protected=precision_for(entry,archive,config,meta)<600
    eligible=protected&q.OFF
    if family=='B':
        label=f'{s.g.label(item_for(meta))}_{meta["scenario"]}'
        scores=[structure.archive_unit(config,f'{label}_PROBE{i:05d}')['MAG'] for i in range(0,int(meta['window_end']),1000)]
        ranks=s.rank_baselines(scores)
        eligible=q.OFF&~protected
        eligible[q.OFF]&=(ranks['LOCAL-MAG']<=.25)&(ranks[PRIMARY]<=.25)
    trial=data['trials'][0]
    obs=trial['observed']
    param=data['param']
    drive=trial['phi']@param['Theta'].reshape(20,-1).T
    archive_seconds=perf_counter()-began
    started=perf_counter()
    values=[]
    for gain in ((1.,1.05,1.10,1.15,1.25) if family=='A' else (.75,.85,.90,.95,1.)):
        changed=q.gain_estimate(a,eligible,gain)
        np.testing.assert_array_equal(changed[:,~eligible],a[:,~eligible])
        radius=q.var_companion_spectral_radius(changed)
        ll=observed_loglikelihood(obs['y'],drive,changed,obs['C'],param['Q'],obs['R']) if radius<q.RADIUS else -np.inf
        values.append(dict(meta,gain=gain,likelihood=ll,spectral_radius=radius,eligible_groups=int(eligible.sum())))
    base=next(v for v in values if v['gain']==1.)
    tolerance=1e-8*max(1,abs(base['likelihood']))
    best=max(v['likelihood'] for v in values)
    chosen=min((v for v in values if v['likelihood']>=best-tolerance),key=lambda v:(abs(v['gain']-1),v['gain']))
    choice=chosen if best>base['likelihood']+tolerance else base
    scoring=perf_counter()-started
    for row in values:
        row['selected']=row is choice
    started=perf_counter()
    recovery=[]
    for tag,gain in [('BASE',1.),('REFINED',choice['gain'])]:
        arr=q.gain_estimate(a,eligible,gain)
        metrics,_=q.metrics(arr,data,config)
        missed=data['truth']['mask']&~protected&q.OFF
        held=data['trials'][6]
        o=held['observed']
        metrics['heldout_loglik_per_T']=observed_loglikelihood(o['y'],held['phi']@param['Theta'].reshape(20,-1).T,
                                                             arr,o['C'],param['Q'],o['R'])/len(o['y'])
        metrics['missed_active_RMSE']=np.sqrt(np.mean((arr[:,missed]-data['truth']['A'][:,missed])**2)) if missed.any() else 0.
        recovery.append(dict(meta,variant=tag,family=family,gain=gain,**metrics))
    return dict(grid=values,recovery=recovery,runtime=[dict(meta,archive_seconds=archive_seconds,
                selection_seconds=scoring,evaluation_seconds=perf_counter()-started,selected_gain=choice['gain'])])


def pilot_gate(pairs,family):
    by=pairs.groupby('rho').median(numeric_only=True)
    checks=dict(coverage=len(pairs)==12 and len(by)==2,
                GC_NRMSE=bool(len(by)==2 and by.GC_NRMSE_relative.le(-.05).all()),
                GC_AUPRC=bool(len(by)==2 and by.GC_AUPRC.ge(-.02).all()),
                relative_A=bool(len(by)==2 and by.RelErr_A_relative.le(.01).all()),
                active_A=bool(len(by)==2 and by.active_A_RMSE_relative.le(.02).all()),
                inactive_GC=bool(len(by)==2 and by.inactive_GC_energy_relative.le(.01 if family=='A' else 0.).all()),
                dynamic=bool(pairs[pairs.scenario!='N0'].GC_NRMSE_relative.median()<=-.05))
    if family=='B':
        checks['missed_active']=bool(len(by)==2 and by.missed_active_RMSE_relative.le(.02).all())
    return dict(passes=all(checks.values()),checks=checks)


def report_diagnostics(root,records):
    by={name:pd.DataFrame([row for record in records for row in record['rows'][name]]) for name in FIELDS}
    for name,frame in by.items():
        atomic_csv(frame,root/f'{FIELDS[name]}.csv')
    paired=effects(by['oracle'],'intervention')
    atomic_csv(paired,root/'oracle_paired_effects.csv')
    summary=[]
    for groups in (['intervention','rho'],['intervention','scenario'],['intervention','seed']):
        summary.extend(summarize(paired,groups,[*METRICS,*[m+'_relative' for m in METRICS]]))
    atomic_csv(summary,root/'component1_summary.csv')
    categories=by['categories'].query("method==@PRIMARY").groupby(['rho','category'])[
                 ['A_RMSE','A_SSE','A_SSE_per_group','GC_energy','magnitude_ratio','cosine_median']].median().reset_index()
    atomic_csv(categories,root/'component2_summary.csv')
    geometry=by['geometry'].copy()
    geometry['strength_stratum']=np.where(geometry.true_magnitude.eq(0),'inactive',
        np.where(geometry.true_magnitude<=geometry.loc[geometry.true_magnitude.gt(0),'true_magnitude'].median(),
                 'lower active','upper active'))
    association=[]
    for (rho,category,strength),data in geometry.groupby(['rho','category','strength_stratum']):
        for predictor in ('conditional_curvature','group_coherence','covariance_trace','historical_rank','historical_rank_SD'):
            for outcome in ('A_SSE','magnitude_error','directional_energy','GC_SSE'):
                if data[predictor].nunique()>1 and data[outcome].nunique()>1:
                    association.append(dict(rho=rho,category=category,strength=strength,predictor=predictor,
                        outcome=outcome,edges=len(data),spearman=spearmanr(data[predictor],data[outcome]).statistic))
    atomic_csv(association,root/'reliability_error_associations.csv')
    plot(root,'error_components',by['global_error'],'method',['magnitude_fraction','direction_fraction','inactive_fraction','self_dynamics_fraction'])
    plot(root,'oracle_GC',paired,'intervention',['GC_NRMSE','GC_AUPRC'])
    plot(root,'protection',by['categories'].query("method==@PRIMARY"),'category',['A_RMSE','A_SSE_per_group','A_SSE'])
    plot(root,'frequency_GC',by['frequency'],'intervention',['GC_RMSE'],'frequency_index')
    if 'factor' in by['attribution']:
        plot(root,'GC_attribution',by['attribution'].dropna(subset=['factor']),'factor',['GC_SSE_reduction'])
    extra_figures(root,by,paired)
    return paired,by


def extra_figures(root,by,paired):
    import matplotlib.pyplot as plt

    def save(fig,name):
        fig.savefig(root/'figures'/f'{name}.png',dpi=220,bbox_inches='tight')
        plt.close(fig)

    fractions=['magnitude_fraction','direction_fraction','inactive_fraction','self_dynamics_fraction','unresolved_active_fraction']
    aggregate=by['global_error'].groupby('method')[fractions].mean()
    fig,ax=plt.subplots(figsize=(9,4))
    aggregate.rename(columns=lambda x:x.replace('_fraction','').replace('_',' ')).plot.bar(stacked=True,ax=ax)
    ax.set(ylabel='Mean fraction of squared A error',xlabel='')
    ax.legend(fontsize=8,ncol=3)
    save(fig,'stacked_A_error')
    active=by['edges'].query("method==@PRIMARY and true_magnitude>0")
    geom=by['geometry'].merge(active[[*KEY,'target','source','cosine']],on=[*KEY,'target','source'])
    fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
    for i,rho in enumerate((0.,.95)):
        for j,(frame,x,y) in enumerate([(active,'true_magnitude','estimated_magnitude'),
                                        (geom,'conditional_curvature','cosine'),(geom,'group_coherence','cosine')]):
            ax=axes[i,j]
            for category,group in frame[frame.rho==rho].groupby('category'):
                ax.scatter(group[x],group[y],s=9,alpha=.45,label=category.replace('_',' '))
            ax.set(xlabel=x.replace('_',' '),ylabel=y.replace('_',' '),title=f'rho = {rho:g}')
            if i==j==0:
                ax.legend(fontsize=7)
    save(fig,'active_group_fidelity')
    interactions=by['interaction']
    for rho,part in (interactions.groupby('rho') if 'rho' in interactions else []):
        matrix=np.full((4,4),np.nan)
        for (a,b),rows in part.groupby(['factor_a','factor_b']):
            i,j=q.FACTORS.index(a),q.FACTORS.index(b)
            matrix[i,j]=matrix[j,i]=rows.mean_interaction.median()
        limit=max(np.nanmax(abs(matrix)),1e-12)
        fig,ax=plt.subplots(figsize=(5,4))
        image=ax.imshow(matrix,cmap='coolwarm',vmin=-limit,vmax=limit)
        ax.set_xticks(range(4),q.FACTORS,rotation=30,ha='right')
        ax.set_yticks(range(4),q.FACTORS)
        fig.colorbar(image,ax=ax,label='Median interaction in GC squared error')
        save(fig,f'interaction_rho_{rho}')
    plot(root,'active_components_by_rho',by['global_error'].query("method==@PRIMARY"),'rho',
         ['magnitude_fraction','direction_fraction'])
    plot(root,'oracle_by_scenario',paired[paired.intervention.isin(('ORACLE-MAG','ORACLE-INACTIVE','ORACLE-SELF'))],
         'scenario',['GC_NRMSE_relative','GC_AUPRC'])
    plot(root,'polar_initial_final',by['trajectory'].query("archive in ['initial','final']"),'archive',
         ['magnitude','direction','inactive','self_dynamics'])
    plot(root,'saved_VB_metrics',by['trajectory'].query("archive=='saved Full VB scalar trajectory'"),'rho',
         ['GC_NRMSE','GC_AUPRC','active_A_RMSE','inactive_A_RMSE'],'iteration')


def scientific(root,by,paired,decision):
    global_error=by['global_error'].query("method==@PRIMARY").groupby('rho')[
        ['magnitude_fraction','direction_fraction','inactive_fraction','self_dynamics_fraction','unresolved_active_fraction']
        ].median()
    endpoint=paired.groupby(['rho','intervention']).GC_NRMSE_relative.median().unstack()
    changes=by['global_error'].query("method==@PRIMARY").groupby('scenario')[
        ['magnitude_fraction','direction_fraction','inactive_fraction','self_dynamics_fraction']].median()
    trajectory=by['trajectory'].query("archive in ['initial','final']").groupby('archive')[
        ['magnitude','direction','inactive','self_dynamics']].median()
    lines=['# Experiment 41Q',f'**{decision["status"]}**',
           '## Where coefficient error occurs',global_error.to_string(),changes.to_string(),
           '## Quantitative GC sensitivity',endpoint.to_string(),
           'Negative changes are improvements. All interventions use the archived estimated Q. Shapley effects '
           'are conditional on the fitted system and are emitted only for complete stable factorials.',
           '## Protection and reliability',pd.read_csv(root/'component2_summary.csv').to_string(index=False),
           'Aggregate and per-group leakage are reported separately. Edge-level correlations in the reliability table are '
           'descriptive within true-strength and protection strata. The native covariance intervals are conditional proxies.',
           '## Initialization and convergence',trajectory.to_string(),
           'Saved intermediate sweeps contain scalar metrics. Polar components are available only for the saved initializer and final coefficients.',
           '## Refinement, runtime, and replication',json.dumps(decision,indent=2,default=str),
           'The diagnostic analysis is exploratory and dependent windows are not independent replicates. '
           'The practical gain is selected solely by target-window observed likelihood, with predictive likelihood labeled separately. '
           'Until a practical correction passes, retain the archived Rank-EWMA-080 estimator and use the dominant oracle corrections '
           'to prioritize subsequent work.']
    save_text(root/'scientific_report.md','\n\n'.join(lines)+'\n')


def replication(root,digest,config,family,allow,workers,hours):
    plan=[]
    tasks={}
    for seed in (370122,370123):
        for rho in (0.,.95):
            item=dict(seed=seed,rho=rho,kind='archived',stage='replication')
            for scenario in SCENARIOS:
                meta=dict(seed=seed,rho=rho,scenario=scenario,window_end=11000)
                label=f'{s.g.label(item)}_{scenario}'
                archive=structure.archive_unit(config,label+'_STRUCTURE')
                src=archive['maps'][11000,'EWMA-080']
                spec=dict(src,method=PRIMARY)
                key=f'{label}_11000_{spec["precision_sha256"][:20]}_FIT'
                cached=unit(SOURCE_O,config['ref_o'],key)
                existing=unit(root,digest,key)
                plan.append((meta,dict(method=PRIMARY,artifact=key,precision_sha256=spec['precision_sha256'],
                                      reused_41o=cached is not None),existing,cached))
                if not cached and not existing and allow:
                    tasks[key]=(root,digest,config,item,scenario,11000,spec,False)
    runtime=pd.read_csv(SOURCE_P/'downstream_runtime.csv').drop_duplicates('artifact')
    atomic_json(dict(new_fits=len(tasks),reused_archived=sum(bool(cached) for _,_,_,cached in plan),workers=workers,
                median_sweeps=float(runtime.total_sweeps.median()) if 'total_sweeps' in runtime else None,
                median_seconds_per_sweep=float(runtime.average_sweep_seconds.median()) if 'average_sweep_seconds' in runtime else None,
                measured_median_fit_seconds=runtime.seconds.median(),
                estimated_hours=len(tasks)*runtime.seconds.median()/workers/3600,budget_hours=hours,
                available_RAM_GiB=psutil.virtual_memory().available/2**30),root/'replication_resource_plan.json')
    timer=Timer(hours*3600,lambda:atomic_json(dict(reason='optional budget'),root/'_PAUSE_REQUESTED'))
    timer.daemon=True
    timer.start()
    stopped=False
    rows=[]
    try:
        if tasks:
            try:
                dispatch(root,'replication_baselines',downstream.fit,tasks,workers)
            except InterruptedError:
                stopped=True
        for meta,entry,existing,cached in plan:
            if (root/'_PAUSE_REQUESTED').exists():
                stopped=True
                rows.append(dict(meta,status='DEFERRED_WALL_CLOCK_BUDGET'))
            elif cached or existing or unit(root,digest,entry['artifact']):
                result=unit(root,digest,token(meta)+'_GAIN',lambda:gain_grid(root,digest,config,meta,entry,family,not cached))
                rows.extend(result['recovery'] or [dict(meta,status='UNASSESSED_BASELINE_BUDGET_LIMIT')])
            else:
                rows.append(dict(meta,status='UNASSESSED_MISSING_CONVERGED_BASELINE'))
    finally:
        timer.cancel()
    atomic_csv(rows,root/'replication_results.csv')
    return dict(status='PAUSED_BUDGET' if stopped else 'COMPLETE_AVAILABLE',
                missing=sum(r.get('status','').startswith('UNASSESSED') for r in rows))


def setup(root):
    config,p=historical(SOURCE_P)
    oconfig,o=historical(SOURCE_O)
    for key in ('initializer','code','budget','block','parent_n','n_frequencies'):
        if config[key]!=oconfig[key]:
            raise ValueError(f'41P and 41O archive mismatch: {key}')
    if config['budget']!=1500 or config['n_frequencies']!=128 or config['window_length']!=1000:
        raise ValueError('Unexpected archived scientific configuration')
    for source in (SOURCE_P,SOURCE_O,Path(config['source_n']),Path(config['source_m'])):
        if root.resolve()==source.resolve() or source.resolve() in root.resolve().parents:
            raise ValueError('Use an isolated 41Q results directory')
    digests={}
    for source,token_id,stage in [(SOURCE_P,p,'replication'),(SOURCE_O,o,'validate')]:
        status=json.loads((source/'terminal_status.json').read_text())
        if status!=dict(status='COMPLETED',stage=stage,digest=token_id):
            raise ValueError(f'Expected a completed {source.name} archive')
        for path in [source/'experiment_config.json',source/'terminal_status.json',
                     *sorted((source/'artifacts').glob('*.sha256.json'))]:
            digests[str(path)]=s.g.A.file_hash(path)
    nsource=Path(config['source_n'])
    for path in [nsource/'experiment_config.json',nsource/'terminal_status.json',
                 *sorted((nsource/'artifacts').glob('370121_*sha256.json'))]:
        digests[str(path)]=s.g.A.file_hash(path)
    index=SOURCE_P/'cache_reuse_manifest.csv'
    digests[str(index)]=s.g.A.file_hash(index)
    frame=pd.read_csv(index).query("status=='COMPLETE' and seed==370121").copy()
    if len(frame)!=84 or frame.groupby(KEY).method.nunique().ne(7).any() or set(frame.scenario)!=set(SCENARIOS):
        raise ValueError('Unexpected 41P matched cohort')
    files=[*Path('experiments/experiment_41q').glob('*.py'),Path('src/stats/coefficient_fidelity41q.py')]
    return dict(config,ref_p=p,ref_o=o,archive_hashes_q=digests,radius=q.RADIUS,near_zero=q.ZERO,
                code_q={str(path):s.g.A.file_hash(path) for path in files}),frame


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
        parser.error('Worker count and wall budget must be positive')
    root=s.g.A.native(args.results_dir)
    config,frame=setup(root)
    digest=s.g.A.configuration_digest(config)
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,psutil.cpu_count(logical=False) or 1,
                max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.5)))
    with exclusive_run(root/'_RUNNING.lock'):
        path=root/'experiment_config.json'
        if path.exists() and (not args.resume or json.loads(path.read_text())!=config):
            parser.error('Use --resume with the frozen 41Q configuration')
        atomic_json(config,path)
        atomic_json(config['code_q'],root/'implementation_manifest.json')
        (root/'_PAUSE_REQUESTED').unlink(missing_ok=True)
        documentation(root)
        grouped=[(dict(zip(KEY,keys)),rows.to_dict('records')) for keys,rows in frame.groupby(KEY)]
        meta,entries=grouped[0]
        stage='validation'
        try:
            def status(state,**extras):
                atomic_json(dict(status=state,stage=stage,digest=digest,**extras),root/'terminal_status.json')
            status('RUNNING')
            bench=unit(root,digest,'VALIDATION',lambda:diagnose(root,digest,config,meta,entries,True))
            atomic_csv(bench['rows']['validation'],root/'numerical_validation.csv')
            atomic_json(dict(workers=workers,reused_fits=len(frame),new_primary_fits=0,
                             benchmark_factorial_and_geometry_seconds=bench['seconds'],
                             optional_wall_hours=args.optional_wall_hours),root/'computational_resource_plan.json')
            if args.through_stage!='validation':
                stage='diagnostics'
                status('RUNNING')
                from experiments.experiment_41q.__main__ import job as worker
                tasks={token(m):(root,digest,config,m,e) for m,e in grouped}
                dispatch(root,stage,worker,tasks,workers)
                records=[s.j.i41.required(root,digest,name+'_DIAGNOSTICS') for name in tasks]
                paired,by=report_diagnostics(root,records)
                decision=select_family(paired,by['global_error'],by['edges'])
                family=decision['family']
                decision['status']='DIAGNOSTIC_COMPLETE_NO_REFINEMENT' if not family else 'DIAGNOSTIC_GATE_PASSED'
                atomic_csv([dict(seed=seed,rho=rho,scenario=scenario,window_end=11000,
                                 status='UNASSESSED_NO_MATCHED_CONVERGED_BASELINE')
                            for seed in (370122,370123) for rho in (0.,.95) for scenario in SCENARIOS],
                           root/'replication_artifact_inventory.csv')
                if family and args.through_stage in ('pilot','replication'):
                    stage='pilot'
                    status('RUNNING')
                    results=[]
                    for m,e in grouped:
                        baseline=next(r for r in e if r['method']==PRIMARY)
                        results.append(unit(root,digest,token(m)+'_GAIN',lambda:gain_grid(root,digest,config,m,baseline,family)))
                    for key,name in [('grid','gain_selection_results'),('recovery','practical_refinement_recovery'),
                                     ('runtime','refinement_runtime')]:
                        atomic_csv([row for result in results for row in result[key]],root/f'{name}.csv')
                    recovery=pd.read_csv(root/'practical_refinement_recovery.csv')
                    effects_table=effects(recovery,'variant')
                    atomic_csv(effects_table,root/'practical_refinement_paired_effects.csv')
                    decision['pilot']=pilot_gate(effects_table,family)
                    decision['status']='REFINEMENT_PILOT_COMPLETE'
                    decision['identity_fraction']=recovery.query("variant=='REFINED'").gain.eq(1.).mean()
                    timing=pd.read_csv(root/'refinement_runtime.csv')
                    decision['gain_grid_benchmark_seconds']=float(timing.selection_seconds.iloc[0])
                    atomic_csv(recovery.merge(timing,on=KEY,how='left'),root/'accuracy_runtime_pareto.csv')
                    if args.through_stage=='replication' and decision['pilot']['passes']:
                        stage='replication'
                        status('RUNNING')
                        decision['replication']=replication(root,digest,config,family,args.allow_new_baseline_fits,workers,args.optional_wall_hours)
                decision.setdefault('replication',dict(status='DEFERRED_BY_GATE' if not family or not
                                                       decision.get('pilot',{}).get('passes') else 'NOT_REQUESTED'))
                atomic_json(decision['replication'],root/'replication_status.json')
                atomic_json(decision,root/'refinement_selection_decision.json')
                scientific(root,by,paired,decision)
                manifests=[pd.read_csv(path).assign(stage=path.parent.name) for path in root.glob('*/run_manifest.csv')]
                atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
            after={name:s.g.A.file_hash(Path(name)) for name in config['archive_hashes_q']}
            unchanged=after==config['archive_hashes_q']
            atomic_json(dict(unchanged=unchanged,files=len(after)),root/'historical_noninterference.json')
            if not unchanged:
                raise ValueError('Historical source changed during 41Q')
            status('PAUSED' if args.through_stage!='validation' and decision['replication']['status']=='PAUSED_BUDGET'
                   else 'COMPLETED',requested_stage=args.through_stage)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


def documentation(root):
    save_text(root/'README.md','Run from the repository root with python -u -m experiments.experiment_41q --workers 3 --resume.\n'
              'The default respects both gates and leaves missing replication fits unassessed.\n')
    save_text(root/'methodology.md','# 41Q methodology\n\nDirected groups store five lags in target, source orientation. '
              'The near-zero tolerance is 1e-12. Magnitude-only corrections retain near-zero groups and mark attribution incomplete. '
              'The companion radius limit is 0.995, with no projection. Low, mid and high split the inherited frequency grid into thirds '
              'as in 41N. B, Q, R, and precision are frozen. Oracle factorial and one final-posterior reconstruction per primary '
              'checkpoint are diagnostic. Earlier trajectories provide scalar metrics; only archived initial and final arrays receive polar decomposition. '
              'Magnitude calibration requires that magnitude exceed directional active error and lead the singleton GC improvements. '
              'Leakage attenuation requires dominant inactive A error. Both require the registered two-rho oracle and protection evidence. '
              'The pilot permits at most a 1% inactive GC energy increase for magnitude calibration, applied per rho; attenuation requires nonincrease. '
              'The optional budget is per invocation and stops at stored sweep boundaries.\n')
    save_text(root/'historical_method_audit.md',"""# Historical method audit

38K evaluated fixed-posterior sparse M-steps, including generalized Dantzig and Lasso. 38L–38P investigated posterior dependence, profiles and local information. The new diagnostic does no sparse M-step or likelihood profiling.

40F–40H used nuisance-refitted anchors and recurrent updates with observable trajectory controls. 41A studied sparse geometry and GC sensitivity. 41B tested posterior-aware support proposals. 41C tested conditional curvature penalties, identifiable subspaces, anchored restricted refits and damping. 41Q changes no support and does no coefficient reoptimization. Its gated alternative applies one shared gain to a prespecified set of converged groups.

41I–41K varied precision and tested support corruption or rescue. 41J's diagnosis was oracle selectivity only and 41K's was a precision allocation bottleneck. 41L identified complementary edge evidence. 41Q keeps historical precision and does not repeat DROP/ADD/SWAP, prior scaling or false-negative rescue.

41M pooled historical structure. 41N studied compatibility and rank forgetting. 41O compared rank forgetting with weighted iterative pooling. 41P found that frozen-information pooling did not support downstream replication under its gate. These studies supply exact 41P/41O converged fits, 41N observations and map/initializer artifacts. 41M independent-window evidence is not a matched chronological Rank-EWMA cohort. The reduced 41O cohort is already linked in 41P and is not counted twice. 41P structural replication supplies no additional converged Rank-EWMA cohort.

The polar error identity, four-factor substitutions, and protection-stratified fidelity are the primary additions. The deployable grid, if eligible, takes a single filter-only likelihood-selected cross-group gain after convergence, with nuisance fixed. No broad search, anchored refit, or nuisance update is performed.
""")


if __name__=='__main__':
    main()
