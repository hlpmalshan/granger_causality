"""Fixed posterior -> frozen sparse paths -> full raw coefficient evaluation."""
import time
import numpy as np
from src.varx.dntk38_profile import profile,unpack,standardized_reference
from src.varx.dntk38_solvers import METHODS,SPARSE,OLS,norms,support
from src.varx.dntk38_path import path
from src.ssm.dntk38_moments import ReplayFailure
from src.ssm.trfb38_basis import reconstruct_B,gaussian_basis
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.dntk38_support import REFERENCES,TRUE_POST,IND_POST,F_POST,ORACLE,IND,HARD
from src.stats.dntk38_metrics import ordered_ranks,edges_for_fit,aggregate_edges,recovery
from src.stats.gp_ard_diagnostics import production_spectra
from src.stats.gp_moment_meg_metrics import point_ranking
from src.utils.dntk38_io import unit,path_cache

REGCODE={TRUE_POST:'T',IND_POST:'I',F_POST:'F'}


def posterior_summary(posterior,data,ind,hard,cfg,meta):
    arrays=posterior['arrays']; G,H=arrays['G'],arrays['H']; p,m=cfg['p'],cfg['M_x']
    profiles=[]; pressure=[]
    for i in range(m):
        problem=profile(G,H[:,i],i,p,m)
        if problem['row']['nuisance_profile_replay_error']>cfg['replay_tolerance']:
            raise ReplayFailure('Nuisance profiling does not replay the full unpenalized solve')
        profiles.append(dict(meta,**problem['row']))
        refs={'PRESSURE_AT_ZERO':np.zeros(len(problem['hs'])),'PRESSURE_AT_IND':standardized_reference(problem,ind['A'],i),
            'PRESSURE_AT_38F':standardized_reference(problem,hard['A'],i),'PRESSURE_AT_TRUTH':standardized_reference(problem,data['A'],i)}
        for label,reference in refs.items():
            residual=problem['hs']-problem['Gs']@reference; values=norms(residual,problem['groups']); ranks=ordered_ranks(values,problem['sources'])
            for k,j in enumerate(problem['sources']):
                pressure.append(dict(meta,target=i,source=int(j),reference_vector=label,pressure_group_norm=float(values[k]),
                    pressure_rank=int(ranks[k]),pressure_percentile=1-(int(ranks[k])-1)/max(1,len(ranks)-1),
                    true_active=bool(data['mask'][i,j]),true_group_norm=float(np.linalg.norm(data['A'][:,i,j])),
                    IND_group_norm=float(np.linalg.norm(ind['A'][:,i,j])),**{'38F_group_norm':float(np.linalg.norm(hard['A'][:,i,j]))},
                    truth_only=label=='PRESSURE_AT_TRUTH',truth_used_in_selection=False))
    return dict(completed=True,G=G,H=H,phi=arrays['phi'],info=posterior['info'],profiles=profiles,pressure=pressure,meta=meta)


def fit_regime(root,digest,k,posterior,data,historical,retained,regime,Q,cfg,meta,guard=None,progress=None):
    started=time.perf_counter(); p,m=cfg['p'],cfg['M_x']; paths={method:[] for method in METHODS}; selection=[]; sensitivity=[]
    profile_seconds=0.
    for i in range(m):
        if guard:
            guard()
        problem=profile(posterior['G'],posterior['H'][:,i],i,p,m); profile_seconds+=problem['row']['profiling_runtime']
        K=int(np.sum(retained[i])-bool(retained[i,i]))
        for mi,method in enumerate(METHODS):
            row_name=f'RW_{k}_{REGCODE[regime]}{i:02d}{mi}'
            identity=dict(G=array_hash(problem['Gs']),h=array_hash(problem['hs']),target=i,regime=regime,method=method,K=K)
            def calculate_row():
                checkpoint=path_cache(root,digest,row_name,identity) if method in SPARSE else None
                def cached(fraction,calculate):
                    if progress:
                        progress(f'{regime} target {i+1}/{m} {method} fraction={fraction:.5g}')
                    from src.utils.dntk38_convergence import record
                    try:
                        value=checkpoint(fraction,calculate)
                    except BaseException as error:
                        if hasattr(error,'diagnostics'):
                            error.diagnostics.update(meta,target=i,target_one_based=i+1,method=method,regularization_fraction=fraction)
                            record(root,digest,meta,i,method,fraction,error.diagnostics)
                        raise
                    record(root,digest,meta,i,method,fraction,value['row'])
                    return value
                if checkpoint is not None:
                    cached.initial_for=checkpoint.initial_for
                result=path(problem['Gs'],problem['hs'],problem['groups'],method,K,cfg['solver_options'],cached,guard)
                packed=unpack(problem,result['selected']['theta'])
                return dict(identity=identity,path=result,packed=packed,completed=True)
            row=unit(root,digest,row_name,calculate_row)
            if row['identity']!=identity:
                raise ValueError('Frozen target/method checkpoint identity changed')
            paths[method].append(row)
    path_done=time.perf_counter(); truth=production_spectra(data['A'],data['Q'],np.linspace(0,np.pi,cfg['n_frequencies']))
    fits={}; edges=[]; pathrows=[]; runtime={}
    for method in METHODS:
        rows=paths[method]; packed=np.stack([r['packed'] for r in rows]); A=np.stack([packed[:,lag*m:(lag+1)*m] for lag in range(p)])
        Theta=packed[:,p*m:].reshape(m,-1,4); B=reconstruct_B(Theta,gaussian_basis())
        actual=np.eye(m,dtype=bool); scores=np.full((m,m),np.nan)
        for i,row in enumerate(rows):
            result=row['path']; sources=[j for j in range(m) if j!=i]; actual[i,sources]=result['selected']['active']; scores[i,sources]=result['path_entry_score']
            selected=result['selected']; K=int(np.sum(retained[i])-bool(retained[i,i]))
            target_mask=np.asarray(data['mask'][i]).copy(); target_mask[i]=False; off=np.arange(m)!=i
            error=A[:,i]-data['A'][:,i]; ranking=point_ranking(target_mask[off],np.linalg.norm(A[:,i,off],axis=0),{},'physical coefficient norm')
            selection.append(dict(meta,method=method,target=i,regularization_max=result['regularization_max'],
                regularization_selected=selected['regularization'],regularization_fraction=selected['fraction'],
                support_size=selected['support_size'],K_38F=K,support_size_error=selected['support_size']-K,
                support_size_difference_from_K38F=selected['support_size']-K,support_epsilon=selected['support_epsilon'],
                A_active_RMSE=float(np.sqrt(np.mean(error[:,target_mask]**2))) if target_mask.any() else np.nan,
                A_zero_RMSE=float(np.sqrt(np.mean(error[:,off&~target_mask]**2))),AUPRC=ranking['AUPRC'],AUROC=ranking['ROC_AUC'],
                solver_status=selected['row']['solver_status'],constraint_violation=selected['row']['max_constraint_violation'],
                support_nonmonotonicity_count=result['support_nonmonotonicity_count'],regularization_solves=len(result['points'])))
            for point in result['points']:
                pathrows.append(dict(meta,target=i,method=method,fraction=point['fraction'],support_size=point['support_size'],K_38F=K,
                    regularization_max=result['regularization_max'],support_epsilon=point['support_epsilon'],coefficient_norm=point['coefficient_norm'],
                    **{a:b for a,b in point['row'].items() if a!='method'}))
            if not result['points']:
                pathrows.append(dict(meta,target=i,method=method,fraction=np.nan,support_size=selected['support_size'],K_38F=K,
                    regularization_max=np.nan,support_epsilon=selected['support_epsilon'],coefficient_norm=float(np.linalg.norm(selected['theta'])),
                    **{a:b for a,b in selected['row'].items() if a!='method'}))
            for relative in cfg['support_threshold']['relative_sensitivity']:
                candidates=result['points'] or [selected]
                assessed=[(point,support(point['theta'],[np.arange(p)*(m-1)+j for j in range(m-1)],relative)) for point in candidates]
                point,(chosen,epsilon)=min(assessed,key=lambda r:(abs(int(r[1][0].sum())-K),-r[0]['fraction'] if np.isfinite(r[0]['fraction']) else 0.,np.linalg.norm(r[0]['theta'])))
                sensitivity.append(dict(meta,target=i,method=method,relative_support_threshold=relative,absolute_support_epsilon=epsilon,
                    regularization_fraction=point['fraction'],support_size=int(chosen.sum()),K_38F=K,
                    selected_sources=','.join(str(j) for j,s in zip(sources,chosen) if s),used_for_primary_decision=relative==1e-5))
        fit=dict(A=A,Theta=Theta,B=B,Q=np.array(Q,copy=True),row=dict(meta,method=method,Q_updated=False,A_stability_projection=False,N_eff=cfg['historical_N_eff']))
        evaluated=recovery(fit,data,cfg,truth); fit['row'].update(evaluated['row']); fit['gc_energy']=evaluated['energy']['AONLY']
        records=edges_for_fit(fit,data,retained,historical['edges'],meta,method,scores,actual)
        fit['row'].update(aggregate_edges(records)); absolute=abs(A).ravel(); norms_A=np.linalg.norm(A,axis=0); off=~np.eye(m,dtype=bool)
        fit['row'].update(A_abs_max=float(absolute.max()),A_abs_q99=float(np.quantile(absolute,.99)),
            active_group_norm_median=float(np.median(norms_A[data['mask']&off])),zero_group_norm_q95=float(np.quantile(norms_A[off&~data['mask']],.95)),
            spectral_radius=fit['row']['raw_spectral_radius'],stable_VAR=fit['row']['stationary_VAR'],
            path_runtime=sum(row['path']['runtime'] for row in rows),fitted_N_eff=cfg['historical_N_eff'])
        for r in selection:
            if r['method']==method:
                own=[e for e in records if e['target']==r['target']]; audit=aggregate_edges(own)
                r.update(fixedK_recall=audit['fixedK_pooled_recall'],fixedK_precision=audit['fixedK_precision'],
                    spectral_radius=fit['row']['spectral_radius'],stable_VAR=fit['row']['stable_VAR'])
        runtime[method+'_path_runtime' if method!=OLS else 'OLS_runtime']=fit['row']['path_runtime']; edges.extend(records); fits[method]=fit
    # Saved comparators are scored identically, but never passed to a new smoother
    # except as fixed IND/38F anchors prepared in separate POST work units.
    for method in REFERENCES:
        old=historical['fits'][method]; records=edges_for_fit(old,data,retained,historical['edges'],meta,method)
        row=dict(old['row']); row.update(meta,method=method,reused=True,reference_training_N_eff=old['row'].get('fitted_N_eff',old['row'].get('N_eff')))
        row.update(aggregate_edges(records)); fits[method]=dict(A=old['A'],B=old['B'],Theta=old['Theta'],Q=old['Q'],row=row)
        edges.extend(records)
    pressure={(r['target'],r['source']):r for r in posterior['pressure'] if r['reference_vector']==cfg['primary_pressure_reference']}
    for row in edges:
        value=pressure[row['target'],row['source']]
        row.update(Dantzig_pressure=value['pressure_group_norm'],Dantzig_pressure_rank=value['pressure_rank'])
    runtime.update(meta,profiling_runtime=profile_seconds,evaluation_runtime=time.perf_counter()-path_done,total_runtime=time.perf_counter()-started,
        posterior_load_or_smoother_runtime=posterior['info']['diagnostics']['posterior_load_or_smoother_runtime'],
        moment_construction_runtime=posterior['info']['diagnostics']['moment_construction_runtime'])
    return dict(completed=True,fits=fits,edges=edges,selection=selection,pathrows=pathrows,sensitivity=sensitivity,runtime=runtime,meta=meta)
