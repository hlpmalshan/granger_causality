"""Posterior-state, exact-moment and frozen OLS/secondary readouts for 38L."""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtri
from src.stats.edge_uq_reporting import correlation
from src.ssm.dntk38_moments import relative
from src.ssm.trfb38_basis import gaussian_basis,reconstruct_B
from src.ssm.hybrid_gp_refit import array_hash
from src.varx.dntk38_profile import profile,unpack
from src.varx.dntk38_path import path
from src.varx.dntk38_solvers import GLASSO,norms
from src.varx.dntk38_group import group_kkt
from src.stats.dntk38_metrics import recovery,edges_for_fit,aggregate_edges,ordered_ranks
from src.stats.gp_ard_diagnostics import production_spectra
from src.utils.dntk38_io import path_cache
from src.stats.pblk38_support import unit,old,ReplayFailure


def ols(G,H,p,m):
    packed=cho_solve(cho_factor(G,lower=True),H).T
    A=np.stack([packed[:,lag*m:(lag+1)*m] for lag in range(p)])
    theta=packed[:,p*m:].reshape(m,-1,4)
    return dict(A=A,Theta=theta,B=reconstruct_B(theta,gaussian_basis()))


def state_diagnostics(arrays,data):
    mean=arrays['state_mean']; covariance=arrays['state_covariance']; truth=data['x']
    variance=np.diagonal(covariance,axis1=1,axis2=2)
    if np.min(variance)<-1e-10*max(1.,float(np.max(abs(variance)))):
        raise ReplayFailure('Posterior state variance is materially negative')
    variance=np.maximum(variance,0.); error=mean-truth; corr=np.array([correlation(mean[:,i],truth[:,i]) for i in range(mean.shape[1])])
    trace=variance.sum(axis=1); sd=np.sqrt(variance)
    summary=dict(state_RMSE=float(np.sqrt(np.mean(error**2))),
        state_NRMSE=float(np.linalg.norm(error)/np.linalg.norm(truth-truth.mean(axis=0))),
        state_corr_mean=float(np.mean(corr)),state_corr_median=float(np.median(corr)),state_corr_min=float(np.min(corr)),
        posterior_variance_trace_mean=float(np.mean(trace)),posterior_variance_trace_median=float(np.median(trace)),
        state_coverage_90=float(np.mean(abs(error)<=ndtri(.95)*sd)),state_coverage_95=float(np.mean(abs(error)<=ndtri(.975)*sd)),
        SSE_std=float(np.mean(error**2/(variance+1e-12))),state_diagnostic_N=len(mean),initial_state_included=True)
    source=[dict(source=i,source_state_RMSE=float(np.sqrt(np.mean(error[:,i]**2))),source_state_corr=float(corr[i]),
        source_posterior_variance=float(np.mean(variance[:,i])),state_coverage_90=float(np.mean(abs(error[:,i])<=ndtri(.95)*sd[:,i])),
        state_coverage_95=float(np.mean(abs(error[:,i])<=ndtri(.975)*sd[:,i])),SSE_std=float(np.mean(error[:,i]**2/(variance[:,i]+1e-12)))) for i in range(mean.shape[1])]
    return summary,source


def replay_errors(current,reference,previous_fit,cfg):
    names=dict(smoothed_mean='state_mean',posterior_covariance='state_covariance',
        posterior_cross_lag_covariance='cross_covariances_1to5',G='G',h='H')
    result={}
    for label,name in names.items():
        a,b=current[name],reference[name]
        if not np.array_equal(np.isnan(a),np.isnan(b)):
            raise ReplayFailure('Historical initial-lag availability differs')
        use=np.isfinite(b)
        result[label]=relative(a[use],b[use])
    fit=ols(current['G'],current['H'],cfg['p'],cfg['M_x'])
    for label in ('A','B'):
        result['PM_OLS_'+label]=relative(fit[label],previous_fit[label])
    if not np.isfinite(list(result.values())).all() or max(result.values())>=cfg['replay_tolerance']:
        raise ReplayFailure('38K TTT/III replay failed: '+str(result))
    return dict(passed=True,relative_errors=result,required_tolerance=cfg['replay_tolerance'],fresh_smoother=True)


def pressure(G,H,target,source,p,m):
    problem=profile(G,H[:,target],target,p,m)
    values=norms(problem['hs'],problem['groups']); ranks=ordered_ranks(values,problem['sources'])
    j=list(problem['sources']).index(source)
    return dict(pressure_group_norm=float(values[j]),pressure_rank=int(ranks[j]),
        pressure_percentile=float(1-(ranks[j]-1)/(m-2)))


def posterior_summary(posterior,data,retained,historical,cfg,label):
    arrays=posterior['arrays']; G,H=arrays['G'],arrays['H']; state,sources=state_diagnostics(arrays,data)
    missed=[r for r in historical['edges'] if r['true_active'] and not r['selected_38f']]
    pressures=[dict(label,target=r['target'],source=r['source'],**pressure(G,H,r['target'],r['source'],cfg['p'],cfg['M_x'])) for r in missed]
    eig=np.linalg.eigvalsh(G)
    return dict(completed=True,meta=label,G=G,H=H,state=state,state_sources=[dict(label,**r) for r in sources],
        pressure=pressures,info=posterior['info'],moment_summary=dict(N_eff=cfg['historical_N_eff'],
            G_min_eig=float(eig[0]),G_max_eig=float(eig[-1]),G_condition=float(eig[-1]/eig[0]),
            G_symmetry_error=relative(G,G.T),posterior_mean_products_only=False))


def moment_distance(current,truth,historical,cfg,label):
    G,H=current['G'],current['H']; T,U=truth['G'],truth['H']; d=cfg['p']*cfg['M_x']
    row=dict(label,G_relF=relative(G,T),H_relF=relative(H,U),G_AA_relF=relative(G[:d,:d],T[:d,:d]),
        G_Aphi_relF=relative(G[:d,d:],T[:d,d:]),G_phiphi_relF=relative(G[d:,d:],T[d:,d:]),
        H_A_relF=relative(H[:d],U[:d]),H_phi_relF=relative(H[d:],U[d:]))
    missed_targets={r['target'] for r in historical['edges'] if r['true_active'] and not r['selected_38f']}
    targets=[]
    for i in range(cfg['M_x']):
        a=profile(G,H[:,i],i,cfg['p'],cfg['M_x']); b=profile(T,U[:,i],i,cfg['p'],cfg['M_x'])
        targets.append(dict(label,target=i,missed_edge_target=i in missed_targets,
            profiled_G_relF=relative(a['barG'],b['barG']),
            profiled_h_relF=float(np.linalg.norm(a['barh']-b['barh'])/(np.linalg.norm(b['barh'])+1e-12))))
    for field in ('profiled_G_relF','profiled_h_relF'):
        row[field+'_mean']=float(np.mean([r[field] for r in targets]))
        selected=[r[field] for r in targets if r['missed_edge_target']]
        row[field+'_missed_target_mean']=float(np.mean(selected)) if selected else np.nan
    return row,targets


def evaluate(fit,data,retained,historical,cfg,label,method,truth_spectra=None):
    fit=dict(fit,Q=data['Q'].copy())
    result=recovery(fit,data,cfg,truth_spectra)
    records=edges_for_fit(fit,data,retained,historical['edges'],label,method,actual_support=fit.get('actual_support'))
    row=dict(label,method=method,**result['row'],**aggregate_edges(records))
    missed=[r for r in records if r['historically_missed_38F']]
    return dict(fit=fit,row=row,missed=missed)


def secondary_fit(root,digest,k,regime,post,data,retained,cfg,guard=None,progress=None):
    if regime in ('TTT','III'):
        saved=old('FIT_'+k+'_'+('T' if regime=='TTT' else 'I')); previous=saved['fits']['PM_GROUP_LASSO']
        fit={name:previous[name] for name in ('A','Theta','B')}; mask=np.eye(cfg['M_x'],dtype=bool)
        for edge in saved['edges']:
            if edge['method']=='PM_GROUP_LASSO':
                mask[edge['target'],edge['source']]=edge['selected_MATCHED_K']
        fit['actual_support']=mask
        return fit,[],True
    packed=[]; selection=[]; mask=np.eye(cfg['M_x'],dtype=bool)
    for i in range(cfg['M_x']):
        if guard:
            guard()
        problem=profile(post['G'],post['H'][:,i],i,cfg['p'],cfg['M_x'])
        K=int(retained[i].sum()-bool(retained[i,i])); name=f'ROW_{k}_{regime}_{i:02d}'
        identity=dict(G=array_hash(problem['Gs']),h=array_hash(problem['hs']),method=GLASSO,K=K,target=i)
        def calculate():
            cache=path_cache(root,digest,name,identity)
            def cached(fraction,fn):
                if progress:
                    progress(f'{regime} GROUP_LASSO target{i+1}/{cfg["M_x"]} fraction{fraction:g}')
                return cache(fraction,fn)
            result=path(problem['Gs'],problem['hs'],problem['groups'],GLASSO,K,cfg['solver_options'],cached,guard)
            return dict(completed=True,identity=identity,path=result,packed=unpack(problem,result['selected']['theta']))
        saved=unit(root,digest,name,calculate)
        if saved['identity']!=identity:
            raise ReplayFailure('Secondary readout checkpoint identity changed')
        packed.append(saved['packed'])
        mask[i,problem['sources']]=saved['path']['selected']['active']
        chosen=saved['path']['selected']; selection.append(dict(target=i,K_38F=K,regularization_fraction=chosen['fraction'],
            support_size=chosen['support_size'],KKT_residual=group_kkt(problem['Gs'],problem['hs'],chosen['theta'],problem['groups'],chosen['regularization'])[0]))
    packed=np.stack(packed); m=cfg['M_x']; p=cfg['p']; theta=packed[:,p*m:].reshape(m,-1,4)
    return dict(A=np.stack([packed[:,lag*m:(lag+1)*m] for lag in range(p)]),Theta=theta,B=reconstruct_B(theta,gaussian_basis()),actual_support=mask),selection,False


def readout(root,digest,k,regime,post,truth,data,retained,historical,cfg,label,guard=None,progress=None):
    started=time.perf_counter(); p,m=cfg['p'],cfg['M_x']
    spectra=production_spectra(data['A'],data['Q'],np.linspace(0,np.pi,cfg['n_frequencies']))
    primary=evaluate(ols(post['G'],post['H'],p,m),data,retained,historical,cfg,label,'PM_OLS',spectra)
    fit,selection,reused=secondary_fit(root,digest,k,regime,post,data,retained,cfg,guard,progress)
    secondary=evaluate(fit,data,retained,historical,cfg,label,'PM_GROUP_LASSO',spectra)
    if guard:
        guard()
    decomposed={}
    # D0 and D3 are references, not duplicate evaluations or E-steps.
    if regime=='TTT':
        decomposed={name:primary for name in ('D0','D1','D2','D3')}
    else:
        base=unit(root,digest,'READ_'+k+'_TTT')['primary']
        decomposed=dict(D0=base,D3=primary)
        for name,G,H in (('D1',truth['G'],post['H']),('D2',post['G'],truth['H'])):
            if guard:
                guard()
            decomposed[name]=evaluate(ols(G,H,p,m),data,retained,historical,cfg,label,'PM_OLS',spectra)
    distances,targets=moment_distance(post,truth,historical,cfg,label)
    return dict(completed=True,meta=label,primary=primary,secondary=secondary,
        secondary_selection=selection,secondary_reused_38K=reused,
        decomposed={name:dict(row=v['row'],missed=v['missed']) for name,v in decomposed.items()},
        distance=distances,profile_distances=targets,runtime=time.perf_counter()-started)
