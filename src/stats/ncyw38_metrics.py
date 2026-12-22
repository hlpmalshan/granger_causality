"""38I uses raw coefficient norms and inherited production recovery metrics."""
import numpy as np
from types import SimpleNamespace
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.gp_ard_diagnostics import spectral_metrics,production_spectra
from src.stats.edge_uq_reporting import correlation
from src.stats.trfb38_metrics import total_response,curve_metrics
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.gc.spectral_varx_gc import integrate_spectral_score
from src.stats.ncyw38_support import ORACLE,NAIVE,NC,HOYW,IND,HARD,ALIASES


def rankings(A,retained,escape=False):
    """Truth-free fixed-K and optional excluded-only TOP2; stable source ties."""
    norms=np.linalg.norm(A,axis=0); m=len(norms); off=~np.eye(m,dtype=bool)
    budgets=(np.asarray(retained,bool)&off).sum(axis=1)
    if not np.isfinite(norms[off]).all():
        return dict(norms=norms,rank=np.full((m,m),np.nan),selected=None,escape2=None,valid=False,budgets=budgets)
    rank=np.zeros((m,m),int); selected=np.eye(m,dtype=bool); escaped=np.zeros((m,m),bool)
    for i in range(m):
        order=sorted((j for j in range(m) if j!=i),key=lambda j:(-norms[i,j],j))
        rank[i,order]=np.arange(1,m); selected[i,order[:budgets[i]]]=True
        if escape:
            excluded=[j for j in order if not retained[i,j]]; escaped[i,excluded[:2]]=True
    if not np.array_equal((selected&off).sum(axis=1),budgets):
        raise AssertionError('38I fixed-cardinality audit enlarged support')
    return dict(norms=norms,rank=rank,selected=selected,escape2=escaped,valid=True,budgets=budgets)


def support_metrics(selected,truth,old):
    off=~np.eye(len(old),dtype=bool); active=truth&off
    if selected is None:
        return dict(support_valid=False,support_recall=np.nan,support_precision=np.nan,
            active_retained=0,active_total=int(active.sum()),selected_offdiag=0,support_false_negatives=np.nan,
            support_false_positives=np.nan,support_Jaccard_vs_38F=np.nan)
    s=selected&off; h=old&off; tp=int((s&active).sum()); nt=int(active.sum()); total=int(s.sum())
    return dict(support_valid=True,support_recall=tp/nt if nt else np.nan,support_precision=tp/total if total else np.nan,
        active_retained=tp,active_total=nt,selected_offdiag=total,support_false_negatives=nt-tp,
        support_false_positives=int((s&~active).sum()),support_Jaccard_vs_38F=float((s&h).sum()/(s|h).sum()))


def proxy_state_metrics(z,x):
    e=z-x; correlations=np.array([correlation(z[:,i],x[:,i]) for i in range(x.shape[1])])
    return dict(proxy_state_MSE=float(np.mean(e**2)),proxy_state_NRMSE=float(np.linalg.norm(e)/np.linalg.norm(x-x.mean(axis=0))),
        proxy_state_global_corr=correlation(z,x),proxy_source_corr_median=float(np.median(correlations)),
        proxy_source_corr_q10=float(np.quantile(correlations,.1)),proxy_source_corr_min=float(correlations.min()),proxy_diagnostic_N=len(x))


def recovery(fit,data,config,true_spectra=None):
    A,B,Q=map(np.asarray,(fit['A'],fit['B'],fit['Q'])); m=len(Q); off=~np.eye(m,dtype=bool); active=data['mask']&off
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        fields=['A_all_RMSE','A_active_RMSE','A_zero_RMSE','A_self_RMSE','A_cross_RMSE','active_lag_vector_RMSE',
            'active_lag_shape_error','A_relative_error','A_norm_AUPRC','A_norm_AUROC','TPR_at_FPR_0p05','Precision_at_FPR_0p05',
            'Theta_B_RMSE','B_RMSE','B_relative_error','B_correlation','B_lag_curve_NRMSE','B_peak_lag_error',
            'H_u_NRMSE','H_u_correlation','H_u_peak_time_error','Q_RMSE','Q_relative_error','Q_correlation','trace_Q','Q_min','Q_median','Q_max',
            'raw_spectral_radius','integrated_GC_RMSE','peak_frequency_error']
        row={f:np.nan for f in fields}; row.update(stationary_VAR=False,H_u_status='UNAVAILABLE_NONFINITE_COEFFICIENTS')
        for label in ('AONLY','ENDTOEND'):
            row.update({f'GC_{label}_{k}':np.nan for k in ('NRMSE','AUPRC','AUROC','integrated_GC_RMSE','peak_frequency_error')})
            row[f'GC_{label}_status']='UNAVAILABLE_NONFINITE_COEFFICIENTS'
        return dict(row=row,energy={label:np.full((m,m),np.nan) for label in ('AONLY','ENDTOEND')},gc_edges={})
    error=A-data['A']; norm=np.linalg.norm(A,axis=0); row={}
    for label,mask in (('all',np.ones((m,m),bool)),('active',active),('zero',off&~active),('self',~off),('cross',off)):
        row['A_'+label+'_RMSE']=float(np.sqrt(np.mean(error[:,mask]**2))) if mask.any() else np.nan
    row['active_lag_vector_RMSE']=float(np.sqrt(np.mean(np.sum(error[:,active]**2,axis=0))))
    shapes=[np.linalg.norm(A[:,i,j]/max(norm[i,j],1e-30)-data['A'][:,i,j]/np.linalg.norm(data['A'][:,i,j])) for i,j in zip(*np.where(active))]
    row['active_lag_shape_error']=float(np.mean(shapes)) if shapes else np.nan
    row['A_relative_error']=float(np.linalg.norm(error)/np.linalg.norm(data['A']))
    if np.isfinite(norm[off]).all():
        ranking=point_ranking(active[off],norm[off],{},'raw unprojected lag-vector norm')
        row.update(A_norm_AUPRC=ranking['AUPRC'],A_norm_AUROC=ranking['ROC_AUC'],TPR_at_FPR_0p05=ranking['TPR_at_empirical_FPR_le_0p05'],
            Precision_at_FPR_0p05=ranking['precision_at_empirical_FPR_le_0p05'])
    else:
        row.update(A_norm_AUPRC=np.nan,A_norm_AUROC=np.nan,TPR_at_FPR_0p05=np.nan,Precision_at_FPR_0p05=np.nan)
    theta=fit['Theta']; row.update(Theta_B_RMSE=float(np.sqrt(np.mean((theta-data['Theta_true'])**2))),
        B_RMSE=float(np.sqrt(np.mean((B-data['B'])**2))),B_relative_error=float(np.linalg.norm(B-data['B'])/np.linalg.norm(data['B'])),B_correlation=correlation(B,data['B']))
    curves=[curve_metrics(B[:,i],data['B'][:,i]) for i in range(m)]
    row.update(B_lag_curve_NRMSE=float(np.mean([v['NRMSE'] for v in curves])),B_peak_lag_error=float(np.mean([v['peak_lag_error'] for v in curves])))
    row['raw_spectral_radius']=float(var_companion_spectral_radius(A)) if np.isfinite(A).all() else np.nan
    row['stationary_VAR']=bool(row['raw_spectral_radius']<1)
    try:
        # Raising/recording overflow preserves an unavailable diagnostic without
        # projecting or clipping the raw moment coefficients used for ranking.
        with np.errstate(over='raise',invalid='raise'):
            response=total_response(A,B); actual=total_response(data['A'],data['B'])
            hc=[curve_metrics(response[:,i],actual[:,i]) for i in range(m)]
        row.update(H_u_NRMSE=float(np.mean([v['NRMSE'] for v in hc])),H_u_correlation=correlation(response,actual),
            H_u_peak_time_error=float(np.mean([v['peak_lag_error'] for v in hc])),H_u_status='FINITE_HORIZON_ALGEBRAIC' if not row['stationary_VAR'] else 'STABLE')
    except FloatingPointError as failure:
        row.update(H_u_NRMSE=np.nan,H_u_correlation=np.nan,H_u_peak_time_error=np.nan,H_u_status='UNAVAILABLE_NUMERICAL_OVERFLOW: '+str(failure))
    q,tq=np.diag(Q),np.diag(data['Q'])
    row.update(Q_RMSE=float(np.sqrt(np.mean((q-tq)**2))),Q_relative_error=float(np.linalg.norm(q-tq)/np.linalg.norm(tq)),
        Q_correlation=correlation(q,tq),trace_Q=float(q.sum()),Q_min=float(q.min()),Q_median=float(np.median(q)),Q_max=float(q.max()))
    omega=np.linspace(0,np.pi,config['n_frequencies'])
    truth=production_spectra(data['A'],data['Q'],omega) if true_spectra is None else true_spectra
    energies={}; gc_edges={}; adapter=SimpleNamespace(A_mean_matrices_=A,n_states=m)
    for label,covariance in (('AONLY',data['Q']),('ENDTOEND',Q)):
        try:
            if not np.isfinite(covariance).all():
                raise FloatingPointError('Nonfinite diagnostic Q')
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                values,curves,spectra=spectral_metrics(adapter,{**data,'Q':covariance},{},omega,truth)
            if not np.isfinite(spectra).all():
                raise FloatingPointError('Nonfinite raw algebraic GC')
            energy=np.zeros((m,m))
            for i,j in zip(*np.where(off)):
                energy[i,j]=integrate_spectral_score(omega,spectra[:,i,j])['integral']
            rank=point_ranking(active[off],energy[off],{},'unmasked production transfer GC')
            null=energy[off&~active]; total=energy[off].sum()
            row.update({f'GC_{label}_NRMSE':values['active_spectral_gc_NRMSE'],f'GC_{label}_AUPRC':rank['AUPRC'],f'GC_{label}_AUROC':rank['ROC_AUC'],
                f'GC_{label}_integrated_GC_RMSE':values['integrated_gc_RMSE'],f'GC_{label}_peak_frequency_error':values['mean_peak_frequency_error'],
                f'GC_{label}_status':'STABLE' if row['stationary_VAR'] else 'RAW_ALGEBRAIC_ONLY_UNSTABLE_A'})
            for suffix,value in (('MEAN',null.mean()),('MEDIAN',np.median(null)),('Q90',np.quantile(null,.9)),('Q95',np.quantile(null,.95)),
                ('MAX',null.max()),('TOTAL',null.sum()),('MASS_FRACTION',null.sum()/total if total>0 else np.nan)):
                row[f'{label}_FP_GC_ENERGY_{suffix}' if suffix!='MASS_FRACTION' else f'{label}_FP_GC_MASS_FRACTION']=float(value)
            energies[label]=energy; gc_edges[label]=curves
        except (np.linalg.LinAlgError,FloatingPointError) as failure:
            row.update({f'GC_{label}_NRMSE':np.nan,f'GC_{label}_AUPRC':np.nan,f'GC_{label}_AUROC':np.nan,
                f'GC_{label}_integrated_GC_RMSE':np.nan,f'GC_{label}_peak_frequency_error':np.nan,f'GC_{label}_status':'UNAVAILABLE: '+str(failure)})
            energies[label]=np.full((m,m),np.nan); gc_edges[label]=[]
    row.update(integrated_GC_RMSE=row['GC_AONLY_integrated_GC_RMSE'],peak_frequency_error=row['GC_AONLY_peak_frequency_error'])
    return dict(row=row,energy=energies,gc_edges=gc_edges)


def missed_metrics(edges,alias):
    chosen=[e for e in edges if e['true_active'] and not e['selected_38f']]
    if not chosen:
        return dict(n_missed=0,MISSED_ACTIVE_LAG_VECTOR_RMSE=np.nan,MISSED_ACTIVE_RELATIVE_ERROR=np.nan,MISSED_ACTIVE_NORM_RATIO=np.nan,
            MISSED_ACTIVE_RANK_MEAN=np.nan,MISSED_ACTIVE_RANK_MEDIAN=np.nan,MISSED_ACTIVE_RANK_MAX=np.nan,MISSED_ACTIVE_IN_TOP_K_FRACTION=np.nan)
    errors=np.array([e[alias+'_error'] for e in chosen]); ranks=np.array([e[alias+'_rank'] for e in chosen])
    norms=np.array([e['true_group_norm'] for e in chosen]); estimates=np.array([e[alias+'_group_norm'] for e in chosen])
    selected=np.array([e['selected_'+alias+'_fixedK'] for e in chosen],float)
    return dict(n_missed=len(chosen),MISSED_ACTIVE_LAG_VECTOR_RMSE=float(np.sqrt(np.mean(errors**2))),
        MISSED_ACTIVE_RELATIVE_ERROR=float(np.mean(errors/norms)),MISSED_ACTIVE_NORM_RATIO=float(np.mean(estimates/norms)),
        MISSED_ACTIVE_RANK_MEAN=float(np.mean(ranks)),MISSED_ACTIVE_RANK_MEDIAN=float(np.median(ranks)),MISSED_ACTIVE_RANK_MAX=float(np.max(ranks)),
        MISSED_ACTIVE_IN_TOP_K_FRACTION=float(np.mean(selected)))


def edge_table(fits,data,retained,V,config,meta,true_spectra=None):
    rank={method:rankings(v['A'],retained,method==NC) for method,v in fits.items()}
    # The hard reference's audit remains the exact saved union, not a new norm screen.
    rank[HARD]['selected']=np.array(retained,copy=True)
    omega=np.linspace(0,np.pi,config['n_frequencies']); truth=production_spectra(data['A'],data['Q'],omega) if true_spectra is None else true_spectra
    rows=[]; m=len(retained)
    for i in range(m):
        for j in range(m):
            if i==j:
                continue
            a=data['A'][:,i,j]
            row=dict(meta,target=i,source=j,true_active=bool(data['mask'][i,j]),selected_38f=bool(retained[i,j]),
                true_group_norm=float(np.linalg.norm(a)),true_norm=float(np.linalg.norm(a)),true_integrated_GC=float(integrate_spectral_score(omega,truth[:,i,j])['integral']),
                proxy_noise_variance_target=float(V[i,i]),proxy_noise_variance_source=float(V[j,j]),K_i=int(rank[NC]['budgets'][i]),
                NC_escape2=bool(rank[NC]['escape2'][i,j]) if rank[NC]['escape2'] is not None else False)
            for method,fit in fits.items():
                alias=ALIASES[method]; estimate=fit['A'][:,i,j]
                norm=float(np.linalg.norm(estimate)); row[alias+'_group_norm']=norm; row[alias+'_norm']=norm
                row[alias+'_rank']=float(rank[method]['rank'][i,j]); row[alias+'_error']=float(np.linalg.norm(estimate-a))
                row['selected_'+alias+'_fixedK']=bool(rank[method]['selected'][i,j]) if rank[method]['selected'] is not None else np.nan
                for lag in range(len(a)):
                    row[alias+f'_A_lag{lag+1}']=float(estimate[lag])
            for lag in range(len(a)):
                row[f'true_A_lag{lag+1}']=float(a[lag])
            # Both spellings are retained where the supplied tables used them.
            for alias,lower in (('ORACLE','oracle'),('NAIVE','naive')):
                for suffix in ('group_norm','norm','rank','error'):
                    row[lower+'_'+suffix]=row[alias+'_'+suffix]
                row['selected_'+lower+'_fixedK']=row['selected_'+alias+'_fixedK']
                for lag in range(len(a)):
                    row[lower+f'_A_lag{lag+1}']=row[alias+f'_A_lag{lag+1}']
            rows.append(row)
    support=[]
    for method,r in rank.items():
        support.append(dict(meta,method=method,**support_metrics(r['selected'],data['mask'],retained)))
    missed=[e for e in rows if e['true_active'] and not e['selected_38f']]
    escaped=[e for e in rows if e['NC_escape2']]
    escape=dict(meta,NC_ESCAPE2_ACTIVE_COUNT=sum(e['true_active'] for e in escaped),NC_ESCAPE2_NULL_COUNT=sum(not e['true_active'] for e in escaped),
        NC_ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=sum(e['NC_escape2'] for e in missed)/len(missed) if missed else np.nan,
        n_missed=len(missed),n_missed_captured=sum(e['NC_escape2'] for e in missed),truth_used_in_candidates=False)
    return dict(edges=rows,support=support,escape=escape,rankings=rank)
