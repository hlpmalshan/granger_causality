"""Unchanged coefficient/H_u scores and separately labelled A-only/end-to-end GC."""
import json
import numpy as np
from src.stats.bq38_metrics import spectral_result
from src.stats.gp_ard_diagnostics import production_spectra
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.edge_uq_reporting import correlation
from src.stats.brdg38_curves import state_error,ratio
from src.stats.rhoc38_metrics import mean_geometry
from src.ssm.trfb38_basis import gaussian_basis,trf_features


def coefficient_scores(core,data,meta,trajectory,config):
    row={**core['row'],**meta}
    A,B,Q=map(np.asarray,(core['A'],core['B'],core['Q']))
    error=A-data['A']; m=len(Q); off=~np.eye(m,dtype=bool)
    row.update(A_all_RMSE=float(np.sqrt(np.mean(error**2))), A_active_RMSE=row['active_RMSE'],
        A_zero_RMSE=row['zero_RMSE'], A_self_RMSE=row['self_A_RMSE'],A_cross_RMSE=row['offdiag_A_RMSE'],
        A_relative_error=row['A_relative_frobenius_error'],
        B_relative_error=float(np.linalg.norm(B-data['B'])/np.linalg.norm(data['B'])),
        iterations=int(row['n_iter']),**state_error(trajectory,data['x']))
    row['state_MSE']=row['state_error_MSE']
    rank=point_ranking(data['mask'][off],np.linalg.norm(A,axis=0)[off],{},'unchanged lag norm')
    row['A_AUROC']=rank['ROC_AUC']
    omega=np.linspace(0,np.pi,config['n_frequencies'])
    truth=production_spectra(data['A'],data['Q'],omega)
    for label,q in (('AONLY',data['Q']),('ENDTOEND',Q)):
        metrics,ranking,_=spectral_result(A,q,data,truth,omega,np.ones((m,m),bool),{})
        row.update({f'GC_{label}_NRMSE':metrics['active_spectral_gc_NRMSE'],
                    f'GC_{label}_AUPRC':ranking['AUPRC'],f'GC_{label}_AUROC':ranking['ROC_AUC']})
    if abs(row['GC_ENDTOEND_AUPRC']-core['row']['GC_AUPRC'])>1e-12 or abs(
            row['GC_ENDTOEND_NRMSE']-core['row']['active_spectral_gc_NRMSE'])>1e-12:
        raise AssertionError('Bridge scoring changed historical end-to-end GC')
    row.update(GC_AUPRC=row['GC_AONLY_AUPRC'],GC_NRMSE=row['GC_AONLY_NRMSE'],
        GC_AUROC=row['GC_AONLY_AUROC'],GC_primary='AONLY; true Q',
        runtime_seconds=float(meta.get('runtime_seconds',0.)),reused=bool(meta.get('reused',False)))
    return row


def posterior_state_scores(posterior,truth,family):
    arrays=posterior['arrays']; state=state_error(arrays['state_mean'],truth)
    covariance=arrays['state_covariance']; diagonal=np.diagonal(covariance,axis1=1,axis2=2)
    trace=np.sum(diagonal,axis=1)
    row={f'{family}_state_MSE':state['state_error_MSE'], f'{family}_state_NRMSE':state['state_error_NRMSE'],
         f'{family}_state_global_corr':state['state_corr'],f'{family}_state_source_corr_median':state['state_source_corr_median'],
         f'{family}_posterior_trace_mean':float(np.mean(trace)),f'{family}_posterior_trace_median':float(np.median(trace)),
         f'{family}_posterior_variance_per_source':json.dumps(diagonal.mean(axis=0).tolist())}
    return row


def compare_posteriors(tp,lp,data):
    row={**posterior_state_scores(tp,data['x'],'TP'),**posterior_state_scores(lp,data['x'],'LP')}
    a,b=tp['arrays']['state_mean']-data['x'],lp['arrays']['state_mean']-data['x']
    row.update(LP_over_TP_state_MSE=ratio(row['LP_state_MSE'],row['TP_state_MSE']),
        LP_minus_TP_state_MSE=row['LP_state_MSE']-row['TP_state_MSE'],
        error_frobenius_TP=float(np.linalg.norm(a)),error_frobenius_LP=float(np.linalg.norm(b)),
        TP_LP_error_cosine_similarity=ratio(float(np.sum(a*b)),float(np.linalg.norm(a)*np.linalg.norm(b))),
        TP_LP_error_correlation=correlation(a,b))
    sources=[]
    phi=trf_features(np.vstack((data['input_prehistory'],data['u'])),gaussian_basis())[-len(data['u']):]
    for family,error,posterior in (('TP',a,tp),('LP',b,lp)):
        autocorrelations=[correlation(error[:-1,i],error[1:,i]) for i in range(error.shape[1])]
        finite=[v for v in autocorrelations if np.isfinite(v)]
        row[f'error_lag1_autocorr_median_{family}']=float(np.median(finite)) if finite else float('nan')
        geometry=mean_geometry(error,phi,f'{family}_ERROR_HISTORY_SECONDARY')
        variance=np.diagonal(posterior['arrays']['state_covariance'],axis1=1,axis2=2).mean(axis=0)
        for i,entry in enumerate(geometry):
            sources.append(dict(family=family,source=i,error_variance=float(np.var(error[:,i],ddof=0)),
                error_MSE=float(np.mean(error[:,i]**2)),error_lag1_autocorr=autocorrelations[i],
                posterior_variance_mean=float(variance[i]),error_TRF_canonical_correlation_secondary=entry['canonical_correlation']))
    return dict(row=row,sources=sources)
