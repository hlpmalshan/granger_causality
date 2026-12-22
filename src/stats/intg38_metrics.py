"""Inherited 38B/D scoring, with explicit END_TO_END primary GC aliases."""
from types import SimpleNamespace
import numpy as np
from src.stats.trfb38_metrics import evaluate as parent_evaluate, total_response, curve_metrics
from src.stats.brdg38_metrics import coefficient_scores
from src.stats.gp_ard_diagnostics import coefficient_metrics
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.scale84_metrics import latent_metrics
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.stats.intg38_coverage import coverage


def point_diagnostics(A,B,Q,data,state=None):
    A,B,Q=map(np.asarray,(A,B,Q)); error=A-data['A']; m=len(Q); off=~np.eye(m,dtype=bool)
    q=np.diag(Q); trueq=np.diag(data['Q'])
    H,Htrue=total_response(A,B),total_response(data['A'],data['B'])
    hu=[curve_metrics(H[:,i],Htrue[:,i])['NRMSE'] for i in range(m)]
    row=dict(A_all_RMSE=float(np.sqrt(np.mean(error**2))),
        A_active_RMSE=float(np.sqrt(np.mean(error[:,data['mask']]**2))),
        A_self_RMSE=float(np.sqrt(np.mean(error[:,~off]**2))),A_cross_RMSE=float(np.sqrt(np.mean(error[:,off]**2))),
        B_RMSE=float(np.sqrt(np.mean((B-data['B'])**2))),H_u_NRMSE=float(np.nanmean(hu)),
        Q_RMSE=float(np.sqrt(np.mean((q-trueq)**2))),Q_relative_error=float(np.linalg.norm(q-trueq)/np.linalg.norm(trueq)),
        Q_min=float(q.min()),Q_median=float(np.median(q)),Q_max=float(q.max()),Q_min_over_median=float(q.min()/np.median(q)),
        Q_CV=float(q.std()/q.mean()),trace_Q=float(q.sum()),
        spectral_radius_after_projection=float(var_companion_spectral_radius(A)))
    if state is not None:
        scores=latent_metrics(state,data['x'],{})
        row.update(state_MSE=scores['smoothed_state_MSE'],state_global_corr=scores['global_correlation'],
            state_source_corr_median=scores['median_source_correlation'],state_source_corr_q10=scores['q10_source_correlation'],
            state_source_corr_min=scores['minimum_source_correlation'],
            state_NRMSE=float(np.sqrt(np.sum((state-data['x'])**2)/np.sum((data['x']-data['x'].mean(axis=0))**2))))
    return row


def score_core(core,data,meta,config):
    trajectory=core.get('smoothed_mean')
    # Reference oracle/TP state means are diagnostic-only, never fitting inputs.
    row=coefficient_scores(core,data,meta,data['x'] if trajectory is None else trajectory,config)
    row.update(point_diagnostics(core['A'],core['B'],core['Q'],data,trajectory))
    if trajectory is None:
        for k in list(row):
            if k.startswith(('state_','normalized_state','smoothed_state')):
                row[k]=np.nan
    row.update(GC_NRMSE=row['GC_ENDTOEND_NRMSE'],GC_AUPRC=row['GC_ENDTOEND_AUPRC'],
        GC_AUROC=row['GC_ENDTOEND_AUROC'],GC_primary='ENDTOEND; fitted Q',
        A_norm_AUPRC=row['A_AUPRC'],A_norm_AUROC=row['A_AUROC'])
    adapter=SimpleNamespace(A_mean_matrices_=core['A'],alpha_mean_=core['alpha'],n_states=len(core['Q']))
    _,ranking,_=coefficient_metrics(adapter,data,{})
    row.update(A_alpha_AUROC=ranking['ROC_AUC'],A_alpha_AUPRC=ranking['AUPRC'],
        TPR_at_FPR_0p05=ranking['TPR_at_empirical_FPR_le_0p05'],
        Precision_at_FPR_0p05=ranking['precision_at_empirical_FPR_le_0p05'])
    return row


def evaluate(model,data,config,rule,oracle=False):
    result=parent_evaluate(model,data,config,rule,oracle)
    core={**result,'A':np.asarray(model.A_mean_matrices_),'Q':model.Q,'alpha':model.alpha_mean_,
          'smoothed_mean':model.smoothed_state_mean_}
    row=score_core(core,data,{},config)
    diagnostic,coefficients,groups=coverage(core['A'],model.A_row_covariances_,data)
    row.update(diagnostic,Q_floor_count=row['floor_events'])
    result.update(row=row,coverage=coefficients,group_coverage=groups,
        native_A_row_covariances=np.asarray(model.A_row_covariances_))
    return result


def checkpoint_metrics(model,data,config,rule,previous=None):
    raw=model.smooth(data['y'],data['u'],model.A_mean_matrices_)
    state=raw['smoother']['x_smooth'][:,:model.n_states]
    row=point_diagnostics(model.A_mean_matrices_,model.B_matrices,model.Q,data,state)
    row.update(model.history_[-1] if model.history_ else {},iteration=model.n_iter_,observed_log_likelihood=raw['log_likelihood'])
    if model.n_iter_ in config['spectral_checkpoint_targets'] or model.converged_ or model.n_iter_==config['maximum_iterations']:
        from src.stats.trfb38_metrics import network_metrics
        metrics,_,_,_=network_metrics(np.asarray(model.A_mean_matrices_),model.alpha_mean_,model.Q,
            data,config,raw['sufficient_statistics'],rule)
        row.update(GC_AUPRC=metrics['GC_AUPRC'],GC_NRMSE=metrics['active_spectral_gc_NRMSE'])
    return row,None,raw
