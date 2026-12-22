"""38A inherited point metrics plus B/Q recovery and spectral attribution."""
from types import SimpleNamespace
import numpy as np
from src.stats.gp_ard_diagnostics import coefficient_metrics,spectral_metrics,production_spectra
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.scale84_metrics import latent_metrics,screen_summary
from src.stats.edge_uq_reporting import correlation
from src.ssm.bq38_moments import residual_covariance


def spectral_result(A,Q,data,truth_spectra,omega,retained,meta):
    # spectral_metrics historically reads data['Q'] for its estimate. Supply
    # estimated Q here, with immutable true spectra passed explicitly.
    adapter=SimpleNamespace(A_mean_matrices_=A,n_states=len(Q))
    working={**data,'Q':Q}
    metrics,edges,spectra=spectral_metrics(adapter,working,meta,omega,truth_spectra)
    if not np.all(np.isfinite(spectra)):
        raise FloatingPointError('Nonfinite production spectral GC')
    scores=np.trapezoid(spectra,omega,axis=0)
    scores[~retained]=0.
    off=~np.eye(len(Q),dtype=bool)
    ranking=point_ranking(data['mask'][off],scores[off],meta,'integrated_production_transfer_GC; excluded=0')
    return metrics,ranking,scores


def evaluate(data,fit,meta,truth_spectra,config,monitor):
    meta={**meta,'source':fit['source']}
    m=len(data['Q'])
    off=~np.eye(m,dtype=bool)
    alpha=np.asarray(fit['alpha_mean']).copy()
    alpha[off&~fit['retained']]=np.inf
    adapter=SimpleNamespace(A_mean_matrices_=fit['A'],n_states=m,alpha_mean_=alpha)
    with monitor.stage('LATENT_EVAL'):
        latent=latent_metrics(fit['state_mean'],data['x'],meta)
        centered=data['x']-data['x'].mean(axis=0)
        latent['normalized_state_MSE']=float(np.sum((fit['state_mean']-data['x'])**2)/np.sum(centered**2))
    with monitor.stage('A_EVAL'):
        A_recovery,_,_=coefficient_metrics(adapter,data,meta)
    with monitor.stage('NETWORK_RANKING'):
        norm=np.linalg.norm(fit['A'],axis=0)
        norm[~fit['retained']]=0.
        A_ranking=point_ranking(data['mask'][off],norm[off],meta,'lag_vector_norm; excluded=0')
    omega=np.linspace(0,np.pi,config['n_frequencies'])
    with monitor.stage('SPECTRAL_GC'):
        spectral,GC_ranking,GC_scores=spectral_result(fit['A'],fit['Q'],data,truth_spectra,omega,fit['retained'],meta)
        attribution=[]
        if meta['cell'].endswith('QEST'):
            for label,A,Q,retained in (
                ('production_Ahat_Qhat',fit['A'],fit['Q'],fit['retained']),
                ('A_error_only_Ahat_Qtrue',fit['A'],data['Q'],fit['retained']),
                ('Q_error_only_Atrue_Qhat',data['A'],fit['Q'],np.ones((m,m),bool))):
                values=spectral if label=='production_Ahat_Qhat' else spectral_result(A,Q,data,truth_spectra,omega,retained,meta)[0]
                attribution.append({**meta,'spectral_variant':label,**values,'diagnostic_only':label!='production_Ahat_Qhat'})
    with monitor.stage('B_RECOVERY_EVAL'):
        B,B_true=np.asarray(fit['B']),np.asarray(data['B'])
        error=B-B_true
        structural_zeros=bool(np.any(B_true==0))
        B_recovery={**meta,'B_relative_error':float(np.linalg.norm(error)/np.linalg.norm(B_true)),
            'B_RMSE':float(np.sqrt(np.mean(error**2))),'B_has_structural_zeros':structural_zeros,
            'B_active_RMSE':float(np.sqrt(np.mean(error[B_true!=0]**2))) if structural_zeros else np.nan,
            'condition_number_SUU':fit['condition_number_SUU'],'epsilon_B':fit['epsilon_B'],'N_eff':fit['raw_moments']['N_eff']}
        for lag in range(3):
            B_recovery.update({f'B_lag{lag}_RMSE':float(np.sqrt(np.mean(error[lag]**2))),
                f'B_lag{lag}_relative_error':float(np.linalg.norm(error[lag])/np.linalg.norm(B_true[lag])),
                f'B_lag{lag}_correlation':correlation(B[lag],B_true[lag])})
        U=fit['raw_moments']['U']
        prediction,truth=U@np.hstack(B).T,U@np.hstack(B_true).T
        B_response={**meta,'B_response_NMSE':float(np.sum((prediction-truth)**2)/np.sum((truth-truth.mean(axis=0))**2)),
            'B_response_correlation':correlation(prediction,truth),'samples':len(U)}
    with monitor.stage('Q_RECOVERY_EVAL'):
        q,qtrue=np.diag(fit['Q']),np.diag(data['Q'])
        Q_recovery={**meta,'Q_diag_relative_error':float(np.linalg.norm(q-qtrue)/np.linalg.norm(qtrue)),
            'Q_diag_RMSE':float(np.sqrt(np.mean((q-qtrue)**2))),'mean_q_hat':float(q.mean()),'median_q_hat':float(np.median(q)),
            'std_q_hat':float(q.std(ddof=0)),'min_q_hat':float(q.min()),'max_q_hat':float(q.max()),
            'CV_Q':float(q.std(ddof=0)/q.mean()),'source_SD_ddof':0,
            'Q_floor_affected_iterations':len(fit['Q_floor_activations']),
            'Q_floor_activation_count':sum(len(v['sources']) for v in fit['Q_floor_activations']),
            'Q_floor_repeated_suspicious':fit['Q_floor_repeated_suspicious']}
        Sw=residual_covariance(fit['raw_moments'],np.hstack(fit['A']),np.hstack(B))
        if not np.all(np.isfinite(Sw)):
            raise FloatingPointError('Nonfinite expected residual covariance')
        diagonal=np.diag(Sw)
        valid=bool(np.all(diagonal>0))
        corr=Sw/np.sqrt(np.outer(diagonal,diagonal)) if valid else np.full_like(Sw,np.nan)
        residual={**meta,'rho_off':float(np.linalg.norm(Sw-np.diag(diagonal))/np.linalg.norm(Sw)),
            'N_eff':fit['raw_moments']['N_eff'],'correlation_diagonal_valid':valid,
            'minimum_eigenvalue_Sw':float(np.linalg.eigvalsh(Sw).min())}
        for matrix,suffix in ((Sw,''),(corr,'_correlation')):
            values=np.abs(matrix[off])
            for name,value in (('max_abs_offdiag',values.max()),('mean_abs_offdiag',values.mean()),
                               ('median_abs_offdiag',np.median(values)),('q95_abs_offdiag',np.quantile(values,.95))):
                residual[name+suffix]=float(value)
        residual['rho_off_correlation']=float(np.linalg.norm(corr-np.diag(np.diag(corr)))/np.linalg.norm(corr)) if valid else np.nan
    row={**meta,**latent,**A_recovery,**spectral,
        'A_norm_AUPRC':A_ranking['AUPRC'],'A_norm_TPR':A_ranking['TPR_at_empirical_FPR_le_0p05'],
        'GC_AUPRC':GC_ranking['AUPRC'],'GC_TPR':GC_ranking['TPR_at_empirical_FPR_le_0p05'],
        **{k:B_recovery[k] for k in ('B_relative_error','B_RMSE')},
        **{k:Q_recovery[k] for k in ('Q_diag_relative_error','Q_diag_RMSE','CV_Q')},
        'B_response_NMSE':B_response['B_response_NMSE'],'rho_off':residual['rho_off'],
        'converged':fit['converged'],'n_iter':fit['n_iter'],'final_radius':fit['final_radius'],
        'unstable_raw_final_fit':fit['last_iteration']['spectral_radius_before_projection']>=1.,
        'Q_floor_repeated_suspicious':fit['Q_floor_repeated_suspicious']}
    return dict(row=row,latent=latent,A_recovery=A_recovery,A_ranking=A_ranking,spectral=spectral,
        GC_ranking=GC_ranking,B_recovery=B_recovery,B_response=B_response,Q_recovery=Q_recovery,
        residual=residual,Sw=Sw,q_hat=q,attribution=attribution,A_norm_scores=norm,integrated_GC_scores=GC_scores)


def support_diagnostics(support,truth,values,baseline_support,baseline_values,meta):
    summary=screen_summary(support,truth,meta)
    summary['target_support_sizes']=[len(row)-1 for row in support['sources']]
    off=~np.eye(len(truth),dtype=bool)
    a,b=support['retained']&off,baseline_support['retained']&off
    both=int(np.sum(a&b))
    stability={**meta,'support_Jaccard':both/max(int(np.sum(a|b)),1),
        'fraction_C00_edges_retained':both/max(int(b.sum()),1),
        'fraction_new_candidates':int(np.sum(a&~b))/max(int(a.sum()),1),
        'Spearman_ALPHA_score_vs_C00':correlation(values['scores']['ALPHA'][off],baseline_values['scores']['ALPHA'][off],rank=True),
        'Spearman_MOMENT_score_vs_C00':correlation(values['scores']['MOMENT'][off],baseline_values['scores']['MOMENT'][off],rank=True)}
    return summary,stability
