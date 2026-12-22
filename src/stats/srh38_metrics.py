"""38H paired missed-edge recovery, fixed-tier leakage and compensation."""
import numpy as np
from src.stats.spgp38_metrics import evaluate as previous_evaluate
from src.stats.spgp38_lgc_status import mark_skipped
from src.stats.gp_ard_diagnostics import production_spectra
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.edge_uq_reporting import correlation
from src.gc.spectral_varx_gc import integrate_spectral_score
from src.ssm.srh38_priors import masks,tier_names


def spectrum_bundle(data,fit,config):
    omega=np.linspace(0,np.pi,config['n_frequencies'])
    spectra=dict(TRUE=production_spectra(data['A'],data['Q'],omega),
        AONLY=production_spectra(fit['A'],data['Q'],omega),
        ENDTOEND=production_spectra(fit['A'],fit['Q'],omega))
    if not all(np.isfinite(v).all() for v in spectra.values()):
        raise FloatingPointError('Nonfinite inherited production transfer GC')
    energy={label:np.zeros(fit['Q'].shape) for label in spectra}
    for i in range(len(fit['Q'])):
        for j in range(len(fit['Q'])):
            if i!=j:
                for label,value in spectra.items():
                    energy[label][i,j]=integrate_spectral_score(omega,value[:,i,j])['integral']
    return dict(spectra=spectra,energy=energy)


def frozen_populations(data,hard,core):
    """Evaluation-only populations, published before any soft candidate fit."""
    own,_,rescue=masks(np.asarray(core,bool)); active=np.asarray(data['mask'],bool)&~own
    threshold=float(np.quantile(hard['gc_energy'][~own&~active],.95))
    return dict(missed_active=active&rescue,rescue_null=rescue&~active,
        FP95=~own&~active&(hard['gc_energy']>=threshold),FP95_threshold=threshold,
        evaluation_only=True,used_in_prior_or_fitting=False)


def summarize_edges(edges):
    """Pool edge instances, not means of unequal/empty missed-edge populations."""
    missed=[e for e in edges if e['missed_active_38f']]
    null=[e for e in edges if e['rescue_null']]
    result=dict(n_missed_active=len(missed),n_rescue_null=len(null))
    def mean(values):
        return float(np.mean(values)) if len(values) else np.nan
    def rootmean(values):
        return float(np.sqrt(np.mean(np.asarray(values)**2))) if len(values) else np.nan
    result.update(MISSED_ACTIVE_LAG_VECTOR_RMSE=rootmean([e['soft_lag_vector_error'] for e in missed]),
        MISSED_ACTIVE_HARD_ZERO_LAG_VECTOR_RMSE=rootmean([e['hard_zero_lag_vector_error'] for e in missed]),
        MISSED_ACTIVE_LAG_VECTOR_ERROR_MEAN=mean([e['soft_lag_vector_error'] for e in missed]),
        MISSED_ACTIVE_LAG_VECTOR_ERROR_MEDIAN=float(np.median([e['soft_lag_vector_error'] for e in missed])) if missed else np.nan,
        MISSED_ACTIVE_LAG_VECTOR_RELATIVE_ERROR=mean([e['soft_lag_vector_error']/e['true_group_norm'] for e in missed]),
        MISSED_ACTIVE_A_NORM_TRUE=mean([e['true_group_norm'] for e in missed]),
        MISSED_ACTIVE_A_NORM_EST=mean([e['estimated_group_norm'] for e in missed]),
        MISSED_ACTIVE_A_NORM_RATIO=mean([e['estimated_group_norm']/e['true_group_norm'] for e in missed]),
        MISSED_ACTIVE_TRUE_GC=mean([e['true_integrated_GC'] for e in missed]),
        MISSED_ACTIVE_EST_GC=mean([e['GC_ENDTOEND_estimate'] for e in missed]))
    hard=result['MISSED_ACTIVE_HARD_ZERO_LAG_VECTOR_RMSE']
    result['MISSED_ACTIVE_RMSE_REDUCTION']=1-result['MISSED_ACTIVE_LAG_VECTOR_RMSE']/hard if missed and hard>0 else np.nan
    for label,cutoff in (('IMPROVED',0.),('IMPROVED_10PCT',.10),('IMPROVED_20PCT',.20)):
        result['MISSED_ACTIVE_'+label+'_FRACTION']=mean([e['lag_vector_error_reduction']>cutoff for e in missed])
    if missed:
        truth=np.array([[e[f'true_A_lag_{k+1}'] for k in range(5)] for e in missed])
        estimate=np.array([[e[f'estimate_A_lag_{k+1}'] for k in range(5)] for e in missed])
        result['MISSED_ACTIVE_COEFF_CORRELATION']=correlation(estimate,truth)
    else:
        result['MISSED_ACTIVE_COEFF_CORRELATION']=np.nan
    for label in ('AONLY','ENDTOEND'):
        result['MISSED_ACTIVE_GC_'+label+'_NRMSE']=mean([e['GC_'+label+'_curve_NRMSE'] for e in missed])
        result['MISSED_ACTIVE_GC_'+label+'_INTEGRATED_RMSE']=rootmean([e['GC_'+label+'_estimate']-e['true_integrated_GC'] for e in missed])
    result['RESCUE_NULL_A_RMSE']=float(np.sqrt(np.mean([e['estimated_group_norm']**2/5 for e in null]))) if null else np.nan
    for prefix,values in [('RESCUE_NULL_A_NORM',np.array([e['estimated_group_norm'] for e in null])),
        *[('RESCUE_NULL_GC_'+label,np.array([e['GC_'+label+'_estimate'] for e in null])) for label in ('AONLY','ENDTOEND')]]:
        for suffix,value in (('MEAN',mean(values)),('MEDIAN',float(np.median(values)) if len(values) else np.nan),
            ('Q90',float(np.quantile(values,.9)) if len(values) else np.nan),('Q95',float(np.quantile(values,.95)) if len(values) else np.nan),
            ('MAX',float(np.max(values)) if len(values) else np.nan),('TOTAL',float(np.sum(values)))):
            result[prefix+'_'+suffix]=value
    tail=[e for e in edges if e['was_38f_FP95']]
    result.update(OLD_FP95_FRACTION_DECREASED=mean([e['OLD_FP95_GC_CHANGE']<0 for e in tail]),
        OLD_FP95_MEAN_CHANGE=mean([e['OLD_FP95_GC_CHANGE'] for e in tail]),
        OLD_FP95_Q95_CHANGE=float(np.quantile([e['GC_ENDTOEND_estimate'] for e in tail],.95)-np.quantile([e['OLD_FP95_GC_38F'] for e in tail],.95)) if tail else np.nan,
        OLD_FP95_TOTAL_ENERGY_CHANGE=float(sum(e['OLD_FP95_GC_CHANGE'] for e in tail)),
        OLD_FP95_RETAINED_TOTAL_ENERGY_CHANGE=float(sum(e['OLD_FP95_GC_CHANGE'] for e in tail if e['selected_38f'])))
    return result


def populations(data,fit,hard,core,normalization,config,kappa=None,bundle=None,frozen=None):
    own,core_off,rescue=masks(np.asarray(core,bool)); off=~own
    active=np.asarray(data['mask'],bool)&off; missed=active&rescue; null=rescue&~active
    # Freeze before inspecting any candidate output, and retain boundary ties.
    old_energy=hard['gc_energy']; expected=frozen_populations(data,hard,core)
    frozen=expected if frozen is None else frozen
    for field in ('missed_active','rescue_null','FP95'):
        if not np.array_equal(frozen[field],expected[field]):
            raise ValueError('Frozen historical evaluation population changed: '+field)
    tail=frozen['FP95']; threshold=frozen['FP95_threshold']
    bundle=spectrum_bundle(data,fit,config) if bundle is None else bundle
    energy=bundle['energy']; spectra=bundle['spectra']; tiers=tier_names(np.asarray(core,bool))
    omega=np.linspace(0,np.pi,config['n_frequencies'])
    hard_aonly=spectra['AONLY'] if np.array_equal(fit['A'],hard['A']) else production_spectra(hard['A'],data['Q'],omega)
    if not np.allclose(energy['ENDTOEND'][off],fit['gc_energy'][off],rtol=1e-12,atol=1e-14):
        raise AssertionError('38H population energy changed historical production GC')
    A=np.asarray(fit['A']); d=normalization['d']; edges=[]
    for i in range(len(core)):
        for j in range(len(core)):
            a,b=data['A'][:,i,j],A[:,i,j]; true_norm=float(np.linalg.norm(a)); norm=float(np.linalg.norm(b))
            error=float(np.linalg.norm(b-a)); lam=kappa*d[i,j] if kappa is not None and np.isfinite(kappa) and rescue[i,j] else np.nan
            e=dict(target=i,source=j,prior_tier=tiers[i,j],true_active=bool(active[i,j]),selected_38f=bool(core[i,j]),
                missed_active_38f=bool(missed[i,j]),rescue_null=bool(null[i,j]),kappa=kappa,
                rescue_precision_scale=float(d[i,j]),rescue_fixed_precision=float(lam),
                prior_tier_role='FROZEN_38H_PROVENANCE_CLASSIFICATION',
                actual_prior_family='SELF_FIXED_PRECISION' if i==j else 'HISTORICAL_IND_ARD' if kappa is None else
                    'HARD_ZERO' if np.isinf(kappa) and rescue[i,j] else tiers[i,j],
                alpha_role='SELF_FIXED_PRECISION' if i==j else 'HISTORICAL_IND_ARD' if kappa is None else
                    'NOT_APPLICABLE_HARD_ZERO' if np.isinf(kappa) and rescue[i,j] else
                    'NOT_APPLICABLE_FIXED_RESCUE_PRIOR' if rescue[i,j] else 'CORE_GROUP_ARD',
                true_group_norm=true_norm,estimated_group_norm=norm,hard_zero_lag_vector_error=true_norm,
                soft_lag_vector_error=error,lag_vector_error_reduction=1-error/true_norm if missed[i,j] and true_norm else np.nan,
                rescue_standardized_norm=norm/np.sqrt(5/lam) if np.isfinite(lam) else np.nan,
                RESCUE_STANDARDIZED_NORM=norm/np.sqrt(5/lam) if np.isfinite(lam) else np.nan,
                true_integrated_GC=float(energy['TRUE'][i,j]),GC_AONLY_estimate=float(energy['AONLY'][i,j]),
                GC_ENDTOEND_estimate=float(energy['ENDTOEND'][i,j]),GC_AONLY_energy=float(energy['AONLY'][i,j]),
                GC_ENDTOEND_energy=float(energy['ENDTOEND'][i,j]),was_38f_FP95=bool(tail[i,j]),
                OLD_FP95_GC_38F=float(old_energy[i,j]),OLD_FP95_GC_SOFT=float(energy['ENDTOEND'][i,j]),
                OLD_FP95_GC_CHANGE=float(energy['ENDTOEND'][i,j]-old_energy[i,j]),
                OLD_FP95_GC_RELATIVE_CHANGE=float((energy['ENDTOEND'][i,j]-old_energy[i,j])/old_energy[i,j]) if old_energy[i,j]>0 else np.nan)
            for lag in range(5):
                e.update({f'true_A_lag_{lag+1}':float(a[lag]),f'estimate_A_lag_{lag+1}':float(b[lag])})
            for label in ('AONLY','ENDTOEND'):
                norm_true=np.linalg.norm(spectra['TRUE'][:,i,j])
                e['GC_'+label+'_curve_NRMSE']=float(np.linalg.norm(spectra[label][:,i,j]-spectra['TRUE'][:,i,j])/max(norm_true,1e-30))
            e['HARD_GC_AONLY_curve_NRMSE']=float(np.linalg.norm(hard_aonly[:,i,j]-spectra['TRUE'][:,i,j])/max(np.linalg.norm(spectra['TRUE'][:,i,j]),1e-30))
            e['HARD_GC_AONLY_estimate']=float(integrate_spectral_score(omega,hard_aonly[:,i,j])['integral']) if i!=j else 0.
            edges.append(e)
    row=summarize_edges(edges)
    norms=np.linalg.norm(A,axis=0)
    row.update(offdiag_group_norm_median=float(np.median(norms[off])),offdiag_group_norm_q90=float(np.quantile(norms[off],.9)),
        offdiag_group_norm_q95=float(np.quantile(norms[off],.95)),core_group_norm_mean=float(norms[core_off].mean()),
        rescue_group_norm_mean=float(norms[rescue].mean()) if rescue.any() else np.nan)
    for value in (.01,.02,.05):
        row['fraction_rescue_norm_gt_'+str(value).replace('.','p')]=float(np.mean(norms[rescue]>value)) if rescue.any() else np.nan
    targets=[]
    for i in np.flatnonzero(missed.any(axis=1)):
        row_missed=[e for e in edges if e['target']==i and e['missed_active_38f']]
        old=float(old_energy[i,core_off[i]&~active[i]].sum()); new=float(energy['ENDTOEND'][i,core_off[i]&~active[i]].sum())
        targets.append(dict(target=int(i),n_missed_active=int(missed[i].sum()),
            missed_active_RMSE_reduction=summarize_edges(row_missed)['MISSED_ACTIVE_RMSE_REDUCTION'],
            TARGET_COMPENSATION_FP_ENERGY_38F=old,TARGET_COMPENSATION_FP_ENERGY_SOFT=new,
            TARGET_COMPENSATION_FP_ENERGY_CHANGE=new-old,missed_recovery_and_FP_reduction=bool(new<old and any(e['lag_vector_error_reduction']>0 for e in row_missed))))
    return dict(row=row,edges=edges,targets=targets,FP95_threshold=threshold,FP95=tail)


def evaluate(model,data,config,rule,normalization,hard,frozen=None):
    # Reuse production point/response/GC/native diagnostics with the actual NA
    # rescue alphas. Coupled legacy alpha-ranking outputs are discarded; no
    # placeholder alpha is ever fabricated for the fixed rescue family.
    value=previous_evaluate(model,data,config,rule,screen=model.core_retained_)
    row=value['row_38f']; m=model.n_states; off=~np.eye(m,dtype=bool)
    norm=point_ranking(data['mask'][off],np.linalg.norm(value['A'],axis=0)[off],{},'lag_vector_norm')
    for name in ('A_alpha_AUPRC','A_alpha_AUROC','AUPRC','ROC_AUC'):
        row[name]=np.nan
    row.update(A_alpha_score_excluded='NA: rescue has no ARD; alpha ranking only within CORE',
        TPR_at_FPR_0p05=norm['TPR_at_empirical_FPR_le_0p05'],Precision_at_FPR_0p05=norm['precision_at_empirical_FPR_le_0p05'])
    core=model.core_mask_
    ranking=point_ranking(data['mask'][core],-np.log(model.alpha_mean_[core]),{},'core-only negative log alpha')
    row.update(A_core_alpha_AUPRC=ranking['AUPRC'],A_core_alpha_AUROC=ranking['ROC_AUC'],
        alpha_role='NOT_APPLICABLE_FIXED_RESCUE_PRIOR outside core',
        Q_moment_policy=model.Q_moment_policy_,native_covariance_label='NATIVE_POSTERIOR_DIAGNOSTIC_ONLY')
    pop=populations(data,value,hard,model.core_retained_,normalization,config,model.kappa_,frozen=frozen)
    row.update(pop['row'],A_relative_change_from_38F=float(np.linalg.norm(value['A']-hard['A'])/max(np.linalg.norm(hard['A']),1e-12)))
    value.update(row=row,populations=pop,row_38f=row)
    tiers=model.prior_tiers_
    for field in ('edge_gc','group_coverage'):
        value[field]=[dict(e,prior_tier=tiers[e['target'],e['source']]) for e in value.get(field,[])]
    mark_skipped(value)
    return value
