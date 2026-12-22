"""Unmasked production spectral GC; selected hard-support native diagnostics."""
from types import SimpleNamespace
import numpy as np
from src.stats.trfb38_metrics import evaluate as historical_evaluate
from src.stats.intg38_metrics import score_core,point_diagnostics
from src.stats.gp_ard_diagnostics import production_spectra
from src.gc.spectral_varx_gc import integrate_spectral_score
from src.stats.edge_uq_reporting import correlation
from src.stats.spgp38_coverage import coverage


def spectral_energy(A,Q,data,config,retained=None):
    m=len(Q); off=~np.eye(m,dtype=bool); true=data['mask']&off
    retained=np.ones((m,m),bool) if retained is None else retained
    omega=np.linspace(0,np.pi,config['n_frequencies'])
    spectra=production_spectra(A,Q,omega); truth=production_spectra(data['A'],data['Q'],omega)
    energy=np.zeros((m,m)); actual=np.zeros((m,m)); edges=[]
    for i,j in zip(*np.where(off)):
        energy[i,j]=integrate_spectral_score(omega,spectra[:,i,j])['integral']
        actual[i,j]=integrate_spectral_score(omega,truth[:,i,j])['integral']
        edges.append(dict(target=i,source=j,true_active=bool(true[i,j]),selected_by_screen=bool(retained[i,j]),
            integrated_spectral_GC=float(energy[i,j]),FP_GC_energy_if_null=float(energy[i,j]) if not true[i,j] else np.nan,
            true_integrated_spectral_GC=float(actual[i,j])))
    null=energy[off&~true]; active=energy[true]; total=float(null.sum()+active.sum())
    row=dict(FP_GC_ENERGY_MEAN=float(null.mean()),FP_GC_ENERGY_MEDIAN=float(np.median(null)),
        FP_GC_ENERGY_Q90=float(np.quantile(null,.9)),FP_GC_ENERGY_Q95=float(np.quantile(null,.95)),
        FP_GC_ENERGY_MAX=float(null.max()),FP_GC_ENERGY_TOTAL=float(null.sum()),
        ACTIVE_GC_ENERGY_MEAN=float(active.mean()),ACTIVE_GC_ENERGY_MEDIAN=float(np.median(active)),ACTIVE_GC_ENERGY_TOTAL=float(active.sum()),
        FP_GC_MASS_FRACTION=float(null.sum()/total) if total>0 else np.nan,
        FP_TO_ACTIVE_GC_ENERGY_RATIO=float(null.mean()/active.mean()) if active.mean()>0 else np.nan,
        GC_spectra_finite=bool(np.isfinite(spectra).all()),
        excluded_GC_interpretation='unmasked transfer GC includes indirect paths; zero A does not imply zero transfer GC')
    for label,mask in (('RETAINED',off&~true&retained),('EXCLUDED',off&~true&~retained)):
        values=energy[mask]
        row.update({f'FP_GC_ENERGY_{label}_MEAN':float(values.mean()) if len(values) else np.nan,
            f'FP_GC_ENERGY_{label}_Q95':float(np.quantile(values,.95)) if len(values) else np.nan,
            f'FP_GC_ENERGY_{label}_TOTAL':float(values.sum())})
    return row,edges,energy


def evaluate(model,data,config,rule,with_coverage=True,screen=None):
    # Scoring view preserves the fitted parameters and cached E-step. It removes
    # the historical reporting mask, not any restriction in the fitted model.
    view=SimpleNamespace(**model.__dict__); view.smooth=model.smooth
    view.active_sources=None; view.retained_=np.ones((model.n_states,model.n_states),bool)
    view.alpha_mean_=model.alpha_mean_.copy()
    retained=getattr(model,'retained_',view.retained_)
    view.alpha_mean_[~retained]=np.inf
    original=historical_evaluate(view,data,config,rule)
    core=dict(original,A=np.asarray(model.A_mean_matrices_),Q=model.Q,alpha=view.alpha_mean_,smoothed_mean=model.smoothed_state_mean_)
    row=score_core(core,data,{},config)
    row.update(A_alpha_score_excluded='negative infinity; cannot be reactivated',
        integrated_GC_RMSE=row['integrated_gc_RMSE'],peak_GC_RMSE=row['peak_gc_RMSE'],
        mean_GC_curve_correlation=row['mean_curve_correlation'],peak_frequency_error=row['mean_peak_frequency_error'])
    energy,edges,matrix=spectral_energy(core['A'],model.Q,data,config,retained if screen is None else screen); row.update(energy)
    coefficients=[]; groups=[]
    if with_coverage:
        diagnostic,coefficients,groups=coverage(core['A'],model.A_row_covariances_,data,retained)
        row.update(diagnostic)
    row.update(Q_floor_count=row['floor_events'])
    return dict(**original,row_38f=row,edge_gc=edges,gc_energy=matrix,coverage=coefficients,group_coverage=groups,
        A=core['A'],Q=model.Q.copy(),alpha=model.alpha_mean_.copy(),native_A_row_covariances=np.asarray(model.A_row_covariances_),
        smoothed_mean=model.smoothed_state_mean_.copy())


def cheap_checkpoint(model,data):
    raw=model.smooth(data['y'],data['u'],model.A_mean_matrices_)
    row=point_diagnostics(model.A_mean_matrices_,model.B_matrices,model.Q,data,raw['smoother']['x_smooth'][:,:model.n_states])
    off=~np.eye(model.n_states,dtype=bool)
    row['A_zero_RMSE']=float(np.sqrt(np.mean((np.asarray(model.A_mean_matrices_)-data['A'])[:,off&~data['mask']]**2)))
    row.update(model.history_[-1] if model.history_ else {},iteration=model.n_iter_,observed_log_likelihood=raw['log_likelihood'])
    row.setdefault('stage','A_ONLY')
    return row
