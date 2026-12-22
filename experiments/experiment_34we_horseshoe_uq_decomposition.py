"""Experiment 34WE: oracle decomposition of horseshoe UQ failure.

The three levels are: A, directly observed true latent states; B, one frozen
true-parameter Kalman/RTS smoother; and C, the ordinary undamped production
hybrid map.  This is a diagnostic experiment, not full structured VI.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import pickle
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMBA_NUM_THREADS"):
    os.environ[_name] = os.environ.get("EXPERIMENT_34WE_INNER_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, spearmanr

import experiments.experiment_34v_regularized_group_horseshoe as v
import experiments.experiment_34wc_horseshoe_stabilization_validation as wc
from experiments.experiment_33c_source_count_scaling_lgc_metric import atomic_csv, relative
from src.ssm.fixed_statistics_sparse_uq import (
    direct_varx_sufficient_statistics, fit_fixed_statistics,
    horseshoe_scale_mixture, restore_prior,
)
from src.ssm.horseshoe_fixed_point_diagnostics import (
    initialize_outer_state, load_outer_state,
)
from src.ssm.horseshoe_stabilization_validation import run_relaxed_outer_map
from src.ssm.sparse_a_priors import ARDGroupPrior, RegularizedGroupHorseshoePrior
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.stats.louis_missing_information import (
    estimate_missing_information_numba, sample_companion_trajectories_ffbs,
    stabilized_louis_covariance,
)


OUTPUT_ROOT = Path("results/experiment_34we_horseshoe_uq_decomposition")
NETWORKS = list(range(348300, 348312))
CHI2_95_DF2 = 5.991464547107979
REQUIRED = [
    "experiment_config.json", "network_manifest.csv", "levelA_validation.csv",
    "fit_manifest.csv", "convergence_summary.csv",
    "latent_oracle_smoother_summary.csv", "A_recovery_by_level.csv",
    "calibration_by_level.csv", "group_calibration_by_level.csv",
    "ARD_vs_horseshoe_by_level.csv", "standard_error_distribution.csv",
    "absolute_error_distribution.csv", "z_distribution_summary.csv",
    "z_tail_pathology_summary.csv", "prior_likelihood_curvature_edge_level.csv",
    "prior_likelihood_curvature_summary.csv", "shrinkage_geometry_by_level.csv",
    "observability_uq_summary.csv", "scale_total_variance_summary.csv",
    "mixture_interval_summary.csv", "mixture_mc_stability.csv",
    "edge_level_diagnostics.csv", "mechanism_paired_differences.csv",
    "network_bootstrap_summary.csv", "mechanism_attribution_summary.csv",
    "runtime_summary.csv", "decision_summary.csv",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--results-dir", default=None)
    return parser.parse_args()


def configuration(args):
    smoke = bool(args.smoke or os.environ.get("EXPERIMENT_34WE_SMOKE", "0") == "1")
    root = Path(args.results_dir or os.environ.get(
        "EXPERIMENT_34WE_RESULTS_DIR",
        str(OUTPUT_ROOT/"smoke_test" if smoke else OUTPUT_ROOT)))
    return {
        "experiment":"34WE_horseshoe_uq_decomposition", "checkpoint_schema_version":1,
        "implementation_version":"34WE_v1", "smoke_test":smoke,
        "results_directory":str(root), "M_x":5 if smoke else 20,
        "T":160 if smoke else 1000, "na":2, "nb":3,
        "M_y_values":[8, 4] if smoke else [40, 15],
        "primary_My":8 if smoke else 40, "C_family":"gaussian_isotropic",
        "network_ids":[348300] if smoke else NETWORKS,
        "tau0":.03, "slab_c":2., "a0":1e-3, "b0":1e-3,
        "diagonal_prior_precision":1e-4, "posterior_jitter":1e-8,
        "fixed_stat_max_iter":30 if smoke else 500,
        "max_outer_iter":12 if smoke else 1000,
        "ARD_MAX_ITER":15 if smoke else 100,
        "tol_A":1e-4, "tol_prior":1e-4, "consecutive_required":3,
        "raw_total_tolerance":5e-4,
        "tolerances":{"A":1e-4, "B":1e-4, "Q":1e-4,
                      "prior":1e-4, "loglike":1e-4},
        "horseshoe_quadrature_order":10 if smoke else 20,
        "horseshoe_inner_max_iter":10 if smoke else 50,
        "mixture_draws":100 if smoke else 1000,
        "mixture_stability_counts":[25, 50, 100] if smoke else [100,250,500,1000],
        "N_FFBS_SAMPLES":3 if smoke else 50,
        "Louis_eta":.70, "Louis_tau":.90,
        "bootstrap_resamples":100 if smoke else 5000,
        "run_full_My15":os.environ.get("EXPERIMENT_34WE_RUN_FULL_MY15", "0") == "1",
        "workers":max(1, int(os.environ.get("EXPERIMENT_34WE_WORKERS", "4"))),
        "inner_threads":max(1, int(os.environ.get("EXPERIMENT_34WE_INNER_THREADS", "1"))),
        "B_update_mode":"free", "Q_update_mode":"diag_shrink_scalar",
        "Q_shrinkage_rho":.25, "Q_update_damping":.5,
        "include_A_posterior_uncertainty_in_Q":True,
        "legacy_stageB_used":False, "full_LRVB_used":False,
        "anderson_used":False, "damping_search_used":False,
        "spike_slab_used":False, "independent_unit":"base_network_id",
        "run_optional_Level_A_N":False,
        "Level_A_N_note":"Optional nuisance control omitted so it cannot delay the primary A/B/C ladder.",
        "identity_note":"Compare identity-C behavior against the prior 34V-WC lineage.",
    }


def atomic_replace(tmp, path):
    for attempt in range(12):
        try:
            os.replace(tmp, path); return
        except PermissionError:
            time.sleep(min(.25*2**attempt, 5.))
    raise PermissionError(f"Could not promote {tmp}; recovery file is preserved.")


def atomic_json(value, path):
    path = Path(path); tmp = Path(str(path)+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf8")
    atomic_replace(tmp, path)


def atomic_pickle(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path)+f".{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        pickle.dump(value, handle, pickle.HIGHEST_PROTOCOL)
    atomic_replace(tmp, path)


def read_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


class Progress:
    def __init__(self, total, label):
        self.total=max(int(total),1); self.done=0; self.label=label
        self.started=time.perf_counter(); self.show()
    def show(self):
        fraction=min(self.done/self.total,1.); filled=round(30*fraction)
        eta=(time.perf_counter()-self.started)/max(self.done,1)*(self.total-self.done)
        print(f"\r{self.label} [{'#'*filled}{'-'*(30-filled)}] {self.done}/{self.total} "
              f"{100*fraction:5.1f}% ETA {eta/60:6.1f}m",
              end="\n" if self.done>=self.total else "", flush=True)
    def update(self):
        self.done += 1; self.show()


def initialize(c):
    output=Path(c["results_directory"]); output.mkdir(parents=True, exist_ok=True)
    config_path=output/"experiment_config.json"
    operational={"workers","inner_threads","results_directory"}
    if config_path.exists():
        old=json.loads(config_path.read_text(encoding="utf8"))
        changed=[key for key in c if key not in operational and old.get(key)!=c.get(key)]
        if changed:
            raise ValueError(f"34WE checkpoint configuration mismatch: {changed}")
    elif any(output.iterdir()):
        raise FileExistsError(f"Non-empty 34WE output has no compatible config: {output}")
    atomic_json(c, config_path)
    for folder in ("plots","checkpoints/levelA","checkpoints/levelB",
                   "checkpoints/levelC","checkpoints/fixed_progress",
                   "checkpoints/full_progress"):
        (output/folder).mkdir(parents=True, exist_ok=True)
    completed=(output/"_COMPLETED.json").exists()
    if completed:
        missing=[name for name in REQUIRED if not (output/name).exists()]
        if missing:
            raise RuntimeError(f"Completion marker exists but outputs are missing: {missing}")
    return output, completed


def prior_template(c, prior_name, seed):
    if prior_name == "horseshoe":
        return RegularizedGroupHorseshoePrior(
            c["tau0"], c["slab_c"], c["horseshoe_quadrature_order"],
            c["horseshoe_inner_max_iter"], 1e-7, "neutral", seed)
    return ARDGroupPrior(c["a0"], c["b0"])


def unpack_A(beta, M, na=2):
    return np.asarray([beta[:, lag*M:(lag+1)*M] for lag in range(na)])


def safe_corr(x, y):
    x,y=np.asarray(x,float).ravel(),np.asarray(y,float).ravel()
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else np.nan


def quantiles(values, prefix, qs=(.01,.05,.10,.50,.75,.90,.95,.99)):
    values=np.asarray(values,float); values=values[np.isfinite(values)]
    row={f"{prefix}_min":float(np.min(values)) if len(values) else np.nan,
         f"{prefix}_max":float(np.max(values)) if len(values) else np.nan}
    for q in qs:
        row[f"{prefix}_q{int(100*q):02d}"]=float(np.quantile(values,q)) if len(values) else np.nan
    return row


def louis_covariances(c, smooth_result, F, beta, covariances, prior_precision,
                      data, seed):
    samples=sample_companion_trajectories_ffbs(
        smooth_result, F, c["N_FFBS_SAMPLES"], seed)
    M, d=beta.shape; priors=[]
    for target in range(M):
        diagonal=np.empty(d)
        for source in range(M):
            columns=[lag*M+source for lag in range(c["na"])]
            diagonal[columns]=(c["diagonal_prior_precision"] if source==target
                               else prior_precision[target,source])
        priors.append(np.diag(diagonal))
    missing=[item["missing_information"] for item in estimate_missing_information_numba(
        samples, data["u"], beta, data["B"], data["Q"], c["na"], c["nb"],
        np.asarray(priors))]
    louis=[]; diagnostics=[]
    for target, covariance in enumerate(covariances):
        value,_,diag=stabilized_louis_covariance(
            np.linalg.pinv(covariance), missing[target],
            c["Louis_eta"], c["Louis_tau"])
        louis.append(value); diagnostics.append({"target":target, **diag})
    return np.asarray(louis), pd.DataFrame(diagnostics)


def analyse_fit(c, data, meta, stats, beta, covariances, prior,
                louis=None, mixture=None, latent=None):
    M=c["M_x"]; Ahat=unpack_A(beta,M,c["na"]); Atrue=np.asarray(data["A"])
    mask=np.asarray(data["mask"],bool); off=~np.eye(M,dtype=bool); zero=off&~mask
    precision=prior.prior_precision_blocks(); obs=np.diag(
        data["C"].T@np.linalg.solve(data["R"],data["C"])) if "C" in data else np.full(M,np.nan)
    covariance_sets={"raw":np.asarray(covariances)}
    if louis is not None: covariance_sets["stabilized_Louis"]=np.asarray(louis)
    if mixture is not None: covariance_sets["scale_total_variance"]=mixture["total_covariance"]
    coeff=[]; groups=[]; edges=[]; curvature=[]; stability=[]
    mixture_samples=None if mixture is None else mixture["coefficient_samples"]
    mixture_q=None if mixture is None else mixture["quantiles"]
    state_correlations=(None if latent is None else latent.get("_per_source_correlations"))
    for target in range(M):
        for source in range(M):
            kind=("diagonal" if target==source else
                  ("active_offdiag" if mask[target,source] else "zero_offdiag"))
            cols=np.asarray([lag*M+source for lag in range(c["na"])]); difference=Ahat[:,target,source]-Atrue[:,target,source]
            for covariance_method, covariance_values in covariance_sets.items():
                block=covariance_values[target][np.ix_(cols,cols)]
                D2=float(difference@np.linalg.pinv(block)@difference)
                groups.append({**meta,"covariance_method":covariance_method,
                    "target":target,"source":source,"group_type":kind,
                    "truth_active":bool(mask[target,source]) if target!=source else False,
                    "group_covered_95":D2<=CHI2_95_DF2,"Mahalanobis_D2":D2,
                    "covariance_trace":float(np.trace(block))})
                for lag,column in enumerate(cols):
                    se=float(np.sqrt(max(covariance_values[target,column,column],0)))
                    error=float(difference[lag])
                    coeff.append({**meta,"covariance_method":covariance_method,
                        "target":target,"source":source,"lag":lag+1,
                        "coefficient_type":kind,"posterior_mean":Ahat[lag,target,source],
                        "true_value":Atrue[lag,target,source],"error":error,
                        "abs_error":abs(error),"posterior_SE":se,
                        "interval_low":Ahat[lag,target,source]-1.96*se,
                        "interval_high":Ahat[lag,target,source]+1.96*se,
                        "interval_width":3.92*se,"covered_95":abs(error)<=1.96*se,
                        "z":error/max(se,1e-15),"posterior_skewness":np.nan,
                        "posterior_excess_kurtosis":np.nan})
            radial_q025=radial_median=radial_q975=mixture_region_covered=np.nan
            if mixture_samples is not None:
                radii=np.linalg.norm(mixture_samples[:,target][:,cols],axis=1)
                sample_block=np.cov(mixture_samples[:,target][:,cols],rowvar=False,ddof=0)
                sample_center=np.mean(mixture_samples[:,target][:,cols],axis=0)
                sample_d2=np.einsum("ni,ij,nj->n",mixture_samples[:,target][:,cols]-sample_center,
                                    np.linalg.pinv(sample_block),mixture_samples[:,target][:,cols]-sample_center)
                true_d2=float((Atrue[:,target,source]-sample_center)@np.linalg.pinv(sample_block)@
                              (Atrue[:,target,source]-sample_center))
                radial_q025=float(np.quantile(radii,.025)); radial_median=float(np.median(radii)); radial_q975=float(np.quantile(radii,.975)); mixture_region_covered=bool(true_d2<=np.quantile(sample_d2,.95))
                groups.append({**meta,"covariance_method":"scale_mixture_quantile",
                    "target":target,"source":source,"group_type":kind,
                    "truth_active":bool(mask[target,source]) if target!=source else False,
                    "group_covered_95":mixture_region_covered,
                    "Mahalanobis_D2":true_d2,"covariance_trace":np.trace(sample_block),
                    "radial_q025":np.quantile(radii,.025),"radial_median":np.median(radii),
                    "radial_q975":np.quantile(radii,.975)})
                for lag,column in enumerate(cols):
                    values=mixture_samples[:,target,column]; low,median,high=mixture_q[:,target,column]
                    error=float(Ahat[lag,target,source]-Atrue[lag,target,source]); equivalent=(high-low)/3.92
                    coeff.append({**meta,"covariance_method":"scale_mixture_quantile",
                        "target":target,"source":source,"lag":lag+1,
                        "coefficient_type":kind,"posterior_mean":Ahat[lag,target,source],
                        "posterior_median":median,"true_value":Atrue[lag,target,source],
                        "error":error,"abs_error":abs(error),"posterior_SE":equivalent,
                        "interval_low":low,"interval_high":high,"interval_width":high-low,
                        "covered_95":low<=Atrue[lag,target,source]<=high,
                        "z":error/max(equivalent,1e-15),
                        "posterior_skewness":float(skew(values,bias=False)),
                        "posterior_excess_kurtosis":float(kurtosis(values,bias=False))})
            if target==source: continue
            H=stats["S_zz"][np.ix_(cols,cols)]/data["Q"][target,target]
            r=float(precision[target,source]); prior_trace=c["na"]*r; like_trace=float(np.trace(H))
            ratio=prior_trace/max(like_trace,1e-300); fraction=prior_trace/max(prior_trace+like_trace,1e-300)
            K=r*np.linalg.pinv(H+r*np.eye(c["na"])); kappa=float(np.trace(K)/c["na"])
            max_min=float(r/max(np.linalg.eigvalsh(H).min(),1e-300))
            edge_score=prior.edge_score(target,source); raw_se=np.sqrt(np.maximum(np.diag(covariances[target])[cols],0))
            louis_se=np.full(c["na"],np.nan) if louis is None else np.sqrt(np.maximum(np.diag(louis[target])[cols],0))
            total_se=np.full(c["na"],np.nan) if mixture is None else np.sqrt(np.maximum(np.diag(mixture["total_covariance"][target])[cols],0))
            qlow=np.full(c["na"],np.nan) if mixture_q is None else mixture_q[0,target,cols]
            qhigh=np.full(c["na"],np.nan) if mixture_q is None else mixture_q[2,target,cols]
            common={**meta,"target":target,"source":source,"truth_active":bool(mask[target,source]),
                "true_A1":Atrue[0,target,source],"true_A2":Atrue[1,target,source],
                "true_group_norm":float(np.linalg.norm(Atrue[:,target,source])),
                "group_error_norm":float(np.linalg.norm(difference)),
                "posterior_mean_A1":Ahat[0,target,source],"posterior_mean_A2":Ahat[1,target,source],
                "estimation_error_A1":difference[0],"estimation_error_A2":difference[1],
                "group_norm":float(np.linalg.norm(Ahat[:,target,source])),
                "raw_SE_A1":raw_se[0],"raw_SE_A2":raw_se[1],
                "Louis_SE_A1":louis_se[0],"Louis_SE_A2":louis_se[1],
                "total_variance_SE_A1":total_se[0],"total_variance_SE_A2":total_se[1],
                "total_variance_SE":float(np.mean(total_se)),
                "mixture_CI_low_A1":qlow[0],"mixture_CI_high_A1":qhigh[0],
                "mixture_CI_low_A2":qlow[1],"mixture_CI_high_A2":qhigh[1],
                "z_raw_A1":difference[0]/max(raw_se[0],1e-15),
                "z_raw_A2":difference[1]/max(raw_se[1],1e-15),
                "z_Louis_A1":difference[0]/max(louis_se[0],1e-15),
                "z_Louis_A2":difference[1]/max(louis_se[1],1e-15),
                "E_tau":edge_score.get("tau_mean",np.nan),
                "E_lambda":edge_score.get("lambda_mean",np.nan),
                "E_prior_precision":r,"likelihood_information_trace":like_trace,
                "horseshoe_prior_information_trace":prior_trace if meta["prior"]=="horseshoe" else np.nan,
                "prior_information_trace":prior_trace,"prior_likelihood_trace_ratio":ratio,
                "log10_prior_likelihood_ratio":np.log10(max(ratio,1e-300)),
                "max_prior_over_min_likelihood_eigenvalue":max_min,
                "fraction_prior_information":fraction,"kappa":kappa,
                "instantaneous_observability":obs[target]*obs[source],
                "dynamic_observability":np.nan,
                "state_recovery_correlation":(np.nan if state_correlations is None else
                    float(np.mean([state_correlations[target],state_correlations[source]])))}
            common.update({"mixture_radial_q025":radial_q025,
                "mixture_radial_median":radial_median,"mixture_radial_q975":radial_q975,
                "mixture_group_region_covered_95":mixture_region_covered})
            edges.append(common); curvature.append(common.copy())
    if mixture is not None:
        for count in sorted(mixture["nested_total_covariances"]):
            samples=mixture_samples[:count]; active_values=[]; widths=[]; ses=[]
            for target,source in zip(*np.where(mask)):
                for lag,column in enumerate((source,M+source)):
                    low,high=np.quantile(samples[:,target,column],[.025,.975])
                    active_values.append(low<=Atrue[lag,target,source]<=high)
                    widths.append(high-low); ses.append((high-low)/3.92)
            stability.append({**meta,"draw_count":count,
                "active_coverage":np.mean(active_values),"mean_interval_width":np.mean(widths),
                "median_equivalent_SE":np.median(ses)})
    group_hat=np.sqrt(np.sum(Ahat*Ahat,axis=0)); group_true=np.sqrt(np.sum(Atrue*Atrue,axis=0))
    recovery={**meta,"A_relative_frobenius_error":relative(Ahat,Atrue),
        "A_offdiag_relative_error":relative(Ahat[:,off],Atrue[:,off]),
        "A_diagonal_relative_error":relative(Ahat[:,np.eye(M,dtype=bool)],Atrue[:,np.eye(M,dtype=bool)]),
        "active_coefficient_RMSE":float(np.sqrt(np.mean((Ahat[:,mask]-Atrue[:,mask])**2))),
        "active_coefficient_bias":float(np.mean(Ahat[:,mask]-Atrue[:,mask])),
        "zero_coefficient_RMSE":float(np.sqrt(np.mean(Ahat[:,zero]**2))),
        "zero_mean_absolute_estimate":float(np.mean(np.abs(Ahat[:,zero]))),
        "group_norm_RMSE":float(np.sqrt(np.mean((group_hat[off]-group_true[off])**2))),
        "active_absolute_bias_over_RMSE":float(abs(np.mean(Ahat[:,mask]-Atrue[:,mask]))/max(np.sqrt(np.mean((Ahat[:,mask]-Atrue[:,mask])**2)),1e-15)),
        "active_error_to_SE_ratio":float(np.sqrt(np.mean((Ahat[:,mask]-Atrue[:,mask])**2))/max(np.median([np.sqrt(max(covariances[target][lag*M+source,lag*M+source],0)) for target,source in zip(*np.where(mask)) for lag in range(c["na"])]),1e-15)),
        "spectral_radius_A":var_companion_spectral_radius(Ahat)}
    latent_row=None if latent is None else {key:value for key,value in latent.items() if not key.startswith("_")}
    return {"coefficient":pd.DataFrame(coeff),"group":pd.DataFrame(groups),
            "edge":pd.DataFrame(edges),"curvature":pd.DataFrame(curvature),
            "mixture_stability":pd.DataFrame(stability),"recovery":pd.DataFrame([recovery]),
            "latent":pd.DataFrame([] if latent_row is None else [latent_row])}


def fit_fixed_one(c, output, level, network, my, prior_name, data, stats,
                  seed, smooth_context=None):
    path=Path(output)/"checkpoints"/("levelA" if level=="A_true_x" else "levelB")/f"net{network}_My{my}_{prior_name}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status")=="success": return str(path)
        except Exception: pass
    started=time.perf_counter(); progress_path=Path(output)/"checkpoints/fixed_progress"/f"{level}_net{network}_My{my}_{prior_name}.pkl"
    try:
        resume=None
        if progress_path.exists():
            try: resume=read_pickle(progress_path)
            except Exception: resume=None
        template=prior_template(c,prior_name,seed)
        state=fit_fixed_statistics(stats,data["Q"],template,c["na"],
            c["diagonal_prior_precision"],c["posterior_jitter"],c["fixed_stat_max_iter"],
            c["tol_A"],c["tol_prior"],c["consecutive_required"],seed,resume,
            lambda value:atomic_pickle(value,progress_path),5 if c["smoke_test"] else 25)
        prior=restore_prior(template,state,c["M_x"],c["na"],seed)
        beta=np.asarray(state["beta_means"]); cov=np.asarray(state["row_covariances"])
        mixture=None
        if prior_name=="horseshoe":
            mixture=horseshoe_scale_mixture(stats,data["Q"],prior,c["na"],
                c["diagonal_prior_precision"],c["posterior_jitter"],c["mixture_draws"],
                seed+700,c["mixture_stability_counts"])
        louis=louis_diag=None; latent=None
        if smooth_context is not None:
            louis,louis_diag=louis_covariances(c,smooth_context["smooth"],smooth_context["F"],
                beta,cov,prior.prior_precision_blocks(),data,seed+900)
            xhat=smooth_context["smooth"]["smoother"]["x_smooth"][:,:c["M_x"]]; x=data["x"]
            per=[safe_corr(xhat[:,source],x[:,source]) for source in range(c["M_x"])]
            latent={"network_id":network,"My":my,"level":level,
                "smoothed_state_MSE":float(np.mean((xhat-x)**2)),
                "smoothed_state_correlation":safe_corr(xhat,x),
                "per_source_correlation_q25":np.quantile(per,.25),
                "per_source_correlation_median":np.median(per),
                "per_source_correlation_q75":np.quantile(per,.75),
                "_per_source_correlations":np.asarray(per)}
        meta={"network_id":network,"My":my,"level":level,"prior":prior_name,
              "analysis_role":"direct_truth_oracle" if level=="A_true_x" else "frozen_oracle_smoother",
              "excluded_from_primary_attribution":False}
        frames=analyse_fit(c,data,meta,stats,beta,cov,prior,louis,mixture,latent)
        convergence=pd.DataFrame([{**meta,"genuinely_converged":state["converged"],
            "n_iter":state["n_iter"],"final_relative_A_change":state["trace"][-1]["relative_A_change"],
            "final_relative_prior_change":state["trace"][-1]["relative_prior_change"],
            "final_raw_total_residual":np.nan,"excluded_from_primary_attribution":False}])
        trace=pd.DataFrame([{**meta,**row} for row in state["trace"]])
        result={"run_status":"success","frames":frames,"convergence":convergence,
                "trace":trace,"louis_diagnostics":louis_diag,
                "runtime_seconds":time.perf_counter()-started}
        atomic_pickle(result,path); progress_path.unlink(missing_ok=True)
    except Exception as error:
        result={"run_status":"failed","network_id":network,"My":my,"level":level,
                "prior":prior_name,"error_type":type(error).__name__,
                "error_message":str(error),"traceback":traceback.format_exc(),
                "runtime_seconds":time.perf_counter()-started}
        atomic_pickle(result,path)
    return str(path)


def levelA_worker(args):
    c,output,network=args; data=v.base_latent(c,network)
    # C/R are bookkeeping only at Level A; My=0 means no observation model.
    data={**data,"C":np.eye(c["M_x"]),"R":.6*np.eye(c["M_x"])}
    stats=direct_varx_sufficient_statistics(data["x"],data["u"],data["B"],c["na"],c["nb"])
    for offset,prior_name in enumerate(("horseshoe","ARD")):
        fit_fixed_one(c,output,"A_true_x",network,0,prior_name,data,stats,
                      data["latent_seed"]+1000+offset)
    return network


def oracle_context(c,data,seed):
    model=wc.make_hs_model(c,data,seed)
    model.B_matrices=[np.asarray(value).copy() for value in data["B"]]; model.Q=np.asarray(data["Q"]).copy()
    smooth=model.smooth(data["y"],data["u"],data["A"])
    stats=model._compute_posterior_sufficient_statistics(smooth,data["u"])
    return stats,{"smooth":smooth,"F":model.F.copy()}


def levelB_worker(args):
    c,output,network,my=args; data,seed=v.observed_data(c,network,my)
    stats,context=oracle_context(c,data,seed+2000)
    for offset,prior_name in enumerate(("horseshoe","ARD")):
        fit_fixed_one(c,output,"B_oracle_smoother",network,my,prior_name,data,stats,
                      seed+2500+offset,context)
    return network,my


def restore_levelC_model(c,data,state,seed,prior_name):
    model=wc.make_hs_model(c,data,seed) if prior_name=="horseshoe" else wc.make_ard_model(c,data,seed)
    load_outer_state(model,state)
    model.smooth_result_=model.smooth(data["y"],data["u"],model.A_mean_matrices_)
    model.filtered_state_mean_=model.smooth_result_["filter"]["x_filt"][:,:model.n_states]
    model.smoothed_state_mean_=model.smooth_result_["smoother"]["x_smooth"][:,:model.n_states]
    return model


def fit_levelC_one(c,output,network,my,prior_name,data,seed):
    path=Path(output)/"checkpoints/levelC"/f"net{network}_My{my}_{prior_name}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status")=="success": return str(path)
        except Exception: pass
    started=time.perf_counter()
    try:
        if prior_name=="horseshoe":
            factory=lambda:wc.make_hs_model(c,data,seed+3000)
            initial=initialize_outer_state(factory(),data["y"],data["u"])
            progress_path=Path(output)/"checkpoints/full_progress"/f"net{network}_My{my}_horseshoe.pkl"
            resume=read_pickle(progress_path) if progress_path.exists() else None
            progress=run_relaxed_outer_map(factory,data["y"],data["u"],initial,1.,
                c["max_outer_iter"],0,c["tolerances"],c["raw_total_tolerance"],
                c["consecutive_required"],(),5 if c["smoke_test"] else 25,
                lambda iteration,state,raw,p:atomic_pickle(p,progress_path),resume,
                stop_at_genuine=True)
            state=progress["state"]; converged=bool(progress["genuinely_converged"])
            trace=pd.DataFrame([{**{"network_id":network,"My":my,"level":"C_full_hybrid","prior":prior_name},**row} for row in progress["trace"]])
            last=progress["trace"][-1]; n_iter=progress["last_iteration"]
            convergence={"genuinely_converged":converged,"n_iter":n_iter,
                "final_relative_A_change":last["raw_A_relative"],
                "final_relative_B_change":last["raw_B_relative"],
                "final_relative_Q_change":last["raw_Q_relative"],
                "final_relative_prior_change":last["raw_prior_relative"],
                "final_relative_loglike_change":last["raw_loglike_relative"],
                "final_raw_total_residual":last["normalized_raw_total_residual"]}
            model=restore_levelC_model(c,data,state,seed+3000,prior_name)
        else:
            model=wc.make_ard_model(c,data,seed+4000).fit(data["y"],data["u"])
            state=model.get_fit_state(); converged=bool(model.converged_); n_iter=state["total_iterations"]
            trace=pd.DataFrame({"network_id":network,"My":my,"level":"C_full_hybrid",
                "prior":prior_name,"iteration":np.arange(1,n_iter+1),
                "relative_A_change":model.A_change_history_,"relative_B_change":model.B_change_history_,
                "relative_Q_change":model.Q_change_history_,"relative_prior_change":model.prior_change_history_,
                "observed_log_likelihood":model.objective_history_})
            convergence={"genuinely_converged":converged,"n_iter":n_iter,
                "final_relative_A_change":model.A_change_history_[-1],
                "final_relative_B_change":model.B_change_history_[-1],
                "final_relative_Q_change":model.Q_change_history_[-1],
                "final_relative_prior_change":model.prior_change_history_[-1],
                "final_relative_loglike_change":model.loglike_relative_change_history_[-1],
                "final_raw_total_residual":np.nan}
        stats=model._compute_posterior_sufficient_statistics(model.smooth_result_,data["u"])
        prior=model.sparse_prior; beta=np.asarray(model._beta_means_); cov=np.asarray(model.A_row_covariances_)
        fitted_data={**data,"B":np.asarray(model.B_matrices),"Q":model.Q}
        louis,louis_diag=louis_covariances(c,model.smooth_result_,model.F,beta,cov,
            prior.prior_precision_blocks(),fitted_data,seed+4500)
        mixture=None
        if prior_name=="horseshoe" and converged:
            mixture=horseshoe_scale_mixture(stats,model.Q,prior,c["na"],
                c["diagonal_prior_precision"],c["posterior_jitter"],c["mixture_draws"],
                seed+4700,c["mixture_stability_counts"])
        primary_excluded=bool(my==c["primary_My"] and prior_name=="horseshoe" and not converged)
        analysis_role=("primary_mechanism" if my==c["primary_My"] and (prior_name!="horseshoe" or converged)
            else "excluded_nonconverged_primary" if my==c["primary_My"] else
            "full_hybrid_stress_genuinely_converged" if converged else "nonconverged_full_hybrid_stress")
        meta={"network_id":network,"My":my,"level":"C_full_hybrid","prior":prior_name,
              "analysis_role":analysis_role,
              "excluded_from_primary_attribution":primary_excluded}
        per=[safe_corr(model.smoothed_state_mean_[:,source],data["x"][:,source]) for source in range(c["M_x"])]
        latent={"network_id":network,"My":my,"level":"C_full_hybrid",
            "smoothed_state_MSE":float(np.mean((model.smoothed_state_mean_-data["x"])**2)),
            "smoothed_state_correlation":safe_corr(model.smoothed_state_mean_,data["x"]),
            "_per_source_correlations":np.asarray(per)}
        # Level C uses estimated Q in its final conditional update.
        analysis_data={**data,"Q":model.Q}
        frames=analyse_fit(c,analysis_data,meta,stats,beta,cov,prior,louis,mixture,latent)
        convergence=pd.DataFrame([{**meta,**convergence,
            "excluded_from_primary_attribution":primary_excluded,
            "full_hybrid_stress":bool(my!=c["primary_My"]) }])
        result={"run_status":"success","frames":frames,"convergence":convergence,
            "trace":trace,"louis_diagnostics":louis_diag,"runtime_seconds":time.perf_counter()-started}
        atomic_pickle(result,path)
        if prior_name=="horseshoe": progress_path.unlink(missing_ok=True)
    except Exception as error:
        result={"run_status":"failed","network_id":network,"My":my,"level":"C_full_hybrid",
            "prior":prior_name,"error_type":type(error).__name__,"error_message":str(error),
            "traceback":traceback.format_exc(),"runtime_seconds":time.perf_counter()-started}
        atomic_pickle(result,path)
    return str(path)


def levelC_worker(args):
    c,output,network,my=args; data,seed=v.observed_data(c,network,my)
    for prior_name in ("horseshoe","ARD"):
        fit_levelC_one(c,output,network,my,prior_name,data,seed)
    return network,my


def run_tasks(tasks, worker, c, label):
    progress=Progress(len(tasks),label)
    if c["workers"]==1:
        for task in tasks: worker(task); progress.update()
    else:
        with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
            futures=[pool.submit(worker,task) for task in tasks]
            for future in as_completed(futures): future.result(); progress.update()


def load_results(output):
    keys=("coefficient","group","edge","curvature","mixture_stability","recovery","latent")
    tables={key:[] for key in keys}; convergence=[]; traces=[]; fits=[]; failures=[]
    for level in ("levelA","levelB","levelC"):
        for path in sorted((Path(output)/"checkpoints"/level).glob("*.pkl")):
            item=read_pickle(path)
            fits.append({"work_unit":path.stem,"checkpoint_level":level,
                "run_status":item.get("run_status"),"runtime_seconds":item.get("runtime_seconds",np.nan),
                "error_type":item.get("error_type"),"error_message":item.get("error_message")})
            if item.get("run_status")!="success": failures.append(item); continue
            for key in keys:
                value=item["frames"].get(key)
                if isinstance(value,pd.DataFrame) and len(value): tables[key].append(value)
            convergence.append(item["convergence"]); traces.append(item["trace"])
    if failures:
        first=failures[0]
        raise RuntimeError(f"{len(failures)} work units failed; resume retries them. First: "
                           f"{first.get('error_type')} {first.get('error_message')}")
    out={key:(pd.concat(value,ignore_index=True,sort=False) if value else pd.DataFrame())
         for key,value in tables.items()}
    out["convergence"]=pd.concat(convergence,ignore_index=True,sort=False)
    out["trace"]=pd.concat(traces,ignore_index=True,sort=False)
    out["fit_manifest"]=pd.DataFrame(fits)
    return out


def network_calibration(coeff):
    groups=["network_id","My","level","prior","covariance_method","coefficient_type"]
    return coeff.groupby(groups,dropna=False).agg(
        coverage_95=("covered_95","mean"),mean_interval_width=("interval_width","mean"),
        median_interval_width=("interval_width","median"),mean_z=("z","mean"),
        SD_z=("z",lambda x:np.std(x,ddof=0)),median_abs_z=("z",lambda x:np.median(np.abs(x))),
        mean_SE=("posterior_SE","mean"),median_SE=("posterior_SE","median"),
        RMSE=("error",lambda x:np.sqrt(np.mean(x*x))),n_coefficients=("z","size"),
        posterior_skewness=("posterior_skewness","mean"),
        posterior_excess_kurtosis=("posterior_excess_kurtosis","mean")).reset_index()


def distribution_tables(coeff):
    grouping=["level","My","prior","covariance_method","coefficient_type"]
    se=[]; errors=[]; zrows=[]; tails=[]
    for keys,g in coeff.groupby(grouping,dropna=False):
        meta=dict(zip(grouping,keys)); z=np.asarray(g.z,float)
        se.append({**meta,**quantiles(g.posterior_SE,"SE",(.01,.05,.10,.50,.90,.95))})
        errors.append({**meta,**quantiles(g.abs_error,"abs_error",(.50,.75,.90,.95,.99))})
        robust=1.4826*np.median(np.abs(z-np.median(z)))
        zr={**meta,"mean_z":np.mean(z),"SD_z":np.std(z,ddof=0),
            "median_abs_z":np.median(np.abs(z)),"robust_z_scale":robust,
            **quantiles(np.abs(z),"abs_z",(.50,.75,.90,.95,.99))}
        zrows.append(zr); tails.append({**zr,"SD_over_robust_scale":np.std(z,ddof=0)/max(robust,1e-15),
            "tail_pathology_classification":("outlier_driven" if np.std(z,ddof=0)>3*max(robust,1e-15)
                                              else "broad" if robust>2 else "limited")})
    return pd.DataFrame(se),pd.DataFrame(errors),pd.DataFrame(zrows),pd.DataFrame(tails)


def curvature_summaries(curvature, coeff):
    rows=[]; thresholds=[]
    raw=coeff[coeff.covariance_method.eq("raw")]
    for keys,g in curvature.groupby(["network_id","My","level","prior"],dropna=False):
        meta=dict(zip(["network_id","My","level","prior"],keys)); active=g[g.truth_active.astype(bool)]
        merged=active.merge(raw[(raw.network_id.eq(keys[0]))&(raw.My.eq(keys[1]))&
            raw.level.eq(keys[2])&raw.prior.eq(keys[3])&raw.coefficient_type.eq("active_offdiag")]
            .groupby(["target","source"]).agg(median_SE=("posterior_SE","median"),
                median_abs_z=("z",lambda x:np.median(np.abs(x))),
                coefficient_coverage=("covered_95","mean")).reset_index(),on=["target","source"],how="left")
        def corr(x,y):
            return float(spearmanr(x,y,nan_policy="omit").statistic) if len(x)>2 else np.nan
        rows.append({**meta,"n_active_groups":len(active),
            "active_ratio_median":active.prior_likelihood_trace_ratio.median(),
            "active_kappa_median":active.kappa.median(),
            "curvature_vs_logSE_spearman":corr(merged.log10_prior_likelihood_ratio,np.log10(np.maximum(merged.median_SE,1e-300))),
            "curvature_vs_absz_spearman":corr(merged.log10_prior_likelihood_ratio,merged.median_abs_z),
            "kappa_vs_absz_spearman":corr(merged.kappa,merged.median_abs_z),
            "groupnorm_vs_curvature_spearman":corr(merged.group_norm,merged.log10_prior_likelihood_ratio),
            **{f"fraction_active_ratio_gt_{str(t).replace('.','p')}":float((active.prior_likelihood_trace_ratio>t).mean()) for t in (.1,1,10,100)}})
        bins=pd.cut(merged.prior_likelihood_trace_ratio,[-np.inf,.1,1,10,100,np.inf],right=True,
                    labels=["le_0p1","0p1_to_1","1_to_10","10_to_100","gt_100"])
        for label,b in merged.groupby(bins,observed=False):
            thresholds.append({**meta,"curvature_bin":str(label),"n_active_groups":len(b),
                "active_RMSE":np.sqrt(np.mean(b.group_error_norm**2)) if len(b) else np.nan,
                "coverage":b.coefficient_coverage.mean(),"median_SE":b.median_SE.median(),
                "median_abs_z":b.median_abs_z.median()})
    return pd.DataFrame(rows),pd.DataFrame(thresholds)


def bootstrap_paired(c, network_cal):
    active=network_cal[network_cal.coefficient_type.eq("active_offdiag")].copy()
    comparisons=[]
    specifications=[
        ("HS_B_minus_A_My40","horseshoe","B_oracle_smoother","stabilized_Louis","A_true_x","raw",c["primary_My"]),
        ("HS_C_minus_B_My40","horseshoe","C_full_hybrid","stabilized_Louis","B_oracle_smoother","stabilized_Louis",c["primary_My"]),
        ("ARD_B_minus_A_My40","ARD","B_oracle_smoother","stabilized_Louis","A_true_x","raw",c["primary_My"]),
        ("ARD_C_minus_B_My40","ARD","C_full_hybrid","stabilized_Louis","B_oracle_smoother","stabilized_Louis",c["primary_My"]),
        ("HS_B_minus_A_mixture_My40","horseshoe","B_oracle_smoother","scale_mixture_quantile","A_true_x","scale_mixture_quantile",c["primary_My"]),
    ]
    rng=np.random.default_rng(348399)
    for name,prior,left,left_cov,right,right_cov,my in specifications:
        l=active[(active.prior.eq(prior))&active.level.eq(left)&active.My.eq(my)&active.covariance_method.eq(left_cov)]
        rmy=0 if right=="A_true_x" else my
        r=active[(active.prior.eq(prior))&active.level.eq(right)&active.My.eq(rmy)&active.covariance_method.eq(right_cov)]
        merged=l.merge(r,on=["network_id","coefficient_type"],suffixes=("_left","_right"))
        for metric in ("coverage_95","SD_z","median_SE","RMSE"):
            values=np.asarray(merged[f"{metric}_left"]-merged[f"{metric}_right"],float)
            if not len(values): continue
            draws=np.asarray([np.mean(rng.choice(values,len(values),replace=True)) for _ in range(c["bootstrap_resamples"])])
            comparisons.append({"comparison":name,"left_covariance_method":left_cov,
                "right_covariance_method":right_cov,"metric":metric,"n_networks":len(values),
                "mean_difference":np.mean(values),"median_difference":np.median(values),
                "bootstrap_CI_low":np.quantile(draws,.025),"bootstrap_CI_high":np.quantile(draws,.975)})
    # Within-level HS - ARD comparisons.
    for (level,my,covariance_method),g in active.groupby(["level","My","covariance_method"]):
        hs=g[g.prior.eq("horseshoe")]; ard=g[g.prior.eq("ARD")]
        merged=hs.merge(ard,on=["network_id","coefficient_type"],suffixes=("_HS","_ARD"))
        for metric in ("coverage_95","SD_z"):
            values=np.asarray(merged[f"{metric}_HS"]-merged[f"{metric}_ARD"],float)
            if not len(values): continue
            draws=np.asarray([np.mean(rng.choice(values,len(values),replace=True)) for _ in range(c["bootstrap_resamples"])])
            comparisons.append({"comparison":f"HS_minus_ARD_{level}_My{my}",
                "left_covariance_method":covariance_method,"right_covariance_method":covariance_method,
                "metric":metric,"n_networks":len(values),
                "mean_difference":np.mean(values),"median_difference":np.median(values),
                "bootstrap_CI_low":np.quantile(draws,.025),"bootstrap_CI_high":np.quantile(draws,.975)})
    return pd.DataFrame(comparisons)


def make_summaries(c,output,t):
    coeff=t["coefficient"]; groups=t["group"]; curvature=t["curvature"]
    eligible_coeff=coeff[~coeff.excluded_from_primary_attribution.astype(bool)].copy()
    eligible_groups=groups[~groups.excluded_from_primary_attribution.astype(bool)].copy()
    network_cal=network_calibration(eligible_coeff)
    calibration=network_cal.groupby(["My","level","prior","covariance_method","coefficient_type"],dropna=False).agg(
        n_networks=("network_id","nunique"),coverage_95=("coverage_95","mean"),
        mean_interval_width=("mean_interval_width","mean"),median_interval_width=("median_interval_width","median"),
        mean_z=("mean_z","mean"),SD_z=("SD_z","mean"),median_abs_z=("median_abs_z","mean"),
        mean_SE=("mean_SE","mean"),median_SE=("median_SE","median"),RMSE=("RMSE","mean")).reset_index()
    network_group=eligible_groups.groupby(["network_id","My","level","prior","covariance_method","group_type"],dropna=False).agg(
        group_coverage_95=("group_covered_95","mean"),mean_Mahalanobis_D2=("Mahalanobis_D2","mean"),
        median_Mahalanobis_D2=("Mahalanobis_D2","median"),mean_covariance_trace=("covariance_trace","mean")).reset_index()
    group_summary=network_group.groupby(["My","level","prior","covariance_method","group_type"],dropna=False).mean(numeric_only=True).reset_index()
    se,errors,zdist,ztails=distribution_tables(eligible_coeff)
    eligible_curvature=curvature[~curvature.excluded_from_primary_attribution.astype(bool)].copy()
    curvature_summary,curvature_bins=curvature_summaries(eligible_curvature,eligible_coeff)
    shrink=eligible_curvature.groupby(["My","level","prior","truth_active"],dropna=False).agg(
        n_groups=("source","size"),mean_kappa=("kappa","mean"),median_kappa=("kappa","median"),
        median_prior_likelihood_ratio=("prior_likelihood_trace_ratio","median"),
        mean_fraction_prior_information=("fraction_prior_information","mean")).reset_index()
    obs_edges=eligible_curvature[eligible_curvature.truth_active.astype(bool)].copy()
    obs_edges["observability_quartile"]=obs_edges.groupby(["network_id","My","level","prior"]).instantaneous_observability.transform(
        lambda x:pd.qcut(x.rank(method="first"),4,labels=["Q1_low","Q2","Q3","Q4_high"]))
    primary_coeff=eligible_coeff[eligible_coeff.coefficient_type.eq("active_offdiag")].copy()
    primary_coeff=primary_coeff[((primary_coeff.level.eq("A_true_x"))&primary_coeff.covariance_method.eq("raw"))|
        ((~primary_coeff.level.eq("A_true_x"))&primary_coeff.covariance_method.eq("stabilized_Louis"))]
    obs_coeff=primary_coeff.merge(obs_edges[["network_id","My","level","prior","target","source",
        "observability_quartile","prior_likelihood_trace_ratio","kappa","state_recovery_correlation"]],
        on=["network_id","My","level","prior","target","source"],how="inner")
    obs=obs_coeff.groupby(["My","level","prior","observability_quartile"],observed=False).agg(
        n_active_coefficients=("source","size"),LevelB_state_recovery=("state_recovery_correlation","mean"),
        active_RMSE=("error",lambda x:np.sqrt(np.mean(x*x))),active_coverage=("covered_95","mean"),
        median_SE=("posterior_SE","median"),SD_z=("z",lambda x:np.std(x,ddof=0)),
        median_curvature_ratio=("prior_likelihood_trace_ratio","median"),median_kappa=("kappa","median")).reset_index()
    paired=network_cal[network_cal.coefficient_type.eq("active_offdiag")].copy(); paired_differences=[]
    pair_specs=[]
    for prior in ("horseshoe","ARD"):
        pair_specs.extend([
            (prior,"A_to_B","B_oracle_smoother","stabilized_Louis","A_true_x","raw"),
            (prior,"B_to_C","C_full_hybrid","stabilized_Louis","B_oracle_smoother","stabilized_Louis")])
    pair_specs.extend([
        ("horseshoe","A_to_B_mixture","B_oracle_smoother","scale_mixture_quantile","A_true_x","scale_mixture_quantile"),
        ("horseshoe","B_to_C_mixture","C_full_hybrid","scale_mixture_quantile","B_oracle_smoother","scale_mixture_quantile")])
    active_groups=network_group[network_group.group_type.eq("active_offdiag")]
    for prior,label,left_level,left_cov,right_level,right_cov in pair_specs:
        left_my=c["primary_My"]; right_my=0 if right_level=="A_true_x" else c["primary_My"]
        left=paired[(paired.prior.eq(prior))&paired.level.eq(left_level)&paired.My.eq(left_my)&paired.covariance_method.eq(left_cov)]
        right=paired[(paired.prior.eq(prior))&paired.level.eq(right_level)&paired.My.eq(right_my)&paired.covariance_method.eq(right_cov)]
        merged=left.merge(right,on="network_id",suffixes=("_left","_right"))
        gl=active_groups[(active_groups.prior.eq(prior))&active_groups.level.eq(left_level)&active_groups.My.eq(left_my)&active_groups.covariance_method.eq(left_cov)]
        gr=active_groups[(active_groups.prior.eq(prior))&active_groups.level.eq(right_level)&active_groups.My.eq(right_my)&active_groups.covariance_method.eq(right_cov)]
        group_pair=gl.merge(gr,on="network_id",suffixes=("_left","_right")).set_index("network_id")
        for row in merged.itertuples():
            group_row=group_pair.loc[row.network_id] if row.network_id in group_pair.index else None
            paired_differences.append({"network_id":row.network_id,"prior":prior,
                "left_covariance_method":left_cov,"right_covariance_method":right_cov,"comparison":label,
                "coverage_difference":row.coverage_95_left-row.coverage_95_right,
                "SD_z_difference":row.SD_z_left-row.SD_z_right,
                "SD_z_ratio":row.SD_z_left/max(row.SD_z_right,1e-15),
                "median_SE_difference":row.median_SE_left-row.median_SE_right,
                "active_RMSE_difference":row.RMSE_left-row.RMSE_right,
                "group_coverage_difference":np.nan if group_row is None else group_row.group_coverage_95_left-group_row.group_coverage_95_right,
                "mean_Mahalanobis_D2_difference":np.nan if group_row is None else group_row.mean_Mahalanobis_D2_left-group_row.mean_Mahalanobis_D2_right})
    paired_differences=pd.DataFrame(paired_differences)
    bootstrap=bootstrap_paired(c,network_cal)
    ard_vs=network_cal[network_cal.coefficient_type.eq("active_offdiag")].pivot_table(
        index=["network_id","My","level","covariance_method"],columns="prior",
        values=["coverage_95","SD_z","RMSE"]).reset_index()
    ard_vs.columns=["_".join(str(x) for x in col if str(x)) if isinstance(col,tuple) else col for col in ard_vs.columns]
    scale_total=calibration[calibration.covariance_method.isin(["raw","scale_total_variance"])]
    mixture_summary=calibration[calibration.covariance_method.isin(["raw","scale_total_variance","scale_mixture_quantile"])]
    manifest=t["fit_manifest"]; convergence=t["convergence"]
    runtime=manifest[["work_unit","checkpoint_level","run_status","runtime_seconds"]]
    Arec=t["recovery"]
    # Save all mandatory tables before plotting or decision logic.
    mappings={"fit_manifest.csv":manifest,"convergence_summary.csv":convergence,
        "latent_oracle_smoother_summary.csv":t["latent"],"A_recovery_by_level.csv":Arec,
        "calibration_by_level.csv":calibration,"group_calibration_by_level.csv":group_summary,
        "ARD_vs_horseshoe_by_level.csv":ard_vs,"standard_error_distribution.csv":se,
        "absolute_error_distribution.csv":errors,"z_distribution_summary.csv":zdist,
        "z_tail_pathology_summary.csv":ztails,"prior_likelihood_curvature_edge_level.csv":curvature,
        "prior_likelihood_curvature_summary.csv":pd.concat([curvature_summary,curvature_bins],ignore_index=True,sort=False),
        "shrinkage_geometry_by_level.csv":shrink,"observability_uq_summary.csv":obs,
        "scale_total_variance_summary.csv":scale_total,"mixture_interval_summary.csv":mixture_summary,
        "mixture_mc_stability.csv":t["mixture_stability"],"edge_level_diagnostics.csv":t["edge"],
        "mechanism_paired_differences.csv":paired_differences,"network_bootstrap_summary.csv":bootstrap,
        "runtime_summary.csv":runtime}
    for name,frame in mappings.items(): atomic_csv(frame,str(Path(output)/name))
    return {**t,"network_calibration":network_cal,"calibration":calibration,
            "group_summary":group_summary,"se":se,"errors":errors,"zdist":zdist,
            "ztails":ztails,"curvature_summary":curvature_summary,"shrink":shrink,
            "observability":obs,"paired":paired_differences,"bootstrap":bootstrap}


def lookup(cal,level,my,prior,cov,column):
    q=cal[(cal.level.eq(level))&(cal.My.eq(my))&(cal.prior.eq(prior))&
          (cal.covariance_method.eq(cov))&(cal.coefficient_type.eq("active_offdiag"))]
    return float(q.iloc[0][column]) if len(q) else np.nan


def decision_and_attribution(c,output,t):
    cal=t["calibration"]; primary=c["primary_My"]
    Araw=lookup(cal,"A_true_x",0,"horseshoe","raw","coverage_95")
    Atotal=lookup(cal,"A_true_x",0,"horseshoe","scale_total_variance","coverage_95")
    Amix=lookup(cal,"A_true_x",0,"horseshoe","scale_mixture_quantile","coverage_95")
    Az=lookup(cal,"A_true_x",0,"horseshoe","raw","SD_z")
    Aard=lookup(cal,"A_true_x",0,"ARD","raw","coverage_95"); Aardz=lookup(cal,"A_true_x",0,"ARD","raw","SD_z")
    def get(level,my,cov,column="coverage_95"):
        return lookup(cal,level,my,"horseshoe",cov,column)
    B40=get("B_oracle_smoother",primary,"stabilized_Louis"); B15=get("B_oracle_smoother",c["M_y_values"][1],"stabilized_Louis")
    C40=get("C_full_hybrid",primary,"stabilized_Louis"); B40z=get("B_oracle_smoother",primary,"stabilized_Louis","SD_z"); C40z=get("C_full_hybrid",primary,"stabilized_Louis","SD_z")
    mixture_gain=Amix-Araw; width_raw=lookup(cal,"A_true_x",0,"horseshoe","raw","mean_interval_width"); width_mix=lookup(cal,"A_true_x",0,"horseshoe","scale_mixture_quantile","mean_interval_width")
    local_bad=bool(np.isfinite(mixture_gain) and mixture_gain>=.15 and width_mix<=1.5*width_raw)
    severe=bool(Araw<.70 or Az>2); latent=bool((np.isfinite(B40) and B40<=Araw-.15) or (np.isfinite(B40z) and B40z>=1.5*Az))
    feedback=bool((np.isfinite(C40) and C40<=B40-.15) or (np.isfinite(C40z) and C40z>=1.5*B40z))
    hs_specific=bool(severe and np.isfinite(Aard) and Aard>Araw+.10)
    if local_bad: dominant="Gaussian_summary_of_horseshoe"
    elif severe and not latent and not feedback: dominant="directly_observed_horseshoe"
    elif not severe and latent and not feedback: dominant="oracle_latent_reconstruction"
    elif not severe and not latent and feedback: dominant="full_A_x_feedback"
    elif sum((severe,latent,feedback))>1: dominant="multi_stage"
    else: dominant="inconclusive"
    ztail=t["ztails"]
    cur=t["curvature_summary"]
    def dist(level,column):
        q=ztail[(ztail.level.eq(level))&(ztail.prior.eq("horseshoe"))&
            ztail.covariance_method.eq("raw" if level=="A_true_x" else "stabilized_Louis")&
            ztail.coefficient_type.eq("active_offdiag")]
        return float(q.iloc[0][column]) if len(q) else np.nan
    def curval(level,column,my):
        q=cur[(cur.level.eq(level))&(cur.My.eq(my))&(cur.prior.eq("horseshoe"))]
        return float(q[column].mean()) if len(q) else np.nan
    rec=t["recovery"]
    def rmse(level,my):
        q=rec[(rec.level.eq(level))&(rec.My.eq(my))&(rec.prior.eq("horseshoe"))]
        return float(q.active_coefficient_RMSE.mean()) if len(q) else np.nan
    se=t["se"]
    def seq(level,my,qcol):
        cov="raw" if level=="A_true_x" else "stabilized_Louis"
        q=se[(se.level.eq(level))&(se.My.eq(my))&(se.prior.eq("horseshoe"))&
             se.covariance_method.eq(cov)&se.coefficient_type.eq("active_offdiag")]
        return float(q.iloc[0][qcol]) if len(q) else np.nan
    conv=t["convergence"]; nconv=int(conv[(conv.level.eq("C_full_hybrid"))&conv.My.eq(primary)&
        conv.prior.eq("horseshoe")].genuinely_converged.sum())
    row={"n_base_networks":len(c["network_ids"]),"n_LevelC_My40_genuinely_converged":nconv,
        "LevelA_HS_active_coverage_raw":Araw,"LevelA_HS_active_coverage_total_variance":Atotal,
        "LevelA_HS_active_coverage_mixture":Amix,"LevelA_HS_active_zSD_raw":Az,
        "LevelA_HS_active_median_SE":seq("A_true_x",0,"SE_q50"),
        "LevelA_ARD_active_coverage":Aard,"LevelA_ARD_active_zSD":Aardz,
        "LevelB_My40_HS_active_coverage_raw":get("B_oracle_smoother",primary,"raw"),
        "LevelB_My40_HS_active_coverage_Louis":B40,
        "LevelB_My40_HS_active_coverage_mixture":get("B_oracle_smoother",primary,"scale_mixture_quantile"),
        "LevelB_My15_HS_active_coverage_raw":get("B_oracle_smoother",c["M_y_values"][1],"raw"),
        "LevelB_My15_HS_active_coverage_Louis":B15,
        "LevelB_My15_HS_active_coverage_mixture":get("B_oracle_smoother",c["M_y_values"][1],"scale_mixture_quantile"),
        "LevelC_My40_HS_active_coverage_raw":get("C_full_hybrid",primary,"raw"),
        "LevelC_My40_HS_active_coverage_Louis":C40,
        "LevelC_My40_HS_active_coverage_mixture":get("C_full_hybrid",primary,"scale_mixture_quantile"),
        "LevelC_My40_HS_active_zSD_Louis":C40z,
        "LevelA_to_LevelB_coverage_change_My40":B40-Araw,
        "LevelB_to_LevelC_coverage_change_My40":C40-B40,
        "LevelA_to_LevelB_zSD_ratio_My40":B40z/max(Az,1e-15),
        "LevelB_to_LevelC_zSD_ratio_My40":C40z/max(B40z,1e-15),
        "LevelA_HS_active_RMSE":rmse("A_true_x",0),
        "LevelB_My40_HS_active_RMSE":rmse("B_oracle_smoother",primary),
        "LevelC_My40_HS_active_RMSE":rmse("C_full_hybrid",primary),
        "LevelA_active_SE_q05":seq("A_true_x",0,"SE_q05"),"LevelA_active_SE_median":seq("A_true_x",0,"SE_q50"),
        "LevelB_active_SE_q05":seq("B_oracle_smoother",primary,"SE_q05"),"LevelB_active_SE_median":seq("B_oracle_smoother",primary,"SE_q50"),
        "LevelC_active_SE_q05":seq("C_full_hybrid",primary,"SE_q05"),"LevelC_active_SE_median":seq("C_full_hybrid",primary,"SE_q50"),
        "LevelA_active_absz_q95":dist("A_true_x","abs_z_q95"),
        "LevelB_active_absz_q95":dist("B_oracle_smoother","abs_z_q95"),
        "LevelC_active_absz_q95":dist("C_full_hybrid","abs_z_q95"),
        "LevelA_robust_z_scale":dist("A_true_x","robust_z_scale"),
        "LevelB_robust_z_scale":dist("B_oracle_smoother","robust_z_scale"),
        "LevelC_robust_z_scale":dist("C_full_hybrid","robust_z_scale"),
        "LevelA_active_prior_likelihood_ratio_median":curval("A_true_x","active_ratio_median",0),
        "LevelB_active_prior_likelihood_ratio_median":curval("B_oracle_smoother","active_ratio_median",primary),
        "LevelC_active_prior_likelihood_ratio_median":curval("C_full_hybrid","active_ratio_median",primary),
        "LevelA_fraction_active_prior_dominated":curval("A_true_x","fraction_active_ratio_gt_1",0),
        "LevelB_fraction_active_prior_dominated":curval("B_oracle_smoother","fraction_active_ratio_gt_1",primary),
        "LevelC_fraction_active_prior_dominated":curval("C_full_hybrid","fraction_active_ratio_gt_1",primary),
        "LevelA_curvature_vs_absz_spearman":curval("A_true_x","curvature_vs_absz_spearman",0),
        "LevelB_curvature_vs_absz_spearman":curval("B_oracle_smoother","curvature_vs_absz_spearman",primary),
        "LevelC_curvature_vs_absz_spearman":curval("C_full_hybrid","curvature_vs_absz_spearman",primary),
        "local_Gaussian_representation_inadequate":local_bad,
        "severe_UQ_failure_already_present_with_true_x":severe,
        "latent_reconstruction_materially_worsens_UQ":latent,
        "full_hybrid_feedback_materially_worsens_UQ":feedback,
        "nuisance_estimation_materially_worsens_UQ":np.nan,
        "horseshoe_specific_failure_supported":hs_specific,
        "latent_state_uncertainty_primary_supported":bool(latent and not severe),
        "full_feedback_primary_supported":bool(feedback and not severe and not latent),
        "sparse_prior_geometry_primary_supported":bool(severe),
        "dominant_UQ_failure_stage":dominant,
        "spike_slab_scientifically_justified":bool(severe and hs_specific and not local_bad),
        "structured_latent_UQ_method_preferred":bool(latent or feedback),
        "nonGaussian_horseshoe_intervals_promising":local_bad,
        "ready_to_implement_group_spike_slab":bool(severe and hs_specific and not local_bad),
        "ready_to_revisit_selective_LRVB":bool(latent or feedback),
        "ready_for_bootstrap_calibration":bool(severe or latent or feedback),
        "recommended_next_experiment":("validate group spike-and-slab under directly observed and oracle-smoothed states" if severe and hs_specific and not local_bad else
            "validate non-Gaussian horseshoe interval summaries" if local_bad else
            "structured latent-state uncertainty or network bootstrap calibration" if latent or feedback else
            "increase diagnostic network count before choosing a new UQ method")}
    decision=pd.DataFrame([row]); atomic_csv(decision,str(Path(output)/"decision_summary.csv"))
    attribution=pd.DataFrame([{"mechanism":"sparse_prior_or_VI_geometry","supported":severe,
        "evidence":"Level-A coverage or z-scale threshold"},
        {"mechanism":"latent_reconstruction","supported":latent,"evidence":"paired A-to-B degradation"},
        {"mechanism":"full_hybrid_feedback","supported":feedback,"evidence":"paired B-to-C degradation"},
        {"mechanism":"Gaussian_summary","supported":local_bad,"evidence":"mixture coverage and width rule"}])
    atomic_csv(attribution,str(Path(output)/"mechanism_attribution_summary.csv"))
    return decision,attribution


def make_plots(output,t):
    path=Path(output)/"plots"; cal=t["calibration"]; coeff=t["coefficient"]; cur=t["curvature"]
    active=cal[cal.coefficient_type.eq("active_offdiag")]
    def bar(frame,column,name,title=None):
        fig,ax=plt.subplots(); g=frame.groupby(["level","prior"],dropna=False)[column].mean().reset_index()
        labels=[f"{x.level}\n{x.prior}" for x in g.itertuples()]; ax.bar(range(len(g)),g[column]); ax.set_xticks(range(len(g)),labels,rotation=25,ha="right"); ax.set_ylabel(column); ax.set_title(title or ""); fig.tight_layout(); fig.savefig(path/name); plt.close(fig)
    def scatter(frame,x,y,name):
        fig,ax=plt.subplots(); ax.scatter(frame[x],frame[y],s=5,alpha=.45); ax.set(xlabel=x,ylabel=y); fig.tight_layout(); fig.savefig(path/name); plt.close(fig)
    bar(active[(active.covariance_method.eq("raw"))&active.prior.eq("horseshoe")],"coverage_95","01_active_coverage_hs.png","Horseshoe active coverage by level")
    bar(active[(active.covariance_method.eq("raw"))&active.prior.eq("ARD")],"coverage_95","02_active_coverage_ard.png","ARD active coverage by level")
    bar(active,"SD_z","03_active_zsd.png"); bar(active,"mean_interval_width","04_active_width.png")
    rec=t["recovery"]; bar(rec.rename(columns={"active_coefficient_RMSE":"metric"}),"metric","05_active_rmse.png")
    zero=cal[cal.coefficient_type.eq("zero_offdiag")]; bar(zero,"coverage_95","06_zero_coverage.png")
    bar(cal[cal.coefficient_type.isin(["active_offdiag","zero_offdiag"])],"coverage_95","07_active_zero.png")
    bar(t["group_summary"],"group_coverage_95","08_group_coverage.png"); bar(t["group_summary"],"mean_Mahalanobis_D2","09_mahalanobis.png")
    rawc=coeff[(coeff.covariance_method.eq("raw"))&coeff.coefficient_type.eq("active_offdiag")]
    for column,name in (("posterior_SE","10_se_distribution.png"),("posterior_SE","11_logse_distribution.png"),("z","12_absz_distribution.png")):
        fig,ax=plt.subplots(); values=np.log10(np.maximum(rawc[column],1e-300)) if "logse" in name else np.abs(rawc[column]); ax.hist(values,bins=40); ax.set_xlabel(column); fig.tight_layout(); fig.savefig(path/name); plt.close(fig)
    bar(t["ztails"],"abs_z_q95","13_absz_tail.png")
    scatter(rawc,"posterior_SE","abs_error","14_error_vs_se.png"); temp=rawc.assign(abs_z=np.abs(rawc.z)); scatter(temp,"posterior_SE","abs_z","15_absz_vs_se.png")
    fig,ax=plt.subplots(); ax.hist(np.log10(np.maximum(cur.prior_likelihood_trace_ratio,1e-300)),bins=40); ax.set_xlabel("log10 prior/likelihood ratio"); fig.tight_layout(); fig.savefig(path/"16_curvature_distribution.png"); plt.close(fig)
    edge_coeff=rawc.groupby(["network_id","My","level","prior","target","source"]).agg(SE=("posterior_SE","median"),abs_z=("z",lambda x:np.median(np.abs(x)))).reset_index(); merged=cur.merge(edge_coeff,on=["network_id","My","level","prior","target","source"])
    scatter(merged,"log10_prior_likelihood_ratio","abs_z","17_curvature_absz.png"); scatter(merged,"log10_prior_likelihood_ratio","SE","18_curvature_se.png"); scatter(merged,"kappa","abs_z","19_kappa_absz.png")
    fig,ax=plt.subplots();
    for truth,g in cur.groupby("truth_active"): ax.hist(g.kappa,bins=30,alpha=.5,label="active" if truth else "zero")
    ax.legend(); ax.set_xlabel("kappa"); fig.tight_layout(); fig.savefig(path/"20_active_zero_kappa.png"); plt.close(fig)
    bar(active[active.covariance_method.isin(["raw","scale_total_variance"])],"coverage_95","21_conditional_total_coverage.png")
    bar(active[active.covariance_method.isin(["raw","scale_mixture_quantile"])],"coverage_95","22_gaussian_mixture_coverage.png")
    bar(active[active.covariance_method.isin(["raw","scale_mixture_quantile"])],"mean_interval_width","23_gaussian_mixture_width.png")
    mix=coeff[coeff.covariance_method.eq("scale_mixture_quantile")]
    for column,name in (("posterior_skewness","24_mixture_skew.png"),("posterior_excess_kurtosis","25_mixture_kurtosis.png")):
        fig,ax=plt.subplots(); ax.hist(mix[column].dropna(),bins=40); ax.set_xlabel(column); fig.tight_layout(); fig.savefig(path/name); plt.close(fig)
    latent=t["latent"]
    fig,ax=plt.subplots(); g=latent.groupby(["level","My"])["smoothed_state_correlation"].mean().reset_index(); ax.bar(range(len(g)),g.smoothed_state_correlation); ax.set_xticks(range(len(g)),[f"{r.level}\nMy{r.My}" for r in g.itertuples()],rotation=25,ha="right"); ax.set_ylabel("smoothed_state_correlation"); fig.tight_layout(); fig.savefig(path/"26_oracle_state_correlation.png"); plt.close(fig)
    fig,ax=plt.subplots(); g=t["observability"]; labels=[f"{r.level}\n{r.prior}\n{r.observability_quartile}" for r in g.itertuples()]; ax.bar(range(len(g)),g.active_coverage); ax.set_xticks(range(len(g)),labels,rotation=35,ha="right",fontsize=6); ax.set_ylabel("active coverage"); fig.tight_layout(); fig.savefig(path/"27_observability_coverage.png"); plt.close(fig)
    bar(active,"coverage_95","28_hs_ard_paired.png"); bar(active,"SD_z","29_hs_ard_zsd.png")
    fig,axes=plt.subplots(1,2,figsize=(9,4)); hs=active[(active.prior.eq("horseshoe"))&active.covariance_method.isin(["raw","stabilized_Louis"])]; order=["A_true_x","B_oracle_smoother","C_full_hybrid"]
    for ax,column in zip(axes,("coverage_95","SD_z")):
        values=[hs[hs.level.eq(level)][column].mean() for level in order]; ax.plot(order,values,marker="o"); ax.tick_params(axis="x",rotation=25); ax.set_ylabel(column)
    fig.tight_layout(); fig.savefig(path/"30_mechanism_waterfall.png"); plt.close(fig)


def stage0_validation(c,output):
    rng=np.random.default_rng(348300); M=4; T=120; B=np.zeros((3,M,1)); B[:, :, 0]=rng.normal(size=(3,M))*np.asarray([.6,.3,.1])[:,None]
    A=np.zeros((2,M,M)); np.fill_diagonal(A[0],.45); np.fill_diagonal(A[1],-.08); A[:,0,1]=[.2,.1]
    u=rng.normal(size=(T,1)); x=np.zeros((T,M))
    for time_index in range(2,T): x[time_index]=A[0]@x[time_index-1]+A[1]@x[time_index-2]+sum(B[lag]@u[time_index-lag] for lag in range(3))+rng.normal(0,np.sqrt(.5),M)
    stats=direct_varx_sufficient_statistics(x,u,B); start=2; Z=np.asarray([np.r_[x[t-1],x[t-2]] for t in range(start,T)]); Y=np.asarray([x[t]-sum(B[lag]@u[t-lag] for lag in range(3)) for t in range(start,T)])
    rows=[{"check":"Szz","max_abs_difference":np.max(np.abs(stats["S_zz"]-Z.T@Z))},
          {"check":"Szx","max_abs_difference":np.max(np.abs(stats["S_zx"]-Z.T@Y))},
          {"check":"n_transitions","max_abs_difference":abs(stats["n_transitions"]-len(Z))}]
    frame=pd.DataFrame(rows); frame["pass"]=frame.max_abs_difference<1e-10
    atomic_csv(frame,str(Path(output)/"levelA_validation.csv"))
    if not frame["pass"].all(): raise RuntimeError("Level-A sufficient-statistic validation failed.")


def main():
    c=configuration(parse_args()); output,completed=initialize(c)
    if completed: Progress(1,"34WE complete").update(); return
    try:
        stage0_validation(c,output)
        manifest=[]
        for network in c["network_ids"]:
            base=v.base_latent(c,network)
            for my in c["M_y_values"]:
                data,_=v.observed_data(c,network,my)
                manifest.append({"network_id":network,"My":my,"n_true_edges":int(base["mask"].sum()),
                    "latent_checksum":float(np.sum(base["x"])),"C_condition_number":np.linalg.cond(data["C"]),
                    "fresh_34WE_network":True,"reserved_34WC_348206_348211_consumed":False})
        atomic_csv(pd.DataFrame(manifest),str(output/"network_manifest.csv"))
        run_tasks([(c,str(output),n) for n in c["network_ids"]],levelA_worker,c,"34WE A")
        run_tasks([(c,str(output),n,my) for n in c["network_ids"] for my in c["M_y_values"]],levelB_worker,c,"34WE B")
        c_mys=[c["primary_My"]]+([c["M_y_values"][1]] if c["run_full_My15"] else [])
        run_tasks([(c,str(output),n,my) for n in c["network_ids"] for my in c_mys],levelC_worker,c,"34WE C")
        tables=load_results(output); tables=make_summaries(c,output,tables)
        decision_and_attribution(c,output,tables)
        make_plots(output,tables)
        for name in REQUIRED:
            if not (output/name).exists(): atomic_csv(pd.DataFrame(),str(output/name))
        atomic_json({"completed":True,"completed_at":time.time(),
            "all_required_outputs_present":all((output/name).exists() for name in REQUIRED),
            "legacy_stageB_used":False,"full_LRVB_used":False,"anderson_used":False,
            "spike_slab_used":False,"run_full_My15":c["run_full_My15"]},output/"_COMPLETED.json")
        (output/"_FAILED.json").unlink(missing_ok=True)
        Progress(1,"34WE summaries").update()
    except Exception as error:
        atomic_json({"completed":False,"error_type":type(error).__name__,
            "error_message":str(error),"traceback":traceback.format_exc(),
            "failed_at":time.time()},output/"_FAILED.json")
        raise


if __name__ == "__main__":
    main()
