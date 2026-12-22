"""Unchanged 37G metric definitions, timed separately for 37H resource attribution."""
from types import SimpleNamespace
import numpy as np
from src.stats.gp_ard_diagnostics import coefficient_metrics,spectral_metrics,production_spectra
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.edge_uq_reporting import correlation
from src.stats.tempered_metrics import assess
from src.stats.hybrid_gp_metrics import support_gate


def latent_metrics(estimate,truth,meta):
    per=np.array([correlation(estimate[:,j],truth[:,j]) for j in range(truth.shape[1])])
    return {**meta,"global_correlation":correlation(estimate,truth),"median_source_correlation":float(np.median(per)),
        "q10_source_correlation":float(np.quantile(per,.1)),"minimum_source_correlation":float(per.min()),
        "smoothed_state_MSE":float(np.mean((estimate-truth)**2))}


def evaluate(data,fit,meta,truth_spectra,config,monitor):
    m=len(data["Q"])
    off=~np.eye(m,dtype=bool)
    alpha=np.asarray(fit["alpha_mean"]).copy()
    alpha[off&~fit["retained"]]=np.inf
    adapter=SimpleNamespace(A_mean_matrices_=fit["A"],n_states=m,alpha_mean_=alpha)
    with monitor.stage("LATENT_EVALUATION",**meta):
        latent=latent_metrics(fit["state_mean"],data["x"],meta)
    with monitor.stage("A_EVALUATION",**meta):
        recovery,ranking_alpha,edges=coefficient_metrics(adapter,data,meta)
    with monitor.stage("SPECTRAL_GC",**meta):
        omega=np.linspace(0,np.pi,config["n_frequencies"])
        spectral,gc_edges,spectra=spectral_metrics(adapter,data,meta,omega,truth_spectra)
    with monitor.stage("NETWORK_RANKING",**meta):
        norm=np.linalg.norm(fit["A"],axis=0)
        norm[~fit["retained"]]=0.
        rank_A=point_ranking(data["mask"][off],norm[off],meta,"lag_vector_norm; excluded=0")
        integral=np.trapezoid(spectra,omega,axis=0)
        integral[~fit["retained"]]=0.
        rank_gc=point_ranking(data["mask"][off],integral[off],meta,"integrated_production_transfer_GC; excluded score=0")
    row={**meta,**recovery,**latent,**spectral,"A_norm_TPR":rank_A["TPR_at_empirical_FPR_le_0p05"],
        "GC_TPR":rank_gc["TPR_at_empirical_FPR_le_0p05"],"A_norm_AUPRC":rank_A["AUPRC"],"GC_AUPRC":rank_gc["AUPRC"],
        "converged":fit["converged"],"unstable_raw_final_fit":fit["last_iteration"]["spectral_radius_before_projection"]>=1.,
        "n_iter":fit["n_iter"],"final_radius":fit["final_radius"]}
    return {"row":row,"latent":latent,"A_recovery":recovery,"ranking_A":rank_A,"gc_ranking":rank_gc,"ranking_alpha":ranking_alpha,
        "spectral":spectral,"edges":edges,"gc_edges":gc_edges,"A_norm_scores":norm,"integrated_GC_scores":integral}


def screen_summary(support,truth,meta):
    from src.ssm.multiscore_screens import audit_support
    result,_=audit_support(support["sources"],truth,meta)
    sizes=np.array([len(row)-1 for row in support["sources"]])
    classes=support["provenance"]
    count=sum(np.sum(classes==cls) for cls in (1,2,3))
    result.update(minimum_support_size=int(sizes.min()),
        fraction_alpha_only=float(np.sum(classes==2)/count),fraction_moment_only=float(np.sum(classes==3)/count),
        fraction_consensus=float(np.sum(classes==1)/count))
    return result


def describe_scale(evaluations,support_rows,benchmark,config):
    result=assess(evaluations,"G2_TDC_025",expected=9,identity="IND-HARD-REFIT")
    support=support_gate(support_rows,.90,.85)
    h=result["method_means"]["G2_TDC_025"]
    flags={"active_RMSE":h["active_RMSE"]<=1.25*benchmark["active_RMSE"],"zero_RMSE":h["zero_RMSE"]<=1.25*benchmark["zero_RMSE"],
        "spectral_GC_NRMSE":h["active_spectral_gc_NRMSE"]<=1.25*benchmark["active_spectral_gc_NRMSE"],
        "A_norm_AUPRC":h["A_norm_AUPRC"]>=.85*benchmark["A_norm_AUPRC"],"GC_AUPRC":h["GC_AUPRC"]>=.85*benchmark["GC_AUPRC"],
        "latent_correlation":h["global_correlation"]>=benchmark["global_correlation"]-.05,"screen_recall":support["passed"]}
    result.update(support=support,strong_retention_flags=flags,strong_retention=bool(all(flags.values())),descriptive_only=True)
    status=("SCALE_84X155_SCREEN_DEGRADED" if not support["passed"] else
        "SCALE_84X155_VALIDATED" if result["passed"] and result["strong_retention"] else "SCALE_84X155_COMPLETED_WITH_ACCURACY_DEGRADATION")
    return status,result


def cluster_bootstrap(evaluations,config):
    methods=config["methods"]
    networks=config["networks"]
    fields=("active_RMSE","zero_RMSE","active_lag_shape_error","active_spectral_gc_NRMSE","A_norm_AUPRC","GC_AUPRC","global_correlation")
    rng=np.random.default_rng(config["bootstrap_seed"])
    indices=rng.integers(0,len(networks),size=(config["bootstrap_samples"],len(networks)))
    rows=[]
    for method in methods:
        for field in fields:
            means=[]
            for network in networks:
                selected=[e["row"][field] for e in evaluations if e["row"]["network"]==network and e["row"]["method"]==method]
                if len(selected)!=3:
                    raise ValueError("Network-cluster bootstrap requires all three replicates of each network")
                means.append(np.mean(selected))
            means=np.asarray(means)
            draws=means[indices].mean(axis=1)
            rows.append({"method":method,"metric":field,"mean":float(means.mean()),"CI_low":float(np.quantile(draws,.025)),
                "CI_high":float(np.quantile(draws,.975)),"resamples":config["bootstrap_samples"],"seed":config["bootstrap_seed"],
                "resampling_unit":"true network with all three observation replicates","independent_networks":3,"descriptive_only":True})
    return rows
