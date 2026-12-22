"""Fixed-sufficient-statistic diagnostics for Experiment 34W.

These routines propagate the existing lognormal horseshoe scale posterior
through the conditional Gaussian A update. They do not rerun the Kalman
smoother and are not an exact coupled posterior calculation.
"""
from __future__ import annotations

import numpy as np

from src.stats.louis_missing_information import stabilized_louis_covariance


def lognormal_sd(mu, std):
    variance = std*std
    return float(np.sqrt((np.exp(variance)-1.0)*np.exp(2.0*mu+variance)))


def shrinkage_geometry(model, sufficient_statistics, true_A=None):
    """Return local likelihood/prior shrinkage geometry for every edge."""
    prior=model.sparse_prior;M=model.n_states;p=model.na;Szz=sufficient_statistics["S_zz"]
    truth=None if true_A is None else np.asarray(true_A,float);rows=[]
    tau_sd=lognormal_sd(prior.mu_tau_,np.exp(prior.rho_tau_))
    edge_scores={(row["target"],row["source"]):row for row in model.get_edge_scores()}
    for target,source in prior.groups_:
        columns=np.asarray([lag*M+source for lag in range(p)]);H=Szz[np.ix_(columns,columns)]/model.Q[target,target]
        r=float(prior.precision_[target,source]);K=r*np.linalg.inv(H+r*np.eye(p));kappa=float(np.trace(K)/p)
        index=prior.group_index_[(target,source)];lambda_sd=lognormal_sd(prior.mu_local_[index],np.exp(prior.rho_local_[index]))
        tau_lambda=float(prior.tau_mean_*prior.lambda_mean_[index]);saturation=float(tau_lambda**2/(prior.slab_scale**2+tau_lambda**2))
        estimate=np.asarray(model.A_mean_matrices_)[:,target,source];true=np.zeros(p) if truth is None else truth[:,target,source]
        rows.append({"target":target,"source":source,"truth_active":bool(np.linalg.norm(true)>0) if truth is not None else np.nan,
            "true_group_norm":float(np.linalg.norm(true)),"posterior_group_norm":float(np.linalg.norm(estimate)),
            "group_error_norm":float(np.linalg.norm(estimate-true)),"tau_mean":float(prior.tau_mean_),"tau_sd":tau_sd,
            "lambda_mean":float(prior.lambda_mean_[index]),"lambda_sd":lambda_sd,"expected_prior_precision":r,
            "effective_prior_variance":float(prior.effective_variance_[target,source]),"kappa":kappa,"retention":1.0-kappa,
            "slab_saturation":saturation,"tau_lambda_over_c":tau_lambda/prior.slab_scale,
            "group_posterior_covariance_trace":edge_scores[(target,source)]["group_posterior_covariance_trace"],
            "group_snr":edge_scores[(target,source)]["group_snr_score"]})
    return rows


def _conditional_rows(model, stats, precision):
    M,p=model.n_states,model.na;d=M*p;means=np.empty((M,d));covariances=np.empty((M,d,d))
    for target in range(M):
        diagonal=np.empty(d)
        for source in range(M):
            columns=[lag*M+source for lag in range(p)]
            diagonal[columns]=model.diagonal_prior_precision if source==target else precision[target,source]
        information=stats["S_zz"]/model.Q[target,target]+np.diag(diagonal)+model.posterior_jitter*np.eye(d)
        covariance=np.linalg.inv(.5*(information+information.T));covariance=.5*(covariance+covariance.T)
        covariances[target]=covariance;means[target]=covariance@(stats["S_zx"][:,target]/model.Q[target,target])
    return means,covariances


def _finalize_moments(sum_mean,sum_outer,sum_cov,n):
    mean=sum_mean/n;between=sum_outer/n-np.einsum("ij,ik->ijk",mean,mean);between=.5*(between+between.transpose(0,2,1))
    total=sum_cov/n+between;total=.5*(total+total.transpose(0,2,1));return mean,total,between


def propagate_scale_covariances(model, stats, n_draws=1000,
                                stability_counts=(100,250,500,1000),
                                random_state=None, missing_information=None,
                                louis_draws=200, eta=.70, tau=.90):
    """Compute C0/C1/C2/C3 total-variance covariance approximations.

    Louis propagation uses the final-fit missing-information matrix frozen
    across scale draws. This approximation is labeled in the returned data.
    """
    prior=model.sparse_prior;M,p=model.n_states,model.na;d=M*p;G=len(prior.groups_);rng=np.random.default_rng(random_state)
    z_tau=rng.normal(prior.mu_tau_,np.exp(prior.rho_tau_),int(n_draws));z_local=rng.normal(prior.mu_local_,np.exp(prior.rho_local_),(int(n_draws),G))
    modes=("tau_only","lambda_only","joint_scale");results={};stability={};requested=sorted(set(int(x) for x in stability_counts if 0<int(x)<=n_draws))
    conditional_mean=np.asarray(model._beta_means_).copy();conditional_cov=np.asarray(model.A_row_covariances_).copy()
    conditional_louis=None
    if missing_information is not None:
        conditional_louis=np.asarray([stabilized_louis_covariance(np.linalg.pinv(cov),missing_information[row],eta,tau)[0] for row,cov in enumerate(conditional_cov)])
    results["conditional_scale"]={"mc_mean":conditional_mean,"raw_total":conditional_cov,"raw_between":np.zeros_like(conditional_cov),"louis_total":conditional_louis,"louis_between":np.zeros_like(conditional_cov),"draws_raw":0,"draws_louis":0,"louis_approximation":"conditional fitted-scale stabilized Louis"}
    local_mean=np.asarray(prior.lambda_mean_);tau_mean=float(prior.tau_mean_);slab_precision=prior.slab_scale**-2
    for mode in modes:
        sum_mean=np.zeros((M,d));sum_outer=np.zeros((M,d,d));sum_cov=np.zeros((M,d,d));sum_louis=np.zeros((M,d,d));sum_louis_mean=np.zeros((M,d));sum_louis_outer=np.zeros((M,d,d));snapshots={}
        n_louis=min(int(louis_draws),int(n_draws)) if missing_information is not None else 0
        for draw in range(int(n_draws)):
            tau_value=np.exp(z_tau[draw]) if mode in ("tau_only","joint_scale") else tau_mean
            lambda_value=np.exp(z_local[draw]) if mode in ("lambda_only","joint_scale") else local_mean
            precision=np.full((M,M),np.nan)
            for index,(target,source) in enumerate(prior.groups_):precision[target,source]=1.0/(tau_value*tau_value*lambda_value[index]*lambda_value[index])+slab_precision
            means,covariances=_conditional_rows(model,stats,precision);sum_mean+=means;sum_outer+=np.einsum("ij,ik->ijk",means,means);sum_cov+=covariances
            if draw<n_louis:
                for row in range(M):sum_louis[row]+=stabilized_louis_covariance(np.linalg.pinv(covariances[row]),missing_information[row],eta,tau)[0]
                sum_louis_mean+=means;sum_louis_outer+=np.einsum("ij,ik->ijk",means,means)
            count=draw+1
            if mode=="joint_scale" and count in requested:snapshots[count]=_finalize_moments(sum_mean.copy(),sum_outer.copy(),sum_cov.copy(),count)[1]
        mc_mean,raw_total,raw_between=_finalize_moments(sum_mean,sum_outer,sum_cov,n_draws)
        louis_total=louis_between=None
        if n_louis:
            _,louis_total,louis_between=_finalize_moments(sum_louis_mean,sum_louis_outer,sum_louis,n_louis)
        results[mode]={"mc_mean":mc_mean,"raw_total":raw_total,"raw_between":raw_between,"louis_total":louis_total,"louis_between":louis_between,"draws_raw":int(n_draws),"draws_louis":n_louis,"louis_approximation":"frozen-final missing information across scale draws"}
        if mode=="joint_scale":stability=snapshots
    return results,stability


__all__=["lognormal_sd","shrinkage_geometry","propagate_scale_covariances"]
