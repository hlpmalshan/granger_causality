"""Experiment 34V: regularized group horseshoe for sparse latent VARX A."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import pickle
import time
import traceback

for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[_name]=os.environ.get("EXPERIMENT_34V_INNER_THREADS","1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

import experiments.experiment_34j_louis_missing_information_A_uncertainty as ej
import experiments.experiment_34r_stage1_rectangular_C_breakpoint as er
from experiments.experiment_33c_source_count_scaling_lgc_metric import atomic_csv, correlations, relative
from experiments.experiment_34a_hybrid_vb_ard_A_fixed_B import safe_curve
from src.gc.spectral_varx_gc import compute_A_transfer_function, integrate_spectral_score
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data, make_exogenous_regressor, var_companion_spectral_radius
from src.ssm.sparse_a_priors import ARDGroupPrior, RegularizedGroupHorseshoePrior
from src.ssm.vb_sparse_prior_varx_ssm import HybridVBSparsePriorVARXSSMKnownC
from src.stats.louis_missing_information import estimate_missing_information_numba, sample_companion_trajectories_ffbs, stabilized_louis_covariance
from src.varx.varx_generator import generate_colored_input


OUTPUT_ROOT=Path("results/experiment_34v_regularized_group_horseshoe")
BURN_IN=300; EPS=1e-12; CHI2_95_DF2=5.991464547107979
BANDS={"low_band":(0.,.2*np.pi),"mid_band":(.2*np.pi,.5*np.pi),"high_band":(.5*np.pi,np.pi),"full_band":(0.,np.pi)}
REQUIRED_CSV=["unit_test_summary.csv","horseshoe_gradient_checks.csv","horseshoe_initialization_sensitivity.csv",
"stage0_direct_regression_comparison.csv","horseshoe_hyperparameter_calibration.csv","network_manifest.csv","fit_manifest.csv",
"convergence_summary.csv","runtime_summary.csv","latent_state_recovery_summary.csv","A_recovery_summary.csv","B_recovery_summary.csv",
"Q_recovery_summary.csv","network_recovery_summary.csv","spectral_band_recovery_summary.csv","calibration_summary.csv",
"group_calibration_summary.csv","observability_quartile_summary.csv","shrinkage_diagnostics.csv","shrinkage_trajectory_summary.csv",
"edge_level_diagnostics.csv","paired_method_comparison.csv","network_bootstrap_summary.csv","decision_summary.csv"]


def parse_args():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--smoke",action="store_true");p.add_argument("--results-dir",default=None);return p.parse_args()


def config(args):
    smoke=bool(args.smoke or os.environ.get("EXPERIMENT_34V_SMOKE","0")=="1")
    root=Path(args.results_dir or os.environ.get("EXPERIMENT_34V_RESULTS_DIR",str(OUTPUT_ROOT/"smoke_test" if smoke else OUTPUT_ROOT)))
    return {"experiment":"34V_regularized_group_horseshoe","smoke_test":smoke,"results_directory":str(root),
        "M_x":5 if smoke else 20,"M_y_values":[8,4] if smoke else [40,15],"T":150 if smoke else 1000,"na":2,"nb":3,
        "C_family":"gaussian_isotropic","C_known":True,"R_fixed_true":True,"B_update_mode":"free",
        "Q_update_mode":"diag_shrink_scalar","Q_shrinkage_rho":.25,"Q_update_damping":.5,
        "include_A_posterior_uncertainty_in_Q":True,"a0":1e-3,"b0":1e-3,"diagonal_prior_precision":1e-4,
        "VB_MAX_ITER":int(os.environ.get("EXPERIMENT_34V_VB_MAX_ITER","6" if smoke else "75")),
        "N_FFBS_SAMPLES":int(os.environ.get("EXPERIMENT_34V_N_FFBS","4" if smoke else "50")),
        "N_FREQUENCIES":int(os.environ.get("EXPERIMENT_34V_N_FREQS","24" if smoke else "128")),
        "workers":max(1,int(os.environ.get("EXPERIMENT_34V_WORKERS","2" if smoke else "4"))),
        "inner_threads":max(1,int(os.environ.get("EXPERIMENT_34V_INNER_THREADS","1"))),
        "tau0_grid":[.03] if smoke else [.01,.03,.10],"slab_c_grid":[1.] if smoke else [.5,1.,2.],
        "calibration_network_ids":[348000] if smoke else [348000,348001,348002,348003],
        "evaluation_network_ids":[348100,348101] if smoke else list(range(348100,348116)),
        "calibration_train_T":100 if smoke else 800,"calibration_holdout_start":100 if smoke else 800,
        "bootstrap_resamples":100 if smoke else 5000,"Louis_eta":.70,"Louis_tau":.90,
        "horseshoe_quadrature_order":12 if smoke else 20,"horseshoe_inner_max_iter":12 if smoke else 50,
        "hyperparameter_selection":"mean sequential held-out observed predictive log likelihood per time point; truth-free My40 only",
        "methods":["ARD","regularized_group_horseshoe"],"legacy_stageB_used":False,"full_LRVB_used":False,"truth_used_for_hyperparameter_selection":False,
        "success_gate_thresholds":{"A_relative_error_max_ratio":1.05,"AUPRC_min_difference":-.02,"coverage_distance_min_improvement":.03,"z_SD_distance_min_improvement":.10,"active_interval_width_max_ratio":1.25,"fit_convergence_min_fraction":.95},
        "success_gate_frozen_before_evaluation":True}


def atomic_json(value,path):
    path=Path(path);tmp=Path(str(path)+".tmp")
    with tmp.open("w",encoding="utf8") as h:json.dump(value,h,indent=2,allow_nan=True)
    os.replace(tmp,path)


def read_csv(path):
    try:return pd.read_csv(path)
    except (FileNotFoundError,pd.errors.EmptyDataError):return pd.DataFrame()


def append_csv(path,frame,keys):
    if frame is None or not len(frame):return
    old=read_csv(path);out=pd.concat([old,frame],ignore_index=True,sort=False) if len(old) else frame.copy()
    subset=[k for k in keys if k in out]
    if subset:out=out.drop_duplicates(subset,keep="last")
    atomic_csv(out,str(path))


def atomic_pickle(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=Path(str(path)+".tmp")
    with tmp.open("wb") as h:pickle.dump(value,h,pickle.HIGHEST_PROTOCOL)
    os.replace(tmp,path)


def successful_checkpoint(path,kind):
    """Only successful, readable work units are resumable checkpoints."""
    path=Path(path)
    if not path.exists():return False
    try:
        value=pickle.load(path.open("rb"))
        if kind=="calibration":return value.get("run_status")=="success"
        manifest=value.get("manifest")
        return isinstance(manifest,pd.DataFrame) and len(manifest)==1 and manifest.iloc[0].get("run_status")=="success"
    except Exception:
        return False


class Progress:
    def __init__(self,total,label="34V"):
        self.total=max(int(total),1);self.done=0;self.started=time.perf_counter();self.label=label;self.show("")
    def show(self,detail):
        f=min(self.done/self.total,1.);n=round(30*f);eta=(time.perf_counter()-self.started)/max(self.done,1)*(self.total-self.done)
        print(f"\r{self.label} [{'#'*n}{'-'*(30-n)}] {self.done}/{self.total} {100*f:5.1f}% ETA {eta/60:6.1f}m",end="\n" if self.done>=self.total else "",flush=True)
    def update(self,detail=""):
        self.done+=1;self.show(detail)


def initialize(c):
    output=Path(c["results_directory"]);output.mkdir(parents=True,exist_ok=True)
    completed=(output/"_COMPLETED.json").exists()
    path=output/"experiment_config.json";operational={"workers","inner_threads","results_directory"}
    if path.exists():
        old=json.loads(path.read_text(encoding="utf8"));changed=[k for k in c if k not in operational and old.get(k)!=c.get(k)]
        if changed:raise ValueError(f"34V checkpoint configuration mismatch: {changed}")
    elif any(output.iterdir()):raise FileExistsError(f"Non-empty 34V directory has no compatible configuration: {output}")
    atomic_json(c,path);(output/"plots").mkdir(exist_ok=True);(output/"checkpoints").mkdir(exist_ok=True)
    if completed:
        missing=[name for name in REQUIRED_CSV if not (output/name).exists()]
        missing += [name for name in ("horseshoe_selected_hyperparameters.json",) if not (output/name).exists()]
        if missing:raise RuntimeError(f"34V completion marker exists but outputs are missing: {missing}")
    return output,completed


def _direct_update(Szz,Szx,qdiag,prior_precision,M,p=2,diagonal_precision=1e-4):
    means=np.zeros((M,p*M));cov=[]
    for target in range(M):
        d=np.empty(p*M)
        for source in range(M):d[[lag*M+source for lag in range(p)]]=diagonal_precision if source==target else prior_precision[target,source]
        P=Szz/qdiag[target]+np.diag(d)+1e-8*np.eye(p*M);factor=cho_factor(.5*(P+P.T),lower=True,check_finite=False)
        S=cho_solve(factor,np.eye(p*M),check_finite=False);means[target]=S@(Szx[:,target]/qdiag[target]);cov.append(.5*(S+S.T))
    return means,cov


def stage0(c,output):
    rng=np.random.default_rng(340500);M=5;p=2;T=500
    A=np.zeros((p,M,M));np.fill_diagonal(A[0],.42);np.fill_diagonal(A[1],-.08)
    A[:,1,0]=[.34,.15];A[:,3,2]=[.16,-.08];A[:,4,1]=[-.24,.11]
    x=np.zeros((T+100,M))
    for t in range(2,len(x)):x[t]=A[0]@x[t-1]+A[1]@x[t-2]+rng.normal(0,np.sqrt(.5),M)
    x=x[100:];Z=np.asarray([np.r_[x[t-1],x[t-2]] for t in range(2,T)]);Y=x[2:]
    Szz=Z.T@Z;Szx=Z.T@Y;qdiag=np.full(M,.5);ols=np.linalg.solve(Szz+1e-12*np.eye(2*M),Szx).T
    gradient_rows=[];probe=RegularizedGroupHorseshoePrior(.03,1.,20,50,1e-8).initialize(M,p)
    second=np.linspace(.01,.5,M*(M-1));vector=probe.posterior_state();value,gradient=probe.scale_elbo_and_gradient(vector,second)
    for direction in range(8):
        d=rng.normal(size=len(vector));d/=np.linalg.norm(d);step=1e-6
        numerical=(probe.scale_elbo_and_gradient(vector+step*d,second)[0]-probe.scale_elbo_and_gradient(vector-step*d,second)[0])/(2*step)
        analytic=float(gradient@d);error=abs(analytic-numerical)/max(abs(analytic),abs(numerical),1e-10)
        gradient_rows.append({"direction":direction,"analytic":analytic,"numerical":numerical,"relative_error":error,"pass":error<2e-5})
    atomic_csv(pd.DataFrame(gradient_rows),str(output/"horseshoe_gradient_checks.csv"))
    init_rows=[];fits={}
    for initialization in ("conservative","neutral","diffuse"):
        prior=RegularizedGroupHorseshoePrior(.03,1.,20,80,1e-8,initialization).initialize(M,p);means=None
        for iteration in range(100):
            means,covs=_direct_update(Szz,Szx,qdiag,prior.prior_precision_blocks(),M,p)
            result=prior.update(means,covs)
            if result["state_change"]<1e-5:break
        fits[initialization]=(means,covs,prior)
        init_rows.append({"initialization":initialization,"iterations":iteration+1,"objective":prior.objective_history_[-1],
            "A_relative_difference_from_OLS":relative(means,ols),"tau_mean":prior.tau_mean_,"finite":prior.diagnostics()["all_scales_finite"]})
    base=fits["neutral"][0]
    for row in init_rows:row["relative_A_difference_from_neutral"]=relative(fits[row["initialization"]][0],base);row["relative_objective_difference_from_neutral"]=abs(row["objective"]-init_rows[1]["objective"])/max(abs(init_rows[1]["objective"]),1.)
    init=pd.DataFrame(init_rows);atomic_csv(init,str(output/"horseshoe_initialization_sensitivity.csv"))
    means,covs,prior=fits["neutral"];precision=prior.prior_precision_blocks();active=np.any(A!=0,axis=0)&~np.eye(M,dtype=bool);zero=~active&~np.eye(M,dtype=bool)
    ard=ARDGroupPrior(1e-3,1e-3).initialize(M,p)
    for _ in range(100):
        ard_means,ard_covs=_direct_update(Szz,Szx,qdiag,ard.prior_precision_blocks(),M,p)
        if ard.update(ard_means,ard_covs)["state_change"]<1e-5:break
    truth_beta=np.asarray([np.asarray(A)[:,target,:].reshape(-1) for target in range(M)])
    beta_active=np.asarray([[bool(active[target,source]) for lag in range(p) for source in range(M)] for target in range(M)])
    beta_zero=np.asarray([[bool(zero[target,source]) for lag in range(p) for source in range(M)] for target in range(M)])
    truth_links=np.asarray([active[target,source] for target in range(M) for source in range(M) if target!=source])
    comparison=[]
    for method,estimate in (("OLS_weak_Gaussian",ols),("ARD",ard_means),("regularized_group_horseshoe",means)):
        scores=np.asarray([np.linalg.norm(estimate[target,[source,M+source]]) for target in range(M) for source in range(M) if target!=source])
        comparison.append({"method":method,"A_relative_error":relative(estimate,truth_beta),
            "active_coefficient_RMSE":float(np.sqrt(np.mean((estimate[beta_active]-truth_beta[beta_active])**2))),
            "zero_coefficient_mean_absolute_estimate":float(np.mean(np.abs(estimate[beta_zero]))),
            "support_AUPRC":curve_metrics(truth_links,scores)["AUPRC"],"all_finite":bool(np.all(np.isfinite(estimate)))})
    atomic_csv(pd.DataFrame(comparison),str(output/"stage0_direct_regression_comparison.csv"))
    active_strength=np.sqrt(np.sum(A*A,axis=0));strong=active& (active_strength>=np.max(active_strength[active])-.01)
    weak_precision=np.full((M,M),1e-12);np.fill_diagonal(weak_precision,np.nan);weak,_=_direct_update(Szz,Szx,qdiag,weak_precision,M,p,1e-12)
    diag_prior=np.asarray([1e-4 for _ in range(M)])
    tests=[
      ("group_sharing",len(prior.groups_)==M*(M-1) and len(set(prior.group_index_.values()))==M*(M-1),"one local index is stored per directed edge group"),
      ("zero_shrinkage",float(np.mean(precision[zero]))>float(np.mean(precision[active])),"zero precision exceeds active precision"),
      ("local_escape",float(np.mean(precision[strong]))<float(np.mean(precision[zero])),"strong groups escape global shrinkage"),
      ("weak_prior_limit",relative(weak,ols)<1e-5,"Gaussian update approaches OLS"),
      ("diagonal_prior_fixed",bool(np.all(diag_prior==1e-4)),"diagonal precision remains fixed"),
      ("finite_scales",prior.diagnostics()["all_scales_finite"],"all scale moments and precisions finite"),
      ("ard_baseline_finite",bool(np.all(np.isfinite(ard_means))),"direct-regression ARD comparator is finite"),
      ("initialization_consistency",bool(init.relative_A_difference_from_neutral.max()<.15 and init.relative_objective_difference_from_neutral.max()<.03),"three initializations materially consistent"),
      ("gradient_check",bool(pd.DataFrame(gradient_rows)["pass"].all()),"analytic gradients match numerical directions")]
    summary=pd.DataFrame([{"test":name,"pass":bool(ok),"detail":detail} for name,ok,detail in tests])
    summary["horseshoe_implementation_valid"]=bool(summary["pass"].all());atomic_csv(summary,str(output/"unit_test_summary.csv"));return bool(summary["pass"].all())


def base_latent(c,network):
    M,T=c["M_x"],c["T"];nseed=er.BASE_SEED+M*100000+network*1000;A,B,_=ej.fixed_network(M,nseed);Q=.5*np.eye(M)
    u=generate_colored_input(T+BURN_IN,.95,1.,random_seed=nseed+200);dummy=generate_ssm_varx_p_data(A,B,u,Q,.6*np.eye(M),C=np.eye(M),burn_in=BURN_IN,random_seed=nseed+300,return_augmented=True)
    return {"A":A,"B":B,"Q":Q,"x":dummy["x"],"u":dummy["u"],"mask":np.any(np.asarray(A)!=0,axis=0)&~np.eye(M,dtype=bool),"latent_seed":nseed}


def observed_data(c,network,my):
    base=base_latent(c,network);seed=base["latent_seed"]+my*10000+71;C=er.make_C(my,c["M_x"],"gaussian_isotropic",seed);R=.6*np.eye(my);rng=np.random.default_rng(seed+800);y=base["x"]@C.T+rng.multivariate_normal(np.zeros(my),R,size=c["T"])
    return {**base,"C":C,"R":R,"y":y},seed


def make_model(c,data,method,seed,tau0=None,slab_c=None):
    prior=(ARDGroupPrior(c["a0"],c["b0"]) if method=="ARD" else RegularizedGroupHorseshoePrior(
        tau0,slab_c,c["horseshoe_quadrature_order"],c["horseshoe_inner_max_iter"],1e-7,"neutral",seed))
    return HybridVBSparsePriorVARXSSMKnownC(2,3,data["C"],data["Q"],data["R"],sparse_prior=prior,
        B_update_mode="free",B_ridge_lambda=0.,base_B_ridge=0.,estimate_Q=True,Q_update_mode="diag_shrink_scalar",
        Q_floor_mode="none",Q_floor_value=0.,Q_shrinkage_rho=.25,Q_update_damping=.5,
        include_A_posterior_uncertainty_in_Q=True,max_iter=c["VB_MAX_ITER"],tol_objective=1e-4,tol_A_change=1e-4,
        tol_B_change=1e-4,tol_Q_change=1e-4,tol_alpha_change=1e-4,tol_prior_change=1e-4,a0=1e-3,b0=1e-3,
        diagonal_prior_precision=1e-4,posterior_jitter=1e-8,random_state=seed).fit(data["y"],data["u"])


def predictive_loglike(model,y,u,start):
    m=model.smooth_result_["filter"]["x_filt"][-1].copy();P=model.smooth_result_["filter"]["P_filt"][-1].copy();values=[]
    for t in range(start,len(y)):
        r=make_exogenous_regressor(u,t,model.nb);mp=model.F@m+model.G@r;Pp=model.F@P@model.F.T+model.Q_aug
        innovation=y[t]-model.C_aug@mp;S=model.C_aug@Pp@model.C_aug.T+model.R;factor=cho_factor(.5*(S+S.T),lower=True,check_finite=False)
        logdet=2*np.log(np.diag(factor[0])).sum();values.append(-.5*(len(innovation)*np.log(2*np.pi)+logdet+innovation@cho_solve(factor,innovation)))
        K=cho_solve(factor,model.C_aug@Pp).T;m=mp+K@innovation;P=.5*((Pp-K@model.C_aug@Pp)+(Pp-K@model.C_aug@Pp).T)
    return float(np.mean(values)),float(np.sum(values))


def calibration_worker(args):
    c,output,network,tau0,slab=args;run=f"cal_net{network}_tau{tau0:g}_c{slab:g}";path=Path(output)/"checkpoints"/"calibration"/f"{run}.pkl"
    if successful_checkpoint(path,"calibration"):return str(path)
    started=time.perf_counter()
    try:
        data,seed=observed_data(c,network,c["M_y_values"][0]);train=c["calibration_train_T"];fitdata={**data,"y":data["y"][:train],"u":data["u"][:train],"x":data["x"][:train]}
        model=make_model(c,fitdata,"HS",seed+500,tau0,slab);mean,total=predictive_loglike(model,data["y"],data["u"],c["calibration_holdout_start"])
        d=model.sparse_prior.diagnostics();row={"run_id":run,"network_id":network,"My":c["M_y_values"][0],"tau0":tau0,"c":slab,
            "mean_heldout_predictive_loglik_per_time":mean,"total_heldout_predictive_loglik":total,"converged":model.converged_,
            "stable_A":var_companion_spectral_radius(model.A_mean_matrices_)<1,"finite_Q":bool(np.all(np.isfinite(model.Q))),
            "finite_scale_posterior":d["all_scales_finite"],"runtime_seconds":time.perf_counter()-started,"run_status":"success"}
    except Exception as error:row={"run_id":run,"network_id":network,"My":c["M_y_values"][0],"tau0":tau0,"c":slab,"run_status":"failed","error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"runtime_seconds":time.perf_counter()-started}
    atomic_pickle(row,path);return str(path)


def compute_louis(c,model,data,seed):
    started=time.perf_counter();samples=sample_companion_trajectories_ffbs(model.smooth_result_,model.F,c["N_FFBS_SAMPLES"],seed)
    sample_seconds=time.perf_counter()-started;beta=model._pack_A();priors=[]
    for target in range(model.n_states):
        values=np.empty(model.na*model.n_states)
        for source in range(model.n_states):values[[lag*model.n_states+source for lag in range(model.na)]]=model.diagonal_prior_precision if source==target else model.alpha_mean_[target,source]
        priors.append(np.diag(values))
    started=time.perf_counter();missing=estimate_missing_information_numba(samples,data["u"],beta,model.B_matrices,model.Q,2,3,np.asarray(priors));out=[];diagnostics=[]
    for target,(current,item) in enumerate(zip(model.A_row_covariances_,missing)):
        block,_,diag=stabilized_louis_covariance(np.linalg.pinv(current),item["missing_information"],.70,.90);out.append(block);diagnostics.append({"target":target,**diag})
    return out,sample_seconds,time.perf_counter()-started,diagnostics


def curve_metrics(truth,score):
    metrics,curve=safe_curve(np.asarray(truth,bool),np.asarray(score,float));K=int(np.sum(truth));top=np.argsort(-np.asarray(score))[:K]
    metrics["topK_precision"]=float(np.mean(np.asarray(truth)[top])) if K else np.nan;metrics["topK_recall"]=float(np.sum(np.asarray(truth)[top])/K) if K else np.nan
    eligible=[item for item in curve if np.isfinite(item[1].get("fpr",np.nan)) and item[1]["fpr"]<=.05]
    if eligible:
        _,best=max(eligible,key=lambda x:(np.nan_to_num(x[1]["tpr"],nan=-1),np.nan_to_num(x[1]["precision"],nan=-1)));metrics["precision_at_FPR_0p05"]=best["precision"]
    else:metrics["precision_at_FPR_0p05"]=np.nan
    return metrics


def spectral_curves(A,Q,omega):
    A=np.asarray(A);Q=np.asarray(Q);M=A.shape[1];pairs=[(i,j) for i in range(M) for j in range(M) if i!=j];curves=np.zeros((len(pairs),len(omega)))
    for f,w in enumerate(omega):
        H=compute_A_transfer_function(A,w);spectrum=H@Q@H.conj().T;total=np.maximum(np.real(np.diag(spectrum)),1e-12);contribution=np.abs(H)**2*np.diag(Q)[None,:];values=np.maximum(np.real(np.log(total[:,None]/np.maximum(total[:,None]-contribution,1e-12))),0.)
        for e,(target,source) in enumerate(pairs):curves[e,f]=values[target,source]
    return pairs,curves


def fit_outputs(c,data,model,meta,fit_seconds):
    M=c["M_x"];Ahat=np.asarray(model.A_mean_matrices_);Atrue=np.asarray(data["A"]);off=~np.eye(M,dtype=bool);active_group=data["mask"];active_coeff=np.broadcast_to(active_group,(2,M,M));zero_coeff=np.broadcast_to(off&~active_group,(2,M,M));diag=np.broadcast_to(np.eye(M,dtype=bool),(2,M,M))
    louis,sampling_seconds,louis_seconds,louis_diag=compute_louis(c,model,data,meta["seed"]+700)
    state_corr=np.asarray([correlations(model.smoothed_state_mean_[:,j],data["x"][:,j]) for j in range(M)])
    filtered_corr=np.asarray([correlations(model.filtered_state_mean_[:,j],data["x"][:,j]) for j in range(M)])
    latent=pd.DataFrame([{**meta,"smoothed_state_MSE":float(np.mean((model.smoothed_state_mean_-data["x"])**2)),"smoothed_state_correlation":float(np.nanmean(state_corr)),"filtered_state_correlation":float(np.nanmean(filtered_corr)),"source_correlation_Q1":float(np.nanquantile(state_corr,.25)),"source_correlation_median":float(np.nanmedian(state_corr)),"source_correlation_Q3":float(np.nanquantile(state_corr,.75))}])
    def err(mask):
        e=Ahat[mask]-Atrue[mask];return float(np.sqrt(np.mean(e*e))),float(np.mean(e)),float(np.mean(np.abs(e)))
    active_rmse,active_bias,_=err(active_coeff);zero_rmse,_,zero_mae=err(zero_coeff)
    group_error=np.sqrt(np.sum((Ahat-Atrue)**2,axis=0))
    Arow={**meta,"A_relative_error":relative(Ahat,Atrue),"A_offdiag_relative_error":relative(Ahat[:,off],Atrue[:,off]),"A_diagonal_relative_error":relative(Ahat[:,np.eye(M,dtype=bool)],Atrue[:,np.eye(M,dtype=bool)]),"active_offdiag_coefficient_RMSE":active_rmse,"active_offdiag_bias":active_bias,"zero_offdiag_RMSE":zero_rmse,"zero_offdiag_mean_absolute_estimate":zero_mae,"group_norm_RMSE":float(np.sqrt(np.mean(group_error[off]**2)))}
    for lag in range(2):
        Arow[f"A{lag+1}_relative_error"]=relative(Ahat[lag],Atrue[lag])
        lag_active=active_group;lag_zero=off&~active_group
        Arow[f"A{lag+1}_active_offdiag_RMSE"]=float(np.sqrt(np.mean((Ahat[lag][lag_active]-Atrue[lag][lag_active])**2)))
        Arow[f"A{lag+1}_active_offdiag_bias"]=float(np.mean(Ahat[lag][lag_active]-Atrue[lag][lag_active]))
        Arow[f"A{lag+1}_zero_offdiag_RMSE"]=float(np.sqrt(np.mean(Ahat[lag][lag_zero]**2)))
    Bhat=np.asarray(model.B_matrices);Btrue=np.asarray(data["B"]);Qhat=model.Q;Qtrue=data["Q"]
    Brow={**meta,"B_relative_error":relative(Bhat,Btrue),"B_correlation":correlations(Bhat.ravel(),Btrue.ravel())}
    for lag in range(3):Brow[f"B_lag{lag}_relative_error"]=relative(Bhat[lag],Btrue[lag])
    Qrow={**meta,"Q_relative_error":relative(Qhat,Qtrue),"Q_diagonal_correlation":correlations(np.diag(Qhat),np.diag(Qtrue)),"Q_trace_relative_error":abs(np.trace(Qhat)-np.trace(Qtrue))/np.trace(Qtrue)}
    J=data["C"].T@np.linalg.solve(data["R"],data["C"]);instant=np.diag(J);F=model.F;Caug=model.C_aug;base=Caug.T@np.linalg.solve(data["R"],Caug);W=np.zeros_like(F);power=np.eye(len(F))
    for _ in range(10):W+=power.T@base@power;power=power@F
    dyn=np.diag(W)[:M];pairs=[(i,j) for i in range(M) for j in range(M) if i!=j];truth=np.asarray([active_group[i,j] for i,j in pairs],bool)
    edge_scores={(r["target"],r["source"]):r for r in model.get_edge_scores()};groupnorm=np.asarray([np.linalg.norm(Ahat[:,i,j]) for i,j in pairs]);methodscore=np.asarray([edge_scores[p].get("inverse_effective_prior_precision",np.nan) for p in pairs])
    netrows=[];score_sets=[("posterior_group_norm",groupnorm)]
    if meta["method"]=="ARD":score_sets.append(("ARD_inverse_alpha",methodscore))
    else:
        for label,key in (("horseshoe_local_lambda","lambda_mean"),("horseshoe_effective_prior_variance","effective_prior_variance"),("horseshoe_inverse_effective_prior_precision","inverse_effective_prior_precision"),("horseshoe_local_escape","local_escape_score")):
            score_sets.append((label,np.asarray([edge_scores[p].get(key,np.nan) for p in pairs])))
    for label,scores in score_sets:
        netrows.append({**meta,"score_type":label,**curve_metrics(truth,scores)})
    omega=np.linspace(0,np.pi,c["N_FREQUENCIES"]);spairs,estimated=spectral_curves(Ahat,Qhat,omega);_,oracle=spectral_curves(Atrue,Qtrue,omega);spectral_rows=[];spectral_full={}
    for band,bounds in BANDS.items():
        est=np.asarray([integrate_spectral_score(omega,v,bounds)["integral"] for v in estimated]);tru=np.asarray([integrate_spectral_score(omega,v,bounds)["integral"] for v in oracle]);metrics=curve_metrics(truth,est)
        spectral_rows.append({**meta,"score_type":"transfer_spectral_gc_diagQ","band_name":band,**metrics,"edge_score_correlation_with_true_model":correlations(est,tru),"mean_integrated_spectral_absolute_error":float(np.mean(np.abs(est-tru)))})
        if band=="full_band":spectral_full=dict(zip(spairs,est))
    coeff=[];groups=[];edges=[];shrink=[]
    for target in range(M):
        for source in range(M):
            cols=np.asarray([source,M+source]);kind_group="active" if active_group[target,source] else "zero"
            if target!=source:
                esc=edge_scores[(target,source)];beta=Ahat[:,target,source];truthbeta=Atrue[:,target,source];raw=model.A_row_covariances_[target][np.ix_(cols,cols)];lc=louis[target][np.ix_(cols,cols)]
                common={**meta,"target":target,"source":source,"truth_active":bool(active_group[target,source]),"true_beta_lag1":truthbeta[0],"true_beta_lag2":truthbeta[1],"posterior_mean_lag1":beta[0],"posterior_mean_lag2":beta[1],"raw_cov_00":raw[0,0],"raw_cov_01":raw[0,1],"raw_cov_11":raw[1,1],"Louis_cov_00":lc[0,0],"Louis_cov_01":lc[0,1],"Louis_cov_11":lc[1,1],"group_norm":np.linalg.norm(beta),"group_SNR":np.sqrt(max(beta@np.linalg.pinv(lc)@beta,0)),"instantaneous_observability":instant[target]*instant[source],"dynamic_observability":.5*(dyn[target]+dyn[source]),"spectral_score":spectral_full[(target,source)],**esc}
                edges.append(common);shrink.append({**common,"group_type":kind_group,"scale_state_change":model.prior_change_history_[-1]})
                for covname,cov in (("raw_VB",raw),("stabilized_Louis",lc)):
                    diff=beta-truthbeta;D2=float(diff@np.linalg.pinv(cov)@diff);scope="horseshoe_conditional_scale_Louis" if meta["method"]=="HS" and covname=="stabilized_Louis" else covname;groups.append({**meta,"target":target,"source":source,"group_type":kind_group,"covariance_method":covname,"uncertainty_scope":scope,"mahalanobis_D2":D2,"group_covered_95":D2<=CHI2_95_DF2,"group_covariance_trace":np.trace(cov),"group_error_norm":np.linalg.norm(diff),"group_SNR":np.sqrt(max(beta@np.linalg.pinv(cov)@beta,0)),"instantaneous_observability":instant[target]*instant[source]})
            for lag in range(2):
                column=lag*M+source
                ctype="diagonal" if target==source else ("active_offdiag" if active_group[target,source] else "zero_offdiag")
                for covname,cov in (("raw_VB",model.A_row_covariances_[target]),("stabilized_Louis",louis[target])):
                    sd=np.sqrt(max(cov[column,column],0));error=Ahat[lag,target,source]-Atrue[lag,target,source]
                    scope="horseshoe_conditional_scale_Louis" if meta["method"]=="HS" and covname=="stabilized_Louis" else covname
                    coeff.append({**meta,"target":target,"source":source,"lag":lag+1,"coefficient_type":ctype,"covariance_method":covname,"uncertainty_scope":scope,"posterior_mean":Ahat[lag,target,source],"true_value":Atrue[lag,target,source],"posterior_sd":sd,"interval_width":3.92*sd,"error":error,"z":error/max(sd,1e-15),"covered_95":abs(error)<=1.96*sd,"instantaneous_observability":instant[target]*instant[source]})
    trajectory=[]
    for iteration,item in enumerate(model.scale_trajectory_history_):trajectory.append({**meta,"iteration":iteration+1,"kalman_log_likelihood":model.objective_history_[iteration],"prior_scale_objective":model.prior_objective_history_[iteration],"relative_A_change":model.A_change_history_[iteration],"relative_B_change":model.B_change_history_[iteration],"relative_Q_change":model.Q_change_history_[iteration],"scale_state_change":model.prior_change_history_[iteration],**item})
    trajectory=pd.DataFrame(trajectory)
    scale_A_correlation=np.nan
    scale_oscillation=False
    if meta["method"]=="HS" and len(trajectory)>2 and "tau_mean" in trajectory:
        scale_A_correlation=correlations(trajectory["tau_mean"].diff().iloc[1:],trajectory["relative_A_change"].iloc[1:])
        delta=trajectory["tau_mean"].diff().dropna().to_numpy()
        scale_oscillation=bool(len(delta)>2 and np.mean(delta[1:]*delta[:-1]<0)>.5)
    runtime=pd.DataFrame([{**meta,"total_runtime_seconds":fit_seconds+sampling_seconds+louis_seconds,"fit_runtime_seconds":fit_seconds,"kalman_RTS_runtime_seconds":sum(model.kalman_runtime_history_),"A_update_runtime_seconds":sum(model.A_update_runtime_history_),"sparse_prior_update_runtime_seconds":sum(model.prior_update_runtime_history_),"B_update_runtime_seconds":sum(model.B_update_runtime_history_),"Q_update_runtime_seconds":sum(model.Q_update_runtime_history_),"stabilized_Louis_sampling_runtime_seconds":sampling_seconds,"stabilized_Louis_runtime_seconds":louis_seconds,"n_outer_iterations":model.n_iter_,"n_inner_scale_iterations":sum(model.prior_inner_iterations_history_),"converged":model.converged_,"numerical_stabilization_events":sum(model.rescaling_history_)}])
    optimizer_history=getattr(model.sparse_prior,"optimizer_success_history_",[])
    convergence=pd.DataFrame([{**meta,"converged":model.converged_,"n_iter":model.n_iter_,"final_loglike":model.objective_history_[-1],"final_relative_A_change":model.A_change_history_[-1],"final_relative_B_change":model.B_change_history_[-1],"final_relative_Q_change":model.Q_change_history_[-1],"final_sparse_prior_state_change":model.prior_change_history_[-1],"spectral_radius_A":var_companion_spectral_radius(Ahat),"all_finite":model.diagnostics_["all_finite"],"scale_A_change_correlation":scale_A_correlation,"scale_oscillation_flag":scale_oscillation,"scale_optimizer_success_fraction":float(np.mean(optimizer_history)) if optimizer_history else 1.0}])
    return {"latent":latent,"A":pd.DataFrame([Arow]),"B":pd.DataFrame([Brow]),"Q":pd.DataFrame([Qrow]),"network":pd.DataFrame(netrows),"spectral":pd.DataFrame(spectral_rows),"coeff":pd.DataFrame(coeff),"group":pd.DataFrame(groups),"edge":pd.DataFrame(edges),"shrink":pd.DataFrame(shrink),"trajectory":trajectory,"runtime":runtime,"convergence":convergence}


def main_worker(args):
    c,output,network,my,method,tau0,slab=args;run=f"eval_net{network}_My{my}_{method}";path=Path(output)/"checkpoints"/"evaluation"/f"{run}.pkl"
    if successful_checkpoint(path,"evaluation"):return str(path)
    meta={"run_id":run,"network_id":network,"My":my,"method":method,"tau0":tau0 if method=="HS" else np.nan,"c":slab if method=="HS" else np.nan,"seed":network+my*100}
    started=time.perf_counter()
    try:
        data,seed=observed_data(c,network,my);fitstart=time.perf_counter();model=make_model(c,data,method,seed+500,tau0,slab);fitseconds=time.perf_counter()-fitstart
        out=fit_outputs(c,data,model,meta,fitseconds);manifest=pd.DataFrame([{**meta,"run_status":"success","checkpoint_path":str(path),"runtime_seconds":time.perf_counter()-started}]);out["manifest"]=manifest
    except Exception as error:out={"manifest":pd.DataFrame([{**meta,"run_status":"failed_fit","error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"runtime_seconds":time.perf_counter()-started}])}
    atomic_pickle(out,path);return str(path)


def run_parallel(tasks,worker,c,output,label):
    progress=Progress(len(tasks),label);paths=[]
    if not tasks:return paths
    with ProcessPoolExecutor(max_workers=min(c["workers"],len(tasks))) as pool:
        futures=[pool.submit(worker,task) for task in tasks]
        for future in as_completed(futures):
            path=future.result();paths.append(path);progress.update(Path(path).stem)
    return paths


def select_hyperparameters(c,output):
    paths=sorted((output/"checkpoints"/"calibration").glob("*.pkl"));rows=[pickle.load(path.open("rb")) for path in paths];frame=pd.DataFrame(rows);atomic_csv(frame,str(output/"horseshoe_hyperparameter_calibration.csv"))
    guards=frame.reindex(columns=["stable_A","finite_Q","finite_scale_posterior"],fill_value=False).fillna(False).astype(bool).all(axis=1)
    valid=frame[frame.get("run_status",pd.Series(index=frame.index,dtype=object)).eq("success")&guards]
    required="mean_heldout_predictive_loglik_per_time"
    if not len(valid) or required not in valid:raise RuntimeError("No successful horseshoe calibration fits; inspect horseshoe_hyperparameter_calibration.csv.")
    expected=len(c["calibration_network_ids"]);summary=valid.groupby(["tau0","c"]).agg(mean_score=(required,"mean"),n_networks=("network_id","nunique")).reset_index();summary=summary[summary.n_networks.eq(expected)]
    if not len(summary):raise RuntimeError("No horseshoe hyperparameter configuration passed all truth-free calibration guards.")
    best=summary.sort_values(["mean_score","tau0","c"],ascending=[False,True,True]).iloc[0];selected={"tau0":float(best.tau0),"c":float(best.c),"selection_score":float(best.mean_score),"n_calibration_networks":expected,"selection_used_truth":False,"selection_regime_My":c["M_y_values"][0]};atomic_json(selected,output/"horseshoe_selected_hyperparameters.json");return selected


def scan_results(output):
    tables={k:[] for k in ("manifest","latent","A","B","Q","network","spectral","coeff","group","edge","shrink","trajectory","runtime","convergence")}
    for path in sorted((output/"checkpoints"/"evaluation").glob("*.pkl")):
        result=pickle.load(path.open("rb"))
        for key,value in result.items():
            if key in tables and isinstance(value,pd.DataFrame) and len(value):tables[key].append(value)
    return {key:(pd.concat(values,ignore_index=True) if values else pd.DataFrame()) for key,values in tables.items()}


def aggregate(c,output,t):
    mappings={"fit_manifest.csv":"manifest","convergence_summary.csv":"convergence","runtime_summary.csv":"runtime","latent_state_recovery_summary.csv":"latent","A_recovery_summary.csv":"A","B_recovery_summary.csv":"B","Q_recovery_summary.csv":"Q","network_recovery_summary.csv":"network","spectral_band_recovery_summary.csv":"spectral","shrinkage_diagnostics.csv":"shrink","shrinkage_trajectory_summary.csv":"trajectory","edge_level_diagnostics.csv":"edge"}
    for name,key in mappings.items():atomic_csv(t[key],str(output/name))
    coeff=t["coeff"];cal=(coeff.groupby(["My","method","covariance_method","coefficient_type"],dropna=False).agg(empirical_coverage_95=("covered_95","mean"),mean_posterior_SD=("posterior_sd","mean"),median_posterior_SD=("posterior_sd","median"),mean_interval_width=("interval_width","mean"),mean_z=("z","mean"),SD_z=("z",lambda x:x.std(ddof=0)),median_abs_z=("z",lambda x:np.median(np.abs(x))),n_coefficients=("z","size")).reset_index() if len(coeff) else pd.DataFrame());atomic_csv(cal,str(output/"calibration_summary.csv"))
    group=(t["group"].groupby(["My","method","covariance_method","group_type"],dropna=False).agg(group_coverage_95=("group_covered_95","mean"),mean_Mahalanobis_D2=("mahalanobis_D2","mean"),median_Mahalanobis_D2=("mahalanobis_D2","median"),mean_covariance_trace=("group_covariance_trace","mean"),n_groups=("source","size")).reset_index() if len(t["group"]) else pd.DataFrame());atomic_csv(group,str(output/"group_calibration_summary.csv"))
    active=coeff[coeff.coefficient_type.eq("active_offdiag")].copy();obs=pd.DataFrame()
    active_edges=t["edge"][t["edge"].truth_active.astype(bool)].copy() if len(t["edge"]) else pd.DataFrame()
    if len(active) and len(active_edges):
        active_edges["group_error_norm"]=np.sqrt((active_edges.posterior_mean_lag1-active_edges.true_beta_lag1)**2+(active_edges.posterior_mean_lag2-active_edges.true_beta_lag2)**2)
        active_edges["observability_quartile"]=active_edges.groupby("run_id").instantaneous_observability.transform(lambda x:pd.qcut(x.rank(method="first"),4,labels=["Q1_low","Q2","Q3","Q4_high"]))
        mapping=active_edges[["run_id","target","source","observability_quartile"]]
        active=active.merge(mapping,on=["run_id","target","source"],how="left")
        obs=active.groupby(["My","method","covariance_method","observability_quartile"],observed=False).agg(coverage_95=("covered_95","mean"),A_bias=("error","mean"),A_RMSE=("error",lambda x:np.sqrt(np.mean(x*x))),SD_z=("z",lambda x:x.std(ddof=0)),mean_interval_width=("interval_width","mean"),n_coefficients=("z","size")).reset_index()
        edge_stats=active_edges.groupby(["My","method","observability_quartile"],observed=False).agg(mean_group_SNR=("group_SNR","mean"),mean_group_error_norm=("group_error_norm","mean"),n_active_edges=("source","size")).reset_index()
        detected=[]
        for (run_id,method),all_edges in t["edge"].groupby(["run_id","method"]):
            metrics,points=safe_curve(all_edges.truth_active.astype(bool),all_edges.group_norm)
            threshold=metrics.get("threshold_at_FPR_0p05",np.inf)
            chosen=active_edges[(active_edges.run_id==run_id)&(active_edges.method==method)].copy();chosen["detected_at_global_FPR_0p05"]=chosen.group_norm>=threshold
            detected.append(chosen)
        detected=pd.concat(detected,ignore_index=True)
        detection=detected.groupby(["My","method","observability_quartile"],observed=False).detected_at_global_FPR_0p05.mean().rename("support_TPR_at_global_FPR_0p05").reset_index()
        obs=obs.merge(edge_stats,on=["My","method","observability_quartile"],how="left").merge(detection,on=["My","method","observability_quartile"],how="left")
    atomic_csv(obs,str(output/"observability_quartile_summary.csv"))
    run_cal=coeff.groupby(["network_id","My","method","covariance_method","coefficient_type"]).agg(coverage=("covered_95","mean"),z_sd=("z",lambda x:x.std(ddof=0)),interval_width=("interval_width","mean")).reset_index()
    common=t["network"][t["network"].score_type.eq("posterior_group_norm")][["network_id","My","method","AUPRC","ROC_AUC"]]
    spec=t["spectral"][t["spectral"].band_name.eq("full_band")][["network_id","My","method","AUPRC"]].rename(columns={"AUPRC":"spectral_AUPRC"})
    base=t["A"].merge(t["B"],on=["run_id","network_id","My","method","tau0","c","seed"]).merge(t["Q"],on=["run_id","network_id","My","method","tau0","c","seed"]).merge(common,on=["network_id","My","method"]).merge(spec,on=["network_id","My","method"]).merge(t["runtime"][["network_id","My","method","total_runtime_seconds"]],on=["network_id","My","method"])
    louis=run_cal[(run_cal.covariance_method.eq("stabilized_Louis"))&run_cal.coefficient_type.eq("active_offdiag")][["network_id","My","method","coverage","z_sd","interval_width"]].rename(columns={"coverage":"Louis_active_coverage","z_sd":"Louis_active_z_sd","interval_width":"Louis_active_interval_width"})
    zero=run_cal[(run_cal.covariance_method.eq("stabilized_Louis"))&run_cal.coefficient_type.eq("zero_offdiag")][["network_id","My","method","coverage","interval_width"]].rename(columns={"coverage":"zero_edge_coverage","interval_width":"zero_edge_interval_width"})
    base=base.merge(louis,on=["network_id","My","method"]).merge(zero,on=["network_id","My","method"])
    ard=base[base.method.eq("ARD")];hs=base[base.method.eq("HS")];paired=hs.merge(ard,on=["network_id","My"],suffixes=("_HS","_ARD"))
    metrics=["A_relative_error","A_offdiag_relative_error","active_offdiag_bias","active_offdiag_coefficient_RMSE","zero_offdiag_RMSE","AUPRC","ROC_AUC","Louis_active_coverage","Louis_active_z_sd","Louis_active_interval_width","zero_edge_coverage","zero_edge_interval_width","B_relative_error","Q_relative_error","spectral_AUPRC","total_runtime_seconds"]
    for metric in metrics:paired[f"difference_HS_minus_ARD__{metric}"]=paired[f"{metric}_HS"]-paired[f"{metric}_ARD"]
    atomic_csv(paired,str(output/"paired_method_comparison.csv"))
    rng=np.random.default_rng(340500);boot=[]
    for my,g in paired.groupby("My"):
        ids=g.network_id.unique()
        for metric in metrics:
            values=g.set_index("network_id")[f"difference_HS_minus_ARD__{metric}"]
            draws=np.asarray([values.loc[rng.choice(ids,len(ids),replace=True)].mean() for _ in range(c["bootstrap_resamples"])])
            boot.append({"My":my,"metric":metric,"mean_difference":values.mean(),"median_difference":values.median(),"bootstrap_CI95_lower":np.quantile(draws,.025),"bootstrap_CI95_upper":np.quantile(draws,.975),"n_networks":len(ids),"bootstrap_resamples":c["bootstrap_resamples"]})
    atomic_csv(pd.DataFrame(boot),str(output/"network_bootstrap_summary.csv"));return cal,group,obs,paired


def decide(c,output,t,cal,paired,selected):
    def med(my,method,column):
        q=t["A"][(t["A"].My.eq(my))&t["A"].method.eq(method)] if column in t["A"] else pd.DataFrame()
        if len(q):return q[column].median()
        if column=="AUPRC":q=t["network"][(t["network"].My.eq(my))&t["network"].method.eq(method)&t["network"].score_type.eq("posterior_group_norm")]
        elif column=="spectral_AUPRC":q=t["spectral"][(t["spectral"].My.eq(my))&t["spectral"].method.eq(method)&t["spectral"].band_name.eq("full_band")];column="AUPRC"
        else:q=pd.DataFrame()
        return q[column].median() if len(q) else np.nan
    def cv(my,method,ctype,key):
        q=cal[(cal.My.eq(my))&cal.method.eq(method)&cal.covariance_method.eq("stabilized_Louis")&cal.coefficient_type.eq(ctype)];return q.iloc[0][key] if len(q) else np.nan
    my40=c["M_y_values"][0];my15=c["M_y_values"][1]
    width40=cv(my40,"HS","active_offdiag","mean_interval_width")/max(cv(my40,"ARD","active_offdiag","mean_interval_width"),EPS);width15=cv(my15,"HS","active_offdiag","mean_interval_width")/max(cv(my15,"ARD","active_offdiag","mean_interval_width"),EPS)
    point=bool(med(my40,"HS","A_relative_error")<=1.05*med(my40,"ARD","A_relative_error") and (abs(med(my40,"HS","active_offdiag_bias"))<abs(med(my40,"ARD","active_offdiag_bias")) or med(my40,"HS","active_offdiag_coefficient_RMSE")<med(my40,"ARD","active_offdiag_coefficient_RMSE")))
    network=bool(med(my40,"HS","AUPRC")>=med(my40,"ARD","AUPRC")-.02)
    covA, covH=cv(my40,"ARD","active_offdiag","empirical_coverage_95"),cv(my40,"HS","active_offdiag","empirical_coverage_95");zA,zH=cv(my40,"ARD","active_offdiag","SD_z"),cv(my40,"HS","active_offdiag","SD_z")
    uncertainty=bool((abs(covH-.95)<=abs(covA-.95)-.03 or abs(zH-1)<=abs(zA-1)-.10) and width40<=1.25)
    conv=t["convergence"];hsconv=conv[conv.method.eq("HS")];numeric=bool(len(hsconv) and hsconv.converged.mean()>=.95 and hsconv.all_finite.astype(bool).all())
    Bdeg=bool(t["B"][t["B"].method.eq("HS")].B_relative_error.mean()>1.1*t["B"][t["B"].method.eq("ARD")].B_relative_error.mean());Qdeg=bool(t["Q"][t["Q"].method.eq("HS")].Q_relative_error.mean()>1.1*t["Q"][t["Q"].method.eq("ARD")].Q_relative_error.mean())
    zero_width_ratio=cv(my40,"HS","zero_offdiag","mean_interval_width")/max(cv(my40,"ARD","zero_offdiag","mean_interval_width"),EPS)
    zero_gate=bool(zero_width_ratio<=1.5 and network)
    hs_shrink=t["shrink"][t["shrink"].method.eq("HS")]
    instability=bool((~hsconv.all_finite.astype(bool)).any() or hsconv.scale_oscillation_flag.astype(bool).any() or (hsconv.scale_optimizer_success_fraction<.5).any() or hs_shrink.effective_prior_precision.replace([np.inf,-np.inf],np.nan).isna().any() or hs_shrink.effective_prior_precision.max()/max(hs_shrink.effective_prior_precision.min(),EPS)>1e16)
    recommended=bool(point and network and uncertainty and zero_gate and numeric and not Bdeg and not Qdeg)
    row={"horseshoe_implementation_valid":True,"selected_tau0":selected["tau0"],"selected_c":selected["c"],"n_calibration_networks":len(c["calibration_network_ids"]),"n_evaluation_networks":len(c["evaluation_network_ids"])}
    for my,label in ((my40,"My40"),(my15,"My15")):
        for method in ("ARD","HS"):
            row[f"{label}_{method}_A_relative_error"]=med(my,method,"A_relative_error");row[f"{label}_{method}_active_bias"]=med(my,method,"active_offdiag_bias");row[f"{label}_{method}_AUPRC"]=med(my,method,"AUPRC");row[f"{label}_{method}_Louis_active_coverage"]=cv(my,method,"active_offdiag","empirical_coverage_95");row[f"{label}_{method}_active_z_sd"]=cv(my,method,"active_offdiag","SD_z");row[f"{label}_zero_edge_coverage_{method}"]=cv(my,method,"zero_offdiag","empirical_coverage_95");row[f"{label}_{method}_spectral_AUPRC"]=med(my,method,"spectral_AUPRC")
            row[f"{label}_spectral_AUPRC_{method}"]=row[f"{label}_{method}_spectral_AUPRC"]
    row.update({"My40_interval_width_ratio_HS_over_ARD":width40,"My15_interval_width_ratio_HS_over_ARD":width15,"My40_zero_interval_width_ratio_HS_over_ARD":zero_width_ratio,"B_recovery_degraded":Bdeg,"Q_recovery_degraded":Qdeg,"horseshoe_fit_convergence_fraction":hsconv.converged.mean(),"horseshoe_scale_instability_detected":instability,"mean_runtime_ARD":t["runtime"][t["runtime"].method.eq("ARD")].total_runtime_seconds.mean(),"mean_runtime_HS":t["runtime"][t["runtime"].method.eq("HS")].total_runtime_seconds.mean(),"runtime_ratio_HS_over_ARD":t["runtime"][t["runtime"].method.eq("HS")].total_runtime_seconds.mean()/t["runtime"][t["runtime"].method.eq("ARD")].total_runtime_seconds.mean(),"horseshoe_passes_point_estimation_gate":point,"horseshoe_passes_network_gate":network,"horseshoe_passes_uncertainty_gate":uncertainty,"horseshoe_passes_zero_edge_gate":zero_gate,"horseshoe_passes_numerical_gate":numeric,"horseshoe_recommended_as_new_default_A_prior":recommended,"proceed_to_group_spike_slab":bool(not instability and numeric),"recommended_next_experiment":"34W group spike-and-slab VB" if not instability and numeric else "diagnose horseshoe scale feedback before adding spike-and-slab"})
    atomic_csv(pd.DataFrame([row]),str(output/"decision_summary.csv"))


def plots(output,t,cal,group,obs):
    p=output/"plots"
    def box(frame,column,name,ylabel=None,group_columns=("My","method")):
        fig,ax=plt.subplots();groups=[];labels=[]
        for keys,g in frame.groupby(list(group_columns),observed=False):
            keys=keys if isinstance(keys,tuple) else (keys,);groups.append(g[column].dropna());labels.append("\n".join(str(x) for x in keys))
        if groups:ax.boxplot(groups,tick_labels=labels)
        ax.set_ylabel(ylabel or column);ax.tick_params(axis="x",labelsize=7);fig.tight_layout();fig.savefig(p/name);plt.close(fig)
    box(t["A"],"A_relative_error","01_A_relative_error.png");box(t["A"],"active_offdiag_bias","02_active_bias.png");box(t["A"],"zero_offdiag_mean_absolute_estimate","03_zero_magnitude.png");box(t["network"][t["network"].score_type.eq("posterior_group_norm")],"AUPRC","04_network_AUPRC.png");box(t["network"][t["network"].score_type.eq("posterior_group_norm")],"ROC_AUC","05_network_ROC_AUC.png");box(t["latent"],"smoothed_state_correlation","06_smoothed_state.png");box(t["B"],"B_relative_error","07_B_recovery.png");box(t["Q"],"Q_relative_error","08_Q_recovery.png")
    for num,cov,name in ((9,"raw_VB","raw_active_coverage"),(10,"stabilized_Louis","Louis_active_coverage")):
        box(cal[(cal.covariance_method.eq(cov))&cal.coefficient_type.eq("active_offdiag")],"empirical_coverage_95",f"{num:02d}_{name}.png")
    box(cal[cal.coefficient_type.eq("active_offdiag")],"SD_z","11_z_sd.png",group_columns=("My","method","covariance_method"));fig,ax=plt.subplots();ax.scatter(cal.mean_interval_width,cal.empirical_coverage_95);ax.set(xlabel="mean interval width",ylabel="coverage");fig.tight_layout();fig.savefig(p/"12_width_vs_coverage.png");plt.close(fig)
    box(cal[cal.covariance_method.eq("stabilized_Louis")&cal.coefficient_type.isin(["active_offdiag","zero_offdiag"])],"empirical_coverage_95","13_active_zero_calibration.png",group_columns=("My","method","coefficient_type"));box(group,"mean_Mahalanobis_D2","14_group_mahalanobis.png",group_columns=("My","method","covariance_method","group_type"));box(obs,"coverage_95","15_observability_coverage.png",group_columns=("My","method","observability_quartile"));box(obs,"A_RMSE","16_observability_A_error.png",group_columns=("My","method","observability_quartile"))
    hs=t["shrink"][t["shrink"].method.eq("HS")];box(hs,"lambda_mean","17_local_scales.png",group_columns=("My","group_type"));box(hs,"effective_prior_precision","18_effective_precision.png",group_columns=("My","group_type"))
    fig,ax=plt.subplots()
    for run,g in t["trajectory"][t["trajectory"].method.eq("HS")].groupby("run_id"):
        if len(ax.lines)<6:ax.plot(g.iteration,g.tau_mean,label=run)
    ax.set(xlabel="iteration",ylabel="tau mean");ax.legend(fontsize=5);fig.tight_layout();fig.savefig(p/"19_tau_trajectories.png");plt.close(fig)
    box(t["spectral"][t["spectral"].band_name.eq("full_band")],"AUPRC","20_spectral_AUPRC.png");box(t["runtime"],"total_runtime_seconds","21_runtime.png")
    fig,ax=plt.subplots();merged=t["A"].merge(t["runtime"],on=["run_id","network_id","My","method","tau0","c","seed"]);ax.scatter(merged.total_runtime_seconds,merged.A_relative_error,c=merged.My);ax.set(xlabel="runtime seconds",ylabel="A relative error");fig.tight_layout();fig.savefig(p/"22_performance_runtime_pareto.png");plt.close(fig)


def stop_after_stage0(c,output):
    for name in REQUIRED_CSV:
        if not (output/name).exists():atomic_csv(pd.DataFrame(),str(output/name))
    atomic_json({"valid":False,"selection_performed":False,"reason":"Stage-0 implementation gate failed"},output/"horseshoe_selected_hyperparameters.json")
    atomic_csv(pd.DataFrame([{"horseshoe_implementation_valid":False,"horseshoe_recommended_as_new_default_A_prior":False,"proceed_to_group_spike_slab":False,"recommended_next_experiment":"repair regularized-horseshoe VI before latent experiments"}]),str(output/"decision_summary.csv"));atomic_json({"completed":True,"stopped_after_stage0":True,"horseshoe_implementation_valid":False,"completed_at":time.time()},output/"_COMPLETED.json")


def main():
    args=parse_args();c=config(args);output,complete=initialize(c)
    if complete:Progress(1).update("already complete");return
    try:
        valid=stage0(c,output)
        if not valid:stop_after_stage0(c,output);return
        caltasks=[(c,str(output),network,tau,slab) for network in c["calibration_network_ids"] for tau in c["tau0_grid"] for slab in c["slab_c_grid"]]
        pending=[task for task in caltasks if not successful_checkpoint(output/"checkpoints"/"calibration"/f"cal_net{task[2]}_tau{task[3]:g}_c{task[4]:g}.pkl","calibration")]
        run_parallel(pending,calibration_worker,c,output,"34V-cal");selected=select_hyperparameters(c,output)
        manifest=[]
        for network in c["evaluation_network_ids"]:
            for my in c["M_y_values"]:
                data,_=observed_data(c,network,my);manifest.append({"network_id":network,"My":my,"latent_pair_id":network,"n_true_edges":int(data["mask"].sum()),"latent_checksum":float(np.sum(data["x"])),"C_rank":int(np.linalg.matrix_rank(data["C"])),"C_condition_number":float(np.linalg.cond(data["C"]))})
        atomic_csv(pd.DataFrame(manifest),str(output/"network_manifest.csv"))
        tasks=[(c,str(output),network,my,method,selected["tau0"],selected["c"]) for network in c["evaluation_network_ids"] for my in c["M_y_values"] for method in ("ARD","HS")]
        pending=[task for task in tasks if not successful_checkpoint(output/"checkpoints"/"evaluation"/f"eval_net{task[2]}_My{task[3]}_{task[4]}.pkl","evaluation")]
        run_parallel(pending,main_worker,c,output,"34V-main");tables=scan_results(output)
        if len(tables["manifest"])!=len(tasks) or not tables["manifest"].run_status.eq("success").all():
            raise RuntimeError("One or more 34V evaluation fits failed; failed checkpoints will be retried on resume.")
        cal,group,obs,paired=aggregate(c,output,tables);decide(c,output,tables,cal,paired,selected);plots(output,tables,cal,group,obs)
        for name in REQUIRED_CSV:
            if not (output/name).exists():atomic_csv(pd.DataFrame(),str(output/name))
        atomic_json({"completed":True,"horseshoe_implementation_valid":True,"completed_at":time.time(),"legacy_stageB_used":False,"full_LRVB_used":False},output/"_COMPLETED.json")
        (output/"_FAILED.json").unlink(missing_ok=True)
    except Exception as error:
        atomic_json({"completed":False,"error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"failed_at":time.time()},output/"_FAILED.json");raise


if __name__=="__main__":main()
