"""Experiment 34WC: prospective validation of gamma=0.1 horseshoe relaxation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import pickle
import time
import traceback

for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[_name]=os.environ.get("EXPERIMENT_34WC_INNER_THREADS","1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments.experiment_34v_regularized_group_horseshoe as v
import experiments.experiment_34w_horseshoe_uq_diagnosis as w
from experiments.experiment_33c_source_count_scaling_lgc_metric import atomic_csv, correlations, relative
from src.ssm.horseshoe_fixed_point_diagnostics import initialize_outer_state, load_outer_state, pack_state, state_blocks
from src.ssm.horseshoe_stabilization_validation import late_contraction_summary, run_relaxed_outer_map, state_hash
from src.ssm.sparse_a_priors import ARDGroupPrior, RegularizedGroupHorseshoePrior
from src.ssm.vb_sparse_prior_varx_ssm import HybridVBSparsePriorVARXSSMKnownC


OUTPUT_ROOT=Path("results/experiment_34wc_horseshoe_stabilization_validation")
SOURCE_34WB=Path("results/experiment_34wb_horseshoe_fixed_point_dynamics")
STAGE_A_NETWORKS=list(range(348200,348206));STAGE_B_NETWORKS=list(range(348206,348212))
METHODS={"H0":1.0,"H1":.1}
CHI2_95_DF2=5.991464547107979
REQUIRED=["experiment_config.json","prospective_network_manifest.csv","initialization_match_checks.csv",
"convergence_trace.csv","raw_residual_trace.csv","applied_residual_trace.csv","block_raw_residual_trace.csv",
"apparent_vs_genuine_convergence.csv","damping_linear_theory_check.csv","raw_contraction_summary.csv",
"fixed_point_equivalence.csv","latent_state_recovery_summary.csv","A_recovery_summary.csv",
"B_recovery_summary.csv","Q_recovery_summary.csv","network_recovery_summary.csv","calibration_summary.csv",
"group_calibration_summary.csv","scale_state_summary.csv","lambda_trajectory_pca_summary.csv",
"runtime_summary.csv","stageA_gate_summary.csv","stageB_confirmation_summary.csv",
"paired_network_bootstrap.csv","decision_summary.csv"]


def parse_args():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--smoke",action="store_true");p.add_argument("--results-dir",default=None);return p.parse_args()


def configuration(args):
    smoke=bool(args.smoke or os.environ.get("EXPERIMENT_34WC_SMOKE","0")=="1")
    root=Path(args.results_dir or os.environ.get("EXPERIMENT_34WC_RESULTS_DIR",str(OUTPUT_ROOT/"smoke_test" if smoke else OUTPUT_ROOT)))
    checkpoints=([0,3,5,8,12] if smoke else [0,50,75,100,150,200,300,400,500,750,1000])
    return {"experiment":"34WC_horseshoe_stabilization_validation","smoke_test":smoke,
        "results_directory":str(root),"source_34WB":str(SOURCE_34WB),
        "M_x":5 if smoke else 20,"M_y_values":[8,4] if smoke else [40,15],"T":150 if smoke else 1000,
        "na":2,"nb":3,"C_family":"gaussian_isotropic","C_known":True,"R_fixed_true":True,
        "B_update_mode":"free","Q_update_mode":"diag_shrink_scalar","Q_shrinkage_rho":.25,
        "Q_update_damping":.5,"include_A_posterior_uncertainty_in_Q":True,
        "tau0":.03,"slab_c":2.,"methods":{"H0":{"gamma_global":1.},"H1":{"gamma_global":.1}},
        "stageA_network_ids":[348200] if smoke else STAGE_A_NETWORKS,
        "stageB_network_ids":[348206] if smoke else STAGE_B_NETWORKS,
        "max_outer_iter":12 if smoke else 1000,"minimum_outer_iterations":8 if smoke else 500,
        "checkpoint_iterations":checkpoints,"checkpoint_interval":2 if smoke else 25,
        "raw_total_tolerance":5e-4,"consecutive_raw_iterations":3,
        "tolerances":{"A":1e-4,"B":1e-4,"Q":1e-4,"prior":1e-4,"loglike":1e-4},
        "same_fixed_point_tolerances":{"A":1e-3,"B":1e-3,"Q":1e-3,"lambda":5e-3,"mu_tau":5e-3,"loglike_per_T":1e-4},
        "horseshoe_quadrature_order":12 if smoke else 20,"horseshoe_inner_max_iter":12 if smoke else 50,
        "N_FFBS_SAMPLES":2 if smoke else 50,"Louis_eta":.70,"Louis_tau":.90,"ARD_MAX_ITER":20 if smoke else 100,
        "bootstrap_resamples":100 if smoke else 5000,
        "workers":max(1,int(os.environ.get("EXPERIMENT_34WC_WORKERS","2"))),
        "inner_threads":max(1,int(os.environ.get("EXPERIMENT_34WC_INNER_THREADS","1"))),
        "legacy_stageB_used":False,"full_LRVB_used":False,"spike_slab_used":False,
        "gamma_search_performed":False,"independent_unit":"base_network_id"}


def atomic_replace(tmp,path):
    for attempt in range(12):
        try:os.replace(tmp,path);return
        except PermissionError:time.sleep(min(.25*2**attempt,5.))
    raise PermissionError(f"Could not promote {tmp}; recovery file is preserved.")


def atomic_json(value,path):
    path=Path(path);tmp=Path(str(path)+f".{os.getpid()}.tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=True),encoding="utf8");atomic_replace(tmp,path)


def atomic_pickle(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=Path(str(path)+f".{os.getpid()}.tmp")
    with tmp.open("wb") as handle:pickle.dump(value,handle,pickle.HIGHEST_PROTOCOL)
    atomic_replace(tmp,path)


def read_pickle(path):
    with Path(path).open("rb") as handle:return pickle.load(handle)


class Progress:
    def __init__(self,total,label):self.total=max(int(total),1);self.done=0;self.label=label;self.started=time.perf_counter();self.show()
    def show(self):
        f=min(self.done/self.total,1.);filled=round(30*f);eta=(time.perf_counter()-self.started)/max(self.done,1)*(self.total-self.done)
        print(f"\r{self.label} [{'#'*filled}{'-'*(30-filled)}] {self.done}/{self.total} {100*f:5.1f}% ETA {eta/60:6.1f}m",end="\n" if self.done>=self.total else "",flush=True)
    def update(self):self.done+=1;self.show()


def initialize(c):
    output=Path(c["results_directory"]);output.mkdir(parents=True,exist_ok=True);path=output/"experiment_config.json";operational={"workers","inner_threads","results_directory"}
    if path.exists():
        old=json.loads(path.read_text(encoding="utf8"));changed=[k for k in c if k not in operational and old.get(k)!=c.get(k)]
        if changed:raise ValueError(f"34WC checkpoint configuration mismatch: {changed}")
    elif any(output.iterdir()):raise FileExistsError(f"Non-empty 34WC output has no compatible config: {output}")
    atomic_json(c,path)
    for folder in ("plots","checkpoints/stageA","checkpoints/stageB","checkpoints/method_progress","checkpoints/full_states"):(output/folder).mkdir(parents=True,exist_ok=True)
    complete=(output/"_COMPLETED.json").exists()
    if complete:
        missing=[x for x in REQUIRED if not (output/x).exists()]
        if missing:raise RuntimeError(f"Completion marker exists but outputs are missing: {missing}")
    return output,complete


def validate_source(c):
    if c["smoke_test"]:return
    needed=["experiment_config.json","decision_summary.csv","projected_jacobian_summary.csv","_COMPLETED.json"]
    missing=[x for x in needed if not (SOURCE_34WB/x).exists()]
    if missing:raise FileNotFoundError(f"Completed 34WB outputs required: {missing}")
    decision=pd.read_csv(SOURCE_34WB/"decision_summary.csv").iloc[0]
    if not bool(decision.ready_for_34WC_stabilization_validation):raise RuntimeError("34WB did not authorize prospective 34WC validation.")


def make_hs_model(c,data,seed):
    prior=RegularizedGroupHorseshoePrior(.03,2.,c["horseshoe_quadrature_order"],c["horseshoe_inner_max_iter"],1e-7,"neutral",seed)
    return HybridVBSparsePriorVARXSSMKnownC(2,3,data["C"],data["Q"],data["R"],sparse_prior=prior,
        B_update_mode="free",B_ridge_lambda=0.,base_B_ridge=0.,estimate_Q=True,Q_update_mode="diag_shrink_scalar",
        Q_floor_mode="none",Q_floor_value=0.,Q_shrinkage_rho=.25,Q_update_damping=.5,
        include_A_posterior_uncertainty_in_Q=True,max_iter=1,tol_objective=1e-4,tol_A_change=1e-4,
        tol_B_change=1e-4,tol_Q_change=1e-4,tol_alpha_change=1e-4,tol_prior_change=1e-4,
        a0=1e-3,b0=1e-3,diagonal_prior_precision=1e-4,posterior_jitter=1e-8,random_state=seed)


def make_ard_model(c,data,seed):
    prior=ARDGroupPrior(1e-3,1e-3)
    return HybridVBSparsePriorVARXSSMKnownC(2,3,data["C"],data["Q"],data["R"],sparse_prior=prior,
        B_update_mode="free",B_ridge_lambda=0.,base_B_ridge=0.,estimate_Q=True,Q_update_mode="diag_shrink_scalar",
        Q_floor_mode="none",Q_floor_value=0.,Q_shrinkage_rho=.25,Q_update_damping=.5,
        include_A_posterior_uncertainty_in_Q=True,max_iter=c["ARD_MAX_ITER"],tol_objective=1e-4,tol_A_change=1e-4,
        tol_B_change=1e-4,tol_Q_change=1e-4,tol_alpha_change=1e-4,tol_prior_change=1e-4,
        a0=1e-3,b0=1e-3,diagonal_prior_precision=1e-4,posterior_jitter=1e-8,random_state=seed)


def restore(c,data,state,seed,method="HS"):
    model=make_hs_model(c,data,seed) if method=="HS" else make_ard_model(c,data,seed)
    load_outer_state(model,state);model.smooth_result_=model.smooth(data["y"],data["u"],model.A_mean_matrices_)
    model.filtered_state_mean_=model.smooth_result_["filter"]["x_filt"][:,:model.n_states]
    model.smoothed_state_mean_=model.smooth_result_["smoother"]["x_smooth"][:,:model.n_states]
    return model


def safe_corr(a,b):
    a,b=np.asarray(a,float).ravel(),np.asarray(b,float).ravel()
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else np.nan


def recovery_frames(c,model,data,meta):
    Ahat,Atrue=np.asarray(model.A_mean_matrices_),np.asarray(data["A"]);M=Ahat.shape[1];off=~np.eye(M,dtype=bool);active=data["mask"];zero=off&~active
    group_hat=np.sqrt(np.sum(Ahat*Ahat,axis=0));group_true=np.sqrt(np.sum(Atrue*Atrue,axis=0))
    Arow={**meta,"A_relative_frobenius_error":relative(Ahat,Atrue),
        "A_offdiag_relative_error":relative(Ahat[:,off],Atrue[:,off]),
        "active_coefficient_RMSE":float(np.sqrt(np.mean((Ahat[:,active]-Atrue[:,active])**2))),
        "active_coefficient_bias":float(np.mean(Ahat[:,active]-Atrue[:,active])),
        "zero_coefficient_RMSE":float(np.sqrt(np.mean(Ahat[:,zero]**2))),
        "zero_mean_absolute_estimate":float(np.mean(np.abs(Ahat[:,zero]))),
        "group_norm_RMSE":float(np.sqrt(np.mean((group_hat[off]-group_true[off])**2)))}
    truth=np.asarray([active[i,j] for i in range(M) for j in range(M) if i!=j]);scores=np.asarray([group_hat[i,j] for i in range(M) for j in range(M) if i!=j]);network={**meta,**v.curve_metrics(truth,scores)}
    Bhat,Btrue=np.asarray(model.B_matrices),np.asarray(data["B"]);Brow={**meta,"B_relative_frobenius_error":relative(Bhat,Btrue),"B_correlation":safe_corr(Bhat,Btrue)}
    qhat,qtrue=np.diag(model.Q),np.diag(data["Q"]);Qrow={**meta,"Q_relative_error":relative(model.Q,data["Q"]),"Q_diagonal_correlation":safe_corr(qhat,qtrue),"Q_trace_error":float(np.trace(model.Q)-np.trace(data["Q"]))}
    x=np.asarray(data["x"]);latent={**meta,"smoothed_state_MSE":float(np.mean((model.smoothed_state_mean_-x)**2)),"smoothed_state_correlation":safe_corr(model.smoothed_state_mean_,x),"filtered_state_correlation":safe_corr(model.filtered_state_mean_,x)}
    return Arow,Brow,Qrow,network,latent


def uncertainty_frames(c,model,data,meta,seed):
    _,louis=w.missing_and_louis(c,model,data,seed);raw=np.asarray(model.A_row_covariances_);A=np.asarray(model.A_mean_matrices_);truth=np.asarray(data["A"]);M=model.n_states;coeff=[];groups=[]
    for label,covs in (("raw_VB",raw),("stabilized_Louis",louis)):
        for target in range(M):
            for source in range(M):
                kind="diagonal" if target==source else ("active_offdiag" if data["mask"][target,source] else "zero_offdiag")
                columns=np.asarray([source,M+source]);difference=A[:,target,source]-truth[:,target,source];block=covs[target][np.ix_(columns,columns)];D2=float(difference@np.linalg.pinv(block)@difference)
                groups.append({**meta,"covariance_method":label,"group_type":"active" if kind=="active_offdiag" else ("zero" if kind=="zero_offdiag" else "diagonal"),"target":target,"source":source,"covered_95":D2<=CHI2_95_DF2,"Mahalanobis_D2":D2,"covariance_trace":np.trace(block)})
                for lag,column in enumerate(columns):
                    sd=np.sqrt(max(covs[target,column,column],0));error=A[lag,target,source]-truth[lag,target,source]
                    coeff.append({**meta,"covariance_method":label,"coefficient_type":kind,"target":target,"source":source,"lag":lag+1,"covered_95":abs(error)<=1.96*sd,"interval_width":3.92*sd,"z":error/max(sd,1e-15)})
    frame=pd.DataFrame(coeff);cal=frame.groupby(list(meta)+["covariance_method","coefficient_type"],dropna=False).agg(coverage_95=("covered_95","mean"),mean_interval_width=("interval_width","mean"),median_interval_width=("interval_width","median"),mean_z=("z","mean"),SD_z=("z",lambda x:x.std(ddof=0)),median_abs_z=("z",lambda x:np.median(np.abs(x)))).reset_index()
    gf=pd.DataFrame(groups);group=gf.groupby(list(meta)+["covariance_method","group_type"],dropna=False).agg(group_coverage_95=("covered_95","mean"),mean_Mahalanobis_D2=("Mahalanobis_D2","mean"),mean_covariance_trace=("covariance_trace","mean")).reset_index()
    return cal,group


def scale_rows(state,data,meta):
    b=state_blocks(state);mu,rho=b["mu_lambda"],b["s_lambda"];groups=[(i,j) for i in range(data["mask"].shape[0]) for j in range(data["mask"].shape[1]) if i!=j];active=np.asarray([data["mask"][i,j] for i,j in groups],bool)
    precision=[];prior=state["sparse_prior_state"]
    if "precision" in prior:precision=np.asarray(prior["precision"])[~np.eye(data["mask"].shape[0],dtype=bool)]
    return {**meta,"mu_tau":b["mu_tau"][0],"s_tau":np.exp(b["s_tau"][0]),"median_mu_lambda":np.median(mu),"active_median_mu_lambda":np.median(mu[active]),"zero_median_mu_lambda":np.median(mu[~active]),"p90_mu_lambda":np.quantile(mu,.9),"max_mu_lambda":np.max(mu),"median_s_lambda":np.median(np.exp(rho)),"p90_s_lambda":np.quantile(np.exp(rho),.9),"max_s_lambda":np.max(np.exp(rho)),"median_effective_prior_precision":np.median(precision) if len(precision) else np.nan,"p90_effective_prior_precision":np.quantile(precision,.9) if len(precision) else np.nan}


def lambda_pca(progress,meta):
    X=np.asarray(progress["lambda_trajectory"],float);start=min(500,max(1,len(X)//2));X=X[start:]-X[start:].mean(axis=0)
    if len(X)<2:return {**meta,"late_start_iteration":start,"PC1_variance_explained":np.nan,"effective_99pct_rank":np.nan,"PC1_step_amplitude":np.nan,"PC1_step_decay_rate":np.nan}
    u,s,_=np.linalg.svd(X,full_matrices=False);ratio=s*s/max(np.sum(s*s),1e-300);score=u[:,0]*s[0];steps=np.abs(np.diff(score));decay=np.median(steps[1:]/np.maximum(steps[:-1],1e-300)) if len(steps)>1 else np.nan
    return {**meta,"late_start_iteration":start,"PC1_variance_explained":ratio[0],"effective_99pct_rank":int(np.searchsorted(np.cumsum(ratio),.99)+1),"PC1_step_amplitude":float(np.median(steps)) if len(steps) else np.nan,"PC1_step_decay_rate":decay,"PC1_scores":score}


def fit_hs(c,output,stage,network,my,method,data,seed,initial):
    base=Path(output)/"checkpoints/method_progress"/stage/f"net{network}_My{my}_{method}";base.mkdir(parents=True,exist_ok=True);progress_path=base/"progress.pkl";resume=None
    if progress_path.exists():
        try:resume=read_pickle(progress_path)
        except Exception:resume=None
    full_dir=Path(output)/"checkpoints/full_states"/stage/f"net{network}_My{my}_{method}";full_dir.mkdir(parents=True,exist_ok=True)
    def callback(iteration,state,raw_state,progress):
        atomic_pickle(progress,progress_path)
        if iteration is not None:atomic_pickle({"iteration":iteration,"applied_state":state,"raw_proposal_state":raw_state,"initialization_hash":state_hash(initial)},full_dir/f"iter{iteration}.pkl")
    progress=run_relaxed_outer_map(lambda:make_hs_model(c,data,seed+500),data["y"],data["u"],initial,METHODS[method],c["max_outer_iter"],c["minimum_outer_iterations"],c["tolerances"],c["raw_total_tolerance"],c["consecutive_raw_iterations"],c["checkpoint_iterations"],c["checkpoint_interval"],callback,resume)
    atomic_pickle({"iteration":progress["last_iteration"],"applied_state":progress["state"],
        "raw_proposal_state":None,"initialization_hash":state_hash(initial)},full_dir/"final.pkl")
    return progress


def evaluate_progress(c,data,seed,stage,network,my,method,progress):
    Arows=[];Brows=[];Qrows=[];Nrows=[];Lrows=[];Cals=[];Groups=[];Scales=[]
    available=progress["saved_states"];targets=[]
    for label,target in (("iter75",75),("iter500",500),("final",progress["last_iteration"])):
        iteration=min(available,key=lambda x:abs(x-target));targets.append((label,iteration,available[iteration]))
    seen=set()
    for label,iteration,state in targets:
        key=(label,iteration)
        if key in seen:continue
        seen.add(key);meta={"stage":stage,"network_id":network,"My":my,"method":method,"checkpoint":label,"iteration":iteration}
        model=restore(c,data,state,seed+500,"HS");a,b,q,n,l=recovery_frames(c,model,data,meta);Arows.append(a);Brows.append(b);Qrows.append(q);Nrows.append(n);Lrows.append(l);Scales.append(scale_rows(state,data,meta));cal,group=uncertainty_frames(c,model,data,meta,seed+900+iteration);Cals.append(cal);Groups.append(group)
    pca=lambda_pca(progress,{"stage":stage,"network_id":network,"My":my,"method":method})
    pca_scores=pca.pop("PC1_scores",np.asarray([]));score_rows=pd.DataFrame([{"stage":stage,"network_id":network,"My":my,"method":method,"late_index":i,"PC1_score":x} for i,x in enumerate(pca_scores)])
    return {"A":pd.DataFrame(Arows),"B":pd.DataFrame(Brows),"Q":pd.DataFrame(Qrows),"network":pd.DataFrame(Nrows),"latent":pd.DataFrame(Lrows),"calibration":pd.concat(Cals,ignore_index=True),"group":pd.concat(Groups,ignore_index=True),"scale":pd.DataFrame(Scales),"pca":pd.DataFrame([pca]),"pca_scores":score_rows}


def fit_ard(c,data,seed,meta):
    started=time.perf_counter();model=make_ard_model(c,data,seed+1500).fit(data["y"],data["u"]);runtime=time.perf_counter()-started;state=model.get_fit_state();meta={**meta,"method":"M_ARD","checkpoint":"final","iteration":state["total_iterations"]};a,b,q,n,l=recovery_frames(c,model,data,meta);cal,group=uncertainty_frames(c,model,data,meta,seed+1900)
    return {"A":pd.DataFrame([a]),"B":pd.DataFrame([b]),"Q":pd.DataFrame([q]),"network":pd.DataFrame([n]),"latent":pd.DataFrame([l]),"calibration":cal,"group":group,"runtime":pd.DataFrame([{**meta,"runtime_seconds":runtime,"runtime_per_iteration":runtime/max(state["total_iterations"],1),"n_outer_iterations":state["total_iterations"],"genuinely_converged":model.converged_}])}


def method_summary(stage,network,my,method,progress):
    trace=pd.DataFrame(progress["trace"]);last=trace.iloc[-1]
    return {"stage":stage,"network_id":network,"My":my,"method":method,"gamma_global":METHODS[method],
        "genuinely_converged":progress["genuinely_converged"],"apparently_converged":progress["apparently_converged"],"false_convergence":progress["false_convergence"],
        "genuine_convergence_iteration":progress["genuine_convergence_iteration"],"apparent_convergence_iteration":progress["apparent_convergence_iteration"],
        "final_iteration":progress["last_iteration"],"final_raw_residual":last.normalized_raw_total_residual,"final_applied_residual":last.normalized_applied_total_residual,
        "runtime_seconds":progress["elapsed_seconds"],"runtime_per_iteration":progress["elapsed_seconds"]/max(progress["last_iteration"],1),
        "walltime_to_genuine_convergence":progress["walltime_to_genuine"],"walltime_to_apparent_convergence":progress["walltime_to_apparent"],
        "raw_map_evaluations":progress["raw_map_evaluations"],"smoother_calls":progress["smoother_calls"],"scale_optimizer_calls":progress["scale_optimizer_calls"]}


def equivalence(c,p0,p1,meta):
    if not (p0["genuinely_converged"] and p1["genuinely_converged"]):
        # Preserve a stable schema even when a short smoke run (or a difficult
        # production replicate) does not produce two genuine fixed points.
        # A non-joint pair is not evidence of equivalence, so all pass flags
        # remain false and the numerical comparisons are explicitly missing.
        return {**meta,"jointly_genuinely_converged":False,
            "A_relative_difference":np.nan,"B_relative_difference":np.nan,
            "Q_relative_difference":np.nan,"mu_tau_absolute_difference":np.nan,
            "s_tau_absolute_difference":np.nan,
            "lambda_state_relative_difference":np.nan,
            "loglike_difference_per_T":np.nan,
            "scale_ELBO_absolute_difference":np.nan,
            "A_pass":False,"B_pass":False,"Q_pass":False,"tau_pass":False,
            "lambda_pass":False,"objective_pass":False}
    s0,s1=p0["state"],p1["state"];b0,b1=state_blocks(s0),state_blocks(s1);tol=c["same_fixed_point_tolerances"]
    values={"A_relative_difference":relative(b1["A"],b0["A"]),"B_relative_difference":relative(b1["B"],b0["B"]),"Q_relative_difference":relative(b1["Q"],b0["Q"]),"mu_tau_absolute_difference":abs(b1["mu_tau"][0]-b0["mu_tau"][0]),"s_tau_absolute_difference":abs(b1["s_tau"][0]-b0["s_tau"][0]),"lambda_state_relative_difference":relative(np.r_[b1["mu_lambda"],b1["s_lambda"]],np.r_[b0["mu_lambda"],b0["s_lambda"]]),"loglike_difference_per_T":abs(s1["objective"]-s0["objective"])/c["T"],"scale_ELBO_absolute_difference":abs(p1["trace"][-1]["scale_ELBO"]-p0["trace"][-1]["scale_ELBO"])}
    values.update({"A_pass":values["A_relative_difference"]<=tol["A"],"B_pass":values["B_relative_difference"]<=tol["B"],"Q_pass":values["Q_relative_difference"]<=tol["Q"],"tau_pass":max(values["mu_tau_absolute_difference"],values["s_tau_absolute_difference"])<=tol["mu_tau"],"lambda_pass":values["lambda_state_relative_difference"]<=tol["lambda"],"objective_pass":values["loglike_difference_per_T"]<=tol["loglike_per_T"]})
    return {**meta,"jointly_genuinely_converged":True,**values}


def stage_worker(args):
    c,output,stage,network,my=args;path=Path(output)/f"checkpoints/{stage}"/f"net{network}_My{my}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status")=="success":return str(path)
        except Exception:pass
    started=time.perf_counter()
    try:
        data,seed=v.observed_data(c,network,my);initial0=initialize_outer_state(make_hs_model(c,data,seed+500),data["y"],data["u"]);initial1=initialize_outer_state(make_hs_model(c,data,seed+500),data["y"],data["u"])
        h0,h1=fit_hs(c,output,stage,network,my,"H0",data,seed,initial0),fit_hs(c,output,stage,network,my,"H1",data,seed,initial1)
        initial_match=state_hash(initial0)==state_hash(initial1);raw_match=h0["first_raw_proposal_hash"]==h1["first_raw_proposal_hash"]
        init=pd.DataFrame([{"stage":stage,"network_id":network,"My":my,"H0_initialization_hash":state_hash(initial0),"H1_initialization_hash":state_hash(initial1),"initial_states_match":initial_match,"H0_first_raw_proposal_hash":h0["first_raw_proposal_hash"],"H1_first_raw_proposal_hash":h1["first_raw_proposal_hash"],"first_raw_map_evaluations_match":raw_match,"first_raw_max_abs_difference":float(np.max(np.abs(h0["first_raw_proposal"]-h1["first_raw_proposal"])))}])
        if not initial_match or not raw_match:raise RuntimeError("Paired H0/H1 initialization or first raw map proposal did not match.")
        evaluations=[evaluate_progress(c,data,seed,stage,network,my,name,p) for name,p in (("H0",h0),("H1",h1))]
        ard=fit_ard(c,data,seed,{"stage":stage,"network_id":network,"My":my})
        keys=("A","B","Q","network","latent","calibration","group");tables={key:pd.concat([x[key] for x in evaluations]+[ard[key]],ignore_index=True) for key in keys}
        tables["scale"]=pd.concat([x["scale"] for x in evaluations],ignore_index=True);tables["pca"]=pd.concat([x["pca"] for x in evaluations],ignore_index=True);tables["pca_scores"]=pd.concat([x["pca_scores"] for x in evaluations],ignore_index=True)
        traces=[];blocks=[];contractions=[];summaries=[]
        for method,p in (("H0",h0),("H1",h1)):
            meta={"stage":stage,"network_id":network,"My":my,"method":method};t=pd.DataFrame(p["trace"]);[t.insert(i,k,vv) for i,(k,vv) in enumerate(meta.items())];traces.append(t);b=pd.DataFrame(p["block_trace"]);[b.insert(i,k,vv) for i,(k,vv) in enumerate(meta.items())];blocks.append(b);contractions.extend([{**meta,**row} for row in late_contraction_summary(p["trace"],max(2,min(500,p["last_iteration"]//2)))]);summaries.append(method_summary(stage,network,my,method,p))
        eq=pd.DataFrame([equivalence(c,h0,h1,{"stage":stage,"network_id":network,"My":my})]);runtime=pd.concat([pd.DataFrame(summaries),ard["runtime"]],ignore_index=True,sort=False)
        result={"run_status":"success","initialization":init,"trace":pd.concat(traces,ignore_index=True),"blocks":pd.concat(blocks,ignore_index=True),"contraction":pd.DataFrame(contractions),"convergence":pd.DataFrame(summaries),"equivalence":eq,"runtime":runtime,**tables,"runtime_seconds":time.perf_counter()-started}
    except Exception as error:result={"run_status":"failed","stage":stage,"network_id":network,"My":my,"error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"runtime_seconds":time.perf_counter()-started}
    atomic_pickle(result,path);return str(path)


def run_tasks(tasks,worker,c,label):
    progress=Progress(len(tasks),label)
    if c["workers"]==1:
        for task in tasks:worker(task);progress.update()
    else:
        with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
            futures=[pool.submit(worker,x) for x in tasks]
            for future in as_completed(futures):future.result();progress.update()


def load_stage(paths):
    keys=("initialization","trace","blocks","contraction","convergence","equivalence","runtime","A","B","Q","network","latent","calibration","group","scale","pca","pca_scores");out={k:[] for k in keys};fail=[]
    for path in paths:
        item=read_pickle(path)
        if item.get("run_status")!="success":fail.append(item);continue
        for key in keys:out[key].append(item[key])
    if fail:raise RuntimeError("; ".join(f"{x.get('stage')} net{x.get('network_id')} My{x.get('My')}: {x.get('error_type')} {x.get('error_message')}" for x in fail))
    return {k:pd.concat(vv,ignore_index=True,sort=False) if vv else pd.DataFrame() for k,vv in out.items()}


def stage_gate(c,data,stage):
    rows=[];passes=[]
    conv=data["convergence"];eq=data["equivalence"]
    for my in c["M_y_values"]:
        q=conv[conv.My.eq(my)];h0=q[q.method.eq("H0")];h1=q[q.method.eq("H1")];c0=h0.genuinely_converged.mean();c1=h1.genuinely_converged.mean();false=h1.false_convergence.mean();r0=h0.final_raw_residual.median();r1=h1.final_raw_residual.median()
        pass_columns=["A_pass","B_pass","Q_pass","tau_pass","lambda_pass","objective_pass"]
        joint=eq[(eq.My.eq(my))&eq.jointly_genuinely_converged.astype(bool)]
        # No jointly converged pair means there is no evidence for a different
        # fixed point, but the convergence part of the gate must still pass.
        no_different=bool(not len(joint) or joint[pass_columns].all(axis=1).all())
        passed=bool(false<=.10 and (c1>=c0+.20 or r1<=.70*r0) and no_different);passes.append(passed)
        rows.append({"stage":stage,"My":my,"n_base_networks":h0.network_id.nunique(),"genuine_convergence_fraction_H0":c0,"genuine_convergence_fraction_H1":c1,"false_convergence_fraction_H1":false,"median_final_raw_residual_H0":r0,"median_final_raw_residual_H1":r1,"raw_residual_ratio_H1_over_H0":r1/max(r0,1e-300),"no_evidence_different_fixed_point":no_different,"regime_gate_passed":passed})
    frame=pd.DataFrame(rows);frame["overall_stage_gate_passed"]=bool(all(passes));return frame,bool(all(passes))


def theory_check(c,A,B):
    if SOURCE_34WB.exists():
        j=pd.read_csv(SOURCE_34WB/"projected_jacobian_summary.csv");j=j[j.selected_epsilon.astype(bool)] if "selected_epsilon" in j else j;j=j.sort_values("iteration").groupby(["network_id","My"]).tail(1)
    else:j=pd.DataFrame()
    rows=[]
    for stage,data in (("A",A),("B",B)):
        if not len(data.get("contraction",pd.DataFrame())):continue
        for my in c["M_y_values"]:
            lam=float(j[j.My.eq(my)].projected_spectral_radius.median()) if len(j) and len(j[j.My.eq(my)]) else .99935
            empirical=data["contraction"][(data["contraction"].My.eq(my))&data["contraction"].method.eq("H1")&data["contraction"].block.eq("total")].median_raw_contraction_ratio.median()
            rows.append({"stage":stage,"My":my,"lambda_hat_34WB":lam,"gamma":.1,"predicted_relaxed_eigenvalue":1-.1+.1*lam,"empirical_late_raw_contraction_H1":empirical,"empirical_supports_acceleration":bool(empirical<lam-.001)})
    return pd.DataFrame(rows)


def paired_bootstrap(c,data,stage):
    rows=[];rng=np.random.default_rng(348212);conv=data["convergence"];A=data["A"];N=data["network"]
    metrics=[]
    for my in c["M_y_values"]:
        q=conv[conv.My.eq(my)].pivot(index="network_id",columns="method",values=["genuinely_converged","final_raw_residual","walltime_to_genuine_convergence"])
        afinal=A[(A.My.eq(my))&A.checkpoint.eq("final")&A.method.isin(["H0","H1"])].pivot(index="network_id",columns="method",values="A_relative_frobenius_error")
        nfinal=N[(N.My.eq(my))&N.checkpoint.eq("final")&N.method.isin(["H0","H1"])].pivot(index="network_id",columns="method",values="AUPRC")
        for name,frame,column in (("genuine_convergence",q,"genuinely_converged"),("final_raw_residual",q,"final_raw_residual"),("walltime_to_genuine",q,"walltime_to_genuine_convergence"),("A_error",afinal,None),("AUPRC",nfinal,None)):
            values=(frame[column]["H1"]-frame[column]["H0"] if column else frame["H1"]-frame["H0"]).dropna().to_numpy(float)
            if not len(values):continue
            draws=np.asarray([np.mean(rng.choice(values,len(values),replace=True)) for _ in range(c["bootstrap_resamples"])])
            rows.append({"stage":stage,"My":my,"metric":name,"n_networks":len(values),"mean_paired_difference_H1_minus_H0":np.mean(values),"median_paired_difference_H1_minus_H0":np.median(values),"bootstrap_CI95_lower":np.quantile(draws,.025),"bootstrap_CI95_upper":np.quantile(draws,.975),"bootstrap_resamples":c["bootstrap_resamples"]})
    return pd.DataFrame(rows)


def save_outputs(output,A,B,theory,stageA_gate,stageB_summary,bootstrap):
    both={k:pd.concat([A.get(k,pd.DataFrame()),B.get(k,pd.DataFrame())],ignore_index=True,sort=False) for k in set(A)|set(B)}
    trace=both["trace"];atomic_csv(trace,str(output/"convergence_trace.csv"));atomic_csv(trace[[x for x in trace if x.startswith(("stage","network","My","method","iteration","gamma","raw_","normalized_raw","genuine","apparent"))]],str(output/"raw_residual_trace.csv"));atomic_csv(trace[[x for x in trace if x.startswith(("stage","network","My","method","iteration","gamma","applied_","normalized_applied","raw_to"))]],str(output/"applied_residual_trace.csv"));atomic_csv(both["blocks"],str(output/"block_raw_residual_trace.csv"));atomic_csv(both["initialization"],str(output/"initialization_match_checks.csv"));atomic_csv(both["convergence"],str(output/"apparent_vs_genuine_convergence.csv"));atomic_csv(theory,str(output/"damping_linear_theory_check.csv"));atomic_csv(both["contraction"],str(output/"raw_contraction_summary.csv"));atomic_csv(both["equivalence"],str(output/"fixed_point_equivalence.csv"));
    for key,name in (("latent","latent_state_recovery_summary.csv"),("A","A_recovery_summary.csv"),("B","B_recovery_summary.csv"),("Q","Q_recovery_summary.csv"),("network","network_recovery_summary.csv"),("calibration","calibration_summary.csv"),("group","group_calibration_summary.csv"),("scale","scale_state_summary.csv"),("pca","lambda_trajectory_pca_summary.csv"),("runtime","runtime_summary.csv")):atomic_csv(both[key],str(output/name))
    atomic_csv(stageA_gate,str(output/"stageA_gate_summary.csv"));atomic_csv(stageB_summary,str(output/"stageB_confirmation_summary.csv"));atomic_csv(bootstrap,str(output/"paired_network_bootstrap.csv"));atomic_csv(both["pca_scores"],str(output/"lambda_pc1_scores.csv"));both["theory"]=theory;return both


def decision(c,A,B,gateA,gateB,stageB_completed):
    primary=B if stageB_completed else A;conv=primary["convergence"];eq=primary["equivalence"];cal=primary["calibration"];ar=primary["A"];net=primary["network"];br=primary["B"];qr=primary["Q"]
    row={"stageA_completed":True,"stageA_gate_passed":gateA,"stageB_completed":stageB_completed,"n_stageA_networks":A["convergence"].network_id.nunique(),"n_stageB_networks":B["convergence"].network_id.nunique() if stageB_completed else 0}
    for my,label in zip(c["M_y_values"],("My40","My15")):
        q=conv[conv.My.eq(my)];h0=q[q.method.eq("H0")];h1=q[q.method.eq("H1")]
        row.update({f"{label}_raw_convergence_fraction_H0":h0.genuinely_converged.mean(),f"{label}_raw_convergence_fraction_H1":h1.genuinely_converged.mean(),f"{label}_applied_convergence_fraction_H1":h1.apparently_converged.mean(),f"{label}_false_convergence_fraction_H1":h1.false_convergence.mean(),f"{label}_median_final_raw_residual_H0":h0.final_raw_residual.median(),f"{label}_median_final_raw_residual_H1":h1.final_raw_residual.median(),f"{label}_raw_residual_ratio_H1_over_H0":h1.final_raw_residual.median()/max(h0.final_raw_residual.median(),1e-300),f"{label}_iterations_to_raw_convergence_H0":h0.genuine_convergence_iteration.median(),f"{label}_iterations_to_raw_convergence_H1":h1.genuine_convergence_iteration.median(),f"{label}_walltime_to_raw_convergence_H0":h0.walltime_to_genuine_convergence.median(),f"{label}_walltime_to_raw_convergence_H1":h1.walltime_to_genuine_convergence.median()})
        converged_ids=set(h1.loc[h1.genuinely_converged.astype(bool),"network_id"])
        hs=cal[(cal.My.eq(my))&cal.method.eq("H1")&cal.checkpoint.eq("final")&cal.covariance_method.eq("stabilized_Louis")&cal.coefficient_type.eq("active_offdiag")&cal.network_id.isin(converged_ids)]
        ah=ar[(ar.My.eq(my))&ar.method.eq("H1")&ar.checkpoint.eq("final")&ar.network_id.isin(converged_ids)];nh=net[(net.My.eq(my))&net.method.eq("H1")&net.checkpoint.eq("final")&net.network_id.isin(converged_ids)]
        row.update({f"genuinely_converged_HS_active_coverage_{label}":hs.coverage_95.mean(),f"genuinely_converged_HS_active_zSD_{label}":hs.SD_z.mean(),f"genuinely_converged_HS_A_error_{label}":ah.A_relative_frobenius_error.mean(),f"genuinely_converged_HS_AUPRC_{label}":nh.AUPRC.mean()})
    joint=eq[eq.jointly_genuinely_converged.astype(bool)];
    for block,column in (("A","A_pass"),("B","B_pass"),("Q","Q_pass"),("tau","tau_pass"),("lambda","lambda_pass"),("objective","objective_pass")):row[f"same_fixed_point_{block}_pass"]=bool(len(joint) and joint[column].all())
    h0=conv[conv.method.eq("H0")];h1=conv[conv.method.eq("H1")];row["damping_reduces_applied_residual"]=bool(h1.final_applied_residual.median()<=.2*h0.final_applied_residual.median());row["damping_reduces_raw_residual"]=bool(h1.final_raw_residual.median()<=.7*h0.final_raw_residual.median())
    joint_regimes=set(joint.My.unique());same=(all(row[f"same_fixed_point_{x}_pass"] for x in ("A","B","Q","tau","lambda","objective")) and set(c["M_y_values"]).issubset(joint_regimes));success_regimes=[]
    for label in ("My40","My15"):
        c0=row[f"{label}_raw_convergence_fraction_H0"];c1=row[f"{label}_raw_convergence_fraction_H1"];r=row[f"{label}_raw_residual_ratio_H1_over_H0"];t0=row[f"{label}_walltime_to_raw_convergence_H0"];t1=row[f"{label}_walltime_to_raw_convergence_H1"];improve=(c1>=c0+.20 or r<=.70 or (np.isfinite(t0) and np.isfinite(t1) and t1<=.75*t0));success_regimes.append(row[f"{label}_false_convergence_fraction_H1"]<=.10 and c1>=c0 and improve)
    statistical_ok=True
    for my in c["M_y_values"]:
        jointly_converged=set(eq[(eq.My.eq(my))&eq.jointly_genuinely_converged.astype(bool)].network_id)
        af=ar[(ar.My.eq(my))&ar.checkpoint.eq("final")&ar.method.isin(["H0","H1"])&ar.network_id.isin(jointly_converged)]
        nf=net[(net.My.eq(my))&net.checkpoint.eq("final")&net.method.isin(["H0","H1"])&net.network_id.isin(jointly_converged)]
        bf=br[(br.My.eq(my))&br.checkpoint.eq("final")&br.method.isin(["H0","H1"])&br.network_id.isin(jointly_converged)]
        qf=qr[(qr.My.eq(my))&qr.checkpoint.eq("final")&qr.method.isin(["H0","H1"])&qr.network_id.isin(jointly_converged)]
        a=af.pivot(index="network_id",columns="method",values=["A_relative_frobenius_error","active_coefficient_RMSE"]);n=nf.pivot(index="network_id",columns="method",values="AUPRC");bb=bf.pivot(index="network_id",columns="method",values="B_relative_frobenius_error");qq=qf.pivot(index="network_id",columns="method",values="Q_relative_error")
        statistical_ok &= bool(len(a) and a["A_relative_frobenius_error"].H1.mean()<=1.05*a["A_relative_frobenius_error"].H0.mean() and a["active_coefficient_RMSE"].H1.mean()<=1.05*a["active_coefficient_RMSE"].H0.mean() and n.H1.mean()>=n.H0.mean()-.02 and bb.H1.mean()<=1.05*bb.H0.mean() and qq.H1.mean()<=1.05*qq.H0.mean())
    validated=bool(stageB_completed and gateB and all(success_regimes) and same and statistical_ok)
    coverage=np.asarray([row["genuinely_converged_HS_active_coverage_My40"],row["genuinely_converged_HS_active_coverage_My15"]],float);zsd=np.asarray([row["genuinely_converged_HS_active_zSD_My40"],row["genuinely_converged_HS_active_zSD_My15"]],float)
    uq_assessed=bool(np.any(np.isfinite(coverage)) or np.any(np.isfinite(zsd)))
    uq_bad=bool((np.nanmean(coverage)<.8 if np.any(np.isfinite(coverage)) else False) or (np.nanmean(zsd)>1.5 if np.any(np.isfinite(zsd)) else False))
    row.update({"global_damping_validated":validated,"horseshoe_numerical_convergence_problem_solved":validated,"horseshoe_UQ_assessed_on_genuine_convergence":uq_assessed,"horseshoe_UQ_still_miscalibrated":uq_bad,"ready_to_adopt_global_gamma_0p1":validated,"ready_for_true_fixed_point_acceleration_experiment":not validated,"ready_to_return_to_sparse_prior_UQ_question":bool(validated),"ready_to_proceed_to_spike_slab":False,"recommended_next_experiment":("posterior/UQ formulation after validated numerical stabilization" if validated else "true fixed-point acceleration for the positive near-unit lambda mode")})
    return pd.DataFrame([row])


def plots(output,all_data):
    p=output/"plots";trace=all_data["trace"];conv=all_data["convergence"];eq=all_data["equivalence"];A=all_data["A"];N=all_data["network"];cal=all_data["calibration"]
    def line(column,name,log=False):
        fig,ax=plt.subplots();
        if len(trace) and column in trace:
            for method,g in trace.groupby("method"):q=g.groupby("iteration")[column].median();ax.plot(q.index,q.values,label=method)
            ax.legend()
        ax.set(xlabel="iteration",ylabel=column);ax.set_yscale("log" if log else "linear");fig.tight_layout();fig.savefig(p/name);plt.close(fig)
    for col,name,log in (("normalized_raw_total_residual","01_raw_total.png",True),("normalized_applied_total_residual","02_applied_total.png",True),("raw_to_applied_ratio","03_raw_applied_ratio.png",False),("raw_A_residual","04_raw_A.png",True),("raw_B_residual","05_raw_B.png",True),("raw_Q_residual","06_raw_Q.png",True),("raw_tau_residual","07_raw_tau.png",True),("raw_lambda_residual","08_raw_lambda.png",True),("raw_empirical_contraction_ratio","10_raw_contraction.png",False)):line(col,name,log)
    def box(frame,column,group,name):
        fig,ax=plt.subplots();values=[];labels=[]
        if len(frame) and column in frame:
            for key,g in frame.groupby(group):values.append(g[column].dropna());labels.append(str(key))
            if values:ax.boxplot(values,tick_labels=labels)
        ax.set_ylabel(column);fig.tight_layout();fig.savefig(p/name);plt.close(fig)
    fig,ax=plt.subplots();
    if len(conv):
        positions=np.arange(len(conv));ax.scatter(positions,conv.apparent_convergence_iteration,label="apparent",s=10);ax.scatter(positions,conv.genuine_convergence_iteration,label="genuine",s=10);ax.legend()
    ax.set(xlabel="run",ylabel="iteration");fig.tight_layout();fig.savefig(p/"09_apparent_genuine.png");plt.close(fig)
    fig,ax=plt.subplots();theory=all_data["theory"]
    if len(theory):
        ax.scatter(theory.predicted_relaxed_eigenvalue,theory.empirical_late_raw_contraction_H1);lo=min(theory.predicted_relaxed_eigenvalue.min(),theory.empirical_late_raw_contraction_H1.min());hi=max(theory.predicted_relaxed_eigenvalue.max(),theory.empirical_late_raw_contraction_H1.max());ax.plot([lo,hi],[lo,hi],color="k",linewidth=.8)
    ax.set(xlabel="predicted relaxed eigenvalue",ylabel="empirical raw contraction");fig.tight_layout();fig.savefig(p/"11_predicted_empirical.png");plt.close(fig)
    fig,ax=plt.subplots();paired=conv[conv.method.isin(["H0","H1"])].pivot_table(index=["stage","network_id","My"],columns="method",values="final_raw_residual")
    if len(paired):
        for _,r in paired.dropna().iterrows():ax.plot([0,1],[r.H0,r.H1],color="0.6",alpha=.5);ax.scatter([0]*len(paired),paired.H0,s=8);ax.scatter([1]*len(paired),paired.H1,s=8)
    ax.set_xticks([0,1],["H0","H1"]);ax.set_yscale("log");ax.set_ylabel("final raw residual");fig.tight_layout();fig.savefig(p/"12_final_raw_paired.png");plt.close(fig)
    box(conv,"walltime_to_genuine_convergence","method","13_walltime.png");box(eq,"A_relative_difference","My","14_fixed_A_distance.png");box(eq,"loglike_difference_per_T","My","15_likelihood_difference.png")
    scores=all_data["pca_scores"];fig,ax=plt.subplots();
    if len(scores):
        for method,g in scores.groupby("method"):ax.plot(g.groupby("late_index").PC1_score.median(),label=method)
        ax.legend()
    ax.set(xlabel="late index",ylabel="lambda PC1 score");fig.tight_layout();fig.savefig(p/"16_lambda_pc1.png");plt.close(fig)
    box(A[A.method.isin(["H0","H1"])],"active_coefficient_RMSE",["method","checkpoint"],"17_active_RMSE.png");box(N[N.method.isin(["H0","H1"])],"AUPRC",["method","checkpoint"],"18_AUPRC.png")
    active=cal[(cal.coefficient_type.eq("active_offdiag"))&cal.covariance_method.eq("stabilized_Louis")];box(active,"coverage_95",["method","checkpoint"],"19_active_coverage.png");box(active,"SD_z",["method","checkpoint"],"20_active_zSD.png");box(A[A.checkpoint.eq("final")],"A_relative_frobenius_error","method","21_ARD_HS_A.png");box(cal[(cal.checkpoint.eq("final"))&cal.coefficient_type.eq("active_offdiag")&cal.covariance_method.eq("stabilized_Louis")],"coverage_95","method","22_ARD_HS_calibration.png")


def main():
    c=configuration(parse_args());output,complete=initialize(c)
    if complete:Progress(1,"34WC complete").update();return
    try:
        validate_source(c);manifest=[]
        for network in c["stageA_network_ids"]:
            for my in c["M_y_values"]:
                data,_=v.observed_data(c,network,my);manifest.append({"stage":"stageA","network_id":network,"My":my,"fresh_prospective_network":True,"generated_after_gate":False,"n_true_edges":int(data["mask"].sum()),"latent_checksum":float(np.sum(data["x"])),"C_condition_number":np.linalg.cond(data["C"])})
        for network in c["stageB_network_ids"]:
            for my in c["M_y_values"]:manifest.append({"stage":"stageB","network_id":network,"My":my,"fresh_prospective_network":True,"generated_after_gate":False,"n_true_edges":np.nan,"latent_checksum":np.nan,"C_condition_number":np.nan})
        atomic_csv(pd.DataFrame(manifest),str(output/"prospective_network_manifest.csv"))
        tasksA=[(c,str(output),"stageA",n,my) for n in c["stageA_network_ids"] for my in c["M_y_values"]];run_tasks(tasksA,stage_worker,c,"34WC-A prospective")
        A=load_stage(sorted((output/"checkpoints/stageA").glob("*.pkl")));gateA_summary,gateA=stage_gate(c,A,"A");B={k:pd.DataFrame() for k in A};stageB_summary=pd.DataFrame();gateB=False
        if gateA:
            for row in manifest:
                if row["stage"]=="stageB":
                    data,_=v.observed_data(c,int(row["network_id"]),int(row["My"]));row.update({"generated_after_gate":True,"n_true_edges":int(data["mask"].sum()),"latent_checksum":float(np.sum(data["x"])),"C_condition_number":np.linalg.cond(data["C"])})
            atomic_csv(pd.DataFrame(manifest),str(output/"prospective_network_manifest.csv"))
            tasksB=[(c,str(output),"stageB",n,my) for n in c["stageB_network_ids"] for my in c["M_y_values"]];run_tasks(tasksB,stage_worker,c,"34WC-B confirmation");B=load_stage(sorted((output/"checkpoints/stageB").glob("*.pkl")));stageB_summary,_=stage_gate(c,B,"B")
            gateB=bool(stageB_summary.overall_stage_gate_passed.iloc[0])
        theory=theory_check(c,A,B);bootstrap=pd.concat([paired_bootstrap(c,A,"A"),paired_bootstrap(c,B,"B") if len(B["convergence"]) else pd.DataFrame()],ignore_index=True);all_data=save_outputs(output,A,B,theory,gateA_summary,stageB_summary,bootstrap);dec=decision(c,A,B,gateA,gateB,bool(len(B["convergence"])));atomic_csv(dec,str(output/"decision_summary.csv"));plots(output,all_data)
        for name in REQUIRED:
            if not (output/name).exists():atomic_csv(pd.DataFrame(),str(output/name))
        atomic_json({"completed":True,"completed_at":time.time(),"stageA_gate_passed":gateA,"stageB_completed":bool(len(B["convergence"])),"global_damping_validated":bool(dec.iloc[0].global_damping_validated),"legacy_stageB_used":False,"full_LRVB_used":False,"spike_slab_used":False},output/"_COMPLETED.json");(output/"_FAILED.json").unlink(missing_ok=True)
        for tmp in output.rglob("*.tmp"):
            try:tmp.unlink()
            except PermissionError:pass
    except Exception as error:atomic_json({"completed":False,"error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"failed_at":time.time()},output/"_FAILED.json");raise


if __name__=="__main__":main()
