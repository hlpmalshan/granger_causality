"""Experiment 34W: mechanistic diagnosis of horseshoe undercoverage."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import os
from pathlib import Path
import pickle
import time
import traceback

for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[_name]=os.environ.get("EXPERIMENT_34W_INNER_THREADS","1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments.experiment_34v_regularized_group_horseshoe as v
from experiments.experiment_33c_source_count_scaling_lgc_metric import atomic_csv,correlations,relative
from src.ssm.horseshoe_uq_diagnostics import propagate_scale_covariances,shrinkage_geometry
from src.ssm.sparse_a_priors import RegularizedGroupHorseshoePrior
from src.ssm.vb_sparse_prior_varx_ssm import HybridVBSparsePriorVARXSSMKnownC
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.stats.louis_missing_information import estimate_missing_information_numba,sample_companion_trajectories_ffbs,stabilized_louis_covariance


OUTPUT_ROOT=Path("results/experiment_34w_horseshoe_uq_diagnosis")
SOURCE_34V=Path("results/experiment_34v_regularized_group_horseshoe")
VARIANTS={"H0":{"tau0":.03,"c":2.},"H1":{"tau0":.10,"c":2.},"H2":{"tau0":.03,"c":5.},"H3":{"tau0":.10,"c":5.},"H4":{"tau0":.03,"c":10.}}
REQUIRED=["diagnostic_network_manifest.csv","convergence_iteration_trace.csv","convergence_checkpoint_metrics.csv","convergence_audit_summary.csv","shrinkage_geometry_edge_level.csv","shrinkage_variant_summary.csv","local_escape_summary.csv","slab_saturation_summary.csv","scale_mc_stability.csv","scale_uncertainty_coefficient_summary.csv","scale_uncertainty_group_summary.csv","tau_only_covariance_summary.csv","lambda_only_covariance_summary.csv","joint_scale_covariance_summary.csv","covariance_method_calibration.csv","group_covariance_method_calibration.csv","mechanism_effect_decomposition.csv","mechanism_attribution_summary.csv","observability_mechanism_summary.csv","runtime_summary.csv","decision_summary.csv"]


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--smoke",action="store_true");parser.add_argument("--results-dir",default=None);return parser.parse_args()


def configuration(args):
    smoke=bool(args.smoke or os.environ.get("EXPERIMENT_34W_SMOKE","0")=="1")
    root=Path(args.results_dir or os.environ.get("EXPERIMENT_34W_RESULTS_DIR",str(OUTPUT_ROOT/"smoke_test" if smoke else OUTPUT_ROOT)))
    return {"experiment":"34W_horseshoe_uq_diagnosis","smoke_test":smoke,"results_directory":str(root),"source_34V":str(SOURCE_34V),
        "M_x":5 if smoke else 20,"M_y_values":[8,4] if smoke else [40,15],"T":150 if smoke else 1000,"na":2,"nb":3,
        "diagnostic_network_ids":[348100] if smoke else [348100,348103,348106,348109,348112,348115],
        "baseline_tau0":.03,"baseline_c":2.,"variants":VARIANTS,"max_outer_iter":5 if smoke else 500,
        "checkpoint_iterations":[2,3,5] if smoke else [75,100,150,200,300,400,500],
        "N_FFBS_SAMPLES":int(os.environ.get("EXPERIMENT_34W_N_FFBS","2" if smoke else "50")),
        "scale_MC_draws":int(os.environ.get("EXPERIMENT_34W_SCALE_DRAWS","20" if smoke else "1000")),
        "scale_MC_stability_counts":[5,10,20] if smoke else [100,250,500,1000],
        "scale_MC_stability_thresholds":{"frobenius_relative_difference":.15,"trace_relative_difference":.10,"active_interval_width_relative_difference":.05,"minimum_fraction_stable":.80},
        "scale_Louis_draws":int(os.environ.get("EXPERIMENT_34W_LOUIS_DRAWS","5" if smoke else "200")),
        "workers":max(1,int(os.environ.get("EXPERIMENT_34W_WORKERS","2" if smoke else "4"))),"inner_threads":max(1,int(os.environ.get("EXPERIMENT_34W_INNER_THREADS","1"))),
        "Louis_eta":.70,"Louis_tau":.90,"horseshoe_quadrature_order":12 if smoke else 20,"horseshoe_inner_max_iter":12 if smoke else 50,
        "tolerances":{"A":1e-4,"B":1e-4,"Q":1e-4,"prior":1e-4,"loglike":1e-4},
        "mechanism_thresholds":{"convergence_active_RMSE_reduction":.10,"convergence_coverage_gain":.10,"convergence_z_distance_reduction":.20,"convergence_covariance_change":.20,"shrink_active_RMSE_reduction":.10,"shrink_zero_RMSE_max_increase":.25,"shrink_AUPRC_max_drop":.03,"scale_coverage_gain":.15,"component_scale_coverage_gain":.075,"scale_z_distance_reduction":.25,"component_scale_z_distance_reduction":.125,"interaction_extra_coverage":.05},
        "legacy_stageB_used":False,"full_LRVB_used":False,"spike_slab_used":False,"diagnostic_truth_used":True,
        "source_checkpoint_limitation":"34V checkpoints contain derived tables, not resumable parameter states; iteration 75 is deterministically replayed and validated before continuation.",
        "scale_covariance_label":"fixed-sufficient-statistic scale-total-variance covariance; not exact posterior covariance",
        "louis_scale_approximation":"missing-information matrix frozen at final fitted scale state across scale draws"}


def atomic_json(value,path):
    path=Path(path);tmp=Path(str(path)+".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=True),encoding="utf8");os.replace(tmp,path)


def atomic_pickle(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=Path(str(path)+".tmp")
    with tmp.open("wb") as handle:pickle.dump(value,handle,pickle.HIGHEST_PROTOCOL)
    os.replace(tmp,path)


def read_pickle(path):
    with Path(path).open("rb") as handle:return pickle.load(handle)


class Progress:
    def __init__(self,total,label):self.total=max(int(total),1);self.done=0;self.label=label;self.start=time.perf_counter();self._show()
    def _show(self):
        fraction=min(self.done/self.total,1.);filled=round(30*fraction);eta=(time.perf_counter()-self.start)/max(self.done,1)*(self.total-self.done)
        print(f"\r{self.label} [{'#'*filled}{'-'*(30-filled)}] {self.done}/{self.total} {100*fraction:5.1f}% ETA {eta/60:6.1f}m",end="\n" if self.done>=self.total else "",flush=True)
    def update(self):self.done+=1;self._show()


def initialize(c):
    output=Path(c["results_directory"]);output.mkdir(parents=True,exist_ok=True);config_path=output/"experiment_config.json";completed=(output/"_COMPLETED.json").exists();operational={"workers","inner_threads","results_directory"}
    if config_path.exists():
        old=json.loads(config_path.read_text(encoding="utf8"));changed=[key for key in c if key not in operational and old.get(key)!=c.get(key)]
        if changed:raise ValueError(f"34W checkpoint configuration mismatch: {changed}")
    elif any(output.iterdir()):raise FileExistsError(f"Non-empty 34W output has no compatible configuration: {output}")
    atomic_json(c,config_path)
    for folder in ("plots","checkpoints/stageA","checkpoints/stageA_states","checkpoints/stageB","checkpoints/stageB_states","checkpoints/stageC"):(output/folder).mkdir(parents=True,exist_ok=True)
    if completed:
        missing=[name for name in REQUIRED if not (output/name).exists()]
        if missing:raise RuntimeError(f"34W completion marker exists but outputs are missing: {missing}")
    return output,completed


def validate_source(c):
    if c["smoke_test"]:return
    required=["experiment_config.json","horseshoe_selected_hyperparameters.json","unit_test_summary.csv","fit_manifest.csv","network_manifest.csv","convergence_summary.csv","A_recovery_summary.csv","B_recovery_summary.csv","Q_recovery_summary.csv","calibration_summary.csv","group_calibration_summary.csv","shrinkage_diagnostics.csv","shrinkage_trajectory_summary.csv","edge_level_diagnostics.csv","checkpoints"]
    missing=[name for name in required if not (SOURCE_34V/name).exists()]
    if missing:raise FileNotFoundError(f"Experiment 34V outputs required by 34W are missing: {missing}")
    old=json.loads((SOURCE_34V/"experiment_config.json").read_text(encoding="utf8"));selected=json.loads((SOURCE_34V/"horseshoe_selected_hyperparameters.json").read_text(encoding="utf8"))
    checks={"M_x":20,"T":1000,"M_y_values":[40,15],"VB_MAX_ITER":75}
    bad=[key for key,value in checks.items() if old.get(key)!=value]
    if bad or not np.isclose(selected["tau0"],.03) or not np.isclose(selected["c"],2.):raise ValueError(f"34V source configuration is incompatible: {bad}")
    unit=pd.read_csv(SOURCE_34V/"unit_test_summary.csv")
    if not len(unit) or not unit["pass"].map(lambda value:str(value).lower()=="true").all():raise RuntimeError("Experiment 34V horseshoe implementation validation did not pass.")


def make_model(c,data,tau0,slab,max_iter,seed):
    prior=RegularizedGroupHorseshoePrior(tau0,slab,c["horseshoe_quadrature_order"],c["horseshoe_inner_max_iter"],1e-7,"neutral",seed)
    return HybridVBSparsePriorVARXSSMKnownC(2,3,data["C"],data["Q"],data["R"],sparse_prior=prior,
        B_update_mode="free",B_ridge_lambda=0.,base_B_ridge=0.,estimate_Q=True,Q_update_mode="diag_shrink_scalar",Q_floor_mode="none",Q_floor_value=0.,Q_shrinkage_rho=.25,Q_update_damping=.5,include_A_posterior_uncertainty_in_Q=True,
        max_iter=max_iter,tol_objective=c["tolerances"]["loglike"],tol_A_change=c["tolerances"]["A"],tol_B_change=c["tolerances"]["B"],tol_Q_change=c["tolerances"]["Q"],tol_alpha_change=c["tolerances"]["prior"],tol_prior_change=c["tolerances"]["prior"],a0=1e-3,b0=1e-3,diagonal_prior_precision=1e-4,posterior_jitter=1e-8,random_state=seed)


def iteration_rows(model,meta,offset):
    rows=[]
    for index,item in enumerate(model.scale_trajectory_history_):
        flags=[item.get(key,False) for key in ("converged_A_component","converged_B_component","converged_Q_component","converged_sparse_prior_component","converged_loglike_component")]
        rows.append({**meta,"iteration":offset+index+1,"observed_log_likelihood":model.objective_history_[index],"variational_scale_objective":model.prior_objective_history_[index],"relative_A_change":model.A_change_history_[index],"relative_B_change":model.B_change_history_[index],"relative_Q_change":model.Q_change_history_[index],"relative_sparse_prior_change":model.prior_change_history_[index],"spectral_radius_A":model.spectral_radius_history_[index],"inner_optimizer_success":item.get("optimizer_success",True),"inner_optimizer_gradient_norm":item.get("optimizer_gradient_norm",np.nan),"overall_convergence_flag":bool(all(flags)),**item})
    return rows


def fit_to_targets(c,data,seed,tau0,slab,targets,state_dir,prefix):
    state_dir=Path(state_dir);trace=[];state=None;current=0;converged=False;fit_seconds=0.
    existing=[]
    for path in state_dir.glob(f"{prefix}_iter*.pkl"):
        try:
            item=read_pickle(path)
            if item.get("run_status")=="success":existing.append((int(item["iteration"]),item))
        except Exception:pass
    if existing:
        current,item=max(existing,key=lambda value:value[0]);state=item["state"];trace=item["trace"];converged=bool(state.get("converged",False));fit_seconds=float(item.get("fit_seconds",0.))
    for target in sorted(set(int(value) for value in targets if int(value)>current)):
        if converged:break
        model=make_model(c,data,tau0,slab,target-current,seed);started=time.perf_counter();model.fit(data["y"],data["u"],resume_state=state);fit_seconds+=time.perf_counter()-started
        trace.extend(iteration_rows(model,{"tau0":tau0,"c":slab},current));state=model.get_fit_state();current=state["total_iterations"];converged=bool(model.converged_)
        atomic_pickle({"run_status":"success","iteration":current,"state":state,"trace":trace,"fit_seconds":fit_seconds},state_dir/f"{prefix}_iter{current}.pkl")
        if current<target or converged:break
    return state,trace,fit_seconds


def restore_model(c,data,state,tau0,slab,seed):
    model=make_model(c,data,tau0,slab,1,seed);return model.load_fit_state_for_diagnostics(state,data["y"],data["u"])


def missing_and_louis(c,model,data,seed):
    samples=sample_companion_trajectories_ffbs(model.smooth_result_,model.F,c["N_FFBS_SAMPLES"],seed);M=model.n_states;priors=[]
    for target in range(M):
        diagonal=np.empty(2*M)
        for source in range(M):diagonal[[source,M+source]]=model.diagonal_prior_precision if source==target else model.alpha_mean_[target,source]
        priors.append(np.diag(diagonal))
    missing=[item["missing_information"] for item in estimate_missing_information_numba(samples,data["u"],model._beta_means_,model.B_matrices,model.Q,2,3,np.asarray(priors))]
    louis=[stabilized_louis_covariance(np.linalg.pinv(cov),missing[target],c["Louis_eta"],c["Louis_tau"])[0] for target,cov in enumerate(model.A_row_covariances_)]
    return missing,np.asarray(louis)


def basic_metrics(c,model,data,meta,louis=None):
    Ahat=np.asarray(model.A_mean_matrices_);Atrue=np.asarray(data["A"]);M=model.n_states;active=data["mask"];off=~np.eye(M,dtype=bool);zero=off&~active;truth=[];scores=[]
    for target in range(M):
        for source in range(M):
            if target!=source:truth.append(active[target,source]);scores.append(np.linalg.norm(Ahat[:,target,source]))
    support,_=v.safe_curve(truth,scores);row={**meta,"A_relative_error":relative(Ahat,Atrue),"active_coefficient_RMSE":float(np.sqrt(np.mean((Ahat[:,active]-Atrue[:,active])**2))),"active_bias":float(np.mean(Ahat[:,active]-Atrue[:,active])),"zero_coefficient_RMSE":float(np.sqrt(np.mean(Ahat[:,zero]**2))),"zero_mean_absolute_estimate":float(np.mean(np.abs(Ahat[:,zero]))),"AUPRC":support["AUPRC"],"ROC_AUC":support["ROC_AUC"],"B_relative_error":relative(np.asarray(model.B_matrices),np.asarray(data["B"])),"Q_relative_error":relative(model.Q,data["Q"]),"spectral_radius_A":var_companion_spectral_radius(Ahat),"converged":bool(model.converged_)}
    for covariance_method,covariances in (("raw_VB",np.asarray(model.A_row_covariances_)),("stabilized_Louis",louis)):
        if covariances is None:continue
        values={"active":[],"zero":[]}
        widths={"active":[],"zero":[]};covered={"active":[],"zero":[]}
        for target in range(M):
            for lag in range(2):
                for source in range(M):
                    if target==source:continue
                    kind="active" if active[target,source] else "zero";column=lag*M+source;sd=np.sqrt(max(covariances[target,column,column],0));error=Ahat[lag,target,source]-Atrue[lag,target,source]
                    values[kind].append(error/max(sd,1e-15));widths[kind].append(3.92*sd);covered[kind].append(abs(error)<=1.96*sd)
        prefix="raw" if covariance_method=="raw_VB" else "Louis"
        for kind in ("active","zero"):
            row[f"{prefix}_{kind}_coverage"]=float(np.mean(covered[kind]));row[f"{prefix}_{kind}_zSD"]=float(np.std(values[kind]));row[f"{prefix}_{kind}_interval_width"]=float(np.mean(widths[kind]))
    prior=model.sparse_prior;active_lambda=[];zero_lambda=[];active_precision=[];zero_precision=[]
    for target,source in prior.groups_:
        group=active_lambda if active[target,source] else zero_lambda;group.append(prior.lambda_mean_[prior.group_index_[(target,source)]])
        group=active_precision if active[target,source] else zero_precision;group.append(prior.precision_[target,source])
    row.update({"tau_mean":prior.tau_mean_,"median_lambda":float(np.median(prior.lambda_mean_)),"mean_lambda_active":float(np.mean(active_lambda)),"mean_lambda_zero":float(np.mean(zero_lambda)),"mean_precision_active":float(np.mean(active_precision)),"mean_precision_zero":float(np.mean(zero_precision))})
    return row


def source_34v_A(network,my):
    path=SOURCE_34V/"checkpoints"/"evaluation"/f"eval_net{network}_My{my}_HS.pkl";result=read_pickle(path);coeff=result["coeff"];coeff=coeff[coeff.covariance_method.eq("raw_VB")];M=int(np.sqrt(len(coeff)/2));A=np.zeros((2,M,M))
    for row in coeff.itertuples():A[int(row.lag)-1,int(row.target),int(row.source)]=row.posterior_mean
    return A,result


def stageA_worker(args):
    c,output,network,my=args;run=f"net{network}_My{my}";path=Path(output)/"checkpoints/stageA"/f"{run}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status")=="success":return str(path)
        except Exception:pass
    started=time.perf_counter()
    try:
        data,seed=v.observed_data(c,network,my);state,trace,fit_seconds=fit_to_targets(c,data,seed+500,.03,2.,c["checkpoint_iterations"],Path(output)/"checkpoints/stageA_states",run)
        state_files=sorted((Path(output)/"checkpoints/stageA_states").glob(f"{run}_iter*.pkl"),key=lambda p:int(p.stem.split("iter")[-1]));metrics=[];covariances={};states={}
        for state_path in state_files:
            item=read_pickle(state_path);iteration=int(item["iteration"]);checkpoint_state=item["state"];model=restore_model(c,data,checkpoint_state,.03,2.,seed+500);missing,louis=missing_and_louis(c,model,data,seed+700+iteration)
            metrics.append(basic_metrics(c,model,data,{"network_id":network,"My":my,"iteration":iteration,"checkpoint_type":"iter75" if iteration==75 else ("final" if checkpoint_state.get("converged") or iteration==c["max_outer_iter"] else "scheduled")},louis));covariances[iteration]=louis;states[iteration]=checkpoint_state
        final_iteration=max(states);initial_iteration=min(states);final_state=states[final_iteration];initial_state=states[initial_iteration]
        replay_difference=np.nan
        if not c["smoke_test"] and 75 in states:
            replay_difference=float(np.max(np.abs(np.asarray(states[75]["A_mean_matrices"])-source_34v_A(network,my)[0])))
            if replay_difference>1e-8:raise RuntimeError(f"Deterministic iteration-75 replay does not match 34V (max |dA|={replay_difference:.3g}).")
        first=next(row for row in metrics if row["iteration"]==initial_iteration);last=next(row for row in metrics if row["iteration"]==final_iteration);active_cov_change=[];M=c["M_x"]
        for target,source in zip(*np.where(data["mask"])):
            cols=np.asarray([source,M+source]);active_cov_change.append(relative(covariances[initial_iteration][target][np.ix_(cols,cols)],covariances[final_iteration][target][np.ix_(cols,cols)]))
        audit={"network_id":network,"My":my,"iteration_75_or_first":initial_iteration,"final_iteration":final_iteration,"converged_final":bool(final_state.get("converged")),"replay_A_max_abs_difference_to_34V":replay_difference,"delta_A_75_final":relative(np.asarray(initial_state["A_mean_matrices"]),np.asarray(final_state["A_mean_matrices"])),"delta_tau_75_final":abs(first["tau_mean"]-last["tau_mean"])/max(abs(last["tau_mean"]),1e-12),"delta_lambda_75_final":abs(first["median_lambda"]-last["median_lambda"])/max(abs(last["median_lambda"]),1e-12),"delta_active_RMSE_75_final":last["active_coefficient_RMSE"]-first["active_coefficient_RMSE"],"delta_active_coverage_75_final":last["Louis_active_coverage"]-first["Louis_active_coverage"],"delta_active_zSD_75_final":last["Louis_active_zSD"]-first["Louis_active_zSD"],"active_Louis_covariance_relative_change":float(np.mean(active_cov_change))}
        result={"run_status":"success","trace":pd.DataFrame([{**{"network_id":network,"My":my},**row} for row in trace]),"metrics":pd.DataFrame(metrics),"audit":pd.DataFrame([audit]),"final_state":final_state,"fit_seconds":fit_seconds,"runtime_seconds":time.perf_counter()-started}
    except Exception as error:result={"run_status":"failed","network_id":network,"My":my,"error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"runtime_seconds":time.perf_counter()-started}
    atomic_pickle(result,path);return str(path)


def stageB_worker(args):
    c,output,network,my,variant=args;run=f"net{network}_My{my}_{variant}";path=Path(output)/"checkpoints/stageB"/f"{run}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status")=="success":return str(path)
        except Exception:pass
    started=time.perf_counter();settings=c["variants"][variant]
    try:
        data,seed=v.observed_data(c,network,my)
        if variant=="H0":
            stageA=read_pickle(Path(output)/"checkpoints/stageA"/f"net{network}_My{my}.pkl");state=stageA["final_state"];fit_seconds=0.;trace=[]
        else:state,trace,fit_seconds=fit_to_targets(c,data,seed+500,settings["tau0"],settings["c"],c["checkpoint_iterations"],Path(output)/"checkpoints/stageB_states",run)
        model=restore_model(c,data,state,settings["tau0"],settings["c"],seed+500);stats=model._compute_posterior_sufficient_statistics(model.smooth_result_,data["u"]);geometry=pd.DataFrame(shrinkage_geometry(model,stats,data["A"]));geometry.insert(0,"variant",variant);geometry.insert(0,"My",my);geometry.insert(0,"network_id",network)
        metric=basic_metrics(c,model,data,{"network_id":network,"My":my,"variant":variant,"tau0":settings["tau0"],"c":settings["c"],"n_iter":state["total_iterations"],"runtime_seconds":fit_seconds})
        active=geometry[geometry.truth_active.astype(bool)];zero=geometry[~geometry.truth_active.astype(bool)];metric.update({"active_mean_kappa":active.kappa.mean(),"zero_mean_kappa":zero.kappa.mean(),"active_median_retention":active.retention.median(),"zero_median_retention":zero.retention.median(),"fraction_active_kappa_gt_0p5":active.kappa.gt(.5).mean(),"fraction_active_kappa_gt_0p8":active.kappa.gt(.8).mean(),"fraction_zero_kappa_lt_0p5":zero.kappa.lt(.5).mean(),"fraction_active_near_slab_saturation":active.slab_saturation.gt(.8).mean()})
        result={"run_status":"success","geometry":geometry,"summary":pd.DataFrame([metric]),"trace":pd.DataFrame(trace),"final_state":state,"runtime_seconds":time.perf_counter()-started}
    except Exception as error:result={"run_status":"failed","network_id":network,"My":my,"variant":variant,"error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"runtime_seconds":time.perf_counter()-started}
    atomic_pickle(result,path);return str(path)


def coefficient_and_group_rows(model,data,results,meta):
    M=model.n_states;truth=np.asarray(data["A"]);center=np.asarray(model.A_mean_matrices_);conditional={"raw_VB":np.asarray(model.A_row_covariances_)};coeff=[];groups=[]
    for mode,item in results.items():
        covariance_sets={"raw_VB":item["raw_total"]}
        if item["louis_total"] is not None:covariance_sets["stabilized_Louis"]=item["louis_total"]
        for covariance_method,covariances in covariance_sets.items():
            baseline=(conditional["raw_VB"] if covariance_method=="raw_VB" else results["conditional_scale"]["louis_total"]);between=item["raw_between"] if covariance_method=="raw_VB" else item["louis_between"]
            for target in range(M):
                for source in range(M):
                    group_type="diagonal" if target==source else ("active" if data["mask"][target,source] else "zero");columns=np.asarray([source,M+source]);block=covariances[target][np.ix_(columns,columns)];difference=center[:,target,source]-truth[:,target,source];D2=float(difference@np.linalg.pinv(block)@difference)
                    groups.append({**meta,"scale_mode":mode,"covariance_method":covariance_method,"target":target,"source":source,"group_type":group_type,"group_covered_95":D2<=v.CHI2_95_DF2,"mahalanobis_D2":D2,"covariance_trace":np.trace(block),"scale_variance_fraction":float(np.trace(between[target][np.ix_(columns,columns)])/max(np.trace(block),1e-15))})
                    for lag,column in enumerate(columns):
                        variance=max(covariances[target,column,column],0);base_variance=max(baseline[target,column,column],1e-15);sd=np.sqrt(variance);error=center[lag,target,source]-truth[lag,target,source]
                        ratio=variance/base_variance
                        coeff.append({**meta,"scale_mode":mode,"covariance_method":covariance_method,"target":target,"source":source,"lag":lag+1,"coefficient_type":group_type,"posterior_mean":center[lag,target,source],"mc_mean":item["mc_mean"][target,column],"center_change_used_for_inference":0.,"mc_mean_difference_from_fitted_center":item["mc_mean"][target,column]-center[lag,target,source],"true_value":truth[lag,target,source],"posterior_sd":sd,"interval_width":3.92*sd,"covered_95":abs(error)<=1.96*sd,"z":error/max(sd,1e-15),"variance_ratio_to_conditional":ratio,"inflation_tau":ratio if mode=="tau_only" else np.nan,"inflation_lambda":ratio if mode=="lambda_only" else np.nan,"inflation_joint":ratio if mode=="joint_scale" else np.nan,"scale_variance_fraction":between[target,column,column]/max(variance,1e-15),"raw_draws":item["draws_raw"],"Louis_draws":item["draws_louis"],"Louis_approximation":item["louis_approximation"]})
    return pd.DataFrame(coeff),pd.DataFrame(groups)


def stageC_worker(args):
    c,output,network,my=args;run=f"net{network}_My{my}";path=Path(output)/"checkpoints/stageC"/f"{run}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status")=="success":return str(path)
        except Exception:pass
    started=time.perf_counter()
    try:
        data,seed=v.observed_data(c,network,my);stageA=read_pickle(Path(output)/"checkpoints/stageA"/f"{run}.pkl");model=restore_model(c,data,stageA["final_state"],.03,2.,seed+500);stats=model._compute_posterior_sufficient_statistics(model.smooth_result_,data["u"]);missing,_=missing_and_louis(c,model,data,seed+1700)
        results,stability=propagate_scale_covariances(model,stats,c["scale_MC_draws"],c["scale_MC_stability_counts"],seed+1900,missing,c["scale_Louis_draws"],c["Louis_eta"],c["Louis_tau"])
        coeff,groups=coefficient_and_group_rows(model,data,results,{"network_id":network,"My":my});final=results["joint_scale"]["raw_total"];active=data["mask"];M=model.n_states;stability_rows=[]
        active_columns=[(target,lag*M+source) for target,source in zip(*np.where(active)) for lag in range(2)]
        final_width=np.mean([3.92*np.sqrt(max(final[target,column,column],0)) for target,column in active_columns])
        for count,covariance in stability.items():stability_rows.append({"network_id":network,"My":my,"draw_count":count,"trace_relative_difference":abs(np.trace(covariance,axis1=1,axis2=2).sum()-np.trace(final,axis1=1,axis2=2).sum())/max(np.trace(final,axis1=1,axis2=2).sum(),1e-15),"frobenius_relative_difference":relative(covariance,final),"active_interval_width_relative_difference":abs(np.mean([3.92*np.sqrt(max(covariance[target,column,column],0)) for target,column in active_columns])-final_width)/max(final_width,1e-15)})
        result={"run_status":"success","coeff":coeff,"group":groups,"stability":pd.DataFrame(stability_rows),"runtime_seconds":time.perf_counter()-started}
    except Exception as error:result={"run_status":"failed","network_id":network,"My":my,"error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"runtime_seconds":time.perf_counter()-started}
    atomic_pickle(result,path);return str(path)


def task_checkpoint(task,worker):
    _,output,network,my,*rest=task
    if worker is stageA_worker:return Path(output)/"checkpoints/stageA"/f"net{network}_My{my}.pkl"
    if worker is stageC_worker:return Path(output)/"checkpoints/stageC"/f"net{network}_My{my}.pkl"
    return Path(output)/"checkpoints/stageB"/f"net{network}_My{my}_{rest[0]}.pkl"


def run_tasks(tasks,worker,c,label):
    pending=[]
    for task in tasks:
        path=task_checkpoint(task,worker)
        try:
            if path.exists() and read_pickle(path).get("run_status")=="success":continue
        except Exception:pass
        pending.append(task)
    if not pending:Progress(1,label).update();return
    progress=Progress(len(pending),label)
    with ProcessPoolExecutor(max_workers=min(c["workers"],len(pending))) as pool:
        for _ in as_completed([pool.submit(worker,task) for task in pending]):progress.update()


def load_success(paths,keys):
    tables={key:[] for key in keys};failures=[]
    for path in paths:
        item=read_pickle(path)
        if item.get("run_status")!="success":failures.append(item);continue
        for key in keys:
            value=item.get(key)
            if isinstance(value,pd.DataFrame) and len(value):tables[key].append(value)
    if failures:raise RuntimeError(f"{len(failures)} work units failed; failed checkpoints will be retried on resume. First error: {failures[0].get('error_message')}")
    return {key:(pd.concat(value,ignore_index=True,sort=False) if value else pd.DataFrame()) for key,value in tables.items()}


def choose_diagnostic_variant(stageB):
    baseline=stageB[stageB.variant.eq("H0")][["network_id","My","active_coefficient_RMSE","zero_coefficient_RMSE","AUPRC"]]
    candidates=[]
    for variant in ("H1","H2","H3","H4"):
        trial=stageB[stageB.variant.eq(variant)].merge(baseline,on=["network_id","My"],suffixes=("","_H0"));candidates.append({"variant":variant,"active_change":np.median(trial.active_coefficient_RMSE/trial.active_coefficient_RMSE_H0-1),"zero_change":np.median(trial.zero_coefficient_RMSE/trial.zero_coefficient_RMSE_H0-1),"AUPRC_change":np.median(trial.AUPRC-trial.AUPRC_H0)})
    table=pd.DataFrame(candidates);eligible=table[(table.zero_change<=.25)&(table.AUPRC_change>=-.03)];return (eligible.sort_values("active_change").iloc[0].variant if len(eligible) else "H0"),table


def best_variant_louis(c,output,best):
    rows=[]
    for network in c["diagnostic_network_ids"]:
        for my in c["M_y_values"]:
            data,seed=v.observed_data(c,network,my);item=read_pickle(output/"checkpoints/stageB"/f"net{network}_My{my}_{best}.pkl");settings=c["variants"][best]
            model=restore_model(c,data,item["final_state"],settings["tau0"],settings["c"],seed+500);_,louis=missing_and_louis(c,model,data,seed+2700)
            rows.append(basic_metrics(c,model,data,{"network_id":network,"My":my,"variant":best},louis))
    frame=pd.DataFrame(rows);atomic_csv(frame,str(output/"best_diagnostic_variant_covariance.csv"));return frame


def summaries(c,output,A,B,C):
    atomic_csv(A["trace"],str(output/"convergence_iteration_trace.csv"));atomic_csv(A["metrics"],str(output/"convergence_checkpoint_metrics.csv"));atomic_csv(A["audit"],str(output/"convergence_audit_summary.csv"))
    atomic_csv(B["geometry"],str(output/"shrinkage_geometry_edge_level.csv"));atomic_csv(B["summary"],str(output/"shrinkage_variant_summary.csv"))
    local=B["geometry"].groupby(["network_id","My","variant","truth_active"]).agg(n_edges=("source","size"),mean_kappa=("kappa","mean"),median_kappa=("kappa","median"),mean_lambda=("lambda_mean","mean"),median_lambda=("lambda_mean","median"),median_retention=("retention","median"),mean_effective_prior_precision=("expected_prior_precision","mean")).reset_index();atomic_csv(local,str(output/"local_escape_summary.csv"))
    slab=B["geometry"].groupby(["network_id","My","variant","truth_active"]).agg(mean_slab_saturation=("slab_saturation","mean"),median_slab_saturation=("slab_saturation","median"),fraction_near_saturation=("slab_saturation",lambda x:x.gt(.8).mean()),mean_tau_lambda_over_c=("tau_lambda_over_c","mean")).reset_index();atomic_csv(slab,str(output/"slab_saturation_summary.csv"))
    atomic_csv(C["stability"],str(output/"scale_mc_stability.csv"));atomic_csv(C["coeff"],str(output/"scale_uncertainty_coefficient_summary.csv"));atomic_csv(C["group"],str(output/"scale_uncertainty_group_summary.csv"))
    coeff_cal=C["coeff"].groupby(["network_id","My","scale_mode","covariance_method","coefficient_type"]).agg(coverage_95=("covered_95","mean"),SD_z=("z",lambda x:x.std(ddof=0)),mean_interval_width=("interval_width","mean"),median_interval_width=("interval_width","median"),mean_variance_ratio=("variance_ratio_to_conditional","mean"),mean_scale_variance_fraction=("scale_variance_fraction","mean"),mean_abs_MC_center_shift=("mc_mean_difference_from_fitted_center",lambda x:np.mean(np.abs(x)))).reset_index();atomic_csv(coeff_cal,str(output/"covariance_method_calibration.csv"))
    group_cal=C["group"].groupby(["network_id","My","scale_mode","covariance_method","group_type"]).agg(group_coverage_95=("group_covered_95","mean"),mean_Mahalanobis_D2=("mahalanobis_D2","mean"),median_Mahalanobis_D2=("mahalanobis_D2","median"),mean_covariance_trace=("covariance_trace","mean"),mean_scale_variance_fraction=("scale_variance_fraction","mean")).reset_index();atomic_csv(group_cal,str(output/"group_covariance_method_calibration.csv"))
    for mode,name in (("tau_only","tau_only_covariance_summary.csv"),("lambda_only","lambda_only_covariance_summary.csv"),("joint_scale","joint_scale_covariance_summary.csv")):atomic_csv(coeff_cal[coeff_cal.scale_mode.eq(mode)],str(output/name))
    best,variant_diagnostics=choose_diagnostic_variant(B["summary"]);atomic_csv(variant_diagnostics,str(output/"diagnostic_variant_comparison.csv"));return coeff_cal,group_cal,best


def mechanism_tables(c,output,A,B,coeff_cal,best,best_louis):
    rows=[]
    for (network,my),g in A["metrics"].groupby(["network_id","My"]):
        first=g.sort_values("iteration").iloc[0];final=g.sort_values("iteration").iloc[-1];weak=B["summary"][(B["summary"].network_id.eq(network))&B["summary"].My.eq(my)&B["summary"].variant.eq(best)].iloc[0]
        def calibration(mode):return coeff_cal[(coeff_cal.network_id.eq(network))&coeff_cal.My.eq(my)&coeff_cal.scale_mode.eq(mode)&coeff_cal.covariance_method.eq("stabilized_Louis")&coeff_cal.coefficient_type.eq("active")].iloc[0]
        c0,c3=calibration("conditional_scale"),calibration("joint_scale");weak_uq=best_louis[(best_louis.network_id.eq(network))&best_louis.My.eq(my)].iloc[0]
        rows.append({"network_id":network,"My":my,"best_diagnostic_variant":best,"baseline_iter75_active_RMSE":first.active_coefficient_RMSE,"converged_active_RMSE":final.active_coefficient_RMSE,"weaker_shrinkage_active_RMSE":weak.active_coefficient_RMSE,"baseline_iter75_active_coverage":first.Louis_active_coverage,"converged_active_coverage":final.Louis_active_coverage,"weaker_shrinkage_active_coverage":weak_uq.Louis_active_coverage,"joint_scale_active_coverage":c3.coverage_95,"Delta_conv_coverage":final.Louis_active_coverage-first.Louis_active_coverage,"Delta_shrink_coverage":weak_uq.Louis_active_coverage-final.Louis_active_coverage,"Delta_shrink_active_RMSE":weak.active_coefficient_RMSE-final.active_coefficient_RMSE,"Delta_scaleUQ_coverage":c3.coverage_95-c0.coverage_95,"conditional_active_zSD":c0.SD_z,"joint_active_zSD":c3.SD_z,"scale_UQ_center_changed":False,"mean_abs_MC_center_shift_diagnostic":c3.mean_abs_MC_center_shift})
    effects=pd.DataFrame(rows);atomic_csv(effects,str(output/"mechanism_effect_decomposition.csv"));threshold=c["mechanism_thresholds"];attrs=[]
    for my,g in effects.groupby("My"):
        conv=np.median(g.Delta_conv_coverage);scale=np.median(g.Delta_scaleUQ_coverage);shrink=-np.median(g.Delta_shrink_active_RMSE)/max(np.median(g.converged_active_RMSE),1e-15)
        classify=lambda value,medium,large:"large" if abs(value)>=large else ("moderate" if abs(value)>=medium else "small")
        attrs.append({"My":my,"convergence_coverage_contribution":conv,"shrinkage_coverage_contribution":g.Delta_shrink_coverage.median(),"shrinkage_active_RMSE_relative_improvement":shrink,"scaleUQ_coverage_contribution":scale,"convergence_contribution_label":classify(conv,.05,.10),"shrinkage_center_contribution_label":classify(shrink,.05,.10),"missing_scale_covariance_label":classify(scale,.075,.15)})
    attribution=pd.DataFrame(attrs);atomic_csv(attribution,str(output/"mechanism_attribution_summary.csv"));return effects,attribution


def observability_summary(c,output,B,C):
    base=B["geometry"][B["geometry"].variant.eq("H0")].copy();active=base[base.truth_active.astype(bool)].copy();active["observability_quartile"]=active.groupby(["network_id","My"]).retention.transform(lambda x:pd.qcut(x.rank(method="first"),4,labels=["Q1_low","Q2","Q3","Q4_high"]))
    # Geometry checkpoints do not store C information; reconstruct deployable o_i o_j.
    obs=[]
    for (network,my),g in active.groupby(["network_id","My"]):
        data,_=v.observed_data(c,int(network),int(my));info=np.diag(data["C"].T@np.linalg.solve(data["R"],data["C"]));g=g.copy();g["edge_observability"]=[info[int(t)]*info[int(s)] for t,s in zip(g.target,g.source)];g["observability_quartile"]=pd.qcut(g.edge_observability.rank(method="first"),4,labels=["Q1_low","Q2","Q3","Q4_high"]);obs.append(g)
    frame=pd.concat(obs,ignore_index=True);scale=C["group"][(C["group"].scale_mode.isin(["conditional_scale","joint_scale"]))&C["group"].covariance_method.eq("stabilized_Louis")&C["group"].group_type.eq("active")];frame=frame.merge(scale[["network_id","My","target","source","scale_mode","group_covered_95","scale_variance_fraction"]],on=["network_id","My","target","source"])
    summary=frame.groupby(["network_id","My","observability_quartile","scale_mode"],observed=False).agg(active_group_RMSE=("group_error_norm",lambda x:np.sqrt(np.mean(x*x))),mean_kappa=("kappa","mean"),mean_lambda=("lambda_mean","mean"),mean_scale_variance_fraction=("scale_variance_fraction","mean"),coverage=("group_covered_95","mean")).reset_index();atomic_csv(summary,str(output/"observability_mechanism_summary.csv"))


def decision(c,output,A,B,coeff_cal,best,effects,attribution):
    audit=A["audit"];stageB=B["summary"];threshold=c["mechanism_thresholds"]
    def am(my,column,iteration="first"):
        values=[]
        for _,g in A["metrics"][A["metrics"].My.eq(my)].groupby("network_id"):values.append(g.sort_values("iteration").iloc[0 if iteration=="first" else -1][column])
        return float(np.median(values))
    def cm(my,mode,column):
        q=coeff_cal[(coeff_cal.My.eq(my))&coeff_cal.scale_mode.eq(mode)&coeff_cal.covariance_method.eq("stabilized_Louis")&coeff_cal.coefficient_type.eq("active")];return float(q[column].mean())
    my40,my15=c["M_y_values"];geom=B["geometry"][B["geometry"].variant.eq("H0")]
    endpoints=[]
    for (network,my),g in A["metrics"].groupby(["network_id","My"]):
        g=g.sort_values("iteration");first,last=g.iloc[0],g.iloc[-1];endpoints.append({"network_id":network,"My":my,"first_RMSE":first.active_coefficient_RMSE,"first_z":first.Louis_active_zSD,"last_z":last.Louis_active_zSD})
    audit_check=audit.merge(pd.DataFrame(endpoints),on=["network_id","My"]);rmse_improvement=-audit_check.delta_active_RMSE_75_final/np.maximum(audit_check.first_RMSE,1e-15);z_improvement=(np.abs(audit_check.first_z-1)-np.abs(audit_check.last_z-1))/np.maximum(np.abs(audit_check.first_z-1),1e-15)
    h1_by_run=(rmse_improvement>=threshold["convergence_active_RMSE_reduction"]) | (audit_check.delta_active_coverage_75_final>=threshold["convergence_coverage_gain"]) | (z_improvement>=threshold["convergence_z_distance_reduction"]) | (audit_check.active_Louis_covariance_relative_change>=threshold["convergence_covariance_change"])
    incomplete=bool(h1_by_run.mean()>.5)
    baseline=stageB[stageB.variant.eq("H0")];weak=stageB[stageB.variant.eq(best)].merge(baseline,on=["network_id","My"],suffixes=("","_H0"))
    def variant_supported(variant):
        trial=stageB[stageB.variant.eq(variant)].merge(baseline,on=["network_id","My"],suffixes=("","_H0"));condition=(trial.active_coefficient_RMSE<=.9*trial.active_coefficient_RMSE_H0)&(trial.zero_coefficient_RMSE<=1.25*trial.zero_coefficient_RMSE_H0)&(trial.AUPRC>=trial.AUPRC_H0-.03);return bool(condition.mean()>.5)
    active_baseline=B["geometry"][(B["geometry"].variant.eq("H0"))&B["geometry"].truth_active.astype(bool)];high_by_network=active_baseline.assign(high=active_baseline.kappa.gt(.5)).groupby(["network_id","My"]).high.mean();baseline_high_kappa=bool(high_by_network.gt(.5).mean()>.5)
    supported={variant:variant_supported(variant) for variant in ("H1","H2","H3","H4")};excessive=bool(baseline_high_kappa and any(supported.values()));slab=bool(baseline_high_kappa and (supported["H2"] or supported["H4"]));global_shrink=bool(baseline_high_kappa and supported["H1"])
    stability=pd.read_csv(output/"scale_mc_stability.csv");final_count=stability.draw_count.max();pre=stability[stability.draw_count.lt(final_count)];pre=pre[pre.draw_count.eq(pre.groupby(["network_id","My"]).draw_count.transform("max"))];limits=c["scale_MC_stability_thresholds"];stable_rows=(pre.frobenius_relative_difference<=limits["frobenius_relative_difference"])&(pre.trace_relative_difference<=limits["trace_relative_difference"])&(pre.active_interval_width_relative_difference<=limits["active_interval_width_relative_difference"]);scale_mc_stable=bool(len(stable_rows) and stable_rows.mean()>=limits["minimum_fraction_stable"])
    tau_gain=np.mean([cm(my,"tau_only","coverage_95")-cm(my,"conditional_scale","coverage_95") for my in c["M_y_values"]]);lambda_gain=np.mean([cm(my,"lambda_only","coverage_95")-cm(my,"conditional_scale","coverage_95") for my in c["M_y_values"]]);joint_gain=np.mean([cm(my,"joint_scale","coverage_95")-cm(my,"conditional_scale","coverage_95") for my in c["M_y_values"]])
    def z_distance_improvement(mode):
        values=[]
        for my in c["M_y_values"]:
            base=abs(cm(my,"conditional_scale","SD_z")-1);values.append((base-abs(cm(my,mode,"SD_z")-1))/max(base,1e-15))
        return float(np.mean(values))
    tau_z,lambda_z,joint_z=z_distance_improvement("tau_only"),z_distance_improvement("lambda_only"),z_distance_improvement("joint_scale")
    missing_tau=bool(scale_mc_stable and (tau_gain>=threshold["component_scale_coverage_gain"] or tau_z>=threshold["component_scale_z_distance_reduction"]));missing_lambda=bool(scale_mc_stable and (lambda_gain>=threshold["component_scale_coverage_gain"] or lambda_z>=threshold["component_scale_z_distance_reduction"]));interaction=bool(scale_mc_stable and (joint_gain-max(tau_gain,lambda_gain)>=threshold["interaction_extra_coverage"] or joint_z-max(tau_z,lambda_z)>=threshold["component_scale_z_distance_reduction"]))
    def dominant(my):
        row=attribution[attribution.My.eq(my)].iloc[0];values={"incomplete_convergence":abs(row.convergence_coverage_contribution),"excessive_shrinkage":abs(row.shrinkage_active_RMSE_relative_improvement),"missing_scale_uncertainty":abs(row.scaleUQ_coverage_contribution)};return "none_material" if max(values.values())<.05 else max(values,key=values.get)
    row={"n_diagnostic_networks":len(c["diagnostic_network_ids"]),"baseline_tau0":.03,"baseline_c":2.,"best_diagnostic_tau0":c["variants"][best]["tau0"],"best_diagnostic_c":c["variants"][best]["c"],"scale_MC_stable":scale_mc_stable,"incomplete_convergence_supported":incomplete,"slab_local_escape_failure_supported":slab,"excessive_global_shrinkage_supported":global_shrink,"missing_tau_uncertainty_supported":missing_tau,"missing_lambda_uncertainty_supported":missing_lambda,"tau_lambda_interaction_supported":interaction}
    for my,label in ((my40,"My40"),(my15,"My15")):
        q=audit[audit.My.eq(my)];base_geom=geom[geom.My.eq(my)];active=base_geom[base_geom.truth_active.astype(bool)];zero=base_geom[~base_geom.truth_active.astype(bool)];conv=A["metrics"][A["metrics"].My.eq(my)].sort_values("iteration").groupby("network_id").tail(1)
        weak_my=weak[weak.My.eq(my)];active_kappa=active.groupby("network_id").kappa.mean().median();zero_kappa=zero.groupby("network_id").kappa.mean().median();active_high=active.assign(high=active.kappa.gt(.5)).groupby("network_id").high.mean().median();converged_iterations=q.loc[q.converged_final.astype(bool),"final_iteration"];row.update({f"{label}_iter75_convergence_fraction":A["metrics"][(A["metrics"].My.eq(my))&A["metrics"].iteration.eq(A["metrics"].groupby(["network_id","My"]).iteration.transform("min"))].converged.mean(),f"{label}_final_convergence_fraction":q.converged_final.mean(),f"median_iterations_to_convergence_{label}":converged_iterations.median() if len(converged_iterations) else np.nan,f"{label}_maximum_iteration_reached":q.final_iteration.max(),f"{label}_A_change_75_to_final":q.delta_A_75_final.median(),f"{label}_active_coverage_75":am(my,"Louis_active_coverage","first"),f"{label}_active_coverage_final":am(my,"Louis_active_coverage","last"),f"{label}_active_zSD_75":am(my,"Louis_active_zSD","first"),f"{label}_active_zSD_final":am(my,"Louis_active_zSD","last"),f"baseline_active_mean_kappa_{label}":active_kappa,f"baseline_zero_mean_kappa_{label}":zero_kappa,f"fraction_active_kappa_gt_0p5_{label}":active_high,f"active_RMSE_change_weaker_shrinkage_{label}":(weak_my.active_coefficient_RMSE-weak_my.active_coefficient_RMSE_H0).median(),f"zero_RMSE_change_weaker_shrinkage_{label}":(weak_my.zero_coefficient_RMSE-weak_my.zero_coefficient_RMSE_H0).median(),f"conditional_active_coverage_{label}":cm(my,"conditional_scale","coverage_95"),f"tau_only_active_coverage_{label}":cm(my,"tau_only","coverage_95"),f"lambda_only_active_coverage_{label}":cm(my,"lambda_only","coverage_95"),f"joint_scale_active_coverage_{label}":cm(my,"joint_scale","coverage_95"),f"conditional_active_zSD_{label}":cm(my,"conditional_scale","SD_z"),f"joint_scale_active_zSD_{label}":cm(my,"joint_scale","SD_z"),f"active_scale_variance_fraction_{label}":cm(my,"joint_scale","mean_scale_variance_fraction"),f"dominant_mechanism_{label}":dominant(my)})
    repair=bool(incomplete or excessive or missing_tau or missing_lambda or interaction);all_converged=row["My40_final_convergence_fraction"]>=.95 and row["My15_final_convergence_fraction"]>=.95
    next_experiment=("increase scale Monte Carlo draws before mechanism attribution" if not scale_mc_stable else ("prospective corrected-horseshoe confirmation on fresh networks" if repair and all_converged else ("group spike-and-slab on fresh networks" if not repair and all_converged else "horseshoe outer fixed-point dynamics diagnosis")))
    row.update({"horseshoe_repair_appears_possible":repair,"ready_for_prospective_horseshoe_confirmation":bool(scale_mc_stable and repair and all_converged),"ready_to_proceed_to_spike_slab":bool(scale_mc_stable and not repair and all_converged),"recommended_next_experiment":next_experiment})
    atomic_csv(pd.DataFrame([row]),str(output/"decision_summary.csv"))


def plots(output,A,B,C,coeff_cal,group_cal,effects):
    p=output/"plots"
    def lines(column,name,ylabel=None):
        fig,ax=plt.subplots()
        for my,g in A["trace"].groupby("My"):ax.plot(g.groupby("iteration")[column].median(),label=f"My{my}")
        ax.set(xlabel="iteration",ylabel=ylabel or column);ax.legend();fig.tight_layout();fig.savefig(p/name);plt.close(fig)
    lines("observed_log_likelihood","01_likelihood.png");lines("relative_A_change","02_A_change.png");lines("tau_mean","03_tau.png");lines("median_relative_change_mu_lambda","04_lambda_change.png")
    for column,name in (("Louis_active_coverage","05_active_coverage.png"),("Louis_active_zSD","06_active_zSD.png")):
        fig,ax=plt.subplots()
        for my,g in A["metrics"].groupby("My"):ax.plot(g.groupby("iteration")[column].mean(),marker="o",label=f"My{my}")
        ax.legend();ax.set(xlabel="iteration",ylabel=column);fig.tight_layout();fig.savefig(p/name);plt.close(fig)
    geometry=B["geometry"];baseline=geometry[geometry.variant.eq("H0")]
    def grouped_box(frame,column,groups,name):
        fig,ax=plt.subplots();values=[];labels=[]
        for keys,g in frame.groupby(groups):keys=keys if isinstance(keys,tuple) else (keys,);values.append(g[column].dropna());labels.append("\n".join(map(str,keys)))
        if values:ax.boxplot(values,tick_labels=labels);ax.tick_params(axis="x",labelsize=7)
        ax.set_ylabel(column);fig.tight_layout();fig.savefig(p/name);plt.close(fig)
    grouped_box(baseline,"kappa",["My","truth_active"],"07_kappa.png");grouped_box(baseline,"lambda_mean",["My","truth_active"],"08_lambda.png")
    for x,y,name in (("kappa","posterior_group_norm","09_groupnorm_kappa.png"),("kappa","group_error_norm","10_error_kappa.png")):
        fig,ax=plt.subplots();active=baseline[baseline.truth_active.astype(bool)];ax.scatter(active[x],active[y],s=5);ax.set(xlabel=x,ylabel=y);fig.tight_layout();fig.savefig(p/name);plt.close(fig)
    grouped_box(baseline,"slab_saturation",["My","truth_active"],"11_slab_saturation.png")
    for column,name in (("active_coefficient_RMSE","12_variant_active_RMSE.png"),("zero_coefficient_RMSE","13_variant_zero_RMSE.png"),("AUPRC","14_variant_AUPRC.png")):grouped_box(B["summary"],column,["My","variant"],name)
    active=coeff_cal[(coeff_cal.coefficient_type.eq("active"))&coeff_cal.covariance_method.eq("stabilized_Louis")]
    for column,name in (("coverage_95","15_scale_coverage.png"),("SD_z","16_scale_zSD.png"),("mean_interval_width","17_scale_width.png")):grouped_box(active,column,["My","scale_mode"],name)
    grouped_box(C["coeff"][(C["coeff"].scale_mode.isin(["tau_only","lambda_only"]))&C["coeff"].coefficient_type.eq("active")&C["coeff"].covariance_method.eq("raw_VB")],"variance_ratio_to_conditional",["My","scale_mode"],"18_variance_inflation.png")
    grouped_box(C["coeff"][(C["coeff"].scale_mode.eq("joint_scale"))&C["coeff"].coefficient_type.isin(["active","zero"])&C["coeff"].covariance_method.eq("raw_VB")],"scale_variance_fraction",["My","coefficient_type"],"19_scale_fraction.png");grouped_box(group_cal[group_cal.group_type.eq("active")],"mean_Mahalanobis_D2",["My","scale_mode","covariance_method"],"20_group_mahalanobis.png")
    for my,index in zip(sorted(effects.My.unique(),reverse=True),(21,22)):
        fig,ax=plt.subplots();g=effects[effects.My.eq(my)];values=[g.Delta_conv_coverage.mean(),(-g.Delta_shrink_active_RMSE/g.converged_active_RMSE).mean(),g.Delta_scaleUQ_coverage.mean()];ax.bar(["convergence","shrinkage center","scale UQ"],values);ax.set_ylabel("diagnostic effect");fig.tight_layout();fig.savefig(p/f"{index:02d}_mechanism_My{my}.png");plt.close(fig)


def main():
    c=configuration(parse_args());output,complete=initialize(c)
    if complete:Progress(1,"34W").update();return
    try:
        validate_source(c);manifest=[]
        for network in c["diagnostic_network_ids"]:
            for my in c["M_y_values"]:
                data,_=v.observed_data(c,network,my);manifest.append({"network_id":network,"My":my,"development_diagnostic_data":True,"future_prospective_use_prohibited":True,"n_true_edges":int(data["mask"].sum()),"latent_checksum":float(np.sum(data["x"])),"C_condition_number":float(np.linalg.cond(data["C"]))})
        atomic_csv(pd.DataFrame(manifest),str(output/"diagnostic_network_manifest.csv"))
        common=[(c,str(output),network,my) for network in c["diagnostic_network_ids"] for my in c["M_y_values"]];run_tasks(common,stageA_worker,c,"34W-A")
        A=load_success(sorted((output/"checkpoints/stageA").glob("*.pkl")),("trace","metrics","audit"))
        tasks=[(c,str(output),network,my,variant) for network in c["diagnostic_network_ids"] for my in c["M_y_values"] for variant in c["variants"]];run_tasks(tasks,stageB_worker,c,"34W-B")
        B=load_success(sorted((output/"checkpoints/stageB").glob("*.pkl")),("geometry","summary","trace"));run_tasks(common,stageC_worker,c,"34W-C")
        C=load_success(sorted((output/"checkpoints/stageC").glob("*.pkl")),("coeff","group","stability"));coeff_cal,group_cal,best=summaries(c,output,A,B,C);best_louis=best_variant_louis(c,output,best);effects,attribution=mechanism_tables(c,output,A,B,coeff_cal,best,best_louis);observability_summary(c,output,B,C);decision(c,output,A,B,coeff_cal,best,effects,attribution)
        runtime=[]
        for stage,folder in (("A","stageA"),("B","stageB"),("C","stageC")):
            for path in (output/f"checkpoints/{folder}").glob("*.pkl"):
                item=read_pickle(path);runtime.append({"stage":stage,"work_unit":path.stem,"runtime_seconds":item.get("runtime_seconds",np.nan),"run_status":item.get("run_status")})
        atomic_csv(pd.DataFrame(runtime),str(output/"runtime_summary.csv"));plots(output,A,B,C,coeff_cal,group_cal,effects)
        for name in REQUIRED:
            if not (output/name).exists():atomic_csv(pd.DataFrame(),str(output/name))
        atomic_json({"completed":True,"completed_at":time.time(),"legacy_stageB_used":False,"full_LRVB_used":False,"spike_slab_used":False},output/"_COMPLETED.json");(output/"_FAILED.json").unlink(missing_ok=True)
    except Exception as error:atomic_json({"completed":False,"error_type":type(error).__name__,"error_message":str(error),"traceback":traceback.format_exc(),"failed_at":time.time()},output/"_FAILED.json");raise


if __name__=="__main__":main()
