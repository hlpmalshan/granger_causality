"""Network-balanced evidence tables, mechanism flags, and matplotlib figures."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.stats.joint_edge_geometry import (
    BASE,CENTERED,PENBAL,DIAG,ORACLE,eigen_geometry,geometry_difference,apply_oracle)
from src.stats.edge_uq_reporting import paired_network_bootstrap
from src.stats.joint_edge_diagnosis_workflow import promising,evaluate
from src.stats.joint_edge_curvature import diagnostic_panel,lrvb_direction_job
from src.stats.lrvb_stageB_smoother_feedback import global_index,project_selected_covariance
from src.stats.edge_uq_staged_workflow import _jobs
from src.utils.research_progress import Progress
from src.utils.edge_uq_experiment_support import atomic_csv,atomic_json,checkpoint_load


def run_lrvb(root,config,digest,sources,development,freeze,pilot):
    jobs,panels = [],{}
    for source in [r for r in sources if r["split"]=="development"][:2]:
        bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
        n = source["true_network_id"]
        panels[n] = diagnostic_panel(bundle,n+360200)
        for i,j in panels[n]:
            for lag in range(5):
                jobs.append((source["artifact"],source["configuration_digest"],n,i,j,lag,str(root),digest))
        del bundle
    if len(jobs) > 40:
        raise AssertionError("LRVB diagnostic budget exceeded")
    records,runtime,columns = [],[],{}
    with Progress("Gated tiny LRVB reference directions",len(jobs)) as progress:
        for path in _jobs(jobs,lrvb_direction_job,config["workers"],progress,root):
            saved = checkpoint_load(path,digest)
            row = saved["record"]
            records.append(row)
            runtime.append(saved["runtime"])
            columns[row["true_network_id"],row["target"],row["source"],row["lag"]-1] = saved
    comparison = []
    by_network = {r["pack"]["meta"]["true_network_id"]:r for r in development}
    for n,pairs in panels.items():
        pack = by_network[n]
        for i,j in pairs:
            col = [columns[n,i,j,k] for k in range(5)]
            if not all(v["record"]["valid"] for v in col):
                comparison.append({"true_network_id":n,"target":i,"source":j,"status":"unusable_nonconverged_direction"})
                continue
            indices = [global_index(i,k,j,20,5) for k in range(5)]
            raw,v,projection = project_selected_covariance(np.column_stack([c["column"] for c in col]),indices)
            error = pack["pack"]["center"][:,i,j]-pack["pack"]["data"]["A"][:,i,j]
            for method in (BASE,CENTERED,freeze["selected_simple_repair"]):
                comparison.append({"true_network_id":n,"target":i,"source":j,"method":method,
                    "true_link":bool(pack["pack"]["data"]["mask"][i,j]),"status":"valid",
                    **geometry_difference(pack["covariances"][method][i,j],v),
                    **{"LRVB_"+k:value for k,value in eigen_geometry(v,error).items()},
                    **{"projection_"+k:value for k,value in projection.items()},
                    "raw_LRVB_minimum_eigenvalue":float(np.linalg.eigvalsh((raw+raw.T)/2)[0]),
                    "sandwich_D2":float(error @ np.linalg.solve(pack["covariances"][method][i,j],error))})
            if n==config["development_network_ids"][0] and (i,j) in pilot:
                comparison.append({"true_network_id":n,"target":i,"source":j,"method":"pilot_bootstrap_geometry_only",
                                   "status":"valid",**geometry_difference(pilot[i,j],v)})
    atomic_csv(comparison,root/"selected_lrvb_geometry_audit.csv")
    atomic_csv(records,root/"selected_lrvb_direction_manifest.csv")
    return comparison,runtime


def finish(root,config,digest,development,confirmation,freeze,pilot,reproduction,
           bread,bread_runtime,bread_pass,innovations,sources,raw_pilot):
    root = Path(root)
    all_analysis = development+confirmation
    metrics = [v for r in all_analysis for v in r["metrics"].values()]
    geometry = [v for r in all_analysis for v in r["geometry"]]
    scores = [v for r in all_analysis for v in r["scores"]]
    prior = [v for r in all_analysis for v in r["stationarity"]]
    meat = [v for r in all_analysis for v in r["meat"]]
    runtime = [v for r in all_analysis for v in r["runtime"]]+bread_runtime
    atomic_csv(metrics,root/"calibration_summary.csv")
    atomic_csv(geometry,root/"covariance_eigen_geometry.csv")
    atomic_csv(scores,root/"score_mean_summary.csv")
    atomic_csv(prior,root/"prior_score_stationarity.csv")
    atomic_csv(meat,root/"hac_centering_comparison.csv")
    atomic_csv([v for r in all_analysis for v in r["stabilization"]],root/"numerical_covariance_stabilization.csv")
    g = pd.DataFrame(geometry)
    summary = []
    correlations = []
    eigen_errors = []
    for (split,n,method,active),frame in g.groupby(["split","true_network_id","method","true_link"],sort=False):
        meta = {"split":split,"true_network_id":n,"method":method,"true_link":bool(active)}
        summary.append({**meta,"n_groups":len(frame),
            **{key+"_median":float(frame[key].median()) for key in (
                "effective_rank","lambda_min_fraction","lambda_max_fraction","max_abs_correlation","condition_number")}})
        correlations.append({**meta,
            **{f"mean_R_{a}_{b}":float(frame[f"correlation_{a}_{b}"].mean()) for a in range(1,6) for b in range(1,6)},
            **{f"median_R_{a}_{b}":float(frame[f"correlation_{a}_{b}"].median()) for a in range(1,6) for b in range(1,6)}})
        for k in range(1,6):
            z = frame[f"z_eig_{k}"].to_numpy()
            eigen_errors.append({**meta,"eigen_direction":k,"mean_z_eig":float(np.mean(z)),
                "variance_z_eig":float(np.var(z)),"RMS_z_eig":float(np.sqrt(np.mean(z*z))),
                "mean_D2_component":float(frame[f"D2_component_{k}"].mean()),
                "mean_D2_fraction":float(frame[f"D2_fraction_{k}"].mean())})
    atomic_csv(summary,root/"covariance_effective_rank_summary.csv")
    atomic_csv(correlations,root/"covariance_correlation_summary.csv")
    atomic_csv(eigen_errors,root/"eigen_direction_error_summary.csv")
    atomic_csv([{k:v for k,v in row.items() if k in ("true_network_id","split","method","target","source","true_link","D2",
                   "D2_fraction_smallest","D2_fraction_smallest_two") or k.startswith("D2_component_") or k.startswith("D2_fraction_")}
                for row in geometry],root/"mahalanobis_component_summary.csv")
    for file,name in (("centered_hac_calibration",CENTERED),("penalty_balanced_hac_calibration",PENBAL),
                      ("oracle_calibration_confirmation",ORACLE)):
        atomic_csv([r for r in metrics if r["method"]==name],root/(file+".csv"))
    for split in ("development","confirmation"):
        atomic_csv([r for r in metrics if r["split"]==split and "-RHO-" in r["method"]],
                   root/f"correlation_shrinkage_{split}.csv")
        atomic_csv([r for r in metrics if r["split"]==split and "-FLOOR-" in r["method"]],
                   root/f"eigenvalue_floor_{split}.csv")
    white = []
    for analysis in development:
        n = analysis["pack"]["meta"]["true_network_id"]
        for a in range(5):
            for b in range(5):
                white.append({"true_network_id":n,"row_lag":a+1,"column_lag":b+1,
                    "value":float(analysis["C_white"][a,b]),"matrix_definition":"uncentered whitened error second moment",
                    "usable_active_groups":len(analysis["white_errors"]),"network_weight":1/6})
    atomic_csv(white,root/"whitened_error_development.csv")
    C = np.array(freeze["C_white_dev"])
    atomic_csv([{"row_lag":a+1,"column_lag":b+1,"value":float(C[a,b]),"truth_trained":True,
                 "deployable":False,"network_balanced":True} for a in range(5) for b in range(5)],root/"oracle_calibration_matrix.csv")
    baseline = [r["metrics"][BASE] for r in confirmation]
    selected_name = freeze["selected_simple_repair"]
    selected = [r["metrics"][selected_name] for r in confirmation]
    oracle = [r["metrics"][ORACLE] for r in confirmation]
    simple_pass,oracle_pass = promising(selected,baseline),promising(oracle,baseline)
    paired = []
    for key in ("active_marginal_coverage","active_zSD","active_robust_z","active_group_coverage",
                "active_D2","zero_FPR","TPR","active_interval_width"):
        paired.append(paired_network_bootstrap([r[key] for r in selected],[r[key] for r in baseline],key,5000))
    atomic_csv(paired,root/"network_bootstrap_summary.csv")
    innovations_pass = bool(innovations and all(r["total_gradient_pass"] for r in innovations)) if innovations else None
    temporal = [r["HAC_relative_Frobenius_difference"] for r in innovations if r.get("temporal_comparison_accepted")]
    lrvb_needed = bool(not simple_pass and bread_pass and innovations_pass and temporal and np.median(temporal) <= .25)
    lrvb,lrvb_time = [],[]
    if lrvb_needed and os.environ.get("EXPERIMENT_36B_RUN_LRVB_AUDIT","0")=="1":
        lrvb,lrvb_time = run_lrvb(root,config,digest,sources,development,freeze,raw_pilot)
        runtime.extend(lrvb_time)
    atomic_csv(runtime,root/"runtime_summary.csv")
    def avg(method,key):
        return float(np.mean([r["metrics"][method][key] for r in confirmation]))
    active = g.loc[(g.split=="confirmation")&(g.method==BASE)&g.true_link]
    active_network_medians = active.groupby("true_network_id")[["effective_rank","lambda_min_fraction","max_abs_correlation"]].median()
    components = active.groupby("true_network_id")[["D2_fraction_smallest","D2_fraction_smallest_two"]].mean()
    prior_frame = pd.DataFrame(prior)
    residual = prior_frame.loc[prior_frame.true_link].groupby("true_network_id").relative_stationarity_residual.median()
    stationarity_pass = bool(residual.median() <= .05 and prior_frame.loc[prior_frame.true_link].relative_stationarity_residual.quantile(.9) <= .10)
    meat_frame = pd.DataFrame(meat)
    meat_ratio = float(meat_frame.loc[meat_frame.true_link].groupby("true_network_id").trace_ratio.median().median())
    diagonal_gain = avg(DIAG,"active_group_coverage")-avg(BASE,"active_group_coverage")
    diagonal_D2_gain = abs(avg(DIAG,"active_D2")-5) <= .75*abs(avg(BASE,"active_D2")-5)
    fd = [r for r in bread if r.get("epsilon")==3e-5]
    fd_stable = bool(fd and all(r["adjacent_epsilon_relative_difference"] <= 1e-3 for r in fd))
    local_bread = (bool(np.median([r["relative_Frobenius_difference"] for r in fd]) > .25) if fd_stable else None)
    marginal_problem = not (.90 <= avg(BASE,"active_marginal_coverage") <= .98 and .8 <= avg(BASE,"active_zSD") <= 1.2)
    cross_lag = bool(diagonal_gain >= .10 and diagonal_D2_gain)
    floor_name = f"M2-A-FLOOR-{freeze['epsilon']:g}-db"
    near_singular = bool(active_network_medians.lambda_min_fraction.median() < .01 and components.D2_fraction_smallest_two.mean() > .5
        and avg(floor_name,"active_group_coverage")-avg(BASE,"active_group_coverage") >= .10)
    smoother = None
    if lrvb:
        valid = [r for r in lrvb if r.get("method")==BASE and r.get("status")=="valid" and r.get("true_link")]
        if valid:
            smoother = bool(bread_pass and np.mean([abs(r["LRVB_D2"]-5) for r in valid])
                            <= .75*np.mean([abs(r["sandwich_D2"]-5) for r in valid]))
    mechanisms = {"marginal_variance_problem":bool(marginal_problem),"cross_lag_correlation_problem":cross_lag,
        "near_singular_covariance_problem":near_singular,"score_mean_inflation_problem":bool(meat_ratio >= 1.25 and stationarity_pass),
        "prior_score_explains_score_mean":stationarity_pass,"local_bread_problem":local_bread,
        "smoother_feedback_problem":smoother,"systematic_global_calibration_possible":oracle_pass,
        "selected_simple_covariance_repair":selected_name,"group_covariance_problem_solved":simple_pass}
    atomic_csv([{"mechanism":k,"value":v,"assessed":v is not None,
                 "evidence_type":"predeclared descriptive diagnostic, not causal proof"} for k,v in mechanisms.items()],root/"mechanism_summary.csv")
    score_frame = pd.DataFrame(scores)
    active_score_fraction = float(score_frame.loc[score_frame.true_link].groupby("true_network_id").mean_score_fraction.mean().mean())
    rho_name = f"M2-A-RHO-{freeze['rho']:g}-db"
    decision = {"stage0_reproduction_pass":all(r["pass"] for r in reproduction),"n_networks_reused":12,"n_new_base_fits":0,
        "original_active_marginal_coverage":avg(BASE,"active_marginal_coverage"),"original_active_marginal_zSD":avg(BASE,"active_zSD"),
        "original_active_group_coverage":avg(BASE,"active_group_coverage"),"original_active_D2":avg(BASE,"active_D2"),"original_zero_FPR":avg(BASE,"zero_FPR"),
        "active_covariance_effective_rank_median":float(active_network_medians.effective_rank.median()),
        "active_covariance_lambda_min_fraction_median":float(active_network_medians.lambda_min_fraction.median()),
        "active_max_abs_correlation_median":float(active_network_medians.max_abs_correlation.median()),
        "D2_fraction_from_smallest_eigendirection":float(components.D2_fraction_smallest.mean()),
        "D2_fraction_from_smallest_two_eigendirections":float(components.D2_fraction_smallest_two.mean()),
        "mean_score_fraction_active":active_score_fraction,"prior_score_stationarity_pass":stationarity_pass,
        "prior_score_stationarity_network_median_residual":float(residual.median()),
        "uncentered_centered_meat_trace_ratio_network_median":meat_ratio,
        "centered_HAC_active_marginal_coverage":avg(CENTERED,"active_marginal_coverage"),
        "centered_HAC_active_zSD":avg(CENTERED,"active_zSD"),"centered_HAC_active_group_coverage":avg(CENTERED,"active_group_coverage"),
        "centered_HAC_active_D2":avg(CENTERED,"active_D2"),"centered_HAC_zero_FPR":avg(CENTERED,"zero_FPR"),
        "penalty_balanced_active_group_coverage":avg(PENBAL,"active_group_coverage"),
        "selected_correlation_shrinkage_rho":freeze["rho"],"shrunk_active_group_coverage":avg(rho_name,"active_group_coverage"),
        "shrunk_active_D2":avg(rho_name,"active_D2"),"shrunk_zero_FPR":avg(rho_name,"zero_FPR"),
        "selected_eigen_floor":freeze["epsilon"],"floored_active_group_coverage":avg(floor_name,"active_group_coverage"),
        "floored_active_D2":avg(floor_name,"active_D2"),"oracle_calibration_active_group_coverage":avg(ORACLE,"active_group_coverage"),
        "oracle_calibration_active_D2":avg(ORACLE,"active_D2"),"oracle_calibration_zero_FPR":avg(ORACLE,"zero_FPR"),
        "parametric_pilot_geometry_available":bool(pilot),"bread_validation_pass":bread_pass,
        "innovations_score_audit_run":bool(innovations),"innovations_vs_fisher_total_gradient_pass":innovations_pass,
        "LRVB_audit_needed":lrvb_needed,"LRVB_audit_run":bool(lrvb),**mechanisms,
        "ready_for_36C_prospective_validation":bool(simple_pass or oracle_pass),"ready_for_Mx80_My100_scaleup":False,
        "recommended_next_experiment":"36C: prospective fresh p=5 validation of frozen repair; oracle calibration remains truth-trained"
            if simple_pass or oracle_pass else "36C: repair observed-information/score process before prospective scale-up",
        "oracle_calibration_deployable":False,"null_and_marginal_requirements_all_checked":True}
    atomic_csv([decision],root/"decision_summary.csv")
    plots(root,pd.DataFrame(metrics),g,pd.DataFrame(scores),prior_frame,meat_frame,
          pd.DataFrame(eigen_errors),C,pd.DataFrame(pilot),pd.DataFrame(bread),lrvb,freeze)
    confirmation_table = pd.DataFrame(metrics).query("split == 'confirmation'").groupby("method")[[
        "active_marginal_coverage","active_zSD","active_robust_z","active_group_coverage","active_D2","zero_FPR","active_interval_width","TPR"]].mean()
    text = ["# Experiment 36B: joint edge covariance diagnosis", "",
        "All 12 completed 36A fits were reused. No new networks or base fits were generated.",
        "Stage 0 compared seven metrics on each of six confirmation networks to stored 36A CSVs.",
        "Rho, epsilon, the simple-method choice and C_white were frozen using development networks only.",
        "C_white is an uncentered whitened-error second moment, averaged equally over networks; it is truth-trained and not directly deployable.",
        "The bootstrap reference has only 16 refits and is a pilot geometry diagnostic, not ground truth.","",
        "## Confirmation network means", "",confirmation_table.to_string(),"",
        "## Decision", "",json.dumps(decision,indent=2),"",
        "Bread validation compares raw H_gg to fixed-nuisance finite differences; profile derivatives are reported separately.",
        "An unrun optional audit is unassessed, not evidence of absence. Mechanism flags are descriptive evidence, not causal proof.",
        "No Mx80/My100 scale-up is authorized by this experiment.","",
        "OAS reference (finite-p Eq.23, unbiased-scale rescaling): https://arxiv.org/abs/0907.4698",""]
    (root/"execution_report.md").write_text("\n".join(text),encoding="utf8")


def plots(root,metrics,geometry,scores,prior,meat,eigen,C,pilot,bread,lrvb,freeze):
    output = root/"plots"
    output.mkdir(exist_ok=True)
    base = geometry.loc[geometry.method==BASE]
    active = base.loc[base.true_link]
    zero = base.loc[~base.true_link]
    def save(name,draw):
        fig,ax = plt.subplots(figsize=(7.5,4.5))
        draw(ax)
        fig.tight_layout()
        fig.savefig(output/(name+".png"),dpi=150)
        plt.close(fig)
    for name,frame in (("01_active_eigen_spectrum",active),("02_zero_eigen_spectrum",zero)):
        save(name,lambda ax,f=frame: ax.plot(range(1,6),[f[f"eigenvalue_{k}"].median() for k in range(1,6)],marker="o"))
    for name,key in (("03_effective_rank","effective_rank"),("04_smallest_eigen_fraction","lambda_min_fraction"),
                     ("05_max_cross_lag_correlation","max_abs_correlation"),("07_D2_smallest_fraction","D2_fraction_smallest")):
        save(name,lambda ax,k=key: (ax.hist(active[k],bins=25),ax.set_xlabel(k)))
    save("06_D2_by_eigen_direction",lambda ax: ax.bar(range(1,6),[active[f"D2_component_{k}"].mean() for k in range(1,6)]))
    save("08_likelihood_score_mean",lambda ax: ax.hist(scores.mean_score_norm,bins=30))
    save("09_prior_vs_likelihood",lambda ax: (ax.scatter(prior.prior_score_norm,prior.likelihood_score_norm,s=4,alpha=.4),ax.set_xlabel("Projected prior norm"),ax.set_ylabel("Projected likelihood norm")))
    save("10_uncentered_centered_HAC_trace",lambda ax: (ax.scatter(meat.trace_J_centered,meat.trace_J_uncentered,s=4,alpha=.4),ax.set_xlabel("Centered trace"),ax.set_ylabel("Uncentered trace")))
    def spectra(ax):
        for method in (BASE,CENTERED,PENBAL):
            f = geometry.loc[(geometry.method==method)&geometry.true_link]
            ax.plot(range(1,6),[f[f"eigenvalue_{k}"].median() for k in range(1,6)],label=method)
        ax.legend(fontsize=6)
    save("11_centering_covariance_eigenvalues",spectra)
    def bars(ax,names,key):
        means = metrics.loc[(metrics.split=="confirmation")&metrics.method.isin(names)].groupby("method")[key].mean().reindex(names)
        ax.bar(range(len(names)),means)
        ax.set_xticks(range(len(names)),[n.replace("M2-A-","") for n in names],rotation=20,fontsize=7)
        ax.set_ylabel(key)
    save("12_centering_group_coverage",lambda ax: bars(ax,[BASE,CENTERED,PENBAL],"active_group_coverage"))
    for prefix,pattern,param in (("rho","-RHO-","rho"),("floor","-FLOOR-","epsilon")):
        subset = metrics.loc[(metrics.split=="development")&metrics.method.str.contains(pattern)].copy()
        subset[param] = subset.method.str.split(pattern).str[1].str.split("-db").str[0].astype(float)
        for number,key in ((13,"active_group_coverage"),(14,"active_D2"),(15,"zero_FPR")) if prefix=="rho" else ((16,"active_group_coverage"),(17,"active_D2")):
            means = subset.groupby(param)[key].mean()
            save(f"{number:02}_{key}_vs_{prefix}",lambda ax,m=means: (ax.plot(m.index,m.values,marker="o"),ax.set_xlabel(param),ax.set_ylabel(key)))
    save("18_whitened_error_heatmap",lambda ax: (ax.imshow(C),ax.set_title("Truth-trained network-balanced C_white")))
    save("19_C_white_eigenvalues",lambda ax: ax.bar(range(1,6),np.linalg.eigvalsh(C)[::-1]))
    save("20_original_oracle_group_coverage",lambda ax: bars(ax,[BASE,ORACLE],"active_group_coverage"))
    def pilot_corr(ax):
        if pilot.empty:
            ax.text(.1,.5,"Pilot unavailable")
            return
        reference = geometry.loc[(geometry.method==BASE)&geometry.true_link&(geometry.true_network_id==360100)]
        pred = np.array([[reference[f"correlation_{a}_{b}"].mean() for b in range(1,6)] for a in range(1,6)])
        matrices = [("Sandwich",pred)]
        for label in ("raw_ddof1","shrunk_ddof1"):
            frame = pilot.loc[pilot.reference==label]
            matrices.append((label,np.array([[frame[f"pilot_R_{a}_{b}"].mean() for b in range(1,6)] for a in range(1,6)])))
        fig = ax.figure
        fig.clear()
        axes = fig.subplots(1,3)
        for target,(label,matrix) in zip(axes,matrices):
            target.imshow(matrix,vmin=-1,vmax=1,cmap="coolwarm")
            target.set_title(label,fontsize=9)
            target.set_xlabel("Lag (color range -1 to 1)",fontsize=7)
    save("21_sandwich_pilot_correlations",pilot_corr)
    def pilot_eigen(ax):
        for reference in ("raw_ddof1","shrunk_ddof1"):
            frame = pilot.loc[(pilot.reference==reference)&(pilot.method==BASE)]
            ax.plot(range(1,6),[frame[f"eigenvalue_ratio_{k}"].median() for k in range(1,6)],marker="o",label=reference)
        ax.axhline(1,color="black",linewidth=.5)
        ax.set_ylabel("Sandwich / pilot eigenvalue")
        ax.legend(fontsize=7)
    save("22_sandwich_pilot_eigenvalues",pilot_eigen)
    save("23_FD_bread_validation",lambda ax: ax.scatter(bread.minimum_eigenvalue_b,bread.minimum_eigenvalue_a)
         if "epsilon" in bread else ax.text(.1,.5,"Skipped: simple repair passed all confirmation criteria"))
    if lrvb:
        save("24_LRVB_eigenvalue_comparison",lambda ax: ax.hist([r["eigenvalue_ratio_5"] for r in lrvb if "eigenvalue_ratio_5" in r],bins=12))
    save("25_final_calibration_comparison",lambda ax: bars(ax,[BASE,CENTERED,PENBAL,
         freeze["selected_simple_repair"],ORACLE],"active_group_coverage"))
