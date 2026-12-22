"""Network-balanced 36C comparisons, predeclared flags and matplotlib figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.stats.meg_leadfield_reporting import stratified_rows
from src.stats.edge_uq_reporting import paired_network_bootstrap
from src.utils.edge_uq_experiment_support import atomic_csv,atomic_json

DECISION_FIELDS = """C_family geometry_seed n_sensors n_candidate_sources n_selected_sources
source_radius_min source_radius_max C_rank C_condition_number C_entropy_effective_rank C_stable_rank
C_max_abs_coherence C_median_abs_coherence C_q90_abs_coherence source_observability_min_percentile
global_gain_gamma static_geometry_gate_passed true_smoother_global_corr true_smoother_median_source_corr
true_smoother_q10_source_corr true_smoother_gate_passed development_usability_gate_passed
n_development_fits_completed n_confirmation_fits_completed gaussian_latent_corr synthetic_meg_latent_corr
gaussian_active_A_RMSE synthetic_meg_active_A_RMSE gaussian_AUPRC synthetic_meg_AUPRC
gaussian_M2db_active_coverage synthetic_meg_M2db_active_coverage gaussian_M2db_zSD synthetic_meg_M2db_zSD
gaussian_active_group_coverage synthetic_meg_active_group_coverage gaussian_active_D2 synthetic_meg_active_D2
gaussian_cov_effective_rank synthetic_meg_cov_effective_rank gaussian_max_crosslag_corr synthetic_meg_max_crosslag_corr
gaussian_lambda_min_fraction synthetic_meg_lambda_min_fraction gaussian_FPR synthetic_meg_FPR gaussian_TPR synthetic_meg_TPR
observability_materially_affects_latent_recovery observability_materially_affects_A_recovery observability_materially_affects_UQ
joint_covariance_pathology_same joint_covariance_pathology_better joint_covariance_pathology_worse
synthetic_meg_positive_control_qualified synthetic_correlated_R_constructed R1_pilot_completed R1_materially_changes_results
primary_C_for_future_experiments primary_R_for_future_experiments ready_for_36D_covariance_repair
ready_for_Mx80_My100_scaleup recommended_next_experiment""".split()

PAIRED_FIELDS = [("latent","global_correlation"),("latent","smoothed_state_MSE"),
    ("A","active_RMSE"),("A","zero_RMSE"),("A","AUPRC"),("A","ROC_AUC"),
    ("B","B_relative_error"),("B","B_correlation"),("Q","Q_relative_error"),
    ("primary","active_marginal_coverage"),("primary","active_zSD"),
    ("primary","active_group_coverage"),("primary","active_D2"),("primary","zero_FPR"),("primary","TPR"),
    ("primary","effective_rank"),("primary","max_abs_correlation"),("primary","lambda_min_fraction"),
    ("primary","D2_fraction_smallest"),("primary","D2_fraction_smallest_two")]


def relative_change(a,b):
    return float((a-b)/max(abs(b),1e-12))


def pathology_comparison(pairs,materiality):
    """At least two concordant material changes, covering geometry and calibration.

    Mixed material directions are explicitly mixed. Network medians of paired
    effects are descriptive; no coefficient is a resampling unit.
    """
    if not pairs:
        return "unassessed",[]
    rel,absolute = materiality["relative_error_change"],materiality["absolute_rate_or_correlation_change"]
    rows = []
    for metric,kind,direction,threshold in (("effective_rank","geometry",1,rel),
        ("max_abs_correlation","geometry",-1,absolute),("lambda_min_fraction","geometry",1,rel),
        ("D2_fraction_smallest","geometry",-1,absolute),("active_group_coverage","calibration",1,absolute),
        ("active_D2","calibration",-1,rel)):
        changes = []
        for new,old in pairs:
            a,b = new["primary"][metric],old["primary"][metric]
            if metric=="active_D2":
                effect = -relative_change(abs(a-5),abs(b-5))
            elif metric=="active_group_coverage":
                effect = abs(b-.95)-abs(a-.95)
            elif metric in ("effective_rank","lambda_min_fraction"):
                effect = relative_change(a,b)
            else:
                effect = direction*(a-b)
            changes.append(effect)
        effect = float(np.median(changes))
        rows.append({"metric":metric,"domain":kind,"median_paired_improvement":effect,
                     "material_threshold":threshold,"direction":1 if effect>=threshold else -1 if effect<=-threshold else 0})
    better,worse = [r for r in rows if r["direction"]==1],[r for r in rows if r["direction"]==-1]
    if not better and not worse:
        label = "same"
    elif not worse and len(better)>=2 and {r["domain"] for r in better}=={"geometry","calibration"}:
        label = "better"
    elif not better and len(worse)>=2 and {r["domain"] for r in worse}=={"geometry","calibration"}:
        label = "worse"
    else:
        label = "mixed"
    return label,rows


def materially_changed(new,old,materiality):
    rel,absolute = materiality["relative_error_change"],materiality["absolute_rate_or_correlation_change"]
    return bool(abs(relative_change(new["A"]["active_RMSE"],old["A"]["active_RMSE"]))>=rel
        or abs(relative_change(abs(new["primary"]["active_D2"]-5),abs(old["primary"]["active_D2"]-5)))>=rel
        or any(abs(new[key][metric]-old[key][metric])>=absolute for key,metric in
            (("latent","global_correlation"),("primary","active_marginal_coverage"),
             ("primary","active_group_coverage"),("primary","zero_FPR"),("primary","TPR"))))


def report(root,config,digest,baseline,geometry,truth,fitted,dynamic,pilots,comparisons,stop_reason=None,detail=None):
    root = Path(root)
    valid = [r for r in fitted if not r.get("failed_fit")]
    valid_pilots = [r for r in pilots if not r.get("failed_fit")]
    analyses = baseline+valid
    by_id = {r["meta"]["true_network_id"]:r for r in baseline}
    for file,key in (("latent_recovery_comparison","latent"),("A_recovery_comparison","A"),
        ("B_recovery_comparison","B"),("Q_recovery_comparison","Q"),("network_recovery_comparison","A")):
        atomic_csv([r[key] for r in analyses],root/(file+".csv"))
    for file,key in (("marginal_UQ_comparison","coefficient_calibration"),("edge_detection_comparison","edge_detection")):
        atomic_csv([row for r in analyses for method in r["evaluations"].values() for row in method[key]],root/(file+".csv"))
    atomic_csv([row for r in analyses for row in r["geometry"]],root/"joint_covariance_geometry_comparison.csv")
    atomic_csv([r["primary"] for r in analyses],root/"primary_network_summary.csv")
    atomic_csv([r["convergence"] for r in fitted if r["meta"]["split"]=="development"],root/"development_fit_summary.csv")
    atomic_csv([r["convergence"] for r in fitted if r["meta"]["split"]=="confirmation"],root/"confirmation_fit_summary.csv")
    atomic_csv([{"true_network_id":r["meta"]["true_network_id"],"branch":r["meta"]["branch"],"target":i,"source":j,
        "alpha_mean":float(r["alpha"][i,j])} for r in analyses for i in range(config["M_x"])
        for j in range(config["M_x"]) if i!=j],root/"ARD_comparison.csv")
    truth_rows = [{"true_network_id":r["true_network_id"],"split":r["split"],"branch":r["branch"],
                   **r["metrics"],"gate_passed":r["gate_passed"]} for r in truth]
    atomic_csv(truth_rows,root/"true_smoother_qualification.csv")
    source_rows,source_summary,strata = [],[],[]
    if geometry is not None:
        obs,exposure = geometry["obs"],np.max(abs(geometry["coherence"]-np.eye(config["M_x"])),axis=1)
        bins = np.unique(np.quantile(obs,(0,.25,.5,.75,1)))
        for r in analyses:
            for row in r["source_recovery"]:
                j = row["source"]
                source_rows.append({**row,"observability":float(obs[j]),"depth":geometry["selected"][j]["depth_below_sensor_shell"],
                    "coherence_exposure":float(exposure[j]),"observability_quartile":int(np.searchsorted(bins[1:-1],obs[j],side="left")+1)})
        atomic_csv(source_rows,root/"fitted_source_recovery.csv")
        for (n,branch,quartile),group in pd.DataFrame(source_rows).groupby(["true_network_id","branch","observability_quartile"]):
            source_summary.append({"true_network_id":n,"branch":branch,"observability_quartile":quartile,
                                   "mean_source_correlation":float(group.correlation.mean())})
        atomic_csv(source_summary,root/"observability_source_summary.csv")
        strata,edges = stratified_rows(analyses,geometry)
        for row in edges:
            row.update(edge_o_min=row["o_edge_min"],edge_o_product=row["o_edge_geom"]**2,edge_o_geom=row["o_edge_geom"])
        atomic_csv(edges,root/"observability_edge_details.csv")
        atomic_csv(strata,root/"observability_stratified_summary.csv")
        atomic_csv([{"true_network_id":r["true_network_id"],"branch":r["branch"],"source":j,"correlation":v,
            "observability":obs[j],"depth":geometry["selected"][j]["depth_below_sensor_shell"],"coherence_exposure":exposure[j]}
            for r in truth for j,v in enumerate(r["per_source"])],root/"true_smoother_source_recovery.csv")
    paired = []
    for split in ("development","confirmation"):
        selected = sorted([r for r in valid if r["meta"]["split"]==split],key=lambda r:r["meta"]["true_network_id"])
        for key,metric in PAIRED_FIELDS:
            if selected:
                paired.append({"split":split,**paired_network_bootstrap([r[key][metric] for r in selected],
                    [by_id[r["meta"]["true_network_id"]][key][metric] for r in selected],metric,5000)})
        for method in ("M0-VB","M1-Louis"):
            def coverage(r):
                return next(v["coverage_95"] for v in r["evaluations"][method]["coefficient_calibration"] if v["coefficient_type"]=="offdiag_nonzero")
            if selected:
                paired.append({"split":split,**paired_network_bootstrap([coverage(r) for r in selected],
                    [coverage(by_id[r["meta"]["true_network_id"]]) for r in selected],method+"_active_coverage",5000)})
        true_new = [r for r in truth if r["branch"]=="synthetic_meg_R0" and r["split"]==split]
        true_old = {r["true_network_id"]:r for r in truth if r["branch"]=="gaussian_R0"}
        if true_new:
            paired.append({"split":split,**paired_network_bootstrap([r["metrics"]["global_correlation"] for r in true_new],
                [true_old[r["true_network_id"]]["metrics"]["global_correlation"] for r in true_new],"true_smoother_global_correlation",5000)})
    atomic_csv(paired,root/"paired_gaussian_vs_synthetic_meg.csv")
    runtime = [v for r in analyses for v in r.get("runtime",[])]+[r["runtime"] for r in truth]
    if geometry is not None:
        runtime += geometry["runtime"]+geometry.get("R1_runtime",[])
    runtime += [v for r in fitted if r.get("failed_fit") for v in r["runtime"]]
    runtime += [v for r in pilots for v in r.get("runtime",[])]
    atomic_csv(runtime,root/"runtime_summary.csv")
    if pilots:
        atomic_csv([{**r["primary"],**r["latent"],**r["A"],**r["B"],**r["Q"]} for r in valid_pilots],root/"R1_pilot_summary.csv")
        ids = config["R1_network_ids"]
        atomic_csv([{**r["primary"],**r["latent"],**r["A"]} for r in valid+valid_pilots if r["meta"]["true_network_id"] in ids],root/"R0_vs_R1_paired_networks.csv")
    d = {key:None for key in DECISION_FIELDS}
    d.update(C_family="synthetic_meg_geometry",geometry_seed=config["geometry_seed"],n_sensors=config["M_y"],
        n_candidate_sources=config["candidate_count"],n_selected_sources=0 if geometry is None else len(geometry["selected_indices"]),
        n_development_fits_completed=sum(r["convergence"]["converged"] for r in fitted if r["meta"]["split"]=="development"),
        n_confirmation_fits_completed=sum(r["convergence"]["converged"] for r in fitted if r["meta"]["split"]=="confirmation"),
        synthetic_correlated_R_constructed=(root/"R1_synthetic_noise.npy").exists(),R1_pilot_completed=len(valid_pilots)==2,
        ready_for_Mx80_My100_scaleup=False,downloads=0,Gaussian_refits=0,new_latent_networks=0,
        stop_reason=stop_reason,stop_detail=detail,experiment_status="stopped" if stop_reason else "completed")
    if geometry is not None:
        s = geometry["summary"]
        d.update(source_radius_min=float(geometry["radii"].min()),source_radius_max=float(geometry["radii"].max()),
            C_rank=s["rank"],C_condition_number=s["condition_number"],C_entropy_effective_rank=s["entropy_effective_rank"],
            C_stable_rank=s["stable_rank"],C_max_abs_coherence=s["max_abs_coherence"],C_median_abs_coherence=s["median_abs_coherence"],
            C_q90_abs_coherence=s["q90_abs_coherence"],source_observability_min_percentile=min(r["candidate_observability_percentile"] for r in geometry["selected"]),
            global_gain_gamma=s["gamma"],static_geometry_gate_passed=s["static_gate_passed"],static_geometry_warning=s["geometry_warning"])
    primary = next((r for r in truth if r["true_network_id"]==360100 and r["branch"]=="synthetic_meg_R0"),None)
    if primary is not None:
        d.update(true_smoother_global_corr=primary["metrics"]["global_correlation"],
            true_smoother_median_source_corr=primary["metrics"]["median_source_correlation"],
            true_smoother_q10_source_corr=primary["metrics"]["q10_source_correlation"],true_smoother_gate_passed=primary["gate_passed"])
    development = [r for r in fitted if r["meta"]["split"]=="development"]
    if development:
        from src.stats.meg_leadfield_qualification import development_gate
        d["development_usability_gate_passed"] = development_gate(development,baseline)
    confirmation = [r for r in valid if r["meta"]["split"]=="confirmation"]
    compare = confirmation if confirmation else valid
    d["comparison_scope"] = "confirmation" if confirmation else "development_only" if valid else "no_synthetic_fits"
    for label,items in (("gaussian",[by_id[r["meta"]["true_network_id"]] for r in compare] if compare else [r for r in baseline if r["meta"]["split"]=="confirmation"]),
                        ("synthetic_meg",compare)):
        for suffix,key,metric in (("latent_corr","latent","global_correlation"),("active_A_RMSE","A","active_RMSE"),
            ("AUPRC","A","AUPRC"),("M2db_active_coverage","primary","active_marginal_coverage"),
            ("M2db_zSD","primary","active_zSD"),("active_group_coverage","primary","active_group_coverage"),
            ("active_D2","primary","active_D2"),("cov_effective_rank","primary","effective_rank"),
            ("max_crosslag_corr","primary","max_abs_correlation"),("lambda_min_fraction","primary","lambda_min_fraction"),
            ("FPR","primary","zero_FPR"),("TPR","primary","TPR")):
            if items:
                d[label+"_"+suffix] = float(np.mean([r[key][metric] for r in items]))
    label,evidence = pathology_comparison([(r,by_id[r["meta"]["true_network_id"]]) for r in compare],config["materiality"])
    d.update(joint_covariance_pathology_classification=label,joint_covariance_pathology_same=label=="same" if compare else None,
        joint_covariance_pathology_better=label=="better" if compare else None,joint_covariance_pathology_worse=label=="worse" if compare else None)
    atomic_csv(evidence,root/"pathology_paired_evidence.csv")
    if valid:
        q = pd.DataFrame(strata)
        q = q.loc[(q.branch=="synthetic_meg_R0")&(q.quartile_metric=="o_edge_min")]
        source = pd.DataFrame(source_summary)
        source = source.loc[source.branch=="synthetic_meg_R0"].groupby("observability_quartile").mean(numeric_only=True)
        effect = q.groupby("observability_quartile").mean(numeric_only=True)
        rel,absolute = config["materiality"]["relative_error_change"],config["materiality"]["absolute_rate_or_correlation_change"]
        if 1 in source.index and 4 in source.index:
            d["observability_materially_affects_latent_recovery"] = bool(abs(source.loc[4,"mean_source_correlation"]-source.loc[1,"mean_source_correlation"])>=absolute)
        if 1 in effect.index and 4 in effect.index:
            d["observability_materially_affects_A_recovery"] = bool(abs(relative_change(effect.loc[1,"active_coefficient_RMSE"],effect.loc[4,"active_coefficient_RMSE"]))>=rel)
            d["observability_materially_affects_UQ"] = bool(abs(effect.loc[1,"marginal_coverage"]-effect.loc[4,"marginal_coverage"])>=absolute
                or abs(relative_change(abs(effect.loc[1,"group_D2"]-5),abs(effect.loc[4,"group_D2"]-5)))>=rel)
    qualified = False
    if len(confirmation)>=2 and d["development_usability_gate_passed"] and d["true_smoother_gate_passed"] and d["static_geometry_gate_passed"]:
        refs = [by_id[r["meta"]["true_network_id"]] for r in confirmation]
        qualified = bool(np.median([r["A"]["active_RMSE"] for r in confirmation])<=2*np.median([r["A"]["active_RMSE"] for r in refs])
            and np.median([r["A"]["A_offdiag_relative_frobenius_error"] for r in confirmation])<=2*np.median([r["A"]["A_offdiag_relative_frobenius_error"] for r in refs])
            and np.median([r["latent"]["global_correlation"] for r in confirmation])>=.75
            and all(r["primary"]["M2_finite"] and r["primary"]["M2_usable_fraction"]==1 for r in confirmation))
    if valid_pilots:
        r0 = {r["meta"]["true_network_id"]:r for r in valid}
        d["R1_materially_changes_results"] = bool(any(materially_changed(r,r0[r["meta"]["true_network_id"]],config["materiality"]) for r in valid_pilots))
    d.update(synthetic_meg_positive_control_qualified=qualified,ready_for_36D_covariance_repair=qualified,
        primary_C_for_future_experiments="synthetic_meg_geometry" if qualified else "Gaussian methodological reference until a new geometry construction is explicitly specified",
        primary_R_for_future_experiments="explicit C,R-whitened testing recommended; retain isotropic_R0 control" if d["R1_materially_changes_results"] else "isotropic_R0",
        recommended_next_experiment="36D: repair observed-information/profile geometry under frozen synthetic-MEG C" if qualified else "Document the failed 36C gate; do not retune this frozen geometry",
        geometry_classification="synthetic_MEG_geometry_stress_setting" if stop_reason in ("static_geometry_gate_failed","true_smoother_gate_failed") else "positive_control" if qualified else "unqualified")
    atomic_csv([d],root/"decision_summary.csv")
    figures(root,geometry,baseline,valid,truth,dynamic,pd.DataFrame(strata),comparisons)
    _write_report(root,config,d,geometry,analyses,truth,paired)
    if stop_reason:
        atomic_json({"experiment":"36C_synthetic_meg_geometry","status":"stopped","reason":stop_reason,
            "configuration_digest":digest,"geometry_redesigned":False,"downloads":0},root/"_STOPPED.json")
        print(f"Synthetic 36C stopped at {stop_reason}; report: {root/'execution_report.md'}",flush=True)


def _write_report(root,config,decision,geometry,analyses,truth,paired):
    columns = ["active_marginal_coverage","active_zSD","active_group_coverage","active_D2","effective_rank",
               "max_abs_correlation","lambda_min_fraction","zero_FPR","TPR"]
    frame = pd.DataFrame([r["primary"] for r in analyses])
    lines = ["# Experiment 36C: synthetic MEG-geometry qualification","",
        "This synthetic experiment supersedes the previous asset-based 36C proposal. No MEG recordings, MRI, "
        "FreeSurfer subjects, sample datasets, BEM files or empty-room recordings are downloaded. "
        "The old asset-discovery outputs and all 36A/B artifacts are preserved.","",
        "The forward operator is n·[q×(s−r)] / ||s−r||³. It is physics-inspired, not an exact Sarvas/BEM "
        "solution or a real MEG lead field. Sensors lie on a unit Fibonacci upper hemisphere with radial "
        "outward normals. Eighty inner-hemisphere candidate sources have seeded radii in [.55,.75] and seeded "
        "unit tangential orientations. No extra sensor smoothing or arbitrary correlated factors are used.","",
        "Independent seeds:","```json",json.dumps(config["geometry_seeds"],indent=2),"```","",
        "Twenty sources are selected by spatial distance after excluding exactly the bottom 20% of valid "
        "candidate observabilities. Coherence is limited to .95, with one predeclared relaxation to .98. "
        "Hemisphere balance is preferred where feasible. Selection receives no latent dynamics, A/edge truth, "
        "observations, recovery or UQ inputs. No individual column is normalized. A single global gamma "
        "matches the median noise-whitened gain of the three development Gaussian C matrices.","",
        "## Decision","","```json",json.dumps(decision,indent=2),"```","",
        "Unknown fields denote unrun or unassessed stages. A stopped gate is a scientific result; geometry "
        "is not regenerated to improve recovery. Absence of fitted synthetic results does not show that "
        "ARD/VB or the 36B covariance approximation failed under this geometry.","",
        "## Available network means","","```text",
        frame.groupby(["branch","split"])[columns].mean().to_string(),"```","",
        "Network ID is the independent unit. Paired bootstrap summaries use 5000 network resamples, "
        "separately for development and confirmation. Only three networks per split are available; "
        "these intervals and the approved materiality flags are descriptive, not causal evidence.","",
    ]
    if geometry is not None:
        lines += ["## Frozen observation geometry","","```json",json.dumps(geometry["summary"],indent=2),"```","",
            "Source observability, depth, orientation and coherence are saved in the geometry CSVs. "
            "The historical 34R matrix is generated once for geometry comparison only, using its historical "
            "parameters; no model is fitted with it. Noise-whitened C spectra use squared singular values "
            "for entropy effective rank.",""]
    if truth:
        lines += ["## True-parameter smoothing","","```text",pd.DataFrame([
            {"network":r["true_network_id"],"branch":r["branch"],**r["metrics"]} for r in truth]).to_string(index=False),"```","",
            "The gate on 360100 requires global correlation >=.85, median source correlation >=.80, "
            "and q10 source correlation >=.50. Observability/depth/coherence associations are descriptive; "
            "they are not used to redesign the selected C.",""]
    lines += ["## Reading the remaining outputs","",
        "A/B/Q recovery and sparse-network ranking use the production A_VB estimator. M0-VB, M1-Louis, "
        "M2-A and M2-A-db use the unchanged 36A methods, HAC L=10 and the inherited 50 joint FFBS draws. "
        "Only beta_db is used as the M2-A-db inferential center. No diagonal repair, correlation shrinkage, "
        "eigenvalue calibration, oracle C_white, LRVB or parametric bootstrap is introduced.","",
        "Joint-covariance tables include effective rank, cross-lag correlations, minimum and smallest-two "
        "eigenvalue fractions, Mahalanobis error contributions, and unchanged chi-square_5 edge testing. "
        "Pairwise changes, observability quartiles, FPR and TPR must be considered together.","",
        "If reached, R1=.6[(1−.25)I+.25K] uses the exact historical marginal noise variance (the scalar "
        "is read from 36A), K_mn=exp(−d_mn²/(2ell_R²)), and ell_R=1.5 times median nearest-neighbor "
        "sensor distance. Only 360100 and 360101 are fitted under R1. C is unchanged and observability "
        "is recomputed after whitening by R1.","",
        "The approved descriptive materiality rules use >=25% changes in errors or |mean D2−5| and "
        ">=0.10 changes in correlations/rates. Joint-pathology classification requires concordant evidence "
        "from both geometry and calibration; conflicting or one-domain-only changes are mixed.","",
        "No Mx80/My100 scale-up is justified by this diagnostic experiment. The decision table records "
        "whether synthetic C qualifies for 36D; joint covariance need not already be calibrated.",""]
    (root/"execution_report.md").write_text("\n".join(lines),encoding="utf8")


def figures(root,g,baseline,fitted,truth,dynamic,strata,comparisons):
    output = root/"plots"
    output.mkdir(exist_ok=True)
    if g is None:
        return
    def save(name,draw,spatial=False):
        fig = plt.figure(figsize=(7.5,5))
        ax = fig.add_subplot(111,projection="3d" if spatial else None)
        draw(ax)
        fig.tight_layout()
        fig.savefig(output/(name+".png"),dpi=150)
        plt.close(fig)
    def spatial(ax,points,label):
        ax.scatter(*np.asarray(points).T,s=15,label=label)
        ax.set_xlabel("x (geometric units)"); ax.set_ylabel("y"); ax.set_zlabel("z")
    save("01_sensor_helmet",lambda ax:spatial(ax,g["sensors"],"sensors"),True)
    save("02_candidate_sources",lambda ax:spatial(ax,g["candidates"],"candidates"),True)
    selected = g["candidates"][g["selected_indices"]]
    save("03_selected_sources",lambda ax:spatial(ax,selected,"selected"),True)
    save("04_sensor_and_source_geometry",lambda ax:(spatial(ax,g["sensors"],"sensors"),spatial(ax,selected,"sources"),ax.legend()),True)
    save("05_source_column_norms",lambda ax:(ax.bar(range(len(selected)),np.linalg.norm(g["C"],axis=0)),ax.set_xlabel("Selected source"),ax.set_ylabel("Column norm")))
    depths = np.array([r["depth_below_sensor_shell"] for r in g["selected"]])
    exposure = np.max(abs(g["coherence"]-np.eye(len(selected))),axis=1)
    save("06_observability_vs_depth",lambda ax:(ax.scatter(depths,g["obs"]),ax.set_xlabel("Depth below sensor shell"),ax.set_ylabel("Noise-whitened observability")))
    save("07_leadfield_coherence",lambda ax:(ax.imshow(g["coherence"],vmin=-1,vmax=1,cmap="coolwarm"),ax.set_title("Synthetic source coherence")))
    def spectrum(ax):
        for r in baseline:
            s = r["C_geometry"]
            ax.semilogy([s[f"singular_value_{k+1}"] for k in range(len(selected))],color="gray",alpha=.35)
        ax.semilogy([g["summary"][f"singular_value_{k+1}"] for k in range(len(selected))],marker="o",label="Synthetic MEG")
        ax.set_ylabel("Whitened C singular value"); ax.legend()
    save("08_Gaussian_synthetic_C_spectrum",spectrum)
    save("09_C_effective_rank",lambda ax:(ax.bar(range(len(comparisons)),[r["entropy_effective_rank"] for r in comparisons]),ax.set_ylabel("Entropy effective rank")))
    save("10_whitened_information_eigenvalues",lambda ax:(ax.semilogy([g["summary"][f"singular_value_{k+1}"]**2 for k in range(len(selected))],marker="o"),ax.set_ylabel("Eigenvalue of C.T R^-1 C")))
    if dynamic:
        save("11_dynamic_observability_spectrum",lambda ax:[ax.semilogy([r[key] for key in sorted(
            (k for k in r if k.startswith("eigenvalue_")),key=lambda k:int(k.split('_')[-1]))],alpha=.3)
            for r in dynamic if r["horizon"]==20])
    primary = next((r for r in truth if r["true_network_id"]==360100 and r["branch"]=="synthetic_meg_R0"),None)
    if primary is not None:
        for number,name,x in ((12,"true_smoother_vs_observability",g["obs"]),(13,"true_smoother_vs_depth",depths)):
            save(f"{number:02}_{name}",lambda ax,x=x:(ax.scatter(x,primary["per_source"]),ax.set_ylabel("True-smoother source correlation")))
    if fitted:
        for number,name,x in ((14,"fitted_vs_observability",g["obs"]),(15,"fitted_vs_coherence_exposure",exposure)):
            save(f"{number:02}_{name}",lambda ax,x=x:[ax.scatter(x,[v["correlation"] for v in r["source_recovery"]],alpha=.4) for r in fitted])
        refs = {r["meta"]["true_network_id"]:r for r in baseline}
        for number,name,key,metric in ((16,"latent_recovery","latent","global_correlation"),
            (17,"active_A_RMSE","A","active_RMSE"),(18,"AUPRC","A","AUPRC"),
            (19,"M2db_coverage","primary","active_marginal_coverage"),(20,"zSD","primary","active_zSD"),
            (21,"group_coverage","primary","active_group_coverage"),(22,"D2","primary","active_D2"),
            (23,"covariance_effective_rank","primary","effective_rank"),(24,"crosslag_correlation","primary","max_abs_correlation"),
            (25,"lambda_min_fraction","primary","lambda_min_fraction")):
            def draw(ax,key=key,metric=metric):
                for r in fitted:
                    ax.plot([0,1],[refs[r["meta"]["true_network_id"]][key][metric],r[key][metric]],marker="o")
                ax.set_xticks([0,1],["Gaussian","Synthetic MEG"]); ax.set_ylabel(metric)
            save(f"{number:02}_paired_{name}",draw)
        for number,key in ((26,"active_coefficient_RMSE"),(27,"group_D2"),(28,"TPR")):
            def draw(ax,key=key):
                frame = strata.loc[strata.quartile_metric=="o_edge_min"]
                for branch,group in frame.groupby("branch"):
                    means = group.groupby("observability_quartile")[key].mean()
                    ax.plot(means.index,means.values,marker="o",label=branch)
                ax.set_xlabel("Edge-observability quartile"); ax.set_ylabel(key); ax.legend(fontsize=7)
            save(f"{number:02}_quartile_{key}",draw)
    if (root/"R1_synthetic_noise.npy").exists():
        R1 = np.load(root/"R1_synthetic_noise.npy")
        correlation = R1/np.sqrt(np.outer(np.diag(R1),np.diag(R1)))
        def noise_correlation(ax):
            fig = ax.figure; fig.clear(); axes = fig.subplots(1,2)
            for target,matrix,label in zip(axes,(np.eye(len(R1)),correlation),("R0","R1")):
                target.imshow(matrix,vmin=-1,vmax=1,cmap="coolwarm"); target.set_title(label)
        save("29_R0_R1_sensor_correlations",noise_correlation)
        from src.ssm.synthetic_meg_geometry import geometry_summary
        s = geometry_summary(g["C"],R1)[0]
        save("30_R0_R1_whitened_C_spectrum",lambda ax:(
            ax.semilogy([g["summary"][f"singular_value_{k+1}"] for k in range(len(selected))],label="R0"),
            ax.semilogy([s[f"singular_value_{k+1}"] for k in range(len(selected))],label="R1"),ax.legend()))
