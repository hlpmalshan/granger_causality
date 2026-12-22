"""36C evidence tables and matplotlib diagnostics, including honest gated stops."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.stats.edge_uq_reporting import paired_network_bootstrap
from src.utils.edge_uq_experiment_support import atomic_csv, atomic_json

DECISION_FIELDS = """leadfield_asset_found leadfield_asset_tier leadfield_subject_or_dataset
leadfield_is_subject_specific leadfield_is_BEM leadfield_is_spherical_proxy sensor_type
n_candidate_sensors n_selected_sensors n_candidate_patches n_selected_patches C_rank
C_condition_number C_entropy_effective_rank C_stable_rank C_max_abs_coherence
C_median_abs_coherence selected_source_min_observability_percentile global_gain_matching_gamma
true_smoother_global_correlation true_smoother_median_source_correlation
true_smoother_q10_source_correlation static_geometry_gate_passed true_smoother_gate_passed
development_usability_gate_passed n_development_fits_completed n_confirmation_fits_completed
gaussian_median_latent_correlation leadfield_median_latent_correlation gaussian_active_A_RMSE
leadfield_active_A_RMSE gaussian_AUPRC leadfield_AUPRC gaussian_M2db_active_coverage
leadfield_M2db_active_coverage gaussian_M2db_zSD leadfield_M2db_zSD gaussian_active_group_coverage
leadfield_active_group_coverage gaussian_active_D2 leadfield_active_D2 gaussian_cov_effective_rank
leadfield_cov_effective_rank gaussian_max_crosslag_corr leadfield_max_crosslag_corr gaussian_zero_FPR
leadfield_zero_FPR gaussian_TPR leadfield_TPR observability_materially_affects_recovery
observability_materially_affects_UQ leadfield_joint_geometry_same_as_gaussian
leadfield_joint_geometry_worse leadfield_joint_geometry_better leadfield_positive_control_qualified
realistic_R_available realistic_R_pilot_completed realistic_R_materially_changes_results
primary_C_for_future_experiments primary_R_for_future_experiments ready_for_36D_covariance_repair
ready_for_Mx80_My100_scaleup recommended_next_experiment""".split()


def stop_report(root, decision, runtime, reason):
    root = Path(root)
    row = {k:None for k in DECISION_FIELDS}
    row.update(n_development_fits_completed=0,n_confirmation_fits_completed=0,
        leadfield_positive_control_qualified=False,ready_for_36D_covariance_repair=False,
        ready_for_Mx80_My100_scaleup=False,
        primary_C_for_future_experiments="Gaussian until leadfield geometry is qualified",
        primary_R_for_future_experiments="known isotropic R0 for controlled methodological work",
        recommended_next_experiment="Provide a validated local MEG forward model; resume 36C qualification")
    row.update(decision)
    row["experiment_status"] = "stopped_before_fitting"
    atomic_csv([row],root/"decision_summary.csv")
    atomic_csv(runtime,root/"runtime_summary.csv")
    atomic_json({"experiment":"36C","status":"stopped","reason":reason,**decision},root/"_STOPPED.json")
    (root/"asset_discovery_report.md").write_text("\n".join([
        "# Experiment 36C: asset discovery and gate status", "", reason, "",
        "No lead-field inference result is claimed. No Gaussian branch was refitted. "
        "No new latent networks, covariance repairs, LRVB or bootstrap refits were run. "
        "Completed 36A/B artifacts were preserved. Unknown scientific quantities are blank, not zero.", "",
        "Downloads are disabled by default. Discovery includes the repository, adjacent research folder, "
        "standard MNE caches, configured MNE/FreeSurfer locations, Documents, Downloads, and OneDrive. "
        "The manifest records missing roots, access errors, candidates, hashes, and validation failures. "
        "Absence is limited to the roots listed in that manifest.", "",
        "A physical forward must have documented real MEG sensors, cortical source geometry and forward physics. "
        "An undocumented gain matrix or a correlated synthetic matrix cannot qualify. MNE is optional until "
        "a FIF forward needs reading. No large data download or package installation was performed.", "",
        "Use --forward PATH --provenance PATH for a supplied forward/export. "
        "See experiments/experiment_36c_meg_leadfield_qualification.py --help and "
        "src/ssm/meg_leadfield_assets.py for the provenance and NPZ export schema. "
        "After a valid asset is available, the same command resumes the gated pipeline. "
        "Preflight revisions are archived before any numerical geometry is frozen.", "",
        "Decision:", "```json", json.dumps(row,indent=2), "```", ""]),encoding="utf8")
    print(f"36C stopped: {reason}\nReport: {root/'asset_discovery_report.md'}",flush=True)


def stratified_rows(analyses, geometry):
    obs, mu = geometry["obs"], geometry["coherence"]
    rows, edges = [], []
    for analysis in analyses:
        primary = analysis["evaluations"]["M2-A-db"]
        coeff = pd.DataFrame(primary["coefficient_details"])
        for group in primary["group_details"]:
            i,j = group["target"],group["source"]
            c = coeff.loc[(coeff.target==i)&(coeff.source==j)]
            point = analysis["point"][:,i,j]
            truth = analysis["truth"][:,i,j]
            edges.append({**analysis["meta"],"target":i,"source":j,"true_link":group["true_link"],
                "o_edge_min":float(min(obs[i],obs[j])),"o_edge_geom":float(np.sqrt(obs[i]*obs[j])),
                "coherence_edge":float(abs(mu[i,j])),"squared_error":float(np.mean((point-truth)**2)),
                "group_norm_squared_error":float((np.linalg.norm(point)-np.linalg.norm(truth))**2),
                "marginal_coverage":float(c.ci95_contains_true.mean()),"group_D2":group["mahalanobis_D2"],
                "detected":group["detected_alpha_0p05"]})
    frame = pd.DataFrame(edges)
    if frame.empty:
        return [],[]
    for metric in ("o_edge_min","o_edge_geom"):
        # Shared geometry-only bins across all networks and both branches.
        bins = np.unique(np.quantile(frame[metric],(0,.25,.5,.75,1)))
        frame["observability_quartile"] = np.searchsorted(bins[1:-1],frame[metric],side="left")+1
        for (n,branch,q),group in frame.groupby(["true_network_id","branch","observability_quartile"]):
            active,zero = group.loc[group.true_link],group.loc[~group.true_link]
            rows.append({"true_network_id":n,"branch":branch,"quartile_metric":metric,"observability_quartile":q,
                "n_active":len(active),"n_zero":len(zero),"active_coefficient_RMSE":float(np.sqrt(active.squared_error.mean())),
                "group_norm_RMSE":float(np.sqrt(active.group_norm_squared_error.mean())),
                "marginal_coverage":float(active.marginal_coverage.mean()),"group_D2":float(active.group_D2.mean()),
                "TPR":float(active.detected.mean()),"FPR":float(zero.detected.mean())})
    return rows,edges


def final_report(root,config,digest,geometry,baseline,fitted,truth,dynamic,dev_pass,noise_pilots,discovery_runtime):
    root = Path(root)
    valid = [r for r in fitted if not r.get("failed_fit")]
    all_analyses = baseline+valid
    for filename,key in (("latent_recovery_comparison","latent"),("A_recovery_comparison","A"),
                         ("B_recovery_comparison","B"),("Q_recovery_comparison","Q"),
                         ("network_recovery_comparison","A"),("C_geometry_summary","C_geometry")):
        rows = [r[key] for r in all_analyses]
        if key == "C_geometry":
            rows.append(geometry["summary"])
        atomic_csv(rows,root/(filename+".csv"))
    for filename,key in (("marginal_UQ_comparison","coefficient_calibration"),
                         ("edge_detection_comparison","edge_detection")):
        atomic_csv([v for r in all_analyses for method in r["evaluations"].values() for v in method[key]],root/(filename+".csv"))
    atomic_csv([v for r in all_analyses for v in r["geometry"]],root/"joint_covariance_geometry_comparison.csv")
    atomic_csv([v for r in all_analyses for v in r["source_recovery"]],root/"fitted_source_recovery.csv")
    atomic_csv([{"true_network_id":r["meta"]["true_network_id"],"branch":r["meta"]["branch"],"target":i,"source":j,
                 "alpha_mean":float(r["alpha"][i,j])} for r in all_analyses
                 for i in range(config["M_x"]) for j in range(config["M_x"]) if i!=j],root/"ARD_comparison.csv")
    strata,edges = stratified_rows(all_analyses,geometry)
    atomic_csv(strata,root/"observability_stratified_summary.csv")
    atomic_csv(edges,root/"observability_edge_details.csv")
    by_id = {r["meta"]["true_network_id"]:r for r in baseline}
    mappings = [("latent","global_correlation"),("latent","smoothed_state_MSE"),
        ("A","active_RMSE"),("A","zero_RMSE"),("A","AUPRC"),("primary","active_marginal_coverage"),
        ("primary","active_zSD"),("primary","active_group_coverage"),("primary","active_D2"),
        ("primary","zero_FPR"),("primary","TPR"),("primary","effective_rank"),
        ("primary","max_abs_correlation"),("primary","lambda_min_fraction")]
    paired = []
    for split in ("development","confirmation"):
        selected = sorted([r for r in valid if r["meta"]["split"]==split],key=lambda r:r["meta"]["true_network_id"])
        if not selected:
            continue
        for key,metric in mappings:
            paired.append({"split":split,**paired_network_bootstrap([r[key][metric] for r in selected],
                [by_id[r["meta"]["true_network_id"]][key][metric] for r in selected],metric,5000)})
        for method in ("M0-VB","M1-Louis"):
            def coverage(r):
                return next(v["coverage_95"] for v in r["evaluations"][method]["coefficient_calibration"]
                            if v["coefficient_type"]=="offdiag_nonzero")
            paired.append({"split":split,**paired_network_bootstrap([coverage(r) for r in selected],
                [coverage(by_id[r["meta"]["true_network_id"]]) for r in selected],method+"_active_coverage",5000)})
    atomic_csv(paired,root/"paired_gaussian_vs_leadfield.csv")
    runtime = discovery_runtime+truth["runtime"]+[v for r in fitted+noise_pilots for v in r.get("runtime",[])]
    atomic_csv(runtime,root/"runtime_summary.csv")
    d = {k:None for k in DECISION_FIELDS}
    p,s = geometry["provenance"],geometry["summary"]
    d.update(leadfield_asset_found=True,leadfield_asset_tier=p["tier"],leadfield_subject_or_dataset=p["dataset"],
        leadfield_is_subject_specific=p["subject_specific"],leadfield_is_BEM=p["forward_method"]=="BEM",
        leadfield_is_spherical_proxy=p["forward_method"]=="spherical",sensor_type=geometry["sensor_type"],
        n_candidate_sensors=geometry["n_candidate_sensors"],n_selected_sensors=len(geometry["sensors"]),
        n_candidate_patches=len(geometry["patches"]),n_selected_patches=len(geometry["selected"]),
        C_rank=s["rank"],C_condition_number=s["condition_number"],C_entropy_effective_rank=s["entropy_effective_rank"],
        C_stable_rank=s["stable_rank"],C_max_abs_coherence=s["max_abs_coherence"],C_median_abs_coherence=s["median_abs_coherence"],
        selected_source_min_observability_percentile=min(v["observability_percentile"] for v in geometry["selected"]),
        global_gain_matching_gamma=s["gamma"],static_geometry_gate_passed=s["static_geometry_gate_passed"],
        true_smoother_gate_passed=truth["gate_passed"],development_usability_gate_passed=dev_pass,
        n_development_fits_completed=sum(r["convergence"]["converged"] for r in fitted if r["meta"]["split"]=="development"),
        n_confirmation_fits_completed=sum(r["convergence"]["converged"] for r in fitted if r["meta"]["split"]=="confirmation"),
        **{"true_smoother_"+k:v for k,v in truth["metrics"].items() if k in ("global_correlation","median_source_correlation","q10_source_correlation")})
    confirmation = [r for r in valid if r["meta"]["split"]=="confirmation"]
    # Report confirmation if reached; otherwise development, with scope explicit.
    subset = confirmation if confirmation else valid
    d["comparison_scope"] = "confirmation" if confirmation else "development_only"
    for label,analyses in (("gaussian",[by_id[r["meta"]["true_network_id"]] for r in subset]),("leadfield",subset)):
        if not analyses:
            continue
        d[label+"_median_latent_correlation"] = float(np.median([r["latent"]["global_correlation"] for r in analyses]))
        for suffix,key,metric in (("active_A_RMSE","A","active_RMSE"),("AUPRC","A","AUPRC"),
            ("M2db_active_coverage","primary","active_marginal_coverage"),("M2db_zSD","primary","active_zSD"),
            ("active_group_coverage","primary","active_group_coverage"),("active_D2","primary","active_D2"),
            ("cov_effective_rank","primary","effective_rank"),("max_crosslag_corr","primary","max_abs_correlation"),
            ("zero_FPR","primary","zero_FPR"),("TPR","primary","TPR")):
            d[label+"_"+suffix] = float(np.mean([r[key][metric] for r in analyses]))
    geometry_changes = []
    for metric,direction in (("effective_rank",1),("lambda_min_fraction",1),("max_abs_correlation",-1)):
        geometry_changes.append(direction*np.median([r["primary"][metric]-by_id[r["meta"]["true_network_id"]]["primary"][metric] for r in subset]))
    for metric,target in (("active_D2",5),("active_group_coverage",.95)):
        geometry_changes.append(np.median([abs(by_id[r["meta"]["true_network_id"]]["primary"][metric]-target)
                    -abs(r["primary"][metric]-target) for r in subset]))
    if subset:
        d.update(leadfield_joint_geometry_better=bool(all(v>1e-12 for v in geometry_changes)),
                 leadfield_joint_geometry_worse=bool(all(v< -1e-12 for v in geometry_changes)),
                 leadfield_joint_geometry_same_as_gaussian=bool(all(abs(v)<=1e-12 for v in geometry_changes)))
    d["joint_geometry_flag_definition"] = "all five median paired directions concordant; exact equality only for same; mixed leaves all false; descriptive, not a materiality test"
    limits = config.get("confirmation_recovery_limits")
    catastrophic_pass = False
    if limits and len(confirmation)>=2:
        refs = [by_id[r["meta"]["true_network_id"]] for r in confirmation]
        catastrophic_pass = bool(np.median([r["latent"]["global_correlation"] for r in confirmation]) >= limits["latent_correlation"]
            and np.median([r["A"]["active_RMSE"] for r in confirmation]) <= limits["relative_recovery_error"]*np.median([r["A"]["active_RMSE"] for r in refs])
            and np.median([r["A"]["A_offdiag_relative_frobenius_error"] for r in confirmation]) <= limits["relative_recovery_error"]*np.median([r["A"]["A_offdiag_relative_frobenius_error"] for r in refs]))
    qualified = bool(s["static_geometry_gate_passed"] and truth["gate_passed"] and dev_pass and len(confirmation)>=2
        and catastrophic_pass and all(r["primary"]["M2_finite"] and r["primary"]["M2_usable_fraction"]==1 for r in confirmation))
    noise_valid = [r for r in noise_pilots if not r.get("failed_fit")]
    d.update(leadfield_positive_control_qualified=qualified,realistic_R_available=(root/"R_realistic.npy").exists(),
        realistic_R_pilot_completed=len(noise_valid)==2,ready_for_36D_covariance_repair=qualified,
        ready_for_Mx80_My100_scaleup=False,primary_C_for_future_experiments="leadfield_positive_control" if qualified else "Gaussian until leadfield geometry is redesigned",
        primary_R_for_future_experiments="leadfield C + R0; R1 materiality undecided" if noise_valid else "known isotropic R0 for controlled methodological work",
        recommended_next_experiment="36D: diagnose and repair joint information geometry under qualified leadfield C" if qualified else "Resolve failed 36C qualification gates before covariance repair",
        materiality_flags_unassessed_reason="No effect-size criterion was specified; paired effects and observability strata are reported without inventing a materiality cutoff")
    atomic_csv([d],root/"decision_summary.csv")
    plots(root,geometry,all_analyses,truth,dynamic,pd.DataFrame(strata))
    report = ["# Experiment 36C: MEG observation-model qualification","",
        "The Gaussian branch was reused. Six original latent networks and their original sensor-noise "
        "realizations define the paired primary C-only comparison. No covariance repair, LRVB, large bootstrap, "
        "or dimensional scale-up was performed.","","## Decision","","```json",json.dumps(d,indent=2),"```","",
        "Unknown materiality flags are unassessed, not evidence of no effect. Paired bootstrap resampling uses "
        "networks as units, with development and confirmation reported separately. With only three networks per "
        "split, bootstrap intervals are descriptive.","",
        "Sensor selection uses physical positions; patch selection uses position, hemisphere and "
        "noise-whitened lead-field coherence only. No per-column normalization was performed. One global "
        "gain scalar was frozen from development Gaussian C matrices.","",
        "See the CSV comparisons for VB, Louis and M2-A-db marginal UQ, joint eigengeometry, parameter recovery, "
        "observability strata, and edge FPR/TPR. A successful observation model need not solve the 36B joint "
        "covariance problem.",""]
    (root/"execution_report.md").write_text("\n".join(report),encoding="utf8")
    if not dev_pass:
        atomic_json({"experiment":"36C","status":"stopped","reason":"development_usability_gate_failed"},root/"_STOPPED.json")


def plots(root,geometry,analyses,truth,dynamic,strata):
    output = root/"plots"
    output.mkdir(exist_ok=True)
    def save(name,draw):
        fig,ax = plt.subplots(figsize=(7,4.5))
        draw(ax)
        fig.tight_layout()
        fig.savefig(output/(name+".png"),dpi=150)
        plt.close(fig)
    sensors,patches = pd.DataFrame(geometry["sensors"]),pd.DataFrame(geometry["selected"])
    save("01_selected_sensor_geometry",lambda ax:(ax.scatter(sensors.x_m,sensors.y_m),ax.set_xlabel("Sensor x (m)"),ax.set_ylabel("Sensor y (m)")))
    save("02_patch_centroids",lambda ax:(ax.scatter(patches.x_m,patches.y_m,c=(patches.hemisphere=="rh").astype(int)),ax.set_xlabel("Source x (m)"),ax.set_ylabel("Source y (m)")))
    save("03_column_norms",lambda ax:ax.bar(range(len(patches)),np.linalg.norm(geometry["C"],axis=0)))
    save("04_source_observability",lambda ax:ax.bar(range(len(patches)),geometry["obs"]))
    save("05_leadfield_coherence",lambda ax:ax.imshow(geometry["coherence"],vmin=-1,vmax=1,cmap="coolwarm"))
    def spectrum(ax):
        for r in analyses:
            s = r["C_geometry"]
            ax.plot(range(1,geometry["C"].shape[1]+1),[s[f"singular_value_{k+1}"] for k in range(geometry["C"].shape[1])],
                    alpha=.4,label=r["meta"]["branch"])
        ax.set_ylabel("Whitened C singular value")
    save("06_C_singular_spectrum",spectrum)
    save("07_C_effective_rank",lambda ax:ax.bar(range(len(analyses)),[r["C_geometry"]["entropy_effective_rank"] for r in analyses]))
    save("08_dynamic_observability",lambda ax:[ax.semilogy([r[f"eigenvalue_{k+1}"] for k in range(len([key for key in r if key.startswith('eigenvalue_')]))],alpha=.3)
        for r in dynamic if r["horizon"]==20])
    save("09_true_smoother_recovery",lambda ax:(ax.scatter(geometry["obs"],truth["per_source"]),ax.set_xlabel("Observability"),ax.set_ylabel("True-smoother source correlation")))
    lead = [r for r in analyses if r["meta"]["branch"]=="leadfield_R0"]
    for number,name,x in ((10,"fitted_source_recovery",geometry["obs"]),(11,"coherence_exposure",patches.coherence_exposure)):
        save(f"{number:02}_{name}",lambda ax,x=x:[ax.scatter(x,[v["correlation"] for v in r["source_recovery"]],alpha=.4) for r in lead])
    baseline = {r["meta"]["true_network_id"]:r for r in analyses if r["meta"]["branch"]=="gaussian_R0"}
    for number,name,key,metric in ((12,"latent_correlation","latent","global_correlation"),
        (13,"active_A_RMSE","A","active_RMSE"),(14,"zero_A_RMSE","A","zero_RMSE"),
        (15,"AUPRC","A","AUPRC"),(16,"active_coverage","primary","active_marginal_coverage"),
        (17,"zSD","primary","active_zSD"),(18,"group_coverage","primary","active_group_coverage"),
        (19,"D2","primary","active_D2"),(20,"covariance_rank","primary","effective_rank"),
        (21,"crosslag_correlation","primary","max_abs_correlation"),(22,"lambda_min_fraction","primary","lambda_min_fraction")):
        def draw(ax,key=key,metric=metric):
            for r in lead:
                reference = baseline[r["meta"]["true_network_id"]]
                ax.plot([0,1],[reference[key][metric],r[key][metric]],marker="o")
            ax.set_xticks([0,1],["Gaussian","Lead field"])
            ax.set_ylabel(metric)
        save(f"{number:02}_paired_{name}",draw)
    for number,key in ((23,"active_coefficient_RMSE"),(24,"group_D2"),(25,"TPR")):
        def draw(ax,key=key):
            if not strata.empty:
                f = strata.loc[strata.quartile_metric=="o_edge_min"]
                for branch,group in f.groupby("branch"):
                    means = group.groupby("observability_quartile")[key].mean()
                    ax.plot(means.index,means.values,marker="o",label=branch)
                ax.legend(fontsize=7)
            ax.set_xlabel("Minimum edge-observability quartile")
            ax.set_ylabel(key)
        save(f"{number:02}_observability_{key}",draw)
    noise = root/"R_realistic_diagnostics.csv"
    if noise.exists():
        record = pd.read_csv(noise).iloc[0]
        save("26_R0_R1_whitened_spectrum",lambda ax:(
            ax.plot([geometry["summary"][f"singular_value_{k+1}"] for k in range(20)],label="R0"),
            ax.plot([record[f"singular_value_{k+1}"] for k in range(20)],label="R1"),ax.legend()))
