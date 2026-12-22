"""Network-balanced 36D tables and plots; plots read saved CSVs only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.stats.edge_uq_reporting import paired_network_bootstrap, correlation
from src.stats.joint_edge_diagnosis_workflow import promising
from src.utils.edge_uq_experiment_support import atomic_csv, atomic_json


def flatten(primary, key):
    return [row for pack in primary for row in pack.get(key,[])]


def evaluation_rows(packs, key):
    return [row for pack in packs for result in pack["evaluations"].values() for row in result[key]]


def aggregate(frame, keys):
    """Input rows are one network each; no edge-level pseudo-replication."""
    if frame.empty:
        return frame
    numeric = [k for k in frame.select_dtypes(include="number").columns
               if k not in keys+["true_network_id","target","source","lag","replicate_id"]]
    grouped = frame.groupby(keys,dropna=False)
    result = grouped[numeric].mean().reset_index()
    result["n_networks"] = grouped.true_network_id.nunique().to_numpy()
    return result


def decisions(config, primary, secondary, louis, status, audit):
    metrics = pd.DataFrame(flatten(primary,"metrics"))
    rows = flatten(primary,"rows") or audit
    validations = [row["validation"] for row in rows]
    curvature = [v for row in rows for v in row["curvature"]]
    gradients = [v for row in rows for v in row["gradient"]]
    profiles = [v for row in rows for v in row["profiles"]]
    all_primary = len(primary) == sum(s["usable"] for s in config["sources"])
    validated = bool(validations and all(v["valid"] for v in validations))
    gradient_pass = bool(gradients and all(v["stable_gradient"] for v in gradients))
    profile_checks = [v for v in curvature if v.get("profile_tangent")]
    profile_pass = bool(profile_checks and all(v["stable_curvature"] for v in profile_checks)
                        and profiles and all(v["status"] == "success" for v in profiles))
    decision = {"experiment_status":status,"primary_HFD_validation_pass":validated if rows else None,
        "score_gradient_validation_pass":gradient_pass if gradients else None,
        "profile_geometry_validation_pass":profile_pass if profile_checks else None,
        "primary_completed":all_primary,"excluded_confirmation_network_ids":";".join(
            str(s["true_network_id"]) for s in config["sources"] if not s["usable"]),
        "louis50_to_HFD_error":None,"louis200_to_HFD_error":None,"louis500_to_HFD_error":None,
        "louis_converges_toward_HFD":None,"finite_FFBS_problem_supported":None,
        "observed_information_problem_supported":None,"profile_projection_problem_supported":None,
        "HFD_method_qualified":None,"ready_for_prospective_scaleup":False,
        "baseline_B_error":None,"ridge_B_error":None,"baseline_Q_error":None,"strong_shrink_Q_error":None,
        "B_regularization_helpful":None,"Q_stronger_shrinkage_helpful":None,"combined_BQ_helpful":None,
        "recommended_BQ_configuration_next_experiment":None,
        "recommended_next_experiment":"Complete 36D numerical validation and frozen primary analysis"}
    for split in ("development","confirmation"):
        for label,method in (("old_M2","M2-A-db"),("HFD","M2-HFD-db")):
            for metric in ("active_marginal_coverage","active_group_coverage","active_D2","zero_FPR","TPR"):
                value = None
                if not metrics.empty:
                    part = metrics.loc[(metrics.split == split)&(metrics.covariance_estimator == method)]
                    if not part.empty:
                        value = float(part[metric].mean())
                decision[f"{split}_{label}_{metric}"] = value
                if split == "confirmation":
                    decision[f"{label}_{metric}"] = value
    if louis:
        frame = pd.DataFrame(louis)
        # First average edges within network, then give each network equal weight.
        mean = frame.groupby(["true_network_id","FFBS_samples"]).relative_Frobenius_difference.mean().groupby("FFBS_samples").mean()
        for k in (50,200,500):
            decision[f"louis{k}_to_HFD_error"] = float(mean[k])
        trend = bool(mean[500] < mean[200] < mean[50])
        decision.update(louis_converges_toward_HFD=trend,finite_FFBS_problem_supported=trend,
            FFBS_interpretation="monotone diagnostic error trend; three K values cannot establish a limiting identity")
    if validated and rows:
        old_full = [v for row in rows for v in row["eigengeometry"] if v["covariance_estimator"] == "M2-A-db"]
        new_full = [v for row in rows for v in row["eigengeometry"] if v["covariance_estimator"] == "M2-HFD-db"]
        usable = [p for p in profiles if p["status"] == "success"]
        decision["observed_information_problem_supported"] = bool(any(
            a["minimum_eigenvalue"] < 0 < b["minimum_eigenvalue"] for a,b in zip(old_full,new_full)) or any(
            p.get("raw_group_old_min_eigenvalue",np.nan) < 0 < p.get("raw_group_HFD_min_eigenvalue",np.nan) for p in usable))
        decision["profile_projection_problem_supported"] = bool(any(
            p.get("old_profile_eigenvalue_5",np.nan) < 0 < p.get("profile_eigenvalue_5",np.nan) for p in usable))
    if all_primary:
        passes = []
        for split in ("development","confirmation"):
            part = metrics.loc[metrics.split == split]
            new = part.loc[part.covariance_estimator == "M2-HFD-db"].sort_values("true_network_id").to_dict("records")
            old = part.loc[part.covariance_estimator == "M2-A-db"].sort_values("true_network_id").to_dict("records")
            rates = bool(new and np.mean([r["TPR"] for r in new]) >= np.mean([r["TPR"] for r in old])-.10)
            improved = bool(new and np.mean([r["active_group_coverage"] for r in new]) > np.mean([r["active_group_coverage"] for r in old])
                and abs(np.mean([r["active_D2"] for r in new])-5) < abs(np.mean([r["active_D2"] for r in old])-5))
            eligible = bool(new and promising(new,old))
            decision[split+"_joint_eligibility_pass"] = eligible
            decision[split+"_TPR_preserved"] = rates
            decision[split+"_group_calibration_improved"] = improved
            passes.append(eligible and rates and improved)
        decision["HFD_method_qualified"] = bool(validated and gradient_pass and profile_pass and all(passes))
        decision["ready_for_prospective_scaleup"] = decision["HFD_method_qualified"]
        decision["recommended_next_experiment"] = (
            "Prospectively validate frozen HFD inference at larger dimension; retain baseline B/Q unless separately validated"
            if decision["HFD_method_qualified"] else
            "Investigate local nuisance scope / estimator-score geometry; do not scale up or change observation geometry")
    if secondary:
        rec = pd.DataFrame([s["recovery"] for s in secondary])
        expected = len(config["development_network_ids"])
        complete = all(len(rec.loc[rec.branch == b]) == expected for b in config["BQ_branches"])
        means = rec.groupby("branch").mean(numeric_only=True)
        for field,branch,metric in (("baseline_B_error","BQ-BASE","B_relative_error"),
                ("ridge_B_error","BQ-BRIDGE","B_relative_error"),("baseline_Q_error","BQ-BASE","Q_relative_error"),
                ("strong_shrink_Q_error","BQ-QSTRONG","Q_relative_error")):
            if branch in means.index:
                decision[field] = float(means.loc[branch,metric])
        if complete:
            base = means.loc["BQ-BASE"]
            candidates = []
            for field,branch in (("B_regularization_helpful","BQ-BRIDGE"),("Q_stronger_shrinkage_helpful","BQ-QSTRONG"),("combined_BQ_helpful","BQ-BOTH")):
                a = means.loc[branch]
                gain_B = a.B_relative_error <= .75*base.B_relative_error
                gain_Q = a.Q_relative_error <= .75*base.Q_relative_error
                recovery_safe = (a.active_RMSE <= 1.25*base.active_RMSE and a.A_offdiag_relative_frobenius_error <= 1.25*base.A_offdiag_relative_frobenius_error
                    and a.smoothed_state_correlation >= base.smoothed_state_correlation-.10 and a.AUPRC >= base.AUPRC-.10
                    and a.smoothed_state_MSE <= 1.25*base.smoothed_state_MSE
                    and a.relative_spectral_score_error <= 1.25*base.relative_spectral_score_error
                    and a.spectral_AUPRC >= base.spectral_AUPRC-.10)
                panels = [s["panel"] for s in secondary if s["recovery"]["branch"] == branch and s["panel"]]
                baseline_panels = [s["panel"] for s in secondary if s["recovery"]["branch"] == "BQ-BASE" and s["panel"]]
                uq_safe = None
                if len(panels) == len(baseline_panels) == len(config["secondary_panel_network_ids"]):
                    aa = [r for p in panels for r in p["metrics"] if r["covariance_estimator"] == "M2-HFD-db"]
                    bb = [r for p in baseline_panels for r in p["metrics"] if r["covariance_estimator"] == "M2-HFD-db"]
                    uq_safe = bool(all(np.isfinite(r["active_D2"]) for r in aa)
                        and np.mean([r["zero_FPR"] for r in aa]) <= np.mean([r["zero_FPR"] for r in bb])+.10
                        and np.mean([r["TPR"] for r in aa]) >= np.mean([r["TPR"] for r in bb])-.10
                        and np.mean([r["active_marginal_coverage"] for r in aa]) >= np.mean([r["active_marginal_coverage"] for r in bb])-.10
                        and np.mean([r["active_group_coverage"] for r in aa]) >= np.mean([r["active_group_coverage"] for r in bb])-.10
                        and abs(np.mean([r["active_D2"] for r in aa])-5) <= 1.25*abs(np.mean([r["active_D2"] for r in bb])-5)
                        and abs(np.mean([r["active_zSD"] for r in aa])-1) <= 1.25*abs(np.mean([r["active_zSD"] for r in bb])-1))
                converged = bool(rec.loc[rec.branch == branch,"converged"].all())
                helpful = (gain_B if branch == "BQ-BRIDGE" else gain_Q if branch == "BQ-QSTRONG" else gain_B or gain_Q)
                decision[field] = bool(helpful and recovery_safe and uq_safe and converged) if uq_safe is not None else None
                if decision[field]:
                    candidates.append((a.B_relative_error/base.B_relative_error+a.Q_relative_error/base.Q_relative_error,branch))
            if candidates:
                decision["recommended_BQ_configuration_next_experiment"] = min(candidates)[1]
                decision["recommended_next_experiment"] = "Prospectively validate the development B/Q candidate with frozen HFD; primary 36D estimator remains unchanged"
    return decision


def finish(root, config, primary, secondary, louis, status, audit=()):
    root = Path(root)
    rows = flatten(primary,"rows") or list(audit)
    curvature = [{k:v for k,v in r.items() if k != "runtime"} for row in rows for r in row["curvature"]]
    gradient = [{k:v for k,v in r.items() if k != "runtime"} for row in rows for r in row["gradient"]]
    tables = {"score_gradient_validation":gradient,"observed_information_validation":curvature,
        "row_information_validation":[row["validation"] for row in rows],
        "observed_information_eigengeometry":[r for row in rows for r in row["eigengeometry"]],
        "profile_information_comparison":[r for row in rows for r in row["profiles"]],
        "louis_ffbs_convergence":louis,"covariance_eigendirection_details":flatten(primary,"geometry"),
        "network_method_metrics":flatten(primary,"metrics"),
        "BQ_ablation_summary":[s["recovery"] for s in secondary],
        "B_recovery_summary":[s["recovery"] for s in secondary],"Q_recovery_summary":[s["recovery"] for s in secondary],
        "parameter_recovery_summary":[{**p["baseline_summary"]["A"],**p["baseline_summary"]["B"],
            **p["baseline_summary"]["Q"],**p["baseline_summary"]["latent"],"branch":"PRIMARY"} for p in primary]+[s["recovery"] for s in secondary],
        "BQ_panel_information_validation":[r["validation"] for s in secondary for r in s["rows"]],
        "BQ_panel_method_metrics":[r for s in secondary if s["panel"] for r in s["panel"]["metrics"]],
        "BQ_panel_covariance_geometry":[r for s in secondary if s["panel"] for r in s["panel"]["geometry"]]}
    for key in ("coefficient_details","group_details","coefficient_calibration","group_calibration","edge_detection"):
        tables[key] = evaluation_rows(primary,key)
    for name,value in tables.items():
        atomic_csv(value,root/(name+".csv"))
    for target,source,extra in (("marginal_uq_comparison","coefficient_calibration",["coefficient_type"]),
        ("group_calibration_summary","group_calibration",["edge_group_type"]),
        ("edge_detection_summary","edge_detection",[])):
        atomic_csv(aggregate(pd.DataFrame(tables[source]),["split","covariance_estimator"]+extra),root/(target+".csv"))
    geometry = pd.DataFrame(tables["covariance_eigendirection_details"])
    if not geometry.empty:
        valid = geometry.loc[geometry.usable == True]
        network_geometry = valid.groupby(["split","covariance_estimator","true_network_id","true_link"]).mean(numeric_only=True).reset_index()
        atomic_csv(aggregate(network_geometry,["split","covariance_estimator","true_link"]),root/"covariance_eigendirection_summary.csv")
    else:
        atomic_csv([],root/"covariance_eigendirection_summary.csv")
    metrics = pd.DataFrame(tables["network_method_metrics"])
    boot = []
    if not metrics.empty:
        for split,part in metrics.groupby("split"):
            old = part.loc[part.covariance_estimator == "M2-A-db"].set_index("true_network_id").sort_index()
            new = part.loc[part.covariance_estimator == "M2-HFD-db"].set_index("true_network_id").reindex(old.index)
            for metric in ("active_marginal_coverage","active_zSD","active_group_coverage","active_D2","zero_FPR","TPR"):
                boot.append({"split":split,**paired_network_bootstrap(new[metric].to_numpy(),old[metric].to_numpy(),metric,config["network_bootstrap_resamples"])})
    atomic_csv(boot,root/"paired_network_bootstrap.csv")
    runtime = []
    for pack in primary:
        n = pack["meta"]["true_network_id"]
        runtime.extend({**r,"true_network_id":n,"time_origin":"reused_36C_base_fit"} for r in pack["base_runtime"])
        runtime.append(pack["old_runtime"])
        duration = 0.
        for row in pack["rows"]:
            seconds = sum(r["wall_seconds"] for r in row["runtime"])
            duration += seconds
            runtime.extend({**r,"true_network_id":n,"branch":"PRIMARY"} for r in row["runtime"])
            runtime.append({"operation":"HFD_local_row","true_network_id":n,"target":row["target"],"wall_seconds":seconds,
                            "accounting":"sum of direction work; concurrency excluded"})
        runtime.append({"operation":"HFD_complete_network","true_network_id":n,"wall_seconds":duration,
                        "accounting":"sum of row work, not elapsed parallel wall clock"})
        if "network_elapsed_this_invocation_seconds" in pack:
            runtime.append({"operation":"HFD_network_elapsed_this_invocation","true_network_id":n,
                "wall_seconds":pack["network_elapsed_this_invocation_seconds"],
                "accounting":"actual elapsed final invocation; earlier audit/checkpoint work excluded"})
    for s in secondary:
        runtime.extend(s["runtime"])
        if s["recovery"]["branch"] != "BQ-BASE":
            runtime.extend({**r,"true_network_id":s["recovery"]["true_network_id"],"branch":s["recovery"]["branch"]}
                           for row in s["rows"] for r in row["runtime"])
    for n in {r["true_network_id"] for r in louis}:
        for k in (50,200,500):
            record = next(r for r in louis if r["true_network_id"] == n and r["FFBS_samples"] == k)
            runtime.append({"operation":"Louis_MC_diagnostic","true_network_id":n,"FFBS_samples":k,"wall_seconds":record["runtime_seconds"]})
    atomic_csv(runtime,root/"runtime_summary.csv")
    directions = [r["wall_seconds"] for r in runtime if r["operation"] == "HFD_direction" and r.get("branch") == "PRIMARY"]
    projections = []
    if directions:
        base_seconds = float(np.mean(directions))
        # Declare both models of scaling; neither is a measured large-network cost.
        for power in (1,3):
            projections.append({"M_x":80,"M_y":100,"p":5,"run":False,"assumed_direction_cost_dimension_power":power,
                "projected_network_seconds_two_eps":80*400*2*base_seconds*4**power,
                "measured_20_source_direction_seconds":base_seconds,"label":"unvalidated extrapolation; filter/smoother dimensions and memory may dominate"})
    atomic_csv(projections,root/"scaleup_cost_projection.csv")
    # Continuous observability association, with networks retained as independent units.
    observation = []
    from src.stats.observed_information_workflow import SOURCE
    selected = pd.read_csv(SOURCE/"selected_source_geometry.csv")
    if not geometry.empty:
        obs = dict(zip(selected.latent_source,selected.observability))
        for (split,n,method),part in geometry.groupby(["split","true_network_id","covariance_estimator"]):
            usable = part.loc[(part.true_link == True)&(part.usable == True)]
            if not usable.empty and "D2" in usable:
                observation.append({"split":split,"true_network_id":n,"covariance_estimator":method,
                    "source_observability_vs_D2_Spearman":correlation(usable.source.map(obs),usable.D2,True),
                    "target_observability_vs_D2_Spearman":correlation(usable.target.map(obs),usable.D2,True),
                    "source_observability_vs_A_error_Spearman":correlation(usable.source.map(obs),usable.A_group_RMSE,True)
                        if "A_group_RMSE" in usable else np.nan,
                    "interpretation":"descriptive within-network association; no pooled-edge significance"})
    atomic_csv(observation,root/"observability_associations.csv")
    decision = decisions(config,primary,secondary,louis,status,list(audit))
    atomic_csv([decision],root/"decision_summary.csv")
    atomic_json({"stage":status,"primary_networks_completed":len(primary),"BQ_network_branches_completed":len(secondary),
                 "Louis_panel_rows_completed":len(louis)},root/"progress.json")
    write_report(root,decision)
    if status in ("completed","primary_completed") or status.startswith("stopped"):
        plots(root)


def write_report(root, decision):
    def value(key):
        v = decision.get(key)
        return "unassessed" if v is None else str(v)
    answers = [
        ("A. Independent curvature",f"HFD validation: {value('primary_HFD_validation_pass')}; score gradient: {value('score_gradient_validation_pass')}. Errors at all three steps are retained in the validation CSVs."),
        ("B. Old narrow/negative directions",f"Observed-information discrepancy supported: {value('observed_information_problem_supported')}. Raw eigenvalues are retained without an information floor."),
        ("C. Nuisance profiling",f"Independent profile-tangent validation: {value('profile_geometry_validation_pass')}; old projection discrepancy supported: {value('profile_projection_problem_supported')}. All 95 nuisance A coordinates use new HFD blocks."),
        ("D. FFBS sample size",f"Louis K=50/200/500 error trend: {value('louis_converges_toward_HFD')}. Common seeds are deterministic but sample sets are not nested. A monotone three-point trend does not prove asymptotic equivalence."),
        ("E. Active group calibration",f"Confirmation group coverage old/HFD: {value('old_M2_active_group_coverage')} / {value('HFD_active_group_coverage')}; mean D2: {value('old_M2_active_D2')} / {value('HFD_active_D2')}."),
        ("F. Null error control",f"Confirmation FPR old/HFD: {value('old_M2_zero_FPR')} / {value('HFD_zero_FPR')}. Failed edges stay in the historical coverage/detection denominators."),
        ("G. Marginal calibration",f"Confirmation active marginal coverage old/HFD: {value('old_M2_active_marginal_coverage')} / {value('HFD_active_marginal_coverage')}. The joint eligibility rule also checks z SD and interval width."),
        ("H. Observability", "See observability_associations.csv for within-network source/target observability versus D2. These continuous descriptive associations do not establish causation."),
        ("I. Historical B ridge",f"Development B regularization helpful: {value('B_regularization_helpful')}. Exact historical ridge scaling is used."),
        ("J. Historical Q shrinkage",f"Development stronger shrinkage helpful: {value('Q_stronger_shrinkage_helpful')}. The scalar target, damping 0.5, and A-posterior contribution are unchanged."),
        ("K. Secondary guardrails",f"Combined B/Q helpful: {value('combined_BQ_helpful')}. Recovery, likelihood, convergence, spectral GC and fixed-panel uncertainty are reported separately; no secondary fit enters primary confirmation."),
        ("L. Next experiment",value('recommended_next_experiment'))]
    text = ["# Experiment 36D execution report", "",f"Execution status: {decision['experiment_status']}.","",
        "Primary inference reuses the exact completed 36C synthetic-MEG C, isotropic R=0.6I, observations and fitted point estimates. The saved M2-A-db center is retained. Only the local A-row information and its consistent profile projection change.","",
        "The development numerical gate precedes full-network calculations. Each full row is checked at 1e-4 and 3e-5; audit rows also use 3e-4. Scalar innovations likelihood checks are independent of score differentiation. The asymmetry budget comes from measured adjacent-step variation and floating-point roundoff.","",
        "Network 360107 is excluded because it failed the unchanged 36C convergence rule at 1200 iterations. Confirmation has only two independent usable networks; paired bootstrap intervals with two units have limited resolution. Development and confirmation remain separate.","",
        "Secondary B/Q variants start cold and use the canonical historical estimator. The reused BQ-BASE is not refitted. HFD diagnostics use the exact eight-edge 36B panel on development networks 360100/360101. No estimator is promoted into primary confirmation.",""]
    config = json.loads((root/"experiment_config.json").read_text()) if (root/"experiment_config.json").exists() else {}
    if config.get("precision_lineage"):
        text.extend(["This precision continuation preserves the original stopped run. Raw HFD directions, Louis information and passing scalar audits are reused with configuration validation. Failed or previously unrun scalar checks use accurately summed per-time Gaussian likelihood differences from the same canonical filter. All step sizes and validation thresholds remain frozen.",""])
    for label,answer in answers:
        text.extend([f"**{label}.** {answer}",""])
    text.extend(["Decision flags are descriptive evidence under the frozen criteria, not mechanism proofs. Optional diagnostics remain unassessed until run. CPU timings, process-lifetime peak memory and assumption-labeled scale-up extrapolations are saved separately. No large-network experiment is run.",""])
    (root/"execution_report.md").write_text("\n".join(text),encoding="utf8")


def plots(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = root/"plots"; folder.mkdir(exist_ok=True)
    specs = [
        ("observed_information_eigengeometry","minimum_eigenvalue","covariance_estimator","old_vs_HFD_full_eigenvalues"),
        ("profile_information_comparison","profile_eigenvalue_5","branch","old_vs_HFD_profile_eigenvalues"),
        ("covariance_eigendirection_details","eigen_fraction_5","covariance_estimator","normalized_covariance_eigenvalues"),
        ("group_details","mahalanobis_D2","covariance_estimator","D2_distributions"),
        ("group_calibration_summary","group_coverage_95","covariance_estimator","active_group_coverage"),
        ("edge_detection_summary","fpr","covariance_estimator","zero_edge_FPR"),
        ("coefficient_details","standardized_error","covariance_estimator","standardized_errors"),
        ("covariance_eigendirection_details","D2_fraction_smallest","covariance_estimator","narrow_D2_contribution"),
        ("louis_ffbs_convergence","relative_Frobenius_difference","FFBS_samples","Louis_MC_convergence"),
        ("B_recovery_summary","B_relative_error","branch","BQ_B_error"),
        ("Q_recovery_summary","Q_relative_error","branch","BQ_Q_error"),
        ("BQ_ablation_summary","active_RMSE","branch","BQ_A_guardrail")]
    for table,metric,label,name in specs:
        frame = pd.read_csv(root/(table+".csv"))
        fig,ax = plt.subplots(figsize=(8,4))
        if metric in frame and label in frame:
            if "coefficient_type" in frame:
                frame = frame.loc[frame.coefficient_type == "offdiag_nonzero"]
            if "edge_group_type" in frame:
                frame = frame.loc[frame.edge_group_type == "true_edge_group"]
            if "true_link" in frame:
                frame = frame.loc[frame.true_link == True]
            if "split" in frame:
                frame = frame.copy()
                frame["plot_label"] = frame["split"].astype(str)+" / "+frame[label].astype(str)
                label = "plot_label"
            if name == "old_vs_HFD_profile_eigenvalues" and "old_profile_eigenvalue_5" in frame:
                good = frame[[metric,"old_profile_eigenvalue_5"]].dropna()
                ax.scatter(good.old_profile_eigenvalue_5,good[metric],s=8)
                ax.set_xlabel("Old Louis profile minimum eigenvalue")
            elif name in ("D2_distributions","standardized_errors"):
                for key,part in frame.groupby(label):
                    values = part[metric].replace([np.inf,-np.inf],np.nan).dropna()
                    if len(values):
                        ax.hist(values,bins=40,histtype="step",density=True,label=str(key))
                ax.legend(fontsize=7)
            else:
                # Summaries in plots give each network equal weight where available.
                keys = [label]+(["true_network_id"] if "true_network_id" in frame else [])
                values = frame.groupby(keys)[metric].mean().groupby(level=0).mean()
                ax.bar([str(k) for k in values.index],values.values)
                ax.tick_params(axis="x",labelrotation=25)
            ax.set_ylabel(metric)
        else:
            ax.text(.5,.5,"Unassessed: stage has no completed results",ha="center",va="center",transform=ax.transAxes)
        ax.set_title(name.replace("_"," ")); fig.tight_layout()
        fig.savefig(folder/(name+".png"),dpi=140); plt.close(fig)
    # Full spectra, rather than only an extreme eigenvalue. Each curve averages
    # edges within network first; development and confirmation get separate axes.
    for table,prefix,output in (("observed_information_eigengeometry","eigenvalue_","full_information_spectra"),
            ("profile_information_comparison","profile_eigenvalue_","profile_information_spectra"),
            ("covariance_eigendirection_details","eigen_fraction_","covariance_normalized_spectra")):
        frame = pd.read_csv(root/(table+".csv"))
        fig,axes = plt.subplots(1,2,figsize=(11,4))
        for ax,split in zip(axes,("development","confirmation")):
            if "split" in frame and ("covariance_estimator" in frame or table == "profile_information_comparison"):
                part = frame.loc[frame.split == split]
                if "true_link" in part:
                    part = part.loc[part.true_link == True]
                columns = sorted([c for c in part if c.startswith(prefix)],key=lambda c:int(c[len(prefix):]))
                if columns:
                    if table == "profile_information_comparison":
                        network = part.groupby("true_network_id")[columns].mean()
                        old_columns = ["old_"+c for c in columns]
                        ax.plot(np.arange(1,len(columns)+1),network.mean(),label="M2-HFD-db")
                        if all(c in part for c in old_columns):
                            old_network = part.groupby("true_network_id")[old_columns].mean()
                            ax.plot(np.arange(1,len(columns)+1),old_network.mean(),label="M2-A-db")
                    else:
                        # Keep the group keys in the index: reset_index inserts
                        # columns into a 100-column aggregation and fragments it.
                        network = part.groupby(["true_network_id","covariance_estimator"])[columns].mean()
                        for method,values in network.groupby(level="covariance_estimator"):
                            ax.plot(np.arange(1,len(columns)+1),values[columns].mean(),label=method)
                    if len(network):
                        ax.legend(fontsize=7)
            ax.set_title(split); ax.set_xlabel("Descending eigenvalue index"); ax.set_ylabel(prefix.rstrip("_"))
        fig.tight_layout(); fig.savefig(folder/(output+".png"),dpi=140); plt.close(fig)
