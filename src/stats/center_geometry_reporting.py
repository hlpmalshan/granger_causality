"""Saved-table reporting for the fixed-center diagnostic (no inference fitting)."""
import json
import numpy as np
import pandas as pd
from src.stats.center_geometry import DB,VB,summarize_metrics,transition_summary
from src.utils.edge_uq_experiment_support import atomic_csv


def plots(root,geometry):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    destination = root/"plots"; destination.mkdir(exist_ok=True)
    frame = pd.DataFrame(geometry)
    def scatter(part,x,y,name,title):
        fig,ax = plt.subplots(figsize=(5.8,5.2))
        for split,group in part.groupby("split"):
            ax.scatter(group[x],group[y],s=11,alpha=.45,label=split)
        values = part[[x,y]].to_numpy();values = values[np.isfinite(values)]
        if len(values):
            lo,hi = float(values.min()),float(values.max())
            ax.plot([lo,hi],[lo,hi],color="black",lw=.8,ls="--")
        ax.set(xlabel="HFD-VBCENTER",ylabel="HFD-DBCENTER",title=title)
        ax.legend();fig.tight_layout();fig.savefig(destination/name,dpi=150);plt.close(fig)
    null = frame.loc[~frame.true_link];active = frame.loc[frame.true_link]
    scatter(null,"Wald_statistic_VBCENTER","Wald_statistic_DBCENTER","null_Wald_comparison.png","Null-edge Wald statistic; identical covariance")
    scatter(null,"group_norm_VB","group_norm_DB","null_group_norm_comparison.png","Null-edge group norm")
    scatter(active,"E_VB","E_DB","true_edge_truth_distance.png","True-edge distance to saved truth")
    scatter(null,"E_VB","E_DB","null_edge_truth_distance.png","Null-edge distance to saved truth")
    fig,ax = plt.subplots(figsize=(6.4,4.8))
    labels = ["TN->TN","TN->FP","FP->TN","FP->FP"]
    for position,label in enumerate(labels,1):
        values = null.loc[null.transition_VB_to_DB == label,"shift_D2"].dropna().to_numpy()
        if len(values):ax.boxplot([values],positions=[position],widths=.6)
    ax.set_xticks(range(1,5),labels);ax.set(xlabel="Transition: VB center to DB center",ylabel="Covariance-scaled center shift D²",title="Null-edge center shifts")
    fig.tight_layout();fig.savefig(destination/"shift_D2_by_null_transition.png",dpi=150);plt.close(fig)


def finish(root,config,results,development,confirmation,bootstrap,recommendation):
    tables = {key:[v for result in results for v in result[key]] for key in ("coefficients","edges","geometry","metrics")}
    for key,name in (("coefficients","coefficient_center_comparison"),("edges","edge_center_comparison"),
                     ("geometry","center_shift_geometry"),("metrics","network_method_metrics")):
        atomic_csv(tables[key],root/(name+".csv"))
    transitions = transition_summary(tables["geometry"])
    atomic_csv(transitions,root/"null_transition_summary.csv")
    dev_summary = summarize_metrics(tables["metrics"],"development")
    atomic_csv(dev_summary,root/"development_summary.csv")
    if confirmation["status"] == "NOT_RUN_DEVELOPMENT_GATE_FAILED":
        atomic_csv([{"status":confirmation["status"],"confirmation_arrays_opened":False}],root/"confirmation_summary.csv")
        atomic_csv([{"status":confirmation["status"],"n_resamples":0}],root/"paired_network_bootstrap.csv")
    else:
        summary = summarize_metrics(tables["metrics"],"confirmation")
        atomic_csv([{**r,**confirmation} for r in summary],root/"confirmation_summary.csv")
        atomic_csv(bootstrap,root/"paired_network_bootstrap.csv")
    decision = {k:(json.dumps(v,sort_keys=True) if isinstance(v,dict) else v) for k,v in development.items()}
    decision.update(saved_M2_HFD_db_reproduced=True,confirmation_status=confirmation["status"],
                    recommended_next_experiment=recommendation,production_UQ_method_solved=False,
                    A_VB_plus_HFD_promoted_to_production=False)
    for r in dev_summary:
        label = "DBCENTER" if r["covariance_estimator"] == DB else "VBCENTER"
        for key in ("active_marginal_coverage","active_zSD","active_group_coverage","active_D2","active_RMSE","null_RMSE","null_mean_absolute_estimate","null_mean_group_norm"):
            decision["development_"+label+"_"+key] = r[key]
    dev_transition = [r for r in transitions if r["split"] == "development" and r["true_network_id"] == "ALL"]
    for r in dev_transition:
        label = r["transition_VB_to_DB"].replace("->","_to_")
        for key in ("count","fraction_of_null_edges","mean_shift_D2","median_shift_D2"):
            decision["null_"+label+"_"+key] = r[key]
    atomic_csv([decision],root/"decision_summary.csv")
    plots(root,tables["geometry"])
    # Optional ARD association: saved precision only, descriptive correlations.
    frame = pd.DataFrame(tables["geometry"])
    ard = []
    for (split,n),part in frame.loc[~frame.true_link].groupby(["split","true_network_id"]):
        part = part.copy();part["TN_to_FP"] = (part.transition_VB_to_DB == "TN->FP").astype(float)
        for variable in ("shift_L2","shift_D2","TN_to_FP"):
            corr = part[["saved_ARD_precision",variable]].corr(method="spearman").iloc[0,1]
            ard.append({"split":split,"true_network_id":n,"variable":variable,"saved_ARD_precision_Spearman":corr,
                        "interpretation":"descriptive association only; not a scientific gate"})
    atomic_csv(ard,root/"saved_ARD_association.csv")
    geometry = pd.DataFrame(tables["geometry"])
    truth_rows = []
    for (split,n,active),part in geometry.groupby(["split","true_network_id","true_link"]):
        truth_rows.append({"split":split,"true_network_id":n,"true_link":active,"n_edges":len(part),
                           "mean_E_VB":part.E_VB.mean(),"mean_E_DB":part.E_DB.mean(),
                           "mean_delta_E":part.delta_E.mean(),"median_delta_E":part.delta_E.median(),
                           "fraction_debiasing_closer_to_truth":float((part.delta_E < 0).mean())})
    atomic_csv(truth_rows,root/"truth_distance_summary.csv")
    lines = ["# Experiment 36EA — Center Geometry Diagnostic","",
             f"Mechanism: **{development['mechanism_conclusion']}**",
             f"Candidate: **{development['candidate_conclusion']}**",
             f"Confirmation: **{confirmation['status']}**","",
             "Exact saved HFD covariances are shared by both fixed-center variants. No model fitting, parameter updates, "
             "Kalman/RTS, FFBS/Louis, finite differences, HFD reconstruction or likelihood/score calculations were performed.","",
             "Saved 36D M2-HFD-db reproduction passed for every evaluated network; see reproduction_check.json. "
             "The predeclared reproduction tolerance is rtol=1e-10, atol=1e-12 (historical 36B convention).", "",
             "Development comparison (equal network weights):", "",
             "| Metric | HFD-DBCENTER | HFD-VBCENTER |","|---|---:|---:|"]
    db = next(r for r in dev_summary if r["covariance_estimator"] == DB)
    vb = next(r for r in dev_summary if r["covariance_estimator"] == VB)
    for key in ("zero_FPR","TPR","active_marginal_coverage","active_zSD","active_group_coverage","active_D2",
                "active_RMSE","null_RMSE","null_mean_absolute_estimate","null_mean_group_norm"):
        lines.append(f"| {key} | {db[key]:.8g} | {vb[key]:.8g} |")
    lines += ["",f"Absolute development FPR reduction: {development['absolute_FPR_reduction']:.8g} (materiality >=0.10).",
              f"TPR change (VB minus DB): {development['TPR_change_VB_minus_DB']:.8g} (allowed loss <=0.10).","",
              "Per-network FPR reductions (DB minus VB):", ""]
    lines += [f"- {n}: {v:.8g}" for n,v in development["per_network_FPR_reduction"].items()]
    lines += ["","The user froze the consistency rule before evaluation: positive FPR reduction in ALL THREE development networks. "
              "The 25% threshold is applied to relative changes in raw z SD and D²; distance from 1/5 determines deterioration direction only. "
              "Coverage deterioration uses a 0.10 absolute drop. No threshold was selected using confirmation data.","",
              "Null-edge transitions (VB center -> DB center; development only):","",
              "| Transition | Count | Fraction of null edges | Mean shift D² | Median shift D² |",
              "|---|---:|---:|---:|---:|"]
    for r in dev_transition:
        lines.append(f"| {r['transition_VB_to_DB']} | {r['count']} | {r['fraction_of_null_edges']:.6g} | {r['mean_shift_D2']:.6g} | {r['median_shift_D2']:.6g} |")
    lines += ["","Transitions and truth distances are descriptive edge summaries. Networks remain the independent units for aggregate decisions and paired resampling.","",
              "The group statistic is the ordinary quadratic Wald statistic. The saved cross and shift terms reproduce the Wald change "
              f"with maximum absolute residual {geometry.Wald_decomposition_residual.abs().max():.6g}.","",
              "Coefficient SEs and shared interval widths are identical between variants. The original production CI bounds "
              "and bound-subtraction widths are retained; any ULP differences in subtracting those bounds are not covariance changes. "
              "The shared width is 2*1.96*SE, preserving 36D's 1.96 convention. Historical invalid groups retain the production denominators and detection policy.","",
              "Historical 36D eligibility ranges are reported descriptively in the split summaries. Satisfying every range is not required "
              "to diagnose the center mechanism. Covariance/width ratios between center variants equal one.","",
              f"Active-calibration deterioration flags: {json.dumps(development['active_calibration_deterioration'],sort_keys=True)}.","",
              f"Confirmation status: {confirmation['status']}. " + ("Confirmation arrays were not opened for candidate assessment." if confirmation['status'] == "NOT_RUN_DEVELOPMENT_GATE_FAILED" else
                  "The frozen comparison and historical 5000 paired-network resamples were used. With only two independent networks, bootstrap resolution is extremely limited and is not strong frequentist evidence."),"",
              "Scientific interpretation:", ""]
    if development["mechanism_conclusion"] == "CENTER_MISMATCH_MATERIALLY_SUPPORTED":
        lines.append("The debiased center is a material contributor to the HFD null-edge false-positive problem in development.")
        if development["candidate_conclusion"] == "VB_CENTER_PROMISING":
            lines.append("The fixed VB center preserves development active performance under the frozen guardrails. This supports investigating "
                         "the debiasing map's influence and uncertainty propagation; it does not establish which missing influence term caused the issue.")
        else:
            lines.append("The correction also carries useful signal recovery: using the VB center violates the frozen active-performance guardrails. "
                         "An estimator-aligned covariance/debiasing influence calculation is still needed.")
    elif development["mechanism_conclusion"] == "CENTER_MISMATCH_NOT_MATERIALLY_SUPPORTED":
        lines.append("Center mismatch is not materially supported as the main explanation. The next specified comparison concerns local nuisance scope A -> ABQ.")
    else:
        lines.append("Network behavior or validity is ambiguous; the center effect cannot explain the problem by itself. Retain center shifts as a secondary diagnostic of estimator-score/nuisance-response geometry.")
    lines += ["","Simply using A_VB with HFD covariance is NOT an established final inference solution. This experiment does not promote either "
              "center to production or claim that the overall UQ problem is solved.","",
              "Provenance: exact point, truth and saved ARD arrays are read from completed 36C summaries; the debiased center is checked "
              "against the saved 36C UQ artifact; HFD covariance blocks are checked against each primary row checkpoint. Large base-fit files "
              "are hashed for protection but never deserialized. All paths, SHA256 values, array shapes and dtypes appear in source_manifest.csv.","",
              "Runtime: RUNTIME_PLACEHOLDER.","",recommendation]
    (root/"execution_report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
