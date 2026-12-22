"""37G kernel trajectories, required outputs, frozen decisions and integrity."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from src.stats.tempered_support import STAGES,SCREEN_SHA256,file_hash,inventory,atomic_json,atomic_csv
from src.ssm.tempered_kernels import METHODS,IDENTITY,CURRENT
from src.utils.edge_uq_experiment_support import _json_default,remove_restart_checkpoints

REQUIRED={
    "D0":("support_provenance.csv","null_rmse_by_provenance.csv","null_sse_by_provenance.csv","active_fraction_by_provenance.csv",
          "gp_excess_sse_decomposition.csv","lag_sign_audit.csv","diagnostic_summary.json"),
    "T":("kernel_definitions.json","kernel_matrices.csv","kernel_eigenvalues.csv","fit_summary.csv","A_recovery.csv","lag_shape.csv",
         "spectral_gc.csv","null_recovery.csv","runtime.csv","triage_decision.csv"),
    "DEV":("kernel_survivors.json","fit_summary.csv","A_recovery.csv","lag_shape.csv","spectral_gc.csv","network_ranking_A_norm.csv",
        "network_ranking_GC.csv","null_recovery.csv","null_by_provenance.csv","latent_recovery.csv","correlation_strength_curve.csv",
        "kernel_pareto_front.csv","gp_incremental_value.csv","paired_bootstrap.csv","runtime.csv","development_gate.json","selected_kernel.json"),
    "CONF":("config.json","support_manifest.csv","support_recall.csv","fit_summary.csv","A_recovery.csv","lag_shape.csv","spectral_gc.csv",
        "null_recovery.csv","null_by_provenance.csv","latent_recovery.csv","network_ranking_A_norm.csv","network_ranking_GC.csv",
        "gp_incremental_value.csv","runtime.csv","confirmation_gate.json")}


def write_specification(root):
    (Path(root)/"method_specification.md").write_text("""# Experiment 37G frozen implementation

37G extends completed 37F and changes only within-edge lag covariance. The exact 37F ALPHA-top8 union MOMENT-top8 rule and SHA256 57990b4602700825178690e148eaf3b12bc2c3858eac735461082b6c7c7e83ec are immutable. Duplicate positions remain unfilled. Historical data, B/Q/C/R, geometry, priors, initialization, convergence, numerical jitter and stability treatment remain fixed. Old experiment files are read-only.

Phase 0 reads nine completed 37F development fits. It performs no fit, Kalman/RTS pass or new GC computation. C1 is ALPHA/MOMENT consensus, C2 ALPHA-only, C3 MOMENT-only, C4 excluded. Null SSE sums squared coefficients across all five lags; class coefficient RMSE is sqrt(pooled SSE/(5*null edge/dataset count)). GP-specific excess is HYBRID SSE minus identity SSE on the same class. Dominance uses positive parts divided by their sum; a zero denominator is unassessed and flags no dominant class. As authorized, >=.50 is literal and exact 50/50 ties may flag two classes. Active-class probabilities use ALL true active edges, including excluded C4, so retained probabilities are not silently renormalized. Lag-sign changes use the exact four adjacent products and the >=.25 materiality criterion; signed DC always runs.

The twelve kernels are exactly the supplied G0-G7 and P1-P4 definitions. Structured kernels are symmetrized, trace normalized to five, then receive 1e-8 I and must pass Cholesky without adaptive repair. As explicitly authorized, G0 remains exactly I5 for equivalence to historical IND-HARD. G5 uses the identical historical lag_kernel arithmetic, with equivalence to D^(1/2) R0 D^(1/2) checked to rounding accuracy, preserving historical kernel hashes. SS2 uses beta=.6^(1/3); signed DC uses the fixed alternating sign matrix. The provenance-aware kernels use their core covariance on C1/C2 and rescue covariance on C3; self precision is unchanged.

Global kernels delegate to the 37F restricted updates unchanged. Provenance-aware methods change only the selected per-group kernel precision and log determinant in the A update, Gamma alpha update and conjugate ELBO. No arbitrary source weights or new regularizer is introduced. Full latent smoothing, sufficient statistics, A/alpha updates, stability projection and stopping remain inherited. Every candidate receives identical pruned IND A and selected IND alpha. Both support and provenance hashes guard resume.

Triage uses replicate zero of each of the three development networks, reusing IND-DENSE, exact identity and current GP. New candidates fit to the same convergence/cap. Strict triage requires null ratio <=1.15, active reduction >=.08, GC nondegradation, latent MSE <=1.05 and no increased unstable count. Other final safety conditions are not added to triage. At most four non-identity strict survivors advance. Ranking repeatedly forms the group within 1e-4 of the smallest remaining null ratio, then uses larger GC, active and lag-shape gains and lexicographic ID. If fewer than two strict candidates qualify, replace that list by the best TWO minimally safe candidates (GC, latent MSE, stability), under the same deterministic null-first ordering. Fewer than two minimal candidates gives KERNEL_FAMILY_NOT_PROMISING. Survivors are frozen before full development.

Full development reuses the three triage anchors and all nine historical references; only six additional datasets per new survivor need fitting. Every promotable structured method must pass the 1.10 null limit, six other safety checks, mandatory .10 active-A gain, at least one of .15 lag-shape or .075 GC gain, and at least one incremental gain over identity (.05 active, .10 lag shape, .05 GC). Comparisons use paired dataset arithmetic means before ratios and direct inequalities at cutoffs. No extra AUPRC gate is introduced. No unconverged primary fit or capped dataset is silently removed.

Among scientifically eligible survivors, form a tie group whose null ratio differs STRICTLY by <.02 from the best ratio, then prefer larger GC, active and lag-shape improvement, smaller median measured runtime ratio and lexicographic ID. Exact matrices and architecture freeze with SHA256. The Pareto frontier minimizes null RMSE, active RMSE and GC NRMSE on the same nine datasets. The complete eta=0,.25,.5,.75,1 mechanism curve uses the SAME three triage datasets for every point. Additional nine-dataset points are labeled separately and never mixed with triage means or filled using new unrequested fits. Mechanism flags describe these paired triage comparisons; they do not alter scientific gates.

Each full-development survivor receives 5000 descriptive paired bootstrap samples on four requested error differences. Seeds are 3790000 plus ZERO-BASED section-32 method index (G0=0,...,P4=11). Bootstrap intervals affect no gates and estimate no posterior covariance.

Confirmation opens only for one frozen winner. IND-DENSE fits once as baseline/selector and reconstructs its final sufficient statistics within its method budget. Only the frozen ALPHA and MOMENT screening scores are calculated. All nine supports/provenance labels commit before truth recall is evaluated. The screen must reach .95 pooled/.90 every network. Failure records stage event FROZEN_37F_SCREEN_NOT_CONFIRMED and primary status KERNEL_DEVELOPMENT_SUCCESS_SCREEN_NOT_CONFIRMED. No restricted methods run on failure. Otherwise only identity and the frozen winning architecture are fitted, with identical support and warm starts. Confirmation applies identical final scientific gates, with null failure prioritized, then active failure, then other science. No kernel sweep or tuning occurs on confirmation.

Absolute per-method caps are 12 hours and 16 GiB, including worker startup, checkpoint writes and evaluation. Confirmation IND fit/score construction and its deferred truth/GC evaluation share one wall budget. Relative winner/identity ratios use medians across all nine paired datasets separately in development and confirmation; both splits must pass <=2.5 for runtime and RAM for final validation. Resources are separate from scientific eligibility; scientific confirmation with failed relative efficiency gets the prescribed inefficient status. Shared selector cost is reported separately. Resource caps and nonconvergence leave execution incomplete with checkpoints retained.

The terminal displays one updating line, heartbeat and current iteration. Detailed library output goes to logs. Numerical/source configurations, frozen selections, support/provenance and artifacts are hash guarded. Complete iterations and work units commit atomically; cached triage fits are reused for full development. Required outputs and historical integrity precede completion and restart cleanup. No 80/100 scaling, native covariance claims, Wald/FDR or calibrated uncertainty is performed.
""",encoding="utf8")


def write_kernels(root,config):
    definitions=config["kernel_definitions"]
    atomic_json(definitions,root/STAGES["T"]/"kernel_definitions.json")
    matrices,eigenvalues=[],[]
    for method,spec in definitions.items():
        roles=("core",) if spec["architecture"]=="global" else ("core","rescue")
        for role in roles:
            K=np.asarray(spec[role+"_kernel"])
            matrices.extend({"method":method,"role":role,"row":i+1,"column":j+1,"value":K[i,j]} for i in range(5) for j in range(5))
            eigenvalues.extend({"method":method,"role":role,"index":i,"eigenvalue":value,"trace":np.trace(K),
                "positive_definite":bool(value>0)} for i,value in enumerate(np.linalg.eigvalsh(K)))
    atomic_csv(matrices,root/STAGES["T"]/"kernel_matrices.csv")
    atomic_csv(eigenvalues,root/STAGES["T"]/"kernel_eigenvalues.csv")


def verify_history(root):
    before=json.loads((root/"historical_inventory.json").read_text())
    after=inventory(root)
    changed={kind:[p for p,v in values.items() if after[kind].get(p)!=v] for kind,values in before.items()}
    hashes=json.loads((root/"historical_input_hashes.json").read_text())
    bad=[p for p,h in hashes.items() if file_hash(p)!=h]
    result={"passed":not any(changed.values()) and not bad,"changes":changed,"changed_reused_inputs":bad,
        "historical_source_count":len(before["source_SHA256"]),"historical_result_count":len(before["result_size_mtime_ns"]),"reused_input_count":len(hashes)}
    atomic_json(result,root/"noninterference_verification.json")
    if not result["passed"]:
        raise RuntimeError("Historical noninterference failed; completion marker withheld")
    return result


def mechanism(study):
    curves=[]
    by_scope={}
    for phase,scope in (("T","three_common_triage_anchors"),("DEV","nine_development_datasets")):
        evaluations=study.records[phase]["evaluations"]
        method_rows={}
        for method in ("IND-DENSE",*METHODS):
            rows=[e["row"] for e in evaluations if e["row"]["method"]==method]
            if not rows:
                continue
            mean={k:float(np.mean([r[k] for r in rows])) for k in
                ("active_RMSE","zero_RMSE","active_lag_shape_error","active_spectral_gc_NRMSE")}
            method_rows[method]=mean
            if method in METHODS[1:6]:
                curves.append({"scope":scope,"datasets":len(rows),"method":method,"eta":study.config["kernel_definitions"][method]["effective_eta"],**mean})
        by_scope[scope]=method_rows
    correlations=[]
    for scope in by_scope:
        rows=[r for r in curves if r["scope"]==scope]
        for key in ("zero_RMSE","active_RMSE","active_lag_shape_error","active_spectral_gc_NRMSE"):
            if len(rows)>1:
                correlations.append({"scope":scope,"metric":key,"eta_Spearman":float(spearmanr([r["eta"] for r in rows],[r[key] for r in rows]).statistic),
                    "kernel_points":len(rows),"complete_eta_grid":len(rows)==5,"descriptive_only":True})
    return curves,{"method_means_by_scope":by_scope,"eta_correlations":correlations,
        "scope":"complete mechanism comparisons use the same three triage anchors; nine-dataset survivor points are separate"}


def flags(study,mechanism_summary):
    diagnostic=study.diagnostic
    excess={r["provenance_class"]:r["dominant"] for r in diagnostic["excess_decomposition"]}
    means=mechanism_summary["method_means_by_scope"].get("three_common_triage_anchors",{})
    less=lambda a,b,key:(means[a][key]<means[b][key]) if a in means and b in means else None
    decay=None
    if METHODS[1] in means and IDENTITY in means:
        a,b=means[METHODS[1]],means[IDENTITY]
        decay=bool(a["active_RMSE"]<=.95*b["active_RMSE"] or a["active_lag_shape_error"]<=.90*b["active_lag_shape_error"] or
                   a["active_spectral_gc_NRMSE"]<=.95*b["active_spectral_gc_NRMSE"])
    winner=None
    if study.selected and study.selected.get("selected"):
        winner=next((r for r in study.gates.get("DEV",{}).get("results",[]) if r["method_id"]==study.selected["method_id"]),None)
    conf=study.gates.get("CONF",{})
    scientific=conf if "checks" in conf else winner
    checks=scientific.get("checks",{}) if scientific else {}
    resources=[g["resources"] for g in (winner,conf) if g and "resources" in g]
    ss2=bool(less(METHODS[6],CURRENT,"zero_RMSE") and less(METHODS[6],CURRENT,"active_lag_shape_error") and
        means[METHODS[6]]["active_spectral_gc_NRMSE"]<means["IND-DENSE"]["active_spectral_gc_NRMSE"]) if METHODS[6] in means and CURRENT in means and "IND-DENSE" in means else None
    return {"NULL_LEAKAGE_DOMINATED_BY_CONSENSUS":excess[1],"NULL_LEAKAGE_DOMINATED_BY_ALPHA_ONLY":excess[2],
        "NULL_LEAKAGE_DOMINATED_BY_MOMENT_ONLY":excess[3],"OSCILLATORY_LAG_STRUCTURE_MATERIAL":diagnostic["lag_sign"]["OSCILLATORY_LAG_STRUCTURE_MATERIAL"],
        "DECAY_ALONE_ADDS_VALUE":decay,"CROSS_LAG_CORRELATION_INCREASES_NULL_LEAKAGE":less(METHODS[1],CURRENT,"zero_RMSE"),
        "CROSS_LAG_CORRELATION_IMPROVES_ACTIVE_A":less(CURRENT,METHODS[1],"active_RMSE"),
        "CROSS_LAG_CORRELATION_IMPROVES_SPECTRAL_GC":less(CURRENT,METHODS[1],"active_spectral_gc_NRMSE"),
        "SS2_IMPROVES_NULL_CONTROL":less(METHODS[6],CURRENT,"zero_RMSE"),"SS2_IMPROVES_ACTIVE_DYNAMICS":ss2,
        "SIGNED_DC_USEFUL":(means[METHODS[7]]["active_RMSE"]<=.95*means[IDENTITY]["active_RMSE"] or
            means[METHODS[7]]["active_spectral_gc_NRMSE"]<=.95*means[IDENTITY]["active_spectral_gc_NRMSE"]) if METHODS[7] in means and IDENTITY in means else None,
        "PROVENANCE_AWARE_KERNEL_IMPROVES_NULL_CONTROL":any(less(m,CURRENT,"zero_RMSE") for m in METHODS[8:]) if CURRENT in means and all(m in means for m in METHODS[8:]) else None,
        "KERNEL_NULL_GATE_PASSED":checks.get("null_gate"),"KERNEL_ACTIVE_GATE_PASSED":checks.get("active_gate"),
        "KERNEL_SPECTRAL_GATE_PASSED":checks.get("spectral_nondegradation"),"WINNING_KERNEL_CONFIRMED":conf.get("passed"),
        "FROZEN_37F_SCREEN_CONFIRMED":conf.get("support",{}).get("passed"),
        "RUNTIME_QUALIFIED":all(r["runtime_passed"] for r in resources) if resources else None,
        "MEMORY_QUALIFIED":all(r["memory_passed"] for r in resources) if resources else None,
        "mechanism_scope":"paired three-anchor comparisons; descriptive flags do not affect gates",
        "spectral_flag_definition":"required spectral nondegradation; meaningful additional GC gain is reported separately",
        "decay_value_definition":"one incremental threshold versus identity: .05 active, .10 lag shape or .05 GC",
        "signed_value_definition":"at least .05 active or .05 GC improvement versus identity; sign audit controls interpretation only"}


def ensure_outputs(study,primary):
    paths=[]
    for phase,names in REQUIRED.items():
        for name in names:
            path=study.root/STAGES[phase]/name
            if not path.exists():
                value={"execution_status":"NOT_RUN","passed":None,"reason":primary}
                if path.suffix==".json":
                    atomic_json(value,path)
                else:
                    atomic_csv([value],path)
            paths.append(path)
    return paths


def report(study,primary,summary):
    dump=lambda value:json.dumps(value,indent=2,default=_json_default)
    dev,conf=study.gates.get("DEV",{}),study.gates.get("CONF",{})
    success=primary in ("KERNEL_TEMPERED_HYBRID_VALIDATED_READY_FOR_37H","KERNEL_HYBRID_VALID_BUT_COMPUTATIONALLY_INEFFICIENT")
    text=f"""# Experiment 37G execution report

Primary status: {primary}. Completed diagnostic/method units: {study.done}/117. Development selects methodology; untouched confirmation validates it.

## A. Where did 37F null leakage originate?
C1/C2/C3 pooled coefficient-SSE decomposition: {dump(study.diagnostic['excess_decomposition'])}. Active distribution, including missed C4: {dump(study.diagnostic['active_distribution'])}. Zero new fitting, smoothing or GC was performed in Phase 0.

## B. Decay or cross-lag correlation?
G0 is exact identity, G1 retains variance decay only, and G2-G5 progressively restore correlation. Paired method means and dataset scopes: {dump(summary['method_means_by_scope'])}. These distinguish decay effects from correlation effects without changing support or alpha hyperpriors.

## C. Does null RMSE change with eta?
Complete eta curves use the SAME three triage anchors. Nine-dataset points exist only for advanced methods and historical references, with their scope marked explicitly. Descriptive Spearman correlations: {dump(summary['eta_correlations'])}. See correlation_strength_curve.csv and the plotted trajectory. Endpoint increases are not automatically claims of monotonicity.

## D. How do active-A and GC gains change along eta?
The same trajectory table reports active RMSE, lag-shape error and GC NRMSE. All candidate triage decisions: {dump(study.gates.get('T','NOT_RUN'))}. Full-development gates: {dump(dev)}.

## E. Does SS2 improve the trade-off?
Compare G6 with G5 on the paired triage datasets. Stronger-smoothness benefit requires lower null RMSE AND lower lag-shape error while retaining GC improvement; null reduction alone is insufficient. Full-development SS2 results are reported only if it survived triage.

## F. Does moment-only rescue cause excess leakage, and does tempering help?
Phase-0 raw fractions: {dump(study.diagnostic['excess_decomposition'])}. P1/P2/P3 preserve current covariance for C1/C2 while tempering C3 only. Their class-specific null SSE and RMSE are in null_by_provenance.csv, with identity and current-GP comparisons. All retained groups remain in every fit.

## G. Does a signed kernel help?
True lag-sign audit: {dump(study.diagnostic['lag_sign'])}. G7 was predeclared and fitted regardless of the flag. Its interpretation uses both sign structure and paired active/GC results; no heterogeneous sign-based kernel selection was introduced.

## H. What exact architecture was frozen?
{dump(study.selected if study.selected else 'NOT_SELECTED')}. For provenance-aware winners both explicit 5x5 matrices are shown above: core for C1/C2 and rescue for C3. All candidate matrices/eigenvalues are saved in Phase 1A. The 37F screen hash remains {SCREEN_SHA256}.

## I. Is the null-active-GC trade-off resolved?
Development eligibility requires null increase <=.10, mandatory active gain >=.10, lag gain >=.15 OR GC gain >=.075, all other safety checks, and incremental value over identity. The exact gate and Pareto table are saved. No cutoff was relaxed based on outcomes. Confirmation science: {dump(conf.get('checks','NOT_RUN'))}.

## J. Does it generalize?
Confirmation support (evaluated before restricted fitting): {dump(conf.get('support','NOT_RUN'))}. Confirmation kernel gate: {dump(conf)}. Only the frozen winning architecture may run on confirmation. Relative cost qualification is separate from scientific gates. No 80/100 scaling occurred.

Experiment 37G shows that controlling the lag-covariance structure within the frozen high-recall hybrid support {'does' if success else 'does not'} resolve the remaining null-edge leakage while preserving the active-edge and spectral-Granger-causality gains.
"""
    (study.root/"execution_report.md").write_text(text,encoding="utf8")


def plot_curves(study,curves):
    if not curves:
        return
    import matplotlib.pyplot as plt
    rows=sorted((r for r in curves if r["scope"]=="three_common_triage_anchors"),key=lambda r:r["eta"])
    if not rows:
        return
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for axis,key,title in zip(axes.ravel(),("zero_RMSE","active_RMSE","active_lag_shape_error","active_spectral_gc_NRMSE"),
        ("Null RMSE","Active RMSE","Lag-shape error","Spectral GC NRMSE")):
        axis.plot([r["eta"] for r in rows],[r[key] for r in rows],marker='o')
        axis.set(xlabel='Cross-lag correlation fraction (eta)',ylabel=title)
    fig.suptitle('Paired three-dataset triage trajectory')
    fig.tight_layout()
    fig.savefig(study.root/"plots"/"tempered_dc_trajectory.png",dpi=160)
    plt.close(fig)


def finalize(study,primary):
    for phase in study.records:
        study.save(phase)
    curves,summary=mechanism(study)
    atomic_csv(curves,study.root/STAGES["DEV"]/"correlation_strength_curve.csv")
    atomic_json(summary,study.root/STAGES["DEV"]/"kernel_mechanism_summary.json")
    paths=ensure_outputs(study,primary)
    atomic_json(flags(study,summary),study.root/"mechanism_flags.json")
    atomic_csv([{"phase":phase,"passed":result.get("passed"),"selected_method":result.get("selected_method"),"stage_event":result.get("stage_event")}
        for phase,result in study.gates.items()]+[{"phase":"experiment","primary_status":primary}],study.root/"decision_summary.csv")
    sources=[{"path":p,"SHA256":h,"role":"numerical implementation"} for p,h in study.config["implementation_hashes"].items()]
    sources += [{"path":p,"SHA256":h,"role":"historical reused input"} for p,h in json.loads((study.root/"historical_input_hashes.json").read_text()).items()]
    sources += [{"path":str(p),"SHA256":file_hash(p),"role":"37G test/specification"} for folder in ("tests","docs") for p in Path(folder).glob("*")
        if p.is_file() and p.name.startswith(("test_tempered_","experiment_37g_"))]
    atomic_csv(sources,study.root/"source_manifest.csv")
    completed="checks" in study.gates.get("CONF",{})
    atomic_json({"completed_work_units":study.done,"maximum_work_units":117,"all_requested_stages_executed":completed,"gates":study.gates,
        "wall_seconds_per_method":43200,"peak_RAM_bytes_max":16*1024**3,"point_estimation_only":True},study.root/"computational_guard.json")
    report(study,primary,summary)
    plot_curves(study,curves)
    verify_history(study.root)
    paths += [study.root/p for p in ("experiment_config.json","historical_reference_metrics.json","source_manifest.csv","method_specification.md",
        "decision_summary.csv","mechanism_flags.json","computational_guard.json","noninterference_verification.json","execution_report.md")]
    if not all(p.is_file() and p.stat().st_size>0 for p in paths):
        raise RuntimeError("Required 37G outputs missing; completion withheld and restart preserved")
    marker={"primary_status":primary,"completed_work_units":study.done,"all_requested_stages_executed":completed,
        "scientific_early_stop":not completed,"required_output_files":len(paths),"historical_noninterference_passed":True}
    atomic_json(marker,study.root/"_COMPLETED.json")
    atomic_json({"execution_status":"COMPLETED",**marker},study.root/"progress_status.json")
    remove_restart_checkpoints(study.root)
