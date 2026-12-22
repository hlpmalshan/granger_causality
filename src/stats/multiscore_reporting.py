"""37F required outputs and reports; confirmation remains the validation split."""
import json
from pathlib import Path
import numpy as np
from src.stats.multiscore_support import STAGES,atomic_csv,atomic_json,inventory,file_hash
from src.utils.edge_uq_experiment_support import _json_default,remove_restart_checkpoints
from src.stats.high_recall_reporting import COMMON

P1A_FILES=("config.json","score_values.csv","score_rankings.csv","single_score_rules.csv","single_score_aggregate_metrics.csv",
    "single_score_network_metrics.csv","single_score_dataset_metrics.csv","active_edge_rank_summary.csv",
    "active_edge_rank_by_network.csv","missed_edge_diagnostics.csv","moment_reconstruction_manifest.csv","phase_1a_summary.json")
P1B_FILES=("pairwise_spearman.csv","pairwise_jaccard.csv","pairwise_rescue_value.csv","complementarity_decisions.csv",
    "union_candidate_rules.csv","union_aggregate_metrics.csv","union_network_metrics.csv","union_dataset_metrics.csv",
    "selected_screen_rule.json","phase_1_gate.json")


def write_specification(root):
    (Path(root)/"method_specification.md").write_text("""# Experiment 37F frozen implementation

37F copies 37E's staged hybrid validation and changes the candidate screen as specified. Completed 37C/37D/37E files remain read-only. B/Q/C/R, trajectories, observation seeds, priors, GP kernel, convergence, stability handling, production GC and point-estimation metrics stay unchanged.

Each development IND-DENSE fit is reused. Final sufficient statistics are used only when explicitly anchored to the final A hash. Otherwise one read-only Kalman/RTS pass at the final historical IND A reconstructs S_zz and S_zx, including posterior covariances, lag-one cross moments and known-B offsets. The completed moment artifact is atomic and never reconstructed on resume. At most nine completed development reconstructions are allowed. There is no iterative fitting in Phase 1. Missed-edge true GC comes from the saved 37D development truth spectra, with no new GC evaluation.

The four scores are exactly negative log mean alpha, five-lag coefficient norm, whitened raw group moment and whitened partial residual moment. The partial residual subtracts every OTHER group's fitted contribution, including self, and never subtracts the candidate's own contribution. Each 5x5 Gram receives 1e-8*max(trace/5,1) ridge. A Cholesky failure uses a symmetric eigensolve with strictly positive stabilized eigenvalues, with no pseudoinverse threshold or additional regularization. Quadratic forms in [-1e-12,0) are clipped to zero; smaller or nonfinite forms stop with SCREEN_SCORE_NUMERICAL_FAILURE. Off-diagonal scores must be finite. Ties use ascending source index; full ranks 1..19 are saved. True-edge rank quantiles are descriptive; smallest-K percentile diagnostics use the empirical order statistic, not an interpolated rank.

All 52 single-score rules K=4..16 are declared before audit. Each of six score pairs is complementary if median absolute ranking Spearman <=.90 OR mean Jaccard at K=8 <=.75 across all 180 dataset-target rows. Spearman uses the complete deterministic source rankings. Raw Spearman, absolute Spearman and Jaccard diagnostics are saved separately. Rescue fractions pool true missed-edge counts and are descriptive; zero denominators are unassessed. Primary score selection compares K=8 pooled recall, minimum-network recall, pooled precision, then score name. Only complementary pairs generate the three symmetric and ten asymmetric unions specified by the protocol. SYM_08_08 and ASYM_08_08 retain both requested IDs although their sets can coincide. Duplicate source positions are removed without filling. Actual off-diagonal support never exceeds 16.

Recall pools edge/dataset counts, with each network pooling its three observation replicates. Eligibility requires .95 overall and .90 for every network. Among qualified single scores and unions, choose smallest mean size (within 1e-12 tied), then largest minimum-network recall, overall recall and precision, then smallest maximum size and lexicographically smallest ID. The exact winning JSON and SHA256 freeze both the rule and its development provenance. No post-hoc candidate additions or threshold changes are allowed.

Both restricted fits use the same support hash, pruned IND A, selected IND alpha and historical latent initialization law. The 37D updates are inherited unchanged; only source lists permit ragged sets up to 16 off-diagonal groups. The largest row solve is 85 versus dense 100. Full latent smoothing and A/alpha iterations continue to the fixed convergence/cap. Excluded coefficients stay zero. Production GC includes indirect paths; only deployed norm/GC ranking scores are masked outside support. Development reproduces Phase-1 supports exactly. All seven safety checks, two of three material benefits and one GP incremental benefit use unchanged cutoffs. Historical dense-GP null repair is diagnostic.

Confirmation opens only after development scientific gates pass. Its IND fit is both baseline and selector; all four scores are calculated without truth. The historical fit wrapper clears its final smoother cache, so one deterministic final-moment reconstruction supplies the four confirmation scores within the IND method's resource budget. All nine confirmation supports commit before truth recall is audited. A failed support gate closes restricted fits. Confirmation applies the same scientific thresholds and is mandatory for validation because screen selection used development truth.

Each split uses 5000 descriptive paired bootstrap resamples on six point-metric differences, seeds 3789000/3789001. These intervals do not affect gates and estimate no posterior covariance. Weak compression means mean size >12 OR maximum size >14 and never invalidates science. Relative runtime/RAM are the medians of nine paired HYBRID/IND-HARD refit ratios in each split, with <=2.5 required in both for final success. Development science opens confirmation independently of relative efficiency. Absolute method caps are 12 hours and 16 GiB; confirmation IND fitting, score construction and deferred evaluation share its budget. Nonconvergence/resource caps leave execution incomplete with checkpoints retained.

The terminal uses one updating line with a heartbeat and current iteration. Library/subprocess output goes to logs. Source/configuration and artifact hashes guard resume. Full latent iterations and complete work units commit atomically. Required outputs and historical integrity are checked before completion and restart cleanup. No 80/100 scale-up, native covariance claims, Wald/FDR or non-variational inference belongs to 37F.
""",encoding="utf8")


def verify_history(root):
    before=json.loads((root/"historical_inventory.json").read_text())
    after=inventory(root)
    changed={kind:[p for p,v in values.items() if after[kind].get(p)!=v] for kind,values in before.items()}
    inputs=json.loads((root/"historical_input_hashes.json").read_text())
    bad=[p for p,h in inputs.items() if file_hash(p)!=h]
    result={"passed":not any(changed.values()) and not bad,"changes":changed,"changed_reused_inputs":bad,
        "historical_source_count":len(before["source_SHA256"]),"historical_result_count":len(before["result_size_mtime_ns"]),"reused_input_count":len(inputs)}
    atomic_json(result,root/"noninterference_verification.json")
    if not result["passed"]:
        raise RuntimeError("Historical noninterference failed; completion marker withheld")
    return result


def flags(study):
    audit=study.audit
    ranks={r["score"]:r for r in audit["rank_summary"]}
    def improved(score):
        return ranks[score]["median_rank"]<ranks["ALPHA"]["median_rank"]
    decisions={(r["score_1"],r["score_2"]):r["COMPLEMENTARY"] for r in audit["decisions"]}
    dev,conf=study.gates.get("DEV",{}),study.gates.get("CONF",{})
    science=conf if "values" in conf else dev
    values,benefits=science.get("values",{}),science.get("material_benefits",[])
    resources=[g["resources"] for g in (dev,conf) if "resources" in g]
    return {"MOMENT_SCORE_IMPROVES_TRUE_EDGE_RANK":improved("MOMENT"),
        "RESIDUAL_SCORE_IMPROVES_TRUE_EDGE_RANK":improved("RES"),"ALPHA_AND_ANORM_REDUNDANT":not decisions["ALPHA","ANORM"],
        "ALPHA_AND_MOMENT_COMPLEMENTARY":decisions["ALPHA","MOMENT"],"ALPHA_AND_RES_COMPLEMENTARY":decisions["ALPHA","RES"],
        "MOMENT_AND_RES_COMPLEMENTARY":decisions["MOMENT","RES"],"MULTISCORE_SURE_SCREEN_FOUND":audit["gate"]["passed"],
        "MULTISCORE_SCREEN_CONFIRMED":conf.get("support",{}).get("passed"),
        "SCREEN_COMPRESSION_WEAK":study.selected.get("SCREEN_COMPRESSION_WEAK"),
        "MULTISCORE_SCREEN_PRESERVES_NULL_REPAIR":dev.get("null_leakage_repaired"),
        "HYBRID_RETAINS_ACTIVE_A_GAIN":"active_RMSE_reduction" in benefits if values else None,
        "HYBRID_RETAINS_LAG_SHAPE_GAIN":"lag_shape_error_reduction" in benefits if values else None,
        "HYBRID_RETAINS_SPECTRAL_GC_GAIN":"spectral_gc_NRMSE_reduction" in benefits if values else None,
        "GP_ADDS_VALUE_AFTER_MULTISCORE_SCREEN":science.get("incremental",{}).get("passed"),
        "HYBRID_PRESERVES_LATENT_RECOVERY":all(science["safety_checks"][k] for k in ("latent_correlation","latent_MSE")) if values else None,
        "HYBRID_RUNTIME_QUALIFIED":all(r["runtime_passed"] for r in resources) if resources else None,
        "HYBRID_MEMORY_QUALIFIED":all(r["memory_passed"] for r in resources) if resources else None,
        "rank_improvement_definition":"lower pooled active-edge median rank versus ALPHA; full distributions are reported",
        "scientific_flag_scope":"confirmation" if "values" in conf else "development" if values else "unassessed"}


def ensure_outputs(study,primary):
    paths=[study.root/STAGES["P1A"]/p for p in P1A_FILES]+[study.root/STAGES["P1B"]/p for p in P1B_FILES]
    for phase in ("DEV","CONF"):
        root=study.root/STAGES[phase]
        names=COMMON+(("null_leakage_repair",) if phase=="DEV" else ("score_values","score_rankings"))
        for name in names:
            p=root/(name+".csv")
            if not p.exists():
                atomic_csv([{"execution_status":"NOT_RUN","reason":primary}],p)
            paths.append(p)
        for name in (("development_gate","support_hash_check") if phase=="DEV" else ("confirmation_gate",)):
            p=root/(name+".json")
            if not p.exists():
                atomic_json({"execution_status":"NOT_RUN","passed":None,"reason":primary},p)
            paths.append(p)
        paths.append(root/"config.json")
    return paths


def report(study,primary):
    dump=lambda v:json.dumps(v,indent=2,default=_json_default)
    audit,dev,conf=study.audit,study.gates.get("DEV",{}),study.gates.get("CONF",{})
    successful=primary in ("MULTISCORE_HYBRID_VALIDATED_READY_FOR_37G","MULTISCORE_HYBRID_VALID_BUT_COMPUTATIONALLY_INEFFICIENT")
    text=f"""# Experiment 37F execution report

Primary status: {primary}. Completed audit/method units: {study.done}. Confirmation is required for scientific validation.

## A. How do the four scores rank true edges?
Pooled active-edge rank distributions: {dump(audit['rank_summary'])}. Network-specific distributions, including 370102, are in active_edge_rank_by_network.csv.

## B. Does moment screening outperform post-ARD scores?
The 52 single-score recall curves are in single_score_aggregate_metrics.csv, with network and dataset panels saved separately. Qualifying single-score rules: {sum(r['qualified'] for r in audit['single_aggregates'])}. No monotonicity or ranking gain is assumed.

## C. Does the residual score rescue edges missed by moment/ARD?
Ordered pair rescue fractions at K=4,8,12 are in pairwise_rescue_value.csv. These pool active edges missed by the first score and rescued by the second. Zero missed counts are unassessed. They do not select unions.

## D. Which scores are complementary?
{dump(audit['decisions'])}. Both complete-ranking Spearman and top-set Jaccard summaries are reported. Only complementary pairs generated union candidates.

## E. What is the smallest high-recall screen?
Exact frozen result: {dump(study.selected)}. Candidate counts and reconstruction policy: {dump(audit['gate'])}.

## F. Which edges remain difficult?
Missed-edge norm, true integrated GC, observability and all four ranks are in missed_edge_diagnostics.csv. All-score top-16 misses and descriptive comparisons: {dump(audit['diagnostics'])}. No threshold was changed for any network.

## G. Does widening support recreate null leakage?
Development safety: {dump(dev.get('safety_checks','NOT_RUN'))}. Historical dense-GP null ratio: {dev.get('historical_dense_GP_null_ratio','NOT_RUN')}. Null-repair diagnostic: {dev.get('null_leakage_repaired','NOT_RUN')}. Confirmation safety: {dump(conf.get('safety_checks','NOT_RUN'))}.

## H. Does GP still add value after the better screen?
Development incremental gains: {dump(dev.get('incremental','NOT_RUN'))}. Confirmation: {dump(conf.get('incremental','NOT_RUN'))}. Material gains and raw means: {dump({p:g.get('values','NOT_RUN') for p,g in [('development',dev),('confirmation',conf)]})}.

## I. Does the frozen rule generalize?
Confirmation support recall is evaluated before restricted fitting: {dump(conf.get('support','NOT_RUN'))}. Confirmation science: {dump(conf.get('checks','NOT_RUN'))}. Development selection alone is not validation.

## J. What will 37G inherit?
The selected rule is eligible for 37G only after successful scientific confirmation. Mean, median and maximum size: {dump({k:study.selected.get(k) for k in ('mean_support_size','median_support_size','maximum_support_size')})}. Maximum row dimension: {study.selected.get('maximum_row_dimension','NOT_SELECTED')} versus dense 100. Weak compression: {study.selected.get('SCREEN_COMPRESSION_WEAK','NOT_SELECTED')}. Relative costs: {dump({p:g.get('resources','NOT_RUN') for p,g in [('development',dev),('confirmation',conf)]})}. No 80/100 fits ran in 37F.

Experiment 37F shows that incorporating pre-shrinkage and partial-residual moment information into candidate-edge screening {'does' if successful else 'does not'} provide a sufficiently high-recall and computationally compact support for the hybrid GP lag-profile estimator.
"""
    (study.root/"execution_report.md").write_text(text,encoding="utf8")


def save_plot(study):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for score in ("ALPHA","ANORM","MOMENT","RES"):
        rows=[r for r in study.audit["single_aggregates"] if r["score_family"]==score]
        ax.plot([r["budgets"][0] for r in rows],[r["aggregate_recall"] for r in rows],marker='.',label=score)
    ax.axhline(.95,color='black',linestyle='--',label='required pooled recall')
    ax.set(xlabel='Off-diagonal sources per target (K)',ylabel='Pooled true-edge recall',ylim=(0,1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(study.root/"plots"/"single_score_recall.png",dpi=160)
    plt.close(fig)


def finalize(study,primary):
    for phase in study.records:
        study.save(phase)
    paths=ensure_outputs(study,primary)
    atomic_json(flags(study),study.root/"mechanism_flags.json")
    atomic_csv([{"gate":k,"passed":v.get("passed"),"failed_checks":','.join(n for n,ok in v.get("checks",{}).items() if not ok)}
        for k,v in study.gates.items()]+[{"gate":"experiment","primary_status":primary}],study.root/"decision_summary.csv")
    sources=[{"path":p,"SHA256":h,"role":"numerical implementation"} for p,h in study.config["implementation_hashes"].items()]
    sources += [{"path":p,"SHA256":h,"role":"historical reused input"} for p,h in json.loads((study.root/"historical_input_hashes.json").read_text()).items()]
    sources += [{"path":str(p),"SHA256":file_hash(p),"role":"37F test/specification"} for folder in ("tests","docs") for p in Path(folder).glob("*")
        if p.is_file() and p.name.startswith(("test_multiscore_","experiment_37f_"))]
    atomic_csv(sources,study.root/"source_manifest.csv")
    complete="values" in study.gates.get("CONF",{})
    atomic_json({"completed_work_units":study.done,"all_requested_stages_executed":complete,"gates":study.gates,
        "maximum_phase1_reconstruction_passes":9,"actual_phase1_reconstruction_passes":study.audit["gate"]["additional_smoother_passes"],
        "wall_seconds_per_method":43200,"peak_RAM_bytes_max":16*1024**3,"point_estimation_only":True},study.root/"computational_guard.json")
    report(study,primary)
    save_plot(study)
    verify_history(study.root)
    paths += [study.root/p for p in ("experiment_config.json","historical_reference_metrics.json","source_manifest.csv","method_specification.md",
        "decision_summary.csv","mechanism_flags.json","computational_guard.json","noninterference_verification.json","execution_report.md")]
    if not all(p.is_file() and p.stat().st_size>0 for p in paths):
        raise RuntimeError("Required 37F outputs missing; restart material preserved")
    marker={"primary_status":primary,"completed_work_units":study.done,"scientific_early_stop":not complete,
        "all_requested_stages_executed":complete,"required_output_files":len(paths),"historical_noninterference_passed":True}
    atomic_json(marker,study.root/"_COMPLETED.json")
    atomic_json({"execution_status":"COMPLETED",**marker},study.root/"progress_status.json")
    remove_restart_checkpoints(study.root)
