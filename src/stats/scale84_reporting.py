"""37H absolute scale results, resource evidence and honest early-stop reports."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.scale84_support import PARENT,METHODS,atomic_csv,atomic_json,file_hash
from src.stats.scale84_benchmark import BENCHMARK,LOWER,flat_metrics
from src.utils.pipeline_resource_monitor import aggregate_resource_sessions,NA

SCIENCE_TABLES=("geometry_summary","true_smoother_summary","support_summary","latent_recovery","A_recovery",
    "A_norm_network_ranking","spectral_gc_recovery","spectral_gc_network_ranking","method_comparison_summary",
    "scale_comparison_37g_vs_37h","scale_retention_flags","computational_scaling_summary","bottleneck_summary")
RESOURCE_TABLES=("resource_samples","stage_resource_summary","method_resource_summary","dataset_resource_summary",
    "run_resource_summary","iteration_timing")
FIGURES=("geometry_singular_spectrum","37g_vs_37h_absolute_metrics","37g_vs_37h_relative_retention",
    "support_recall_by_network","A_recovery_by_method","network_AUPRC_by_method","spectral_gc_NRMSE_by_method",
    "spectral_gc_AUPRC_by_method","latent_correlation_by_method","wall_time_by_pipeline_stage",
    "wall_time_fraction_by_pipeline_stage","CPU_utilization_by_pipeline_stage","peak_RAM_by_pipeline_stage",
    "pilot_resource_timeline","method_runtime_scaling","method_RAM_scaling")
LEAVES={"INITIALIZATION","KALMAN_FILTER","RTS_SMOOTHER","SUFFICIENT_STATISTICS","A_ROW_UPDATES","ALPHA_UPDATE",
    "ELBO_OR_OBJECTIVE","STABILITY_CHECK","CONVERGENCE_CHECK","LATENT_EVALUATION","A_EVALUATION",
    "SPECTRAL_GC","NETWORK_RANKING","CHECKPOINT_WRITE"}


def csv(rows,path,reason="stage not opened"):
    atomic_csv(rows if len(rows) else [{"status":"NOT_RUN","reason":reason}],path)


def text_file(value,path):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(value,encoding="utf8")
    os.replace(temporary,path)


def numeric(value):
    try:
        result=float(value)
        return result if np.isfinite(result) else None
    except (ValueError,TypeError):
        return None


def show(value):
    number=numeric(value)
    return f"{number:.8g}" if number is not None else str(value)


def metric_summaries(study):
    rows=[]
    for e in study.records["evaluations"]:
        rows.append({**e["row"],**flat_metrics(e)})
    stats=[]
    if rows:
        frame=pd.DataFrame(rows)
        for method,group in frame.groupby("method"):
            for metric in BENCHMARK:
                values=group[metric]
                stats.append({"method":method,"metric":metric,"datasets":len(group),"expected_datasets":9,
                    "all_nine_completed":len(group)==9,"scope":"all nine datasets" if len(group)==9 else "partial completed fits only",
                    "mean":float(values.mean()),"median":float(values.median()),"standard_deviation":float(values.std(ddof=1)) if len(values)>1 else NA})
                for network,subset in group.groupby("network"):
                    stats.append({"method":method,"metric":metric,"network":int(network),"datasets":len(subset),
                        "scope":"per-network mean","mean":float(subset[metric].mean())})
    csv(stats,study.root/"metric_aggregation.csv",study.reason)
    comparisons=[]
    for metric,old in study.benchmark.items():
        selected=[r[metric] for r in rows if r["method"]=="G2_TDC_025"]
        new=float(np.mean(selected)) if len(selected)==9 else None
        comparisons.append({"metric":metric,"direction":"lower" if metric in LOWER else "higher",
            "37G_20x40":old,"37G_supplied_rounded":BENCHMARK[metric],"37H_84x155":new if new is not None else "NOT_RUN",
            "absolute_difference":new-old if new is not None else "NOT_RUN","relative_ratio":new/old if new is not None else "NOT_RUN",
            "percent_change":100*(new/old-1) if new is not None else "NOT_RUN","completed_37H_datasets":len(selected),
            "expected_37H_datasets":9,"scope":"mean across all nine datasets"})
    csv(comparisons,study.root/"scale_comparison_37g_vs_37h.csv")
    description=study.gates.get("descriptive_scale",{})
    checks=[{"check":k,"status":"PASS" if v else "FAIL","descriptive_only":True} for k,v in description.get("checks",{}).items()]
    for baseline in ("IND-DENSE","IND-HARD-REFIT"):
        pairs={}
        for e in study.records["evaluations"]:
            r=e["row"]
            pairs.setdefault((r["network"],r["replicate"]),{})[r["method"]]=r
        if len(pairs)!=9 or any(baseline not in p or "G2_TDC_025" not in p for p in pairs.values()):
            continue
        for metric in ("active_RMSE","zero_RMSE","active_lag_shape_error","active_spectral_gc_NRMSE","A_norm_TPR","GC_TPR",
                       "global_correlation","smoothed_state_MSE","unstable_raw_final_fit"):
            fn=sum if metric=="unstable_raw_final_fit" else np.mean
            a=float(fn([p[baseline][metric] for p in pairs.values()]))
            b=float(fn([p["G2_TDC_025"][metric] for p in pairs.values()]))
            checks.append({"baseline":baseline,"metric":metric,"baseline_value":a,"G2_value":b,"difference":b-a,
                "ratio":b/a if a else NA,"reduction":1-b/a if a else NA,"paired_datasets":9,"descriptive_only":True})
    csv(checks,study.root/"method_comparison_summary.csv",study.reason)
    csv([{"criterion":k,"status":"PASS" if v else "FAIL","descriptive_only":True}
        for k,v in description.get("strong_retention_flags",{}).items()],study.root/"scale_retention_flags.csv",study.reason)
    return comparisons


def computational_scaling(study):
    old=pd.read_csv(PARENT/"phase_2_confirmation/fit_summary.csv")
    rows=[]
    for metric,a,b in (("source_count",20,84),("sensor_count",40,155),("companion_state_dimension",100,420),
        ("dense_A_coefficient_count",2000,35280),("offdiagonal_directed_groups",380,6972),("observation_matrix_entries",800,13020)):
        rows.append({"kind":"dimension","metric":metric,"37G_20x40":a,"37H_84x155":b,"scale_factor":b/a})
    for method in METHODS:
        alias="WINNING-KERNEL-HYBRID" if method=="G2_TDC_025" else method
        reference=old[old.method==alias]
        fits=[r for r in study.records["fits"] if r["method"]==method]
        for metric,column,divisor in (("wall_seconds","wall_seconds",1.),("peak_RSS_GiB","peak_RAM_bytes",2**30)):
            a=float(reference[column].mean()/divisor)
            b=float(np.mean([r[column] for r in fits])/divisor) if len(fits)==9 else None
            rows.append({"kind":"measured","method":method,"metric":metric,"37G_20x40":a,
                "37H_84x155":b if b is not None else "NOT_RUN","scale_factor":b/a if b is not None else "NOT_RUN",
                "37H_completed_fits":len(fits),"reference_scope":"37G confirmation nine fits; fit plus evaluation, excluding shared selector for restricted refits",
                "37H_scope":"nine fits including evaluation; process tree RSS includes coordinator; scope differs from isolated 37G worker RSS"})
    resource=pd.read_csv(study.root/"run_resource_summary.csv").iloc[0]
    rows.append({"kind":"measured","metric":"total_experiment_wall_seconds","37G_20x40":NA,
        "37H_84x155":resource["wall_seconds"],"scale_factor":NA,
        "reference_scope":"no directly comparable 37G full-run wall measurement; historical sweep includes kernel selection"})
    csv(rows,study.root/"computational_scaling_summary.csv")
    return rows


def bottlenecks(study,resources):
    stages=resources["stages"]
    rows=[]
    if len(stages):
        stages=stages.copy()
        stages["component"]=stages.stage.str.rsplit('/',n=1).str[-1]
        for method in METHODS:
            selected=stages[(stages.method==method)&stages.component.isin(LEAVES)] if "method" in stages else stages.iloc[:0]
            if not len(selected):
                continue
            sums=selected.groupby("component").wall_seconds.sum().sort_values(ascending=False)
            # Excludes parent fit/FINAL_SMOOTHER/STABILITY_PROJECTION envelopes.
            total=float(sums.sum())
            for rank,(name,wall) in enumerate(sums.head(3).items(),1):
                group=selected[selected.component==name]
                rows.append({"method":method,"rank":rank,"component":name,"wall_seconds":float(wall),
                    "fraction_of_timed_leaf_stages":float(wall/total),"CPU_efficiency":float(group.process_cpu_seconds.sum()/max(wall*(os.cpu_count() or 1),1e-30)),
                    "peak_RSS_GiB":numeric(pd.to_numeric(group.peak_RSS_GiB,errors="coerce").max()) or NA,
                    "scope":"completed or interrupted work; disjoint computational leaf timers; timing overhead outside leaves excluded"})
            for label,column in (("peak_RAM_stage","peak_RSS_GiB"),("I/O_heavy_stage","write_GiB")):
                values=pd.to_numeric(selected[column],errors="coerce")
                if values.notna().any():
                    row=selected.loc[values.idxmax()]
                    rows.append({"method":method,"diagnostic":label,"component":row.component,"value":float(values.max())})
    csv(rows,study.root/"bottleneck_summary.csv",study.reason)
    return rows


def figures(study,resources,comparison,scaling):
    import matplotlib.pyplot as plt
    root=study.root/"plots"
    manifest=[]
    sample,stages=resources["samples"],resources["stages"]
    for name in FIGURES:
        fig,ax=plt.subplots(figsize=(10,5))
        available=False
        if name=="geometry_singular_spectrum" and study.geometry and study.geometry.get("C") is not None:
            C=study.geometry["C"]
            ax.semilogy(np.arange(1,C.shape[1]+1),np.linalg.svd(C/np.sqrt(.6),compute_uv=False),"o-",ms=3)
            ax.set(xlabel="Singular value index",ylabel="Noise-whitened singular value")
            available=True
        elif name in ("37g_vs_37h_absolute_metrics","37g_vs_37h_relative_retention") and len(study.records["fits"])==27:
            keys=("active_RMSE","zero_RMSE","A_norm_AUPRC","GC_AUPRC","active_spectral_gc_NRMSE","global_correlation")
            selected=[next(r for r in comparison if r["metric"]==k) for k in keys]
            x=np.arange(len(keys))
            if "absolute" in name:
                ax.bar(x-.2,[r["37G_20x40"] for r in selected],.4,label="37G 20/40")
                ax.bar(x+.2,[r["37H_84x155"] for r in selected],.4,label="37H 84/155")
                ax.legend()
            else:
                ax.bar(x,[r["relative_ratio"] for r in selected])
                ax.axhline(1,color="black",ls="--")
                ax.set_ylabel("37H / 37G (errors: lower; scores: higher)")
            ax.set_xticks(x,keys,rotation=20,ha="right")
            available=True
        elif name=="support_recall_by_network" and study.records["support"]:
            frame=pd.DataFrame(study.records["support"])
            grouped=frame.groupby("network")[["active_retained","active_total"]].sum()
            ax.bar(grouped.index.astype(str),grouped.active_retained/grouped.active_total)
            ax.axhline(.85,color="black",ls="--")
            ax.set_ylabel("Pooled recall within network; completed screens")
            available=True
        elif name in ("A_recovery_by_method","network_AUPRC_by_method","spectral_gc_NRMSE_by_method","spectral_gc_AUPRC_by_method","latent_correlation_by_method") and study.records["evaluations"]:
            key={"A_recovery_by_method":"active_RMSE","network_AUPRC_by_method":"A_norm_AUPRC",
                "spectral_gc_NRMSE_by_method":"active_spectral_gc_NRMSE","spectral_gc_AUPRC_by_method":"GC_AUPRC",
                "latent_correlation_by_method":"global_correlation"}[name]
            for i,method in enumerate(METHODS):
                values=[e["row"][key] for e in study.records["evaluations"] if e["row"]["method"]==method]
                if values:
                    ax.scatter(np.full(len(values),i),values)
            ax.set(xticks=range(3),xticklabels=METHODS,ylabel=key)
            available=True
        elif name in ("wall_time_by_pipeline_stage","wall_time_fraction_by_pipeline_stage","CPU_utilization_by_pipeline_stage","peak_RAM_by_pipeline_stage") and len(stages):
            selected=stages.copy()
            selected["component"]=selected.stage.str.rsplit('/',n=1).str[-1]
            selected=selected[selected.component.isin(LEAVES|{"GEOMETRY_BUILD","STAGE0_IMPLEMENTATION_VALIDATION"})]
            if len(selected):
                if name.startswith("wall_time"):
                    values=selected.groupby("component").wall_seconds.sum()
                    if "fraction" in name:
                        values=values/values.sum()
                else:
                    key="mean_normalized_CPU_percent" if name.startswith("CPU") else "peak_RSS_GiB"
                    selected[key]=pd.to_numeric(selected[key],errors="coerce")
                    values=selected.groupby("component")[key].max()
                values=values.dropna().sort_values().tail(12)
                if len(values):
                    ax.barh(values.index,values.values)
                    available=True
        elif name=="pilot_resource_timeline" and len(sample):
            chosen=sample[(pd.to_numeric(sample.network,errors="coerce")==380100)&(pd.to_numeric(sample.replicate,errors="coerce")==0)]
            if len(chosen):
                x=chosen.sample_monotonic-chosen.sample_monotonic.min()
                ax.plot(x,chosen.RSS_bytes/2**30,label="Process tree RSS (GiB)")
                ax.plot(x,chosen.CPU_core_equivalents,label="CPU cores")
                ax.set_xlabel("Pilot elapsed seconds")
                ax.legend()
                available=True
        elif name in ("method_runtime_scaling","method_RAM_scaling"):
            key="wall_seconds" if "runtime" in name else "peak_RSS_GiB"
            selected=[r for r in scaling if r.get("method") and r["metric"]==key and numeric(r["37H_84x155"]) is not None]
            if selected:
                x=np.arange(len(selected))
                ax.bar(x-.2,[r["37G_20x40"] for r in selected],.4,label="37G")
                ax.bar(x+.2,[r["37H_84x155"] for r in selected],.4,label="37H")
                ax.set_xticks(x,[r["method"] for r in selected])
                ax.set_ylabel(key)
                ax.legend()
                available=True
        if not available:
            ax.axis("off")
            ax.text(.5,.55,"NOT_RUN",ha="center",va="center",fontsize=22)
            ax.text(.5,.4,study.reason or "Required stage or nine-dataset aggregate unavailable",ha="center",va="center",wrap=True)
        ax.set_title(name.replace('_',' ')+( "" if available else " (stage not reached)"))
        fig.tight_layout()
        temporary=root/(name+".tmp")
        fig.savefig(temporary,format="png",dpi=130)
        plt.close(fig)
        os.replace(temporary,root/(name+".png"))
        manifest.append({"figure":name+".png","status":"AVAILABLE" if available else "NOT_RUN",
            "reason":"" if available else study.reason or "Required stage not reached"})
    atomic_csv(manifest,study.root/"figure_manifest.csv")


def report(study,comparison,bottleneck_rows):
    run=pd.read_csv(study.root/"run_resource_summary.csv").iloc[0]
    geometry=study.geometry["summary"] if study.geometry else {"status":"NOT_RUN"}
    description=study.gates.get("descriptive_scale",{})
    support=description.get("support",{})
    if "GEOMETRY_NOT_QUALIFIED" in study.status or "OBSERVABILITY_NOT_QUALIFIED" in study.status:
        cause="observation geometry"
        next_step="5. revisit observation geometry"
    elif "COMPUTE_LIMITED" in study.status:
        cause="computational scaling"
        top=[r.get("component","") for r in bottleneck_rows if r.get("rank")==1]
        next_step="4. optimize A/alpha row updates" if top and all(t in ("A_ROW_UPDATES","ALPHA_UPDATE") for t in top) else "3. optimize the Kalman/RTS implementation"
    elif "SCREEN_DEGRADED" in study.status:
        cause="support screening"
        next_step="2. revise the screen for Mx=84"
    elif study.status=="SCALE_84X155_VALIDATED":
        cause="no dominant failure identified within this single-trial scale check"
        next_step="1. proceed to NLGC-matched three-trial T=3x1000 evaluation"
    else:
        cause="mixed or insufficient evidence"
        next_step="3. optimize the Kalman/RTS implementation"
    lines=["# Experiment 37H execution report","",f"Primary status: **{study.status}**.","",study.reason or "All requested scale evaluation stages completed.","",
        f"Completed scale fits: **{len(study.records['fits'])}/27**. All-nine-dataset results are reported only after all required paired fits complete.","",
        "## A. Geometry and observability","","| Quantity | Value |","|---|---:|"]
    lines += [f"| {k} | {show(v)} |" for k,v in geometry.items()]
    lines += ["",f"True-parameter smoother: {json.dumps(study.records['true_smoother'],default=str) if study.records['true_smoother'] else 'NOT_RUN'}. Estimated-model recovery is recorded in latent_recovery.csv.","",
        "## B. Computational feasibility","",f"Observed coordinator wall time across sessions: {show(run['wall_seconds'])} seconds. Peak sampled process-tree RAM: {show(run['peak_RSS_GiB'])} GiB.","",
        f"Hard envelope: 24 hours per method/dataset; {study.config['limits']['RAM_bytes']/2**30:.4f} GiB process-tree RSS; disk reserve {study.config['limits']['disk_reserve_bytes']/2**30:g} GiB. Historical warnings at 12 hours / 16 GiB do not stop execution.","",
        "Per-dataset, per-method and stage CPU efficiency, memory and I/O measurements are in the resource tables. A stage shorter than the sampling interval can have NOT_AVAILABLE sample statistics. Interrupted work remains in resource summaries, even when no scientific fit completes.","",
        "## C. Frozen support screen","",json.dumps(support,sort_keys=True) if support else "NOT_RUN as an all-nine-dataset aggregate. Completed individual screens, if any, are in support_summary.csv.","",
        "Support uses the unchanged top-8 ALPHA union top-8 MOMENT rule. The support artifact is committed before its truth audit. Poor support recall does not control pilot continuation.","",
        "## D/E. Absolute 84/155 results beside 37G","","| Metric | 37G 20/40 | 37H 84/155 | Absolute change | Relative change (%) |","|---|---:|---:|---:|---:|"]
    lines += [f"| {r['metric']} | {show(r['37G_20x40'])} | {show(r['37H_84x155'])} | {show(r['absolute_difference'])} | {show(r['percent_change'])} |" for r in comparison]
    lines += ["","Primary aggregation is the arithmetic mean across nine datasets. metric_aggregation.csv also reports median, sample standard deviation and per-network means. Any partial completed fits are explicitly labelled and do not replace the all-nine aggregate.","",
        "The 5000-resample bootstrap uses seed 3819000 and resamples true networks while retaining all three noise replicates. With only three independent networks, intervals are approximate descriptive summaries. It is NOT_RUN if the required datasets did not finish.","",
        "## F. G2 versus IND","",json.dumps(description,sort_keys=True) if description else "NOT_RUN. No paired method or retention claims can be made before all nine datasets complete.","",
        "The old 37G scientific gates and strong-retention flags are descriptive only. No accuracy result changes the frozen method or which remaining dataset is executed. Restricted fit costs are shown separately from the shared IND-DENSE selector.","",
        "## G. Where compute is spent","","| Method | Rank | Component | Seconds | Fraction of timed leaves |","|---|---:|---|---:|---:|"]
    lines += [f"| {r['method']} | {r['rank']} | {r['component']} | {r['wall_seconds']:.6g} | {r['fraction_of_timed_leaf_stages']:.4f} |" for r in bottleneck_rows if r.get("rank")]
    if not bottleneck_rows:
        lines += ["| NOT_RUN | | No scale inference method reached | | |"]
    lines += ["","Parent method, final-smoother and stability-projection timers overlap their children and are excluded from leaf-time totals. Stage summaries include these envelopes for context; they must not be summed together. RAM is summed RSS of the coordinator and descendants, so shared pages can be counted in multiple processes. GPU availability and usage are recorded without changing the CPU solver.","",
        "Dense coefficient count grows 2000 to 35280 (17.64x); directed off-diagonal groups 380 to 6972 (18.3474x); observation entries 800 to 13020 (16.275x). computational_scaling_summary.csv contrasts these dimensions with measured, scope-labelled runtime/RAM ratios; unavailable ratios are not inferred from dimensional complexity.","",
        "## H. Limiting factor","",f"Evidence category: **{cause}**.","",
        "Geometry failures precede screen/parameter/GP/spectral evaluation and cannot establish their performance. When the full study finishes, compare the true-parameter smoother to estimated recovery, then screen recall, active A error and spectral error to distinguish observation, screening, estimation and propagation effects. Mixed evidence remains mixed.","",
        "## I. Next test","",next_step+". This is a recommendation only; no next experiment is implemented.","",
        "The study matches the dimensional scale of [Soleimani et al., NLGC (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9435442/). It uses the declared synthetic geometry and one T=1000 trial; it does not reproduce the original study's full simulation design.","",
        "Frozen input, source, geometry, network and data hashes accompany this report. Historical noninterference is checked after report generation and before publishing _COMPLETED.json. A declared gate stop can have a completion marker while all_requested_scale_fits_completed is false. Compute/numerical stops preserve restart checkpoints."]
    text_file("\n".join(lines)+"\n",study.root/"execution_report.md")
    atomic_json({"primary_status":study.status,"reason":study.reason,"limiting_factor":cause,"recommended_next_test":next_step},study.root/"decision_summary.json")


def finish(study):
    study.save()
    resources=aggregate_resource_sessions(study.root)
    comparison=metric_summaries(study)
    scaling=computational_scaling(study)
    bottleneck_rows=bottlenecks(study,resources)
    for name in SCIENCE_TABLES+("fit_summary","network_cluster_bootstrap"):
        path=study.root/(name+".csv")
        if not path.exists():
            csv([],path,study.reason or "Required stage not reached")
    for name in ("geometry_hashes","network_hashes","data_hashes"):
        if not (study.root/(name+".json")).exists():
            atomic_json({"status":"NOT_RUN","reason":study.reason},study.root/(name+".json"))
    figures(study,resources,comparison,scaling)
    report(study,comparison,bottleneck_rows)
    atomic_csv([{"path":path,"SHA256":sha} for path,sha in study.config["implementation_hashes"].items()],study.root/"source_manifest.csv")
    required=[study.root/(name+".csv") for name in SCIENCE_TABLES+RESOURCE_TABLES]
    required += [study.root/"plots"/(name+".png") for name in FIGURES]
    required += [study.root/"execution_report.md",study.root/"source_manifest.csv"]
    missing=[str(p) for p in required if not p.exists() or not p.stat().st_size]
    if missing:
        raise RuntimeError(f"37H required output integrity failed: {missing}")
    atomic_json({"passed":True,"required_outputs":[{"path":str(p),"SHA256":file_hash(p)} for p in required],
        "all_requested_scale_fits_completed":len(study.records["fits"])==27},study.root/"output_integrity.json")
