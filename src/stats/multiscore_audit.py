"""37F staged audit; all numerical rules are declared before scores are inspected."""
import json
from pathlib import Path
import numpy as np
from src.ssm.multiscore_screens import single_rules,union_rules,select_sources,audit_support,choose_rule
from src.stats.multiscore_support import STAGES,D_ROOT,load_selector,unit,atomic_json,atomic_csv,file_hash,configuration_digest
from src.stats.multiscore_moments import prepare_scores
from src.stats.multiscore_diagnostics import score_rows,active_edges,rank_summary,missed_edges,complementarity,pair_summaries


def audit_case(values,truth,rules,meta):
    outputs={}
    for rule in rules:
        sources=select_sources(values["ranks"],rule)
        dataset,targets=audit_support(sources,truth,{**meta,"rule_id":rule["rule_id"]})
        outputs[rule["rule_id"]]={"sources":sources,"dataset":dataset,"targets":targets}
    return {"rules":outputs}


def aggregate(cases,rules):
    datasets,targets,networks,summaries=[],[],[],[]
    for case in cases:
        for result in case["rules"].values():
            datasets.append(result["dataset"])
            targets.extend(result["targets"])
    for rule in rules:
        rows=[r for r in datasets if r["rule_id"]==rule["rule_id"]]
        pairs={(r["network"],r["replicate"]) for r in rows}
        ids={n for n,_ in pairs}
        if len(rows)!=9 or len(pairs)!=9 or len(ids)!=3 or any({r for n,r in pairs if n==network}!={0,1,2} for network in ids):
            raise ValueError("All nine datasets from three networks and three replicates are required")
        per=[]
        for network in sorted(ids):
            selected=[r for r in rows if r["network"]==network]
            found,total,count=[sum(r[key] for r in selected) for key in ("active_retained","active_total","selected_offdiag")]
            value={"rule_id":rule["rule_id"],"network":network,"active_retained":found,"active_total":total,
                   "selected_offdiag":count,"recall":found/total,"precision":found/count}
            networks.append(value)
            per.append(value)
        found,total,count=[sum(r[key] for r in rows) for key in ("active_retained","active_total","selected_offdiag")]
        sizes=[t["support_size"] for t in targets if t["rule_id"]==rule["rule_id"]]
        recall,minimum=found/total,min(r["recall"] for r in per)
        summaries.append({**rule,"active_retained":found,"active_total":total,"selected_offdiag":count,
            "aggregate_recall":recall,"minimum_network_recall":minimum,"aggregate_precision":found/count,
            "mean_support_size":float(np.mean(sizes)),"median_support_size":float(np.median(sizes)),
            "maximum_support_size":max(sizes),"maximum_row_dimension":5*(1+max(sizes)),
            "qualified":bool(recall>=.95 and minimum>=.90 and max(sizes)<=16)})
    return datasets,targets,networks,summaries


def freeze_rule(root,specification):
    path=Path(root)/STAGES["P1B"]/"selected_screen_rule.json"
    guard=path.with_suffix(".sha256.json")
    if path.exists():
        if not guard.exists() or file_hash(path)!=json.loads(guard.read_text())["SHA256"] or json.loads(path.read_text())!=specification:
            raise ValueError("Frozen Phase-1 rule changed; no post-hoc rescue is permitted")
    else:
        atomic_json(specification,path)
        atomic_json({"SHA256":file_hash(path)},guard)
    return file_hash(path)


def historical_spectra(network):
    if network not in (370100,370101,370102):
        raise ValueError("Phase 1 cannot access confirmation truth")
    cfg=json.loads((D_ROOT/"experiment_config.json").read_text())
    value=unit(D_ROOT,configuration_digest(cfg),f"D1_truth_spectrum_{network}")
    if value is None:
        raise ValueError("Saved development truth GC is required; Phase 1 does not recompute GC")
    return value


def audit_family(root,digest,key,cases,rules,progress,done):
    outputs=[]
    for case in cases:
        meta=case["meta"]
        name=f"{key}_{meta['network']}_{meta['replicate']}"
        progress.set(f"{key} {meta['network']} r{meta['replicate']+1}: {len(rules)} rules",done)
        outputs.append(unit(root,digest,name,lambda c=case:audit_case(c["values"],c["truth"],rules,c["meta"])))
        done+=len(rules)
        progress.set(f"{key} support rules saved",done)
    return aggregate(outputs,rules),done


def no_screen_diagnostics(aggregates,edges,rank_rows):
    missed=[e for e in edges if all(e[s+"_rank"]>16 for s in ("ALPHA","ANORM","MOMENT","RES"))]
    retained=[e for e in edges if e not in missed]
    descriptors={}
    for key in ("true_five_lag_norm","true_integrated_spectral_GC","edge_observability"):
        descriptors[key]={"missed_mean":float(np.mean([e[key] for e in missed])) if missed else None,
            "others_mean":float(np.mean([e[key] for e in retained])) if retained else None,
            "missed_median":float(np.median([e[key] for e in missed])) if missed else None,
            "others_median":float(np.median([e[key] for e in retained])) if retained else None}
    ninety=[r for r in aggregates if r["aggregate_recall"]>=.90]
    return {"best_aggregate_recall":max(aggregates,key=lambda r:(r["aggregate_recall"],r["minimum_network_recall"])),
        "best_minimum_network_recall":max(aggregates,key=lambda r:(r["minimum_network_recall"],r["aggregate_recall"])),
        "smallest_support_for_90pct_aggregate_recall":min(ninety,key=lambda r:(r["mean_support_size"],r["rule_id"])) if ninety else None,
        "maximum_active_rank_by_score":{r["score"]:r["maximum_rank"] for r in rank_rows},
        "missed_by_all_top16_count":len(missed),"missed_by_all_top16":missed,"descriptive_missed_vs_others":descriptors,
        "scope":"descriptive edge/dataset summaries; repeated observation replicates are not independent scientific replications"}


def run_audit(root,config,digest,progress,provider=load_selector,spectra_provider=historical_spectra):
    root=Path(root)
    a,b=root/STAGES["P1A"],root/STAGES["P1B"]
    cases,manifests,values_rows,edges=[],[],[],[]
    done=0
    # All four scores on all nine datasets are validated before any audit.
    for n in config["development_networks"]:
        for rep in range(3):
            progress.set(f"Phase 1A {n} r{rep+1}: saved IND and moments",done)
            selector=provider(n,rep)
            values,manifest=prepare_scores(root,digest,n,rep,selector,progress)
            meta={"network":n,"replicate":rep}
            # These truth diagnostics cannot change scores or their ranks.
            edge=active_edges(selector,values,spectra_provider(n),meta)
            cases.append({"values":values,"truth":selector["data"]["mask"],"meta":meta})
            manifests.append(manifest)
            values_rows.extend(score_rows(values,meta))
            edges.extend(edge)
            done+=1
    passes=sum(r["additional_smoother_passes"] for r in manifests)
    if passes>9:
        raise RuntimeError("Phase-1 smoother reconstruction cap exceeded")
    for name,rows in (("score_values",values_rows),("score_rankings",values_rows),("moment_reconstruction_manifest",manifests),
        ("active_edge_ranks",edges),("active_edge_rank_summary",rank_summary(edges)),
        ("active_edge_rank_by_network",rank_summary(edges,True)),("missed_edge_diagnostics",missed_edges(edges))):
        atomic_csv(rows,a/(name+".csv"))
    singles=single_rules()
    atomic_csv(singles,a/"single_score_rules.csv")
    result,done=audit_family(root,digest,"P1A",cases,singles,progress,done)
    datasets,targets,networks,summaries=result
    for name,rows in (("single_score_dataset_metrics",datasets),("single_score_target_metrics",targets),
                      ("single_score_network_metrics",networks),("single_score_aggregate_metrics",summaries)):
        atomic_csv(rows,a/(name+".csv"))
    atomic_json({"single_rules":52,"datasets":9,"moment_reconstruction_passes":passes,"new_iterative_fits":0,
        "new_spectral_GC_calls":0,"qualified_single_rules":sum(r["qualified"] for r in summaries)},a/"phase_1a_summary.json")
    correlations,jaccards,rescues,decisions=complementarity(cases)
    overlaps,rescue_summary=pair_summaries(jaccards,rescues)
    for name,rows in (("pairwise_spearman",correlations),("pairwise_spearman_summary",decisions),("pairwise_jaccard",overlaps),
        ("pairwise_jaccard_by_target",jaccards),("pairwise_rescue_value",rescue_summary),
        ("pairwise_rescue_by_target",rescues),("complementarity_decisions",decisions)):
        atomic_csv(rows,b/(name+".csv"))
    generated=union_rules(decisions,summaries)
    frozen=unit(root,digest,"complementary_union_generation",lambda:{"rules":generated,"decisions":decisions})
    if frozen["rules"]!=generated or frozen["decisions"]!=decisions:
        raise ValueError("Complementarity candidate generation changed")
    atomic_csv(generated,b/"union_candidate_rules.csv",columns=["rule_id","scores","budgets"])
    if hasattr(progress,"total"):
        progress.total=9+9*52+9*len(generated)+54
    result,done=audit_family(root,digest,"P1B",cases,generated,progress,done)
    udatasets,utargets,unetworks,usummaries=result
    for name,rows in (("union_dataset_metrics",udatasets),("union_target_metrics",utargets),
        ("union_network_metrics",unetworks),("union_aggregate_metrics",usummaries)):
        atomic_csv(rows,b/(name+".csv"),columns=["rule_id","network","replicate","aggregate_recall","qualified"])
    all_summaries=summaries+usummaries
    winner=choose_rule(all_summaries)
    selected=({"selected":True,**winner,"parent_configuration_digest":digest,"selection":config["winner_selection"],
        "SCREEN_COMPRESSION_WEAK":bool(winner["mean_support_size"]>12 or winner["maximum_support_size"]>14)}
        if winner else {"selected":False,"primary_status":"MULTISCORE_SURE_SCREEN_NOT_FOUND","parent_configuration_digest":digest,
            "single_rules":52,"union_rules":len(generated),"support_size_max":16,"recall_min":.95,"minimum_network_recall_min":.90})
    signature=freeze_rule(root,selected)
    gate={"passed":winner is not None,"selected_rule_id":winner["rule_id"] if winner else None,"selected_rule_SHA256":signature,
        "single_rules":52,"union_rules":len(generated),"complementary_pairs":sum(r["COMPLEMENTARY"] for r in decisions),
        "development_datasets":9,"additional_smoother_passes":passes,"new_model_fits":0,"new_spectral_GC_calls":0,
        "confirmation_accessed":False,"selection_uses_development_truth":True}
    diagnostic=no_screen_diagnostics(all_summaries,edges,rank_summary(edges))
    atomic_json(diagnostic,b/"screen_diagnostics.json")
    atomic_csv(diagnostic["missed_by_all_top16"],b/"missed_by_all_scores_top16.csv")
    atomic_json(gate,b/"phase_1_gate.json")
    atomic_json({"execution_status":"PHASE_1_COMPLETE",**gate},root/"progress_status.json")
    return {"gate":gate,"selected":selected,"rule_SHA256":signature,"aggregates":all_summaries,"work_units":done,
        "single_aggregates":summaries,"union_aggregates":usummaries,"decisions":decisions,"rank_summary":rank_summary(edges),
        "diagnostics":diagnostic,"union_rules":generated}
