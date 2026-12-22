"""Null leakage by frozen support provenance; no covariance inference."""
import numpy as np
from src.ssm.synthetic_meg_geometry import geometry_summary
from src.stats.tempered_support import STAGES,unit,atomic_csv,atomic_json,load_development

CLASS_NAMES={1:"consensus",2:"alpha_only",3:"moment_only",4:"excluded"}


def edge_diagnostics(data,fit,evaluation,classes,meta):
    _,obs,_=geometry_summary(data["C"],data["R"])
    estimated=np.asarray(fit["A"])
    norms=np.linalg.norm(estimated,axis=0)
    return [{**meta,"target":i,"source":j,"provenance_class":int(classes[i,j]),"provenance":CLASS_NAMES[int(classes[i,j])],
        "true_active":bool(data["mask"][i,j]),"retained":bool(fit["retained"][i,j]),
        "coefficient_SSE":float(np.sum(estimated[:,i,j]**2)),"estimated_lag_vector_norm":float(norms[i,j]),
        "integrated_GC":float(evaluation["integrated_GC_scores"][i,j]),
        "alpha_mean":float(fit["alpha_mean"][i,j]),"source_observability":float(obs[j]),
        "target_observability":float(obs[i]),"edge_observability":float(min(obs[i],obs[j]))}
        for i in range(len(classes)) for j in range(len(classes)) if i!=j]


def summarize_edges(edges,meta):
    selected=[r for r in edges if r["provenance_class"] in (1,2,3)]
    total=sum(r["coefficient_SSE"] for r in selected if not r["true_active"])
    rows=[]
    for cls in (1,2,3):
        group=[r for r in selected if r["provenance_class"]==cls]
        null=[r for r in group if not r["true_active"]]
        sse=sum(r["coefficient_SSE"] for r in null)
        average=lambda key:float(np.mean([r[key] for r in null])) if null else None
        rows.append({**meta,"provenance_class":cls,"provenance":CLASS_NAMES[cls],"retained_edges":len(group),
            "active_edges":len(group)-len(null),"null_edges":len(null),"active_fraction":(len(group)-len(null))/len(group) if group else None,
            "null_coefficient_RMSE":np.sqrt(sse/(5*len(null))) if null else None,"null_coefficient_SSE":sse,
            "fraction_total_retained_null_SSE":sse/total if total else None,
            "mean_null_lag_vector_norm":average("estimated_lag_vector_norm"),
            "median_null_lag_vector_norm":float(np.median([r["estimated_lag_vector_norm"] for r in null])) if null else None,
            "mean_null_integrated_GC":average("integrated_GC"),"mean_null_alpha":average("alpha_mean"),
            "mean_alpha":float(np.mean([r["alpha_mean"] for r in group])) if group else None,
            **{"mean_"+key:float(np.mean([r[key] for r in group])) if group else None
               for key in ("source_observability","target_observability","edge_observability")}})
    return rows


def excess_decomposition(hybrid,identity):
    differences={h["provenance_class"]:h["null_coefficient_SSE"]-next(
        r["null_coefficient_SSE"] for r in identity if r["provenance_class"]==h["provenance_class"]) for h in hybrid}
    positive=sum(max(value,0.) for value in differences.values())
    rows=[{"provenance_class":cls,"provenance":CLASS_NAMES[cls],"excess_null_SSE":value,
        "positive_excess_fraction":max(value,0.)/positive if positive else None,
        "dominant":bool(max(value,0.)/positive>=.5) if positive else False} for cls,value in differences.items()]
    return rows


def sign_audit(data,classes,meta):
    result=[]
    A=np.asarray(data["A"])
    for i,j in zip(*np.where(data["mask"])):
        q=float(np.mean(A[:-1,i,j]*A[1:,i,j]<0))
        result.append({**meta,"target":int(i),"source":int(j),"sign_change_fraction":q,
            "provenance_class":int(classes[i,j]),"provenance":CLASS_NAMES[int(classes[i,j])]})
    return result


def run_diagnostic(root,config,digest,progress,provider=load_development):
    path=root/STAGES["D0"]
    provenance_rows,edges,signs,manifest=[],[],[],[]
    for index,(n,rep) in enumerate((n,r) for n in config["development_networks"] for r in range(3)):
        progress.set(f"Phase 0 {n} r{rep+1}: saved 37F leakage",index)
        def create(network=n,replicate=rep):
            payload=provider(network,replicate)
            classes=payload["support"]["provenance"]
            meta={"network":network,"replicate":replicate}
            values=[]
            for method in ("G0_IDENTITY","G5_TDC_100_CURRENT"):
                fit=payload["fits"][method]["fit"]
                values.extend(edge_diagnostics(payload["data"],fit,fit["evaluation"],classes,{**meta,"method":method}))
            return {"edges":values,"signs":sign_audit(payload["data"],classes,meta),"audit":payload["audit"],
                "provenance":[{**meta,"target":i,"source":j,"provenance_class":int(classes[i,j]),
                    "provenance":CLASS_NAMES[int(classes[i,j])],"true_active":bool(payload["data"]["mask"][i,j]),
                    "retained":classes[i,j]!=4} for i in range(len(classes)) for j in range(len(classes)) if i!=j]}
        case=unit(root,digest,f"D0_{n}_{rep}",create)
        provenance_rows.extend(case["provenance"])
        edges.extend(case["edges"])
        signs.extend(case["signs"])
        manifest.append(case["audit"])
    pooled={method:summarize_edges([r for r in edges if r["method"]==method],{"method":method,"scope":"pooled edge/dataset counts"})
            for method in ("G0_IDENTITY","G5_TDC_100_CURRENT")}
    excess=excess_decomposition(pooled["G5_TDC_100_CURRENT"],pooled["G0_IDENTITY"])
    fractions=[]
    for cls in (1,2,3,4):
        active=[r for r in provenance_rows if r["true_active"]]
        selected=[r for r in active if r["provenance_class"]==cls]
        candidates=[r for r in provenance_rows if r["provenance_class"]==cls]
        fractions.append({"provenance_class":cls,"provenance":CLASS_NAMES[cls],"active_edges":len(selected),
            "candidate_edges":len(candidates),"active_fraction":len(selected)/len(candidates) if candidates else None,
            "P_class_given_active":len(selected)/len(active)})
    q=np.array([r["sign_change_fraction"] for r in signs])
    oscillation={"mean_q":float(q.mean()),"median_q":float(np.median(q)),"fraction_q_ge_0p50":float(np.mean(q>=.5)),
        "fraction_q_ge_0p75":float(np.mean(q>=.75)),"OSCILLATORY_LAG_STRUCTURE_MATERIAL":bool(np.mean(q>=.5)>=.25)}
    summary={"new_model_fits":0,"new_Kalman_RTS_passes":0,"new_GC_calls":0,"datasets":9,"excess_decomposition":excess,
        "provenance_summary":pooled,"active_distribution":fractions,"lag_sign":oscillation,
        "dominance_tie":sum(r["dominant"] for r in excess)>1,
        "aggregation":"pool coefficient SSE and null candidate counts; coefficient RMSE=sqrt(SSE/(5*null edges)); scientific gates use paired dataset means"}
    for name,rows in (("support_provenance",provenance_rows),("null_rmse_by_provenance",sum(pooled.values(),[])),
        ("null_sse_by_provenance",sum(pooled.values(),[])),("active_fraction_by_provenance",fractions),
        ("gp_excess_sse_decomposition",excess),("lag_sign_audit",signs),("reused_37f_manifest",manifest)):
        atomic_csv(rows,path/(name+".csv"))
    atomic_json(summary,path/"diagnostic_summary.json")
    progress.set("Phase 0 complete; no new fitting",9)
    return summary
