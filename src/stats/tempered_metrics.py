"""37G's triage and stricter null/active trade-off gates."""
import numpy as np
from src.stats.hybrid_gp_metrics import evaluate as previous_evaluate,support_gate,production_spectra
from src.stats.tempered_diagnostics import edge_diagnostics,summarize_edges
from src.ssm.tempered_kernels import IDENTITY,METHODS

ERRORS=("active_RMSE","zero_RMSE","active_lag_shape_error","active_spectral_gc_NRMSE")


def evaluate(data,fit,meta,true_spectra=None,n_frequencies=128):
    value=previous_evaluate(data,fit,meta,true_spectra,n_frequencies)
    if fit.get("provenance") is not None:
        edge=edge_diagnostics(data,fit,value,fit["provenance"],meta)
        value["null_by_provenance"]=summarize_edges(edge,meta)
    return value


def paired(evaluations,method,expected,identity=IDENTITY):
    groups={}
    for value in evaluations:
        row=value["row"]
        key=row["network"],row["replicate"]
        methods=groups.setdefault(key,{})
        if row["method"] in methods:
            raise ValueError("Duplicated paired method result")
        methods[row["method"]]=value
    selected=[v for _,v in sorted(groups.items()) if method in v]
    if len(selected)!=expected or any(m not in p or not p[m]["row"]["converged"] or
        not p[m]["row"].get("valid_for_comparison",True) for p in selected for m in ("IND-DENSE",identity,method)):
        raise RuntimeError("PRIMARY_FIT_INCOMPLETE: all requested paired fits must converge; none may be dropped")
    return selected


def assess(evaluations,method,expected=9,triage=False,runtime=None,identity=IDENTITY):
    pairs=paired(evaluations,method,expected,identity)
    mean=lambda name,key:float(np.mean([p[name]["row"][key] for p in pairs]))
    base="IND-DENSE"
    reduction=lambda name,key:1-mean(method,key)/max(mean(name,key),1e-30)
    unstable=lambda name:sum(int(p[name]["row"]["unstable_raw_final_fit"]) for p in pairs)
    values={"method":method,"paired_datasets":expected,"null_ratio":mean(method,"zero_RMSE")/mean(base,"zero_RMSE"),
        "active_reduction":reduction(base,"active_RMSE"),"lag_shape_reduction":reduction(base,"active_lag_shape_error"),
        "spectral_reduction":reduction(base,"active_spectral_gc_NRMSE"),"latent_MSE_ratio":mean(method,"smoothed_state_MSE")/mean(base,"smoothed_state_MSE"),
        "unstable_count_increase":unstable(method)-unstable(base),
        "A_norm_TPR_difference":mean(method,"A_norm_TPR")-mean(base,"A_norm_TPR"),"GC_TPR_difference":mean(method,"GC_TPR")-mean(base,"GC_TPR"),
        "latent_correlation_difference":mean(method,"global_correlation")-mean(base,"global_correlation")}
    minimal={"spectral_nondegradation":mean(method,"active_spectral_gc_NRMSE")<=mean(base,"active_spectral_gc_NRMSE"),
        "latent_MSE":mean(method,"smoothed_state_MSE")<=1.05*mean(base,"smoothed_state_MSE"),"stability":values["unstable_count_increase"]<=0}
    if triage:
        checks={**minimal,"null_gate":mean(method,"zero_RMSE")<=1.15*mean(base,"zero_RMSE"),
            "active_gate":mean(method,"active_RMSE")<=.92*mean(base,"active_RMSE")}
    else:
        checks={**minimal,"null_gate":mean(method,"zero_RMSE")<=1.10*mean(base,"zero_RMSE"),
            "active_gate":mean(method,"active_RMSE")<=.90*mean(base,"active_RMSE"),
            "A_norm_TPR":mean(method,"A_norm_TPR")>=mean(base,"A_norm_TPR")-.03,
            "GC_TPR":mean(method,"GC_TPR")>=mean(base,"GC_TPR")-.05,
            "latent_correlation":mean(method,"global_correlation")>=mean(base,"global_correlation")-.01,
            "additional_benefit":mean(method,"active_lag_shape_error")<=.85*mean(base,"active_lag_shape_error") or
                mean(method,"active_spectral_gc_NRMSE")<=.925*mean(base,"active_spectral_gc_NRMSE"),
            "incremental_value":mean(method,"active_RMSE")<=.95*mean(identity,"active_RMSE") or
                mean(method,"active_lag_shape_error")<=.90*mean(identity,"active_lag_shape_error") or
                mean(method,"active_spectral_gc_NRMSE")<=.95*mean(identity,"active_spectral_gc_NRMSE")}
    incremental={key:reduction(identity,key) for key in ("active_RMSE","active_lag_shape_error","active_spectral_gc_NRMSE")}
    resources={}
    if runtime is not None:
        costs={(r["network"],r["replicate"],r["method"]):r for r in runtime}
        tr,mr=[],[]
        for p in pairs:
            row=p[method]["row"]
            key=row["network"],row["replicate"]
            a,b=costs[(*key,identity)],costs[(*key,method)]
            tr.append(b["wall_seconds"]/max(a["wall_seconds"],1e-30))
            mr.append(b["peak_RAM_bytes"]/max(a["peak_RAM_bytes"],1))
        resources={"median_runtime_ratio":float(np.median(tr)),"median_RAM_ratio":float(np.median(mr)),
            "runtime_passed":bool(np.median(tr)<=2.5),"memory_passed":bool(np.median(mr)<=2.5),
            "absolute_resources_passed":all(r["resource_status"]=="WITHIN_CAPS" for r in runtime if r["method"] in (method,identity))}
    return {"method_id":method,"passed":bool(all(checks.values())),"checks":checks,"minimal_passed":bool(all(minimal.values())),
        "values":values,"incremental":incremental,"resources":resources,
        "method_means":{name:{key:mean(name,key) for key in (*ERRORS,"A_norm_TPR","GC_TPR","A_norm_AUPRC","GC_AUPRC",
            "global_correlation","smoothed_state_MSE")} for name in {base,identity,method}}}


def rank_triage(results):
    remaining=list(results)
    ordered=[]
    while remaining:
        best=min(r["values"]["null_ratio"] for r in remaining)
        ties=[r for r in remaining if r["values"]["null_ratio"]<=best+1e-4]
        chosen=min(ties,key=lambda r:(-r["values"]["spectral_reduction"],-r["values"]["active_reduction"],
            -r["values"]["lag_shape_reduction"],r["method_id"]))
        ordered.append(chosen)
        remaining.remove(chosen)
    return ordered


def select_survivors(results):
    candidates=[r for r in results if r["method_id"]!=IDENTITY]
    strict=[r for r in candidates if r["passed"]]
    if len(strict)>=2:
        return [r["method_id"] for r in rank_triage(strict)[:4]],"strict"
    minimal=[r for r in candidates if r["minimal_passed"]]
    if len(minimal)<2:
        return [],"fewer_than_two_minimal"
    return [r["method_id"] for r in rank_triage(minimal)[:2]],"minimum_survivor_fallback"


def select_winner(results):
    pool=[r for r in results if r["passed"] and r["method_id"]!=IDENTITY]
    if not pool:
        return None
    best=min(r["values"]["null_ratio"] for r in pool)
    ties=[r for r in pool if r["values"]["null_ratio"]-best<.02]
    return min(ties,key=lambda r:(-r["values"]["spectral_reduction"],-r["values"]["active_reduction"],
        -r["values"]["lag_shape_reduction"],r["resources"]["median_runtime_ratio"],r["method_id"]))


def pareto_front(results):
    rows=[]
    for result in results:
        mean=result["method_means"][result["method_id"]]
        costs=np.array([mean[k] for k in ("zero_RMSE","active_RMSE","active_spectral_gc_NRMSE")])
        dominated=any(np.all(np.array([other["method_means"][other["method_id"]][k] for k in
            ("zero_RMSE","active_RMSE","active_spectral_gc_NRMSE")])<=costs) and
            np.any(np.array([other["method_means"][other["method_id"]][k] for k in
            ("zero_RMSE","active_RMSE","active_spectral_gc_NRMSE")])<costs) for other in results)
        rows.append({"method":result["method_id"],"null_RMSE":costs[0],"active_RMSE":costs[1],"spectral_GC_NRMSE":costs[2],"pareto_front":not dominated})
    return rows


def bootstrap(evaluations,method,samples=5000):
    pairs=paired(evaluations,method,9)
    seed=3790000+METHODS.index(method)
    rng=np.random.default_rng(seed)
    index=rng.integers(0,9,size=(samples,9))
    result=[]
    for key in ERRORS:
        difference=np.array([p[method]["row"][key]-p["IND-DENSE"]["row"][key] for p in pairs])
        draws=difference[index].mean(axis=1)
        result.append({"method":method,"metric":key,"mean_difference":float(difference.mean()),"CI_low":float(np.quantile(draws,.025)),
            "CI_high":float(np.quantile(draws,.975)),"seed":seed,"resamples":samples,"descriptive_only":True})
    return result
