"""37G fixed-support kernel triage, full development and frozen confirmation."""
import json
from pathlib import Path
import numpy as np
from src.stats.tempered_support import (STAGES,METHODS,IDENTITY,CURRENT,SCREEN_SHA256,configuration_digest,initialize,
    load_development,screen_rule,unit,atomic_json,atomic_csv,file_hash)
from src.stats.tempered_diagnostics import run_diagnostic,edge_diagnostics,summarize_edges
from src.stats.tempered_metrics import assess,select_survivors,select_winner,pareto_front,bootstrap,support_gate,production_spectra
from src.stats.tempered_jobs import run_job
from src.stats.hybrid_gp_support import adapt_evaluation,small_dataset
from src.ssm.tempered_screen import make_support
from src.ssm.multiscore_screens import audit_support


def freeze_json(path,value):
    path=Path(path)
    guard=path.with_suffix(".sha256.json")
    if path.exists():
        if not guard.exists() or file_hash(path)!=json.loads(guard.read_text())["SHA256"] or json.loads(path.read_text())!=value:
            raise ValueError("Frozen 37G selection changed; no post-hoc rescue is allowed")
    else:
        atomic_json(value,path)
        atomic_json({"SHA256":file_hash(path)},guard)
    return file_hash(path)


class Study:
    def __init__(self,root,config,digest,progress):
        self.root,self.config,self.digest,self.progress=Path(root),config,digest,progress
        self.records={phase:{key:[] for key in ("evaluations","fits","runtime","support","support_manifest","bootstrap")}
                      for phase in ("T","DEV","CONF")}
        self.gates={}
        self.diagnostic=None
        self.done=0
        self.unique=set()
        self.reference_cache={}
        self.survivors=[]
        self.selected=None
        self.selected_SHA256=None

    def save(self,phase):
        r=self.records[phase]
        evaluations=r["evaluations"]
        rows={"fit_summary":r["fits"],"runtime":r["runtime"],"A_recovery":[e["A_recovery"] for e in evaluations],
            "lag_shape":[e["A_recovery"] for e in evaluations],"spectral_gc":[e["spectral"] for e in evaluations],
            "null_recovery":[e["A_recovery"] for e in evaluations],"latent_recovery":[e["latent"] for e in evaluations],
            "network_ranking_A_norm":[e["ranking_A"] for e in evaluations],"network_ranking_GC":[e["gc_ranking"] for e in evaluations],
            "null_by_provenance":[row for e in evaluations for row in e.get("null_by_provenance",[])],
            "support_manifest":r["support_manifest"],"support_recall":r["support"],"paired_bootstrap":r["bootstrap"]}
        for name,values in rows.items():
            if values:
                atomic_csv(values,self.root/STAGES[phase]/(name+".csv"))

    def context(self,network,rep):
        name=f"DEV_context_{network}_{rep}"
        payload=unit(self.root,self.digest,name,lambda:load_development(network,rep,False))
        return name,payload,file_hash(self.root/"artifacts"/(name+".pkl"))

    def references(self,network,rep):
        key=network,rep
        if key not in self.reference_cache:
            self.reference_cache[key]=load_development(network,rep)
        return self.reference_cache[key]

    def job(self,method,meta,**kwargs):
        job={"kind":"fit","config":self.config,"method":method,"meta":meta,
            "rule_artifact":str(self.root/"frozen_37f_screen_rule.json"),"rule_SHA256":SCREEN_SHA256,
            "label":f"{meta['stage']} {meta['network']} r{meta['replicate']+1} {meta['method']}",**kwargs}
        if meta["stage"]=="CONF":
            job.update(selected_kernel_artifact=str(self.root/STAGES["DEV"]/"selected_kernel.json"),selected_kernel_SHA256=self.selected_SHA256)
        return job

    def record(self,phase,network,rep,method,value,cost,evaluation=True,actual_method=None):
        meta={"stage":phase,"split":"confirmation" if phase=="CONF" else "development","network":network,"replicate":rep,"method":method}
        last=value["last_iteration"]
        row={**meta,**cost,"converged":value["converged"],"n_iter":value["n_iter"],"actual_kernel_method":actual_method or method,
            "final_radius":value["final_radius"],"spectral_radius_before_projection":last["spectral_radius_before_projection"],
            "stability_correction_applied":last["stability_projection"],"truth_evaluated":evaluation,
            **value["component_seconds"],"support_SHA256":value.get("support_SHA256"),"screen_SHA256":SCREEN_SHA256}
        if hasattr(value["model"],"initialization_hashes_"):
            row.update(initial_A_SHA256=value["model"].initialization_hashes_["A"],initial_alpha_SHA256=value["model"].initialization_hashes_["alpha"])
        selector=(next((r for r in self.records["CONF"]["fits"] if r["network"]==network and r["replicate"]==rep and r["method"]=="IND-DENSE"),{})
            if phase=="CONF" else self.reference_cache.get((network,rep),{}).get("fits",{}).get("IND-DENSE",{}).get("resources",{}))
        shared=selector.get("wall_seconds",0.) if method!="IND-DENSE" else 0.
        row.update(IND_selector_seconds=shared if method!="IND-DENSE" else cost["wall_seconds"],
            restricted_refit_seconds=cost["wall_seconds"] if method!="IND-DENSE" else 0.,
            total_pipeline_wall_seconds=cost["wall_seconds"]+shared,
            pipeline_peak_RAM_bytes=max(cost["peak_RAM_bytes"],selector.get("peak_RAM_bytes",0)))
        self.records[phase]["fits"].append(row)
        self.records[phase]["runtime"].append(row)
        if evaluation:
            result=adapt_evaluation(value["evaluation"],method,meta)
            result["row"]["valid_for_comparison"]=cost["resource_status"]=="WITHIN_CAPS"
            self.records[phase]["evaluations"].append(result)
        key="CONF" if phase=="CONF" else "DEV",network,rep,method
        if key not in self.unique:
            self.unique.add(key)
            self.done+=1
        self.progress.set(f"{phase} {network} {method} saved",self.done)
        self.save(phase)

    def method_result(self,phase,network,rep,method):
        name=f"DEV_{network}_{rep}_{method}"
        context_name,context,signature=self.context(network,rep)
        meta={"stage":"DEV","split":"development","network":network,"replicate":rep,"method":method}
        if method in ("IND-DENSE",IDENTITY,CURRENT):
            reference=self.references(network,rep)["fits"][method]
            def reuse():
                fit=reference["fit"]
                evaluation=adapt_evaluation(fit["evaluation"],method,meta)
                # Archived dense baselines retain all required comparison
                # summaries but predate per-edge integrated-GC score arrays.
                # Provenance decomposition is required for restricted kernels.
                if method!="IND-DENSE":
                    edges=edge_diagnostics(context["data"],fit,evaluation,context["support"]["provenance"],meta)
                    evaluation["null_by_provenance"]=summarize_edges(edges,meta)
                return {**fit,"evaluation":evaluation,"source_support_SHA256":fit.get("support_SHA256"),
                    "support_SHA256":signature if method!="IND-DENSE" else None,"reuse_source":reference["source"],"reuse_SHA256":reference["SHA256"]}
            value=unit(self.root,self.digest,name,reuse)
            cost=reference["resources"]
        else:
            truth_name=f"DEV_truth_spectrum_{network}"
            unit(self.root,self.digest,truth_name,lambda:context["truth_spectra"])
            value,cost=run_job(self.root,self.digest,name,self.job(method,meta,data_name=context_name,support_name=context_name,
                truth_spectrum_name=truth_name),self.progress)
        if value is None or cost["resource_status"]!="WITHIN_CAPS":
            raise RuntimeError("RESOURCE_CAP_REACHED: kernel iteration/work-unit checkpoints preserved")
        if method!="IND-DENSE" and value["support_SHA256"]!=signature:
            raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE")
        if not value["converged"]:
            raise RuntimeError("PRIMARY_FIT_INCOMPLETE: no failed dataset is removed")
        self.record(phase,network,rep,method,value,cost)
        return value,cost

    def triage(self):
        for network in self.config["development_networks"]:
            for method in ("IND-DENSE",*METHODS):
                self.method_result("T",network,0,method)
        r=self.records["T"]
        results=[assess(r["evaluations"],method,3,True,r["runtime"]) for method in METHODS]
        survivors,route=select_survivors(results)
        self.survivors=survivors
        rows=[{"method":result["method_id"],**result["values"],"strict_passed":result["passed"],
            "minimal_passed":result["minimal_passed"],"advanced":result["method_id"] in survivors,"route":route,
            "failed_checks":','.join(k for k,v in result["checks"].items() if not v)} for result in results]
        atomic_csv(rows,self.root/STAGES["T"]/"triage_decision.csv")
        self.gates["T"]={"passed":bool(survivors),"survivors":survivors,"route":route,"results":results}
        frozen={"survivors":survivors,"route":route,"configuration_digest":self.digest}
        freeze_json(self.root/STAGES["DEV"]/"kernel_survivors.json",frozen)
        return bool(survivors)

    def development(self):
        methods=list(dict.fromkeys(("IND-DENSE",IDENTITY,CURRENT,*self.survivors)))
        support=[]
        for network in self.config["development_networks"]:
            for rep in range(3):
                _,context,_=self.context(network,rep)
                row,_=audit_support(context["support"]["sources"],context["data"]["mask"],{"network":network,"replicate":rep})
                support.append(row)
                for method in methods:
                    self.method_result("DEV",network,rep,method)
        gate=support_gate(support,.95,.90)
        historical=json.loads((self.root/"historical_reference_metrics.json").read_text())["37F_gate"]["support"]
        if not gate["passed"] or gate["aggregate_recall"]!=historical["aggregate_recall"] or gate["aggregate_precision"]!=historical["aggregate_precision"]:
            raise ValueError("FROZEN_37F_SUPPORT_REPRODUCTION_FAILURE")
        r=self.records["DEV"]
        results=[assess(r["evaluations"],method,9,False,r["runtime"]) for method in methods if method!="IND-DENSE"]
        winner=select_winner([result for result in results if result["method_id"] in self.survivors])
        self.gates["DEV"]={"passed":winner is not None,"support":gate,"results":results,"selected_method":winner["method_id"] if winner else None}
        atomic_json(self.gates["DEV"],self.root/STAGES["DEV"]/"development_gate.json")
        atomic_csv(pareto_front(results),self.root/STAGES["DEV"]/"kernel_pareto_front.csv")
        atomic_csv([{"method":result["method_id"],**result["incremental"],"passed":result["checks"]["incremental_value"]} for result in results],
            self.root/STAGES["DEV"]/"gp_incremental_value.csv")
        r["bootstrap"]=[row for method in self.survivors for row in bootstrap(r["evaluations"],method,self.config["bootstrap_samples"])]
        self.save("DEV")
        selected=({"selected":True,**self.config["kernel_definitions"][winner["method_id"]],"screen_SHA256":SCREEN_SHA256,
            "configuration_digest":self.digest,"development_values":winner["values"],"development_resources":winner["resources"]}
            if winner else {"selected":False,"primary_status":"NO_KERNEL_RESOLVES_NULL_ACTIVE_TRADEOFF","configuration_digest":self.digest})
        self.selected=selected
        self.selected_SHA256=freeze_json(self.root/STAGES["DEV"]/"selected_kernel.json",selected)
        return winner is not None

    def confirmation(self):
        if not self.selected or not self.selected["selected"]:
            raise ValueError("Confirmation requires a frozen development winner")
        selected_path=self.root/STAGES["DEV"]/"selected_kernel.json"
        if file_hash(selected_path)!=self.selected_SHA256:
            raise ValueError("Frozen kernel changed")
        atomic_json({"numerical_configuration":self.config,"selected_kernel_SHA256":self.selected_SHA256,"screen_SHA256":SCREEN_SHA256},
            self.root/STAGES["CONF"]/"config.json")
        pending=[]
        rule=screen_rule()
        for network in self.config["confirmation_networks"]:
            for rep in range(3):
                data_name=f"CONF_data_{network}_{rep}"
                payload=unit(self.root,self.digest,data_name,lambda n=network,r=rep:small_dataset(n,r,self.config,"D2"))
                meta={"stage":"CONF","split":"confirmation","network":network,"replicate":rep,"method":"IND-DENSE"}
                selector_name=f"CONF_{network}_{rep}_IND-DENSE"
                selector,cost=run_job(self.root,self.digest,selector_name,self.job("IND-DENSE",meta,data_name=data_name,selector_only=True),self.progress)
                if selector is None or cost["resource_status"]!="WITHIN_CAPS":
                    raise RuntimeError("RESOURCE_CAP_REACHED: confirmation selector retained")
                if not selector["converged"]:
                    raise RuntimeError("PRIMARY_FIT_INCOMPLETE: confirmation selector did not converge")
                self.record("CONF",network,rep,"IND-DENSE",selector,cost,False)
                support_name=f"CONF_support_{network}_{rep}"
                support=unit(self.root,self.digest,support_name,lambda s=selector:{"support":make_support(
                    s["alpha_mean"],s["A"],s["screen_values"],rule,SCREEN_SHA256)})["support"]
                signature=file_hash(self.root/"artifacts"/(support_name+".pkl"))
                for i,sources in enumerate(support["sources"]):
                    self.records["CONF"]["support_manifest"].extend({**meta,"target":i,"source":int(j),"self_group":i==j,
                        "provenance_class":int(support["provenance"][i,j]),"support_SHA256":signature,"screen_SHA256":SCREEN_SHA256,
                        "row_dimension":5*len(sources),"initial_A_SHA256":support["initial_A_SHA256"],
                        "initial_alpha_SHA256":support["initial_alpha_SHA256"]} for j in sources)
                pending.append((meta,data_name,payload["data"],selector_name,selector,cost,support_name,support,signature))
        # Truth recall is calculated only after all nine supports are frozen.
        for meta,_,data,_,_,_,_,support,_ in pending:
            audit,_=audit_support(support["sources"],data["mask"],meta)
            self.records["CONF"]["support"].append(audit)
        support_result=support_gate(self.records["CONF"]["support"],.95,.90)
        self.save("CONF")
        if not support_result["passed"]:
            self.gates["CONF"]={"passed":False,"support":support_result,"stage_event":"FROZEN_37F_SCREEN_NOT_CONFIRMED"}
            atomic_json(self.gates["CONF"],self.root/STAGES["CONF"]/"confirmation_gate.json")
            return "KERNEL_DEVELOPMENT_SUCCESS_SCREEN_NOT_CONFIRMED"
        for meta,data_name,data,selector_name,selector,cost,support_name,support,signature in pending:
            n,rep=meta["network"],meta["replicate"]
            truth_name=f"CONF_truth_spectrum_{n}"
            unit(self.root,self.digest,truth_name,lambda:production_spectra(data["A"],data["Q"],np.linspace(0,np.pi,self.config["n_frequencies"])))
            budget=self.config["limits"]["wall_seconds"]-cost["wall_seconds"]
            if budget<=0:
                raise RuntimeError("RESOURCE_CAP_REACHED: selector budget exhausted")
            job=self.job("IND-DENSE",meta,kind="evaluate",data_name=data_name,selector_name=selector_name,support_name=support_name,
                truth_spectrum_name=truth_name,remaining_wall_seconds=budget)
            evaluation,evaluation_cost=run_job(self.root,self.digest,selector_name+"_evaluation",job,self.progress)
            if evaluation is None or evaluation_cost["resource_status"]!="WITHIN_CAPS":
                raise RuntimeError("RESOURCE_CAP_REACHED: confirmation selector evaluation retained")
            self.records["CONF"]["evaluations"].append(evaluation["evaluation"])
            row=next(r for r in self.records["CONF"]["fits"] if r["network"]==n and r["replicate"]==rep and r["method"]=="IND-DENSE")
            row.update(wall_seconds=cost["wall_seconds"]+evaluation_cost["wall_seconds"],CPU_seconds=cost["CPU_seconds"]+evaluation_cost["CPU_seconds"],
                peak_RAM_bytes=max(cost["peak_RAM_bytes"],evaluation_cost["peak_RAM_bytes"]),truth_evaluated=True,
                spectral_GC_seconds=evaluation["evaluation"]["spectral_GC_seconds"])
            row.update(total_pipeline_wall_seconds=row["wall_seconds"],pipeline_peak_RAM_bytes=row["peak_RAM_bytes"])
            starts=[]
            for actual,label in ((IDENTITY,"IND-HARD-REFIT"),(self.selected["method_id"],"WINNING-KERNEL-HYBRID")):
                method_meta={**meta,"method":label}
                value,resource=run_job(self.root,self.digest,f"CONF_{n}_{rep}_{label}",self.job(actual,method_meta,
                    data_name=data_name,support_name=support_name,truth_spectrum_name=truth_name),self.progress)
                if value is None or resource["resource_status"]!="WITHIN_CAPS":
                    raise RuntimeError("RESOURCE_CAP_REACHED: confirmation refit retained")
                if not value["converged"]:
                    raise RuntimeError("PRIMARY_FIT_INCOMPLETE: confirmation refit did not converge")
                if value["support_SHA256"]!=signature:
                    raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE")
                starts.append(value["model"].initialization_hashes_)
                self.record("CONF",n,rep,label,value,resource,True,actual)
            if starts[0]!=starts[1]:
                raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE: warm starts differ")
        r=self.records["CONF"]
        result=assess(r["evaluations"],"WINNING-KERNEL-HYBRID",9,False,r["runtime"],"IND-HARD-REFIT")
        result["support"]=support_result
        result["selected_kernel_SHA256"]=self.selected_SHA256
        self.gates["CONF"]=result
        atomic_json(result,self.root/STAGES["CONF"]/"confirmation_gate.json")
        atomic_csv([result["incremental"]],self.root/STAGES["CONF"]/"gp_incremental_value.csv")
        self.save("CONF")
        if not result["checks"]["null_gate"]:
            return "KERNEL_NULL_CONTROL_NOT_CONFIRMED"
        if not result["checks"]["active_gate"]:
            return "KERNEL_ACTIVE_GAIN_NOT_CONFIRMED"
        if not result["passed"]:
            return "KERNEL_SCIENCE_NOT_CONFIRMED"
        dev=next(g for g in self.gates["DEV"]["results"] if g["method_id"]==self.selected["method_id"])
        efficient=all(g["resources"][key] for g in (dev,result) for key in ("runtime_passed","memory_passed","absolute_resources_passed"))
        return "KERNEL_TEMPERED_HYBRID_VALIDATED_READY_FOR_37H" if efficient else "KERNEL_HYBRID_VALID_BUT_COMPUTATIONALLY_INEFFICIENT"


def run(root,progress,validate_only=False,diagnostic_only=False):
    from src.stats.tempered_reporting import write_specification,write_kernels,verify_history,finalize
    root=Path(root)
    config,digest=initialize(root)
    write_specification(root)
    write_kernels(root,config)
    study=Study(root,config,digest,progress)
    if validate_only:
        for network in config["development_networks"]:
            for rep in range(3):
                progress.set(f"Preflight 37F {network} r{rep+1}",0)
                load_development(network,rep)
        verify_history(root)
        atomic_json({"execution_status":"PREFLIGHT_PASSED","new_fits":0,"confirmation_accessed":False},root/"progress_status.json")
        return "PREFLIGHT_PASSED"
    study.diagnostic=run_diagnostic(root,config,digest,progress)
    study.done=9
    if diagnostic_only:
        verify_history(root)
        atomic_json({"execution_status":"PHASE_0_COMPLETE_TRIAGE_NOT_RUN","new_fits":0,"confirmation_accessed":False},root/"progress_status.json")
        return "PHASE_0_COMPLETE_TRIAGE_NOT_RUN"
    if not study.triage():
        status="KERNEL_FAMILY_NOT_PROMISING"
    elif not study.development():
        status="NO_KERNEL_RESOLVES_NULL_ACTIVE_TRADEOFF"
    else:
        status=study.confirmation()
    finalize(study,status)
    return status
