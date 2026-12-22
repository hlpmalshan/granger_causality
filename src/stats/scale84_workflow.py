"""37H execution: framework smoke, geometry/observability, pilot, all nine datasets."""
import json
import shutil
from pathlib import Path
import numpy as np
from src.stats.scale84_support import ROOT,METHODS,SCREEN_SHA,unit,atomic_json,atomic_csv,file_hash
from src.stats.scale84_data import geometry,network,trajectory,observation
from src.stats.scale84_jobs import run_job,WorkUnitFailure
from src.stats.scale84_metrics import screen_summary,describe_scale,cluster_bootstrap
from src.stats.scale84_smoke import run_smoke
from src.ssm.tempered_screen import make_support
from src.ssm.hybrid_gp_refit import array_hash


class Study:
    def __init__(self,root,config,digest,monitor,progress,benchmark):
        self.root,self.config,self.digest,self.monitor,self.progress,self.benchmark=Path(root),config,digest,monitor,progress,benchmark
        self.records={"evaluations":[],"fits":[],"support":[],"datasets":[],"networks":[],"true_smoother":[]}
        self.gates={}
        self.done=0
        self.geometry=None
        self.status=None
        self.reason=None

    def save(self):
        r=self.records
        mapping={"fit_summary":r["fits"],"support_summary":r["support"],"dataset_manifest":r["datasets"],"network_manifest":r["networks"],
            "latent_recovery":[e["latent"] for e in r["evaluations"]],"A_recovery":[e["A_recovery"] for e in r["evaluations"]],
            "A_norm_network_ranking":[e["ranking_A"] for e in r["evaluations"]],"spectral_gc_recovery":[e["spectral"] for e in r["evaluations"]],
            "spectral_gc_network_ranking":[e["gc_ranking"] for e in r["evaluations"]],"true_smoother_summary":r["true_smoother"]}
        for name,rows in mapping.items():
            if rows:
                atomic_csv(rows,self.root/(name+".csv"))

    def meta(self,network,rep,method):
        return {"network":network,"replicate":rep,"dataset_id":f"{network}-r{rep}","method":method,"stage":"SCALE_EVALUATION"}

    def checkpoint_unit(self,name,factory):
        value=unit(self.root,self.digest,name)
        if value is None:
            value=factory()
            with self.monitor.stage("CHECKPOINT_WRITE"):
                unit(self.root,self.digest,name,lambda:value)
        return value

    def job(self,kind,meta,data_name=None,support_name=None,**kwargs):
        paths=[self.root/"frozen_screen_rule.json",self.root/"frozen_kernel.json",self.root/"artifacts/geometry.pkl"]
        if data_name:
            paths.append(self.root/"artifacts"/(data_name+".pkl"))
        if support_name:
            paths.append(self.root/"artifacts"/(support_name+".pkl"))
        for n in (f"network_{meta['network']}",):
            path=self.root/"artifacts"/(n+".pkl")
            if path.exists():
                paths.append(path)
        return {"kind":kind,"config":self.config,"meta":meta,"data_name":data_name,"support_name":support_name,
            "input_hashes":{str(p):file_hash(p) for p in paths},**kwargs}

    def data(self,n,rep):
        net=self.checkpoint_unit(f"network_{n}",lambda:network(self.config,n,self.monitor))
        if not any(r["network"]==n for r in self.records["networks"]):
            self.records["networks"].append(net["audit"])
        latent=self.checkpoint_unit(f"trajectory_{n}",lambda:trajectory(self.config,n,net,self.geometry,self.monitor))
        name=f"data_{n}_{rep}"
        value=self.checkpoint_unit(name,lambda:observation(self.config,n,rep,net,latent,self.geometry,self.monitor))
        audit={**value["audit"],"network_SHA256":file_hash(self.root/"artifacts"/(f"network_{n}.pkl")),
            "data_SHA256":file_hash(self.root/"artifacts"/(name+".pkl")),"geometry_SHA256":file_hash(self.root/"artifacts/geometry.pkl")}
        self.records["datasets"].append(audit)
        atomic_json({str(r["network"]):{"SHA256":file_hash(self.root/"artifacts"/(f"network_{r['network']}.pkl")),"audit":r}
            for r in self.records["networks"]},self.root/"network_hashes.json")
        atomic_json({r["dataset_id"] if "dataset_id" in r else f"{r['network']}-r{r['replicate']}":r["data_SHA256"] for r in self.records["datasets"]},self.root/"data_hashes.json")
        self.save()
        return name,value["data"]

    def record(self,meta,fit,cost,evaluation):
        if not fit["converged"] or not np.all(np.isfinite(fit["A"])):
            raise WorkUnitFailure("SCALE_84X155_NUMERICAL_FAILURE","Nonfinite or unconverged requested fit")
        self.records["fits"].append({**meta,**cost,"converged":fit["converged"],"n_iter":fit["n_iter"],"final_radius":fit["final_radius"],
            "support_SHA256":fit.get("support_SHA256"),**fit["component_seconds"]})
        if evaluation:
            self.records["evaluations"].append(evaluation)
        self.done+=1
        self.progress.set(f"{meta['dataset_id']} {meta['method']} committed",self.done)
        self.save()

    def dataset(self,n,rep):
        with self.monitor.stage("DATASET",network=n,replicate=rep,dataset_id=f"{n}-r{rep}"):
            data_name,data=self.data(n,rep)
            meta=self.meta(n,rep,"IND-DENSE")
            dense_name=f"{n}_{rep}_IND-DENSE"
            dense,dense_cost=run_job(self.root,self.digest,dense_name,self.job("fit",meta,data_name=data_name,method="IND-DENSE",selector_only=True),self.progress,self.monitor)
            with self.monitor.stage("SCREEN_CONSTRUCTION",**meta):
                support_name=f"support_{n}_{rep}"
                rule=json.loads((self.root/"frozen_screen_rule.json").read_text())
                support=self.checkpoint_unit(support_name,lambda:{"support":make_support(dense["alpha_mean"],dense["A"],dense["screen_values"],rule,SCREEN_SHA)})["support"]
                # The immutable support artifact exists before this truth audit.
                self.records["support"].append(screen_summary(support,data["mask"],{**meta,"support_SHA256":file_hash(self.root/"artifacts"/(support_name+".pkl"))}))
                self.save()
            truth_name=f"truth_gc_{n}"
            run_job(self.root,self.digest,truth_name,self.job("truth_gc",self.meta(n,rep,"TRUTH_GC"),data_name=data_name),self.progress,self.monitor)
            remaining=self.config["limits"]["wall_seconds"]-dense_cost["wall_seconds"]
            if remaining<=0:
                raise WorkUnitFailure("SCALE_84X155_COMPUTE_LIMITED","IND-DENSE exhausted its combined method budget")
            evaluated,evaluation_cost=run_job(self.root,self.digest,dense_name+"_evaluation",self.job("evaluate",meta,data_name=data_name,support_name=support_name,
                selector_name=dense_name,truth_spectrum_name=truth_name,remaining_wall_seconds=remaining),self.progress,self.monitor)
            combined={**dense_cost,"wall_seconds":dense_cost["wall_seconds"]+evaluation_cost["wall_seconds"],
                "CPU_seconds":dense_cost["CPU_seconds"]+evaluation_cost["CPU_seconds"],"peak_RAM_bytes":max(dense_cost["peak_RAM_bytes"],evaluation_cost["peak_RAM_bytes"])}
            combined["historical_wall_warning"]=combined["wall_seconds"]>43200
            self.record(meta,dense,combined,evaluated["evaluation"])
            dense.pop("model",None)
            del dense,evaluated
            starts=[]
            for method in METHODS[1:]:
                meta=self.meta(n,rep,method)
                value,cost=run_job(self.root,self.digest,f"{n}_{rep}_{method}",self.job("fit",meta,data_name=data_name,support_name=support_name,
                    method=method,truth_spectrum_name=truth_name),self.progress,self.monitor)
                expected=file_hash(self.root/"artifacts"/(support_name+".pkl"))
                if value["support_SHA256"]!=expected:
                    raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE")
                starts.append(value["initialization_hashes"])
                self.record(meta,value,cost,value["evaluation"])
                value.pop("model",None)
                del value
            if starts[0]!=starts[1]:
                raise ValueError("Restricted methods did not share identical warm starts")

    def run(self):
        with self.monitor.stage("STAGE0_IMPLEMENTATION_VALIDATION"):
            smoke=self.checkpoint_unit("stage0_smoke",lambda:run_smoke(self.root,self.config,self.monitor,json.loads((self.root/"frozen_screen_rule.json").read_text())))
        self.gates["stage0"]=smoke
        atomic_json(smoke,self.root/"stage0_validation.json")
        self.done=1
        self.progress.set("Stage 0 passed",self.done)
        if shutil.disk_usage(self.root).free<self.config["limits"]["initial_disk_required_bytes"]:
            self.reason="Insufficient disk for the declared checkpoint/log reserve"
            return "SCALE_84X155_COMPUTE_LIMITED"
        with self.monitor.stage("GEOMETRY_BUILD"):
            self.geometry=self.checkpoint_unit("geometry",lambda:geometry(self.config))
        atomic_csv([self.geometry["summary"]],self.root/"geometry_summary.csv")
        atomic_json({"artifact_SHA256":file_hash(self.root/"artifacts/geometry.pkl"),"qualified":self.geometry["qualified"]},self.root/"geometry_hashes.json")
        if self.geometry["C"] is not None:
            path=self.root/"C_synthetic_meg.npy"
            if not path.exists():
                np.save(path,self.geometry["C"],allow_pickle=False)
            elif not np.array_equal(np.load(path,allow_pickle=False),self.geometry["C"]):
                raise ValueError("Committed geometry array changed")
            atomic_json({"artifact_SHA256":file_hash(self.root/"artifacts/geometry.pkl"),"C_npy_SHA256":file_hash(path),
                "C_array_SHA256":array_hash(self.geometry["C"]),"qualified":self.geometry["qualified"],
                "coherence_relaxed":self.geometry["summary"]["coherence_relaxed"]},self.root/"geometry_hashes.json")
        self.gates["geometry"]={"passed":self.geometry["qualified"],"checks":self.geometry.get("checks",{}),"summary":self.geometry["summary"]}
        self.done=2
        if not self.geometry["qualified"]:
            self.reason="Predeclared static geometry qualification failed"
            return "SCALE_84X155_GEOMETRY_NOT_QUALIFIED"
        with self.monitor.stage("DATASET",network=380100,replicate=0,dataset_id="380100-r0"):
            data_name,data=self.data(380100,0)
            true,cost=run_job(self.root,self.digest,"true_parameter_smoother",self.job("true_smoother",self.meta(380100,0,"TRUE_PARAMETER"),data_name=data_name),self.progress,self.monitor)
        self.records["true_smoother"].append({**true,**cost})
        checks={key:true[key]>=value for key,value in self.config["true_smoother_gate"].items()}
        self.gates["true_smoother"]={"passed":bool(all(checks.values())),"checks":checks}
        self.save()
        self.done=3
        if not all(checks.values()):
            self.reason="Predeclared true-parameter observability qualification failed"
            return "SCALE_84X155_DYNAMIC_OBSERVABILITY_NOT_QUALIFIED"
        self.records["datasets"]=[]
        self.dataset(380100,0)
        self.gates["pilot"]={"passed":True,"continuation":"all three fits finite/converged and within hard limits; accuracy did not control execution"}
        atomic_json(self.gates["pilot"],self.root/"pilot_continuation.json")
        for n in self.config["networks"]:
            for rep in range(3):
                if (n,rep)!=(380100,0):
                    self.dataset(n,rep)
        with self.monitor.stage("FINAL_AGGREGATION"):
            status,description=describe_scale(self.records["evaluations"],self.records["support"],self.benchmark,self.config)
            self.gates["descriptive_scale"]=description
            atomic_json(description,self.root/"descriptive_37g_gates.json")
            atomic_csv(cluster_bootstrap(self.records["evaluations"],self.config),self.root/"network_cluster_bootstrap.csv")
        return status
