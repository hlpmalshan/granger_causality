"""Serial 37H work units with process-tree guards and complete-iteration resume."""
from src.utils.scale84_environment import configure
configure()
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import numpy as np
import psutil
from src.stats.scale84_support import configuration,unit,atomic_json,file_hash,filesystem_path,SCREEN_SHA,KERNEL_SHA
from src.utils.pipeline_resource_monitor import PipelineResourceMonitor,process_final_snapshot
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model
from src.ssm.scale84_model import make_model
from src.ssm.tempered_screen import frozen_screen_scores
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.stats.scale84_metrics import evaluate,latent_metrics,production_spectra


class WorkUnitFailure(RuntimeError):
    def __init__(self,status,reason):
        super().__init__(reason)
        self.status=status


def verify_job(job):
    if configuration()["implementation_hashes"]!=job["config"]["implementation_hashes"]:
        raise ValueError("37H worker implementation/source mismatch")
    if job["config"]["screen_SHA256"]!=SCREEN_SHA or job["config"]["kernel_SHA256"]!=KERNEL_SHA:
        raise ValueError("37H frozen method hashes changed")
    for path,expected in job.get("input_hashes",{}).items():
        if file_hash(path)!=expected:
            raise ValueError(f"37H committed input changed: {path}")


def worker(path):
    job=json.loads(Path(path).read_text())
    root,digest,name=Path(job["root"]),job["digest"],job["name"]
    verify_job(job)
    cfg=job["config"]
    failure=root/"logs"/(name+"_failure.json")
    stop=root/"checkpoints"/(name+"_stop.json")
    monitor=PipelineResourceMonitor(job["resource_directory"],experiment=cfg["experiment"],metadata=job["meta"],sample=False,
        status_path=root/"monitor_live.json")
    started=time.perf_counter()
    def guard():
        if stop.exists():
            reason=json.loads(stop.read_text())["reason"]
            raise WorkUnitFailure("SCALE_84X155_INCOMPLETE" if reason=="interrupted" else "SCALE_84X155_COMPUTE_LIMITED",reason)
        if job["elapsed_before"]+time.perf_counter()-job["start_monotonic"]>job.get("remaining_wall_seconds",cfg["limits"]["wall_seconds"]):
            raise WorkUnitFailure("SCALE_84X155_COMPUTE_LIMITED","hard wall limit")
    try:
        data=unit(root,digest,job["data_name"])["data"] if job.get("data_name") else None
        support=unit(root,digest,job["support_name"])["support"] if job.get("support_name") else None
        if job["kind"]=="truth_gc":
            with monitor.stage("SPECTRAL_GC"):
                result=production_spectra(data["A"],data["Q"],np.linspace(0,np.pi,cfg["n_frequencies"]))
        elif job["kind"]=="true_smoother":
            model=make_model(data,"IND-DENSE",cfg,monitor,guard=guard)
            with monitor.stage("TRUE_PARAMETER_SMOOTHER"):
                smooth=model.smooth(data["y"],data["u"],data["A"])
                result=latent_metrics(smooth["smoother"]["x_smooth"][:,:len(data["Q"])],data["x"],job["meta"])
                del smooth
                model._smooth_cache_result=None
        elif job["kind"]=="evaluate":
            fit=unit(root,digest,job["selector_name"])
            truth=unit(root,digest,job["truth_spectrum_name"])
            result={"evaluation":evaluate(data,fit,job["meta"],truth,cfg,monitor)}
        elif job["kind"]=="fit":
            model_path=filesystem_path(root/"checkpoints"/(name+".pkl"))
            model=load_model(model_path,digest)
            if model is None:
                model=make_model(data,job["method"],cfg,monitor,support,guard)
            else:
                prefix={"IND-DENSE":"IND_DENSE","IND-HARD-REFIT":"IND_HARD_REFIT","G2_TDC_025":"G2_TDC_025_REFIT"}[job["method"]]
                model.attach_monitor(monitor,prefix,guard)
            if support is not None:
                expected=file_hash(root/"artifacts"/(job["support_name"]+".pkl"))
                if hasattr(model,"support_SHA256_") and model.support_SHA256_!=expected:
                    raise ValueError("Resumed support hash mismatch")
                if model.initialization_hashes_!={"A":support["initial_A_SHA256"],"alpha":support["initial_alpha_SHA256"]}:
                    raise ValueError("Resumed common initialization mismatch")
                model.support_SHA256_=expected
            def checkpoint(value):
                with monitor.stage("CHECKPOINT_WRITE",iteration=value.n_iter_):
                    save_model(value,model_path,digest)
                    atomic_json({"iteration":value.n_iter_,"converged":value.converged_,"stage":monitor._context().get("stage")},
                        root/"checkpoints"/(name+"_progress.json"))
                monitor.flush()
                guard()
            prefix={"IND-DENSE":"IND_DENSE","IND-HARD-REFIT":"IND_HARD_REFIT","G2_TDC_025":"G2_TDC_025_REFIT"}[job["method"]]
            with monitor.stage(prefix):
                model.fit_latent(data["y"],data["u"],checkpoint)
            if not np.all(np.isfinite(model.A_mean_matrices_)) or not np.all(np.isfinite(model.smoothed_state_mean_)):
                raise WorkUnitFailure("SCALE_84X155_NUMERICAL_FAILURE","nonfinite fitted values")
            if not model.converged_:
                raise WorkUnitFailure("SCALE_84X155_NUMERICAL_FAILURE","hard iteration cap reached without convergence")
            m=len(data["Q"])
            result={"A":np.asarray(model.A_mean_matrices_),"alpha_mean":model.alpha_mean_,"state_mean":model.smoothed_state_mean_,
                "retained":np.ones((m,m),dtype=bool) if support is None else support["retained"],"converged":model.converged_,
                "n_iter":model.n_iter_,"last_iteration":model.history_[-1],"history":model.history_,"model":model,
                "component_seconds":model.component_seconds_,"final_radius":var_companion_spectral_radius(model.A_mean_matrices_),
                "support_SHA256":getattr(model,"support_SHA256_",None),"initialization_hashes":getattr(model,"initialization_hashes_",None)}
            if job.get("selector_only"):
                with monitor.stage("SCREEN_CONSTRUCTION"):
                    smooth=model.smooth(data["y"],data["u"],result["A"])
                    stats=model._compute_posterior_sufficient_statistics(smooth,data["u"])
                    result["screen_values"]=frozen_screen_scores(result["alpha_mean"],stats["S_zz"],stats["S_zx"])
                    del smooth
                    model._smooth_cache_result=None
                result["truth_evaluated"]=False
            else:
                truth=unit(root,digest,job["truth_spectrum_name"])
                result["evaluation"]=evaluate(data,result,job["meta"],truth,cfg,monitor)
        else:
            raise ValueError("Unknown 37H worker type")
        guard()
        with monitor.stage("CHECKPOINT_WRITE"):
            unit(root,digest,name,lambda:result)
        guard()
    except WorkUnitFailure as error:
        atomic_json({"status":error.status,"reason":str(error)},failure)
        raise
    except (MemoryError,np.linalg.LinAlgError,FloatingPointError) as error:
        status="SCALE_84X155_COMPUTE_LIMITED" if isinstance(error,MemoryError) else "SCALE_84X155_NUMERICAL_FAILURE"
        atomic_json({"status":status,"reason":repr(error)},failure)
        raise
    finally:
        monitor.finalize()
        final=process_final_snapshot()
        atomic_json({"configuration_digest":digest,"wall_seconds":job["elapsed_before"]+time.perf_counter()-job["start_monotonic"],
            "worker_cpu_seconds":final["cpu_user_seconds"]+final["cpu_system_seconds"],"final_process":final,
            "peak_self_RSS_bytes":monitor.peak_self_rss,"resource_directory":job["resource_directory"]},root/"logs"/(name+"_worker_resources.json"))


def run_job(root,digest,name,job,progress,monitor):
    root=Path(root)
    decision=root/"logs"/(name+"_resources.json")
    verify_job(job)
    if decision.exists():
        prior=json.loads(decision.read_text())
        if prior["configuration_digest"]!=digest:
            raise ValueError("Resource record configuration mismatch")
        if prior.get("resource_status")!="WITHIN_CAPS":
            raise WorkUnitFailure(prior["status"],prior.get("reason","previous terminal work-unit failure"))
    cached=unit(root,digest,name)
    if cached is not None:
        if not decision.exists():
            measured=json.loads((root/"logs"/(name+"_worker_resources.json")).read_text())
            clock_path=root/"logs"/(name+"_clock.json")
            recorded=json.loads(clock_path.read_text()) if clock_path.exists() else {}
            atomic_json({"configuration_digest":digest,"wall_seconds":measured["wall_seconds"],"CPU_seconds":measured["worker_cpu_seconds"],
                "peak_RAM_bytes":max(measured["peak_self_RSS_bytes"],recorded.get("peak_RAM_bytes",0)),
                "resource_status":"WITHIN_CAPS","resource_record_recovered":True},decision)
        cost=json.loads(decision.read_text())
        if cost["configuration_digest"]!=digest:
            raise ValueError("Resource record configuration mismatch")
        return cached,cost
    clock=root/"logs"/(name+"_clock.json")
    previous=json.loads(clock.read_text()) if clock.exists() else {}
    if previous and previous["configuration_digest"]!=digest:
        raise ValueError("Resource clock configuration mismatch")
    if decision.exists() and json.loads(decision.read_text()).get("resource_status")!="WITHIN_CAPS":
        value=json.loads(decision.read_text())
        raise WorkUnitFailure(value["status"],value.get("reason","previous terminal work-unit failure"))
    start=time.perf_counter()
    elapsed_before=previous.get("wall_seconds",0.)
    peak=previous.get("peak_RAM_bytes",0)
    stop=root/"checkpoints"/(name+"_stop.json")
    if stop.exists():
        stop.unlink()
    failure=root/"logs"/(name+"_failure.json")
    if failure.exists():
        failure.unlink()
    resource_directory=root/"resources"/(name+"_"+uuid.uuid4().hex[:12])
    path=root/"checkpoints"/(name+"_job.json")
    specification={**job,"root":str(root),"name":name,"digest":digest,"resource_directory":str(resource_directory),
        "elapsed_before":elapsed_before,"start_monotonic":start}
    atomic_json(specification,path)
    limits=job["config"]["limits"]
    reason=None
    wall_limit=job.get("remaining_wall_seconds",limits["wall_seconds"])
    with monitor.stage("METHOD_WORK_UNIT",**job["meta"]):
        log=root/"logs"/(name+".log")
        with log.open("a",encoding="utf8") as output:
            process=subprocess.Popen([sys.executable,"-u","-m","src.stats.scale84_jobs",str(path)],stdout=output,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            child=psutil.Process(process.pid)
            try:
                while process.poll() is None:
                    elapsed=elapsed_before+time.perf_counter()-start
                    peak=max(peak,monitor.latest.get("RSS_bytes",0))
                    try:
                        counters=child.cpu_times()
                        cpu_partial=counters.user+counters.system
                    except psutil.Error:
                        cpu_partial=0.
                    atomic_json({"configuration_digest":digest,"wall_seconds":elapsed,"peak_RAM_bytes":peak,
                        "CPU_seconds":previous.get("CPU_seconds",0.)+cpu_partial},clock)
                    if elapsed>wall_limit:
                        reason="hard wall time"
                    elif peak>limits["RAM_bytes"]:
                        reason="hard process-tree RSS"
                    elif shutil.disk_usage(root).free<limits["disk_reserve_bytes"]:
                        reason="checkpoint disk reserve"
                    if reason:
                        atomic_json({"reason":reason},stop)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            process.terminate()
                            process.wait(timeout=10)
                        break
                    status=root/"checkpoints"/(name+"_progress.json")
                    detail=json.loads(status.read_text()) if status.exists() else {}
                    stage=monitor.latest.get("stage",job["kind"])
                    progress.set(f"{job['meta'].get('dataset_id',name)} {job['meta'].get('method','')} {stage.rsplit('/',1)[-1]} i{detail.get('iteration',0)}/1200")
                    time.sleep(.5)
            except BaseException:
                atomic_json({"reason":"interrupted"},stop)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)
                raise
        elapsed=elapsed_before+time.perf_counter()-start
        measured_path=root/"logs"/(name+"_worker_resources.json")
        measured=json.loads(measured_path.read_text()) if measured_path.exists() else {}
        peak=max(peak,monitor.latest.get("RSS_bytes",0),measured.get("peak_self_RSS_bytes",0))
        if reason is None:
            if elapsed>wall_limit:
                reason="hard wall time"
            elif peak>limits["RAM_bytes"]:
                reason="hard process-tree RSS"
            elif shutil.disk_usage(root).free<limits["disk_reserve_bytes"]:
                reason="checkpoint disk reserve"
        if measured.get("final_process") and monitor.sampler:
            monitor.sampler.final_process(measured["final_process"])
        problem=json.loads(failure.read_text()) if failure.exists() else None
        status="SCALE_84X155_COMPUTE_LIMITED" if reason else problem.get("status") if problem else None
        if process.returncode and not status:
            detail=log.read_text(encoding="utf8",errors="replace")[-4000:]
            raise RuntimeError(f"37H worker failed; saved work retained. {log}\n{detail}")
        cost={"configuration_digest":digest,"wall_seconds":elapsed,"CPU_seconds":previous.get("CPU_seconds",0.)+measured.get("worker_cpu_seconds",0.),
            "peak_RAM_bytes":peak,"resource_status":"FAILED" if status else "WITHIN_CAPS","status":status,"reason":reason or (problem or {}).get("reason"),
            "historical_wall_warning":elapsed>limits["warning_wall_seconds"],"historical_memory_warning":peak>limits["warning_RAM_bytes"],
            "resource_scope":"coordinator plus all descendants; final child CPU counters ingested","log":str(log)}
        atomic_json(cost,clock)
        atomic_json(cost,decision)
        if status:
            raise WorkUnitFailure(status,cost["reason"])
        return unit(root,digest,name),cost


if __name__=="__main__":
    from experiments.experiment_37h_nlgc_scale_84x155 import exclusive_run
    location=Path(sys.argv[1])
    specification=json.loads(location.read_text())
    with exclusive_run(Path(specification["root"])/"checkpoints"/(specification["name"]+"_RUNNING.lock")):
        worker(location)
