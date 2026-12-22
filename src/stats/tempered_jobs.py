"""Isolated 37G fits, immutable artifacts, iteration resume and resource guards."""
from src.utils.tempered_environment import configure
configure()
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from src.stats.tempered_support import unit, atomic_json, filesystem_path
from src.utils.gp_nonvar_model_checkpoint import load_model, save_model
from src.stats.gp_nonvar_resource import process_usage
from src.utils.edge_uq_experiment_support import peak_ram_bytes


def check_frozen(job):
    from src.stats.tempered_support import file_hash
    if job["rule_SHA256"]!=job["config"]["screen_SHA256"]:
        raise ValueError("Job does not use the frozen 37F screen")
    if file_hash(job["rule_artifact"])!=job["rule_SHA256"]:
        raise ValueError("Frozen 37F rule changed before worker/cache access")
    if job.get("selected_kernel_artifact"):
        if file_hash(job["selected_kernel_artifact"])!=job["selected_kernel_SHA256"]:
            raise ValueError("Frozen development kernel changed before confirmation")
        selected=json.loads(Path(job["selected_kernel_artifact"]).read_text())
        if job.get("method") not in (None,"IND-DENSE","G0_IDENTITY",selected["method_id"]):
            raise ValueError("Only the frozen winning kernel may run on confirmation")


def worker(job_path):
    from src.ssm.gp_moment_meg import MomentMEG
    from src.ssm.gp_group_ard import lag_kernel
    from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
    from src.stats.gp_moment_meg_data import screen_sources
    from src.stats.tempered_metrics import evaluate
    job = json.loads(Path(job_path).read_text())
    root, digest, name, config = Path(job["root"]), job["digest"], job["name"], job["config"]
    from src.stats.tempered_support import configuration
    if configuration()["implementation_hashes"] != config["implementation_hashes"]:
        raise ValueError("37G worker numerical source configuration mismatch")
    data = unit(root, digest, job["data_name"])["data"]
    progress = root/"checkpoints"/(name+"_progress.json")
    model_path = filesystem_path(root/"checkpoints"/(name+".pkl"))
    stop = root/"checkpoints"/(name+"_stop.json")
    def calculate():
        check_frozen(job)
        if job["kind"] not in ("fit", "evaluate"):
            raise ValueError("Unknown 37G worker operation; no scale-up is implemented")
        if job["kind"] == "evaluate":
            fit = unit(root, digest, job["selector_name"])
            support = unit(root, digest, job["support_name"])["support"]
            fit = {**fit, "provenance": support["provenance"]}
            if support["rule_SHA256"] != job["rule_SHA256"]:
                raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE")
            truth = unit(root, digest, job["truth_spectrum_name"])
            started, cpu = time.perf_counter(), time.process_time()
            evaluation = evaluate(data, fit, job["meta"], true_spectra=truth, n_frequencies=config["n_frequencies"])
            return {"evaluation": evaluation, "evaluation_seconds": time.perf_counter()-started,
                    "evaluation_CPU_seconds": time.process_time()-cpu, "worker_peak_RAM_bytes": peak_ram_bytes()}
        from src.ssm.tempered_refit import make_model, TemperedGPRefit
        from src.ssm.multiscore_screens import same_sources
        support, sources = None, None
        if job.get("support_name"):
            support = unit(root, digest, job["support_name"])["support"]
            sources = support["sources"]
        model = load_model(model_path, digest)
        if model is None:
            model = make_model(data, job["method"], config, support=support, coarse_sources=sources)
        elif not isinstance(model, MomentMEG):
            raise ValueError("Unexpected 37G checkpoint estimator")
        if sources is not None and not same_sources(model.active_sources, sources):
            raise ValueError("37G checkpoint fixed support mismatch")
        if isinstance(model, TemperedGPRefit) and model.initialization_hashes_ != {
            "A": support["initial_A_SHA256"], "alpha": support["initial_alpha_SHA256"]}:
            raise ValueError("37G checkpoint common initialization mismatch")
        if isinstance(model, TemperedGPRefit):
            if model.kernel_method_!=job["method"] or model.kernel_definition_!=config["kernel_definitions"][job["method"]] or model.provenance_hash_!=support["provenance_SHA256"]:
                raise ValueError("37G checkpoint kernel/provenance mismatch")
        if support is not None:
            from src.stats.tempered_support import file_hash
            support_signature = file_hash(root/"artifacts"/(job["support_name"]+".pkl"))
            if support["rule_SHA256"] != job["rule_SHA256"] or (hasattr(model, "support_SHA256_") and model.support_SHA256_ != support_signature):
                raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE")
            model.support_SHA256_ = support_signature
        def checkpoint(value):
            save_model(value, model_path, digest)
            last = value.history_[-1]
            atomic_json({"iteration": len(value.history_), "converged": value.converged_,
                "A_change": last["A_relative_change"], "alpha_change": last["alpha_relative_change"],
                "observed_loglike_change": last["observed_log_likelihood_relative_change"]}, progress)
            if stop.exists():
                raise InterruptedError("37G stopped at a committed complete iteration; restart preserved")
        model.fit_latent(data["y"], data["u"], checkpoint)
        m = len(data["Q"])
        retained = np.ones((m, m), bool) if sources is None else np.zeros((m, m), bool)
        if sources is not None:
            retained = support["retained"].copy()
        fit = {"A": np.asarray(model.A_mean_matrices_), "alpha_mean": model.alpha_mean_,
            "state_mean": model.smoothed_state_mean_, "retained": retained, "converged": model.converged_,
            "n_iter": model.n_iter_, "last_iteration": model.history_[-1], "history": model.history_,
            "final_radius": var_companion_spectral_radius(model.A_mean_matrices_),
            "fit_numerical_wall_seconds": model.fit_wall_seconds_, "fit_numerical_CPU_seconds": model.fit_CPU_seconds_,
            "component_seconds": model.component_seconds_, "continued_beyond_600": model.n_iter_ > 600,
            "model": model}
        fit["support_SHA256"] = getattr(model, "support_SHA256_", None)
        fit["provenance"] = support["provenance"] if support is not None else None
        if job.get("selector_only"):
            from src.ssm.tempered_screen import frozen_screen_scores
            from src.ssm.hybrid_gp_refit import array_hash
            before = getattr(model, "actual_smoother_calls_", 0)
            smooth = model.smooth(data["y"], data["u"], fit["A"])
            stats = model._compute_posterior_sufficient_statistics(smooth, data["u"])
            fit["screen_values"] = frozen_screen_scores(fit["alpha_mean"], stats["S_zz"], stats["S_zx"])
            fit["final_sufficient_statistics"] = {"S_zz": stats["S_zz"], "S_zx": stats["S_zx"], "anchor_A_SHA256": array_hash(fit["A"])}
            fit["score_reconstruction_passes"] = model.actual_smoother_calls_-before
            fit["truth_evaluated"] = False
            fit["worker_peak_RAM_bytes"] = peak_ram_bytes()
            return fit
        truth = unit(root, digest, job["truth_spectrum_name"])
        started, cpu = time.perf_counter(), time.process_time()
        fit["evaluation"] = evaluate(data, fit, job["meta"], true_spectra=truth, n_frequencies=config["n_frequencies"])
        fit["spectral_GC_and_evaluation_seconds"] = time.perf_counter()-started
        fit["spectral_GC_and_evaluation_CPU_seconds"] = time.process_time()-cpu
        fit["component_seconds"]["spectral_GC_seconds"] = fit["evaluation"]["spectral_GC_seconds"]
        fit["worker_peak_RAM_bytes"] = peak_ram_bytes()
        return fit
    unit(root, digest, name, calculate)
    wall = job["elapsed_before"]+time.perf_counter()-job["start_monotonic"]
    peak = max(job["peak_before"], peak_ram_bytes())
    capped = wall > job.get("remaining_wall_seconds", config["limits"]["wall_seconds"]) or peak > config["limits"]["RAM_bytes"]
    atomic_json({"configuration_digest": digest, "wall_seconds": wall,
        "CPU_seconds": job["cpu_before"]+time.process_time(), "peak_RAM_bytes": peak,
        "resource_status": "RESOURCE_CAP_REACHED" if capped else "WITHIN_CAPS",
        "RAM_scope": "worker lifetime peak working set", "wall_scope": "complete isolated worker including serialization"},
        root/"logs"/(name+"_worker_resources.json"))


def _stop_child(process, stop_path, reason):
    atomic_json({"reason": reason}, stop_path)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=10)


def run_job(root, digest, name, job, progress):
    root = Path(root)
    check_frozen(job)
    decision_path = root/"logs"/(name+"_resources.json")
    cached = unit(root, digest, name)
    if cached is not None:
        if not decision_path.exists():
            clock_path = root/"logs"/(name+"_worker_resources.json")
            if not clock_path.exists():
                raise ValueError("Completed fit missing resource record; artifact preserved without refitting")
            recovered = json.loads(clock_path.read_text())
            if recovered["configuration_digest"] != digest:
                raise ValueError("37G recovered resource record configuration mismatch")
            recovered["peak_RAM_bytes"] = max(recovered.get("peak_RAM_bytes", 0), cached.get("worker_peak_RAM_bytes", 0))
            limits = {**job["config"]["limits"], "wall_seconds": job.get("remaining_wall_seconds", job["config"]["limits"]["wall_seconds"])}
            capped = recovered["wall_seconds"] > limits["wall_seconds"] or recovered["peak_RAM_bytes"] > limits["RAM_bytes"]
            recovered.update(resource_status="RESOURCE_CAP_REACHED" if capped else "WITHIN_CAPS",
                resource_record_recovered_from_worker=True,
                recovery_scope="worker clock and peak after artifact serialization; fit artifact was not recomputed")
            atomic_json(recovered, decision_path)
        resources = json.loads(decision_path.read_text())
        if resources["configuration_digest"] != digest:
            raise ValueError("37G resource record configuration mismatch")
        return cached, resources
    # A resource-capped attempt is terminal for this frozen execution budget.
    if decision_path.exists():
        resources = json.loads(decision_path.read_text())
        if resources["configuration_digest"] != digest:
            raise ValueError("37G resource record configuration mismatch")
        if resources["resource_status"] == "RESOURCE_CAP_REACHED":
            return None, resources
    clock = root/"logs"/(name+"_clock.json")
    previous = json.loads(clock.read_text()) if clock.exists() else {}
    if previous and previous["configuration_digest"] != digest:
        raise ValueError("37G resource clock configuration mismatch")
    elapsed_before, cpu_before = previous.get("wall_seconds", 0.), previous.get("CPU_seconds") or 0.
    stop_path = root/"checkpoints"/(name+"_stop.json")
    if stop_path.exists():
        stop_path.unlink()
    job_path = root/"checkpoints"/(name+"_job.json")
    settings = {**job["config"]["limits"], "wall_seconds": job.get("remaining_wall_seconds", job["config"]["limits"]["wall_seconds"])}
    started, peak, cpu, reason = time.perf_counter(), previous.get("peak_RAM_bytes", 0), None, None
    atomic_json({**job, "root": str(root), "digest": digest, "name": name,
        "elapsed_before": elapsed_before, "cpu_before": cpu_before, "peak_before": peak,
        "start_monotonic": started}, job_path)
    log = root/"logs"/(name+".log")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log.open("a", encoding="utf8") as output:
        process = subprocess.Popen([sys.executable, "-u", "-m", "src.stats.tempered_jobs", str(job_path)],
            stdout=output, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            while process.poll() is None:
                sample_peak, sample_cpu = process_usage(process)
                peak = max(peak, sample_peak or 0)
                cpu = sample_cpu if sample_cpu is not None else cpu
                elapsed = elapsed_before+time.perf_counter()-started
                atomic_json({"configuration_digest": digest, "wall_seconds": elapsed,
                    "CPU_seconds": cpu_before+(cpu or 0.), "peak_RAM_bytes": peak}, clock)
                if elapsed > settings["wall_seconds"]:
                    reason = "wall_seconds"
                elif peak > settings["RAM_bytes"]:
                    reason = "peak_RAM_bytes"
                if reason:
                    _stop_child(process, stop_path, reason)
                    break
                status = root/"checkpoints"/(name+"_progress.json")
                detail = json.loads(status.read_text()) if status.exists() else {}
                iteration = detail.get("iteration", 0)
                progress.set(job.get("label", name) if job["kind"] != "fit" else f"{job.get('label', name)} iter {iteration}/1200")
                time.sleep(1)
        except BaseException:
            _stop_child(process, stop_path, "interrupted")
            raise
        returncode = process.wait()
        sample_peak, sample_cpu = process_usage(process)
        peak = max(peak, sample_peak or 0)
        cpu = sample_cpu if sample_cpu is not None else cpu
    elapsed = elapsed_before+time.perf_counter()-started
    worker_resources = root/"logs"/(name+"_worker_resources.json")
    if worker_resources.exists():
        measured = json.loads(worker_resources.read_text())
        if measured["configuration_digest"] != digest:
            raise ValueError("37G worker resource record configuration mismatch")
        peak = max(peak, measured["peak_RAM_bytes"])
        elapsed = max(elapsed, measured["wall_seconds"])
    if elapsed > settings["wall_seconds"]:
        reason = reason or "wall_seconds"
    if peak > settings["RAM_bytes"]:
        reason = reason or "peak_RAM_bytes"
    if returncode and not reason:
        text = log.read_text(encoding="utf8", errors="replace")[-4000:]
        if any(word in text.lower() for word in ("memoryerror", "out of memory", "bad_alloc")):
            reason = "platform_memory_exhausted"
        else:
            raise RuntimeError(f"37G worker failed; restart preserved. {log}\n{text}")
    resources = {"configuration_digest": digest, "wall_seconds": elapsed, "CPU_seconds": cpu_before+(cpu or 0.),
        "peak_RAM_bytes": peak, "resource_status": "RESOURCE_CAP_REACHED" if reason else "WITHIN_CAPS",
        "resource_reason": reason, "log": str(log), "RAM_scope": "isolated process lifetime peak working set",
        "wall_scope": "isolated process including startup, checkpoint writes, fit and point/GC evaluation"}
    atomic_json(resources, clock)
    atomic_json(resources, decision_path)
    return unit(root, digest, name), resources


if __name__ == "__main__":
    from experiments.experiment_37g_kernel_tempered_hybrid_gp import exclusive_run
    location = Path(sys.argv[1])
    specification = json.loads(location.read_text())
    with exclusive_run(Path(specification["root"])/"checkpoints"/(specification["name"]+"_RUNNING.lock")):
        worker(location)
