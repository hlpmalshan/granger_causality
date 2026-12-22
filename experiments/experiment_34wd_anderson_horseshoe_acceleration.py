"""Experiment 34WD: safeguarded Anderson acceleration of horseshoe VB."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import pickle
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = os.environ.get("EXPERIMENT_34WD_INNER_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments.experiment_34v_regularized_group_horseshoe as v
import experiments.experiment_34wc_horseshoe_stabilization_validation as wc
from experiments.experiment_33c_source_count_scaling_lgc_metric import atomic_csv, relative
from src.ssm.horseshoe_anderson_acceleration import (
    run_safeguarded_anderson, summarize_safeguards,
)
from src.ssm.horseshoe_fixed_point_diagnostics import (
    initialize_outer_state, state_blocks,
)
from src.ssm.horseshoe_stabilization_validation import state_hash


OUTPUT_ROOT = Path("results/experiment_34wd_anderson_horseshoe_acceleration")
SOURCE_34WC = Path("results/experiment_34wc_horseshoe_stabilization_validation")
STAGE_A_NETWORKS = list(range(348200, 348206))
STAGE_B_NETWORKS = list(range(348206, 348212))
PRIMARY_METHODS = ("AA3", "AA5")
REQUIRED = [
    "experiment_config.json", "source_34wc_manifest.csv",
    "development_network_manifest.csv", "prospective_network_manifest.csv",
    "initialization_match_checks.csv", "raw_residual_trace.csv",
    "block_raw_residual_trace.csv", "anderson_attempt_trace.csv",
    "anderson_coefficients.csv", "anderson_safeguard_summary.csv",
    "anderson_restart_summary.csv", "lambda_trajectory_pca_summary.csv",
    "convergence_summary.csv", "fixed_point_equivalence.csv",
    "fixed_point_replay_checks.csv", "stageA_method_selection.csv",
    "stageA_gate_summary.csv", "stageB_confirmation_summary.csv",
    "A_recovery_summary.csv", "B_recovery_summary.csv",
    "Q_recovery_summary.csv", "latent_state_recovery_summary.csv",
    "network_recovery_summary.csv", "uq_consistency_summary.csv",
    "runtime_summary.csv", "paired_network_bootstrap.csv",
    "local_scale_separability_audit.md", "decision_summary.csv",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--results-dir", default=None)
    return parser.parse_args()


def configuration(args):
    smoke = bool(args.smoke or os.environ.get("EXPERIMENT_34WD_SMOKE", "0") == "1")
    output = Path(args.results_dir or os.environ.get(
        "EXPERIMENT_34WD_RESULTS_DIR",
        str(OUTPUT_ROOT/"smoke_test" if smoke else OUTPUT_ROOT)))
    return {
        "experiment":"34WD_anderson_horseshoe_acceleration",
        "smoke_test":smoke, "results_directory":str(output),
        "source_34WC":str(SOURCE_34WC), "reuse_34WC_H0":not smoke,
        "M_x":5 if smoke else 20, "M_y_values":[8, 4] if smoke else [40, 15],
        "T":150 if smoke else 1000, "na":2, "nb":3,
        "C_family":"gaussian_isotropic", "C_known":True,
        "R_fixed_true":True, "B_update_mode":"free",
        "Q_update_mode":"diag_shrink_scalar", "Q_shrinkage_rho":.25,
        "Q_update_damping":.5,
        "include_A_posterior_uncertainty_in_Q":True,
        "tau0":.03, "slab_c":2., "anderson_memories":[3, 5],
        "anderson_target":"mu_lambda", "fallback_target":"mu_lambda_mu_tau",
        "warmup":3 if smoke else 10, "anderson_ridge":1e-10,
        "safeguard_ratio":.95, "restart_rule":"restart_after_every_rejection",
        "condition_limit":1e14, "coefficient_norm_limit":1e3,
        "max_outer_iterations":20 if smoke else 1000,
        "max_F_evaluations":60 if smoke else 2500,
        "checkpoint_iterations":[0, 5, 10, 20] if smoke else [0, 10, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000],
        "checkpoint_interval":2 if smoke else 25,
        "raw_total_tolerance":5e-4, "consecutive_raw_iterations":3,
        "tolerances":{"A":1e-4, "B":1e-4, "Q":1e-4,
                      "prior":1e-4, "loglike":1e-4},
        "same_fixed_point_tolerances":{"A":1e-3, "B":1e-3, "Q":1e-3,
            "lambda":5e-3, "mu_tau":5e-3, "loglike_per_T":1e-4},
        "horseshoe_quadrature_order":12 if smoke else 20,
        "horseshoe_inner_max_iter":12 if smoke else 50,
        "N_FFBS_SAMPLES":2 if smoke else 50,
        "Louis_eta":.70, "Louis_tau":.90,
        "stageA_network_ids":[348200] if smoke else STAGE_A_NETWORKS,
        "stageB_network_ids":[348206] if smoke else STAGE_B_NETWORKS,
        "bootstrap_resamples":100 if smoke else 5000,
        "workers":max(1, int(os.environ.get("EXPERIMENT_34WD_WORKERS", "2"))),
        "inner_threads":max(1, int(os.environ.get("EXPERIMENT_34WD_INNER_THREADS", "1"))),
        "legacy_stageB_used":False, "full_LRVB_used":False,
        "ordinary_damping_tested":False, "spike_slab_used":False,
        "selection_uses_truth":False, "independent_unit":"base_network_id",
    }


def atomic_replace(tmp, path):
    for attempt in range(12):
        try:
            os.replace(tmp, path); return
        except PermissionError:
            time.sleep(min(.25*2**attempt, 5.))
    raise PermissionError(f"Could not promote {tmp}; recovery file is preserved.")


def atomic_json(value, path):
    path = Path(path); tmp = Path(str(path)+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf8")
    atomic_replace(tmp, path)


def atomic_pickle(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path)+f".{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        pickle.dump(value, handle, pickle.HIGHEST_PROTOCOL)
    atomic_replace(tmp, path)


def read_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


class Progress:
    def __init__(self, total, label):
        self.total=max(int(total), 1); self.done=0; self.label=label
        self.started=time.perf_counter(); self.show()
    def show(self):
        fraction=min(self.done/self.total, 1.); filled=round(30*fraction)
        eta=(time.perf_counter()-self.started)/max(self.done, 1)*(self.total-self.done)
        print(f"\r{self.label} [{'#'*filled}{'-'*(30-filled)}] {self.done}/{self.total} {100*fraction:5.1f}% ETA {eta/60:6.1f}m",
              end="\n" if self.done >= self.total else "", flush=True)
    def update(self):
        self.done += 1; self.show()


def initialize(c):
    output=Path(c["results_directory"]); output.mkdir(parents=True, exist_ok=True)
    config_path=output/"experiment_config.json"; operational={"workers", "inner_threads", "results_directory"}
    if config_path.exists():
        old=json.loads(config_path.read_text(encoding="utf8"))
        changed=[key for key in c if key not in operational and old.get(key) != c.get(key)]
        if changed:
            raise ValueError(f"34WD checkpoint configuration mismatch: {changed}")
    elif any(output.iterdir()):
        raise FileExistsError(f"Non-empty 34WD output has no compatible config: {output}")
    atomic_json(c, config_path)
    for folder in ("plots", "checkpoints/stageA", "checkpoints/stageB",
                   "checkpoints/progress", "checkpoints/replay"):
        (output/folder).mkdir(parents=True, exist_ok=True)
    complete=(output/"_COMPLETED.json").exists()
    if complete:
        missing=[name for name in REQUIRED if not (output/name).exists()]
        if missing:
            raise RuntimeError(f"Completion marker exists but outputs are missing: {missing}")
    return output, complete


def validate_source(c):
    if c["smoke_test"]:
        return
    needed=("experiment_config.json", "decision_summary.csv", "_COMPLETED.json")
    missing=[name for name in needed if not (SOURCE_34WC/name).exists()]
    if missing:
        raise FileNotFoundError(f"Completed 34WC outputs required: {missing}")
    source=json.loads((SOURCE_34WC/"experiment_config.json").read_text(encoding="utf8"))
    for key in ("M_x", "T", "na", "nb", "C_family", "tau0", "slab_c"):
        if source.get(key) != c.get(key):
            raise ValueError(f"34WC source mismatch for {key}: {source.get(key)} != {c.get(key)}")
    complete=json.loads((SOURCE_34WC/"_COMPLETED.json").read_text(encoding="utf8"))
    if not complete.get("completed") or complete.get("stageB_completed"):
        raise RuntimeError("34WC must be complete with its prospective Stage B untouched.")
    decision=pd.read_csv(SOURCE_34WC/"decision_summary.csv").iloc[0]
    if not bool(decision.ready_for_true_fixed_point_acceleration_experiment):
        raise RuntimeError("34WC did not authorize a true fixed-point accelerator.")


def method_spec(method):
    if method == "H0":
        return 0, "lambda"
    if method == "AA3":
        return 3, "lambda"
    if method == "AA5":
        return 5, "lambda"
    if method.startswith("AA_scale_m"):
        return int(method.rsplit("m", 1)[1]), "lambda_tau"
    raise ValueError(method)


def source_progress(network, my):
    path=SOURCE_34WC/"checkpoints/method_progress/stageA"/f"net{network}_My{my}_H0/progress.pkl"
    return read_pickle(path)


def model_factory(c, data, seed):
    return lambda: wc.make_hs_model(c, data, seed+500)


def run_method_worker(args):
    c, output_text, stage, network, my, method=args
    output=Path(output_text); path=output/"checkpoints"/stage/method/f"net{network}_My{my}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status") == "success":
                return str(path)
        except Exception:
            pass
    started=time.perf_counter()
    try:
        data, seed=v.observed_data(c, network, my)
        initial=initialize_outer_state(wc.make_hs_model(c, data, seed+500), data["y"], data["u"])
        source_hash=(state_hash(source_progress(network, my)["initial_state"])
                     if stage == "stageA" and c["reuse_34WC_H0"] else state_hash(initial))
        if state_hash(initial) != source_hash:
            raise RuntimeError("Anderson initialization does not match the H0 reference.")
        memory, target=method_spec(method)
        progress_path=output/"checkpoints/progress"/stage/method/f"net{network}_My{my}.pkl"
        resume=read_pickle(progress_path) if progress_path.exists() else None
        def checkpoint(label, progress):
            atomic_pickle(progress, progress_path)
        progress=run_safeguarded_anderson(
            model_factory(c, data, seed), data["y"], data["u"], initial,
            memory=memory, target=target, warmup=c["warmup"],
            ridge=c["anderson_ridge"], safeguard_ratio=c["safeguard_ratio"],
            max_outer_iterations=c["max_outer_iterations"],
            max_F_evaluations=(c["max_outer_iterations"] if method == "H0" else c["max_F_evaluations"]),
            tolerances=c["tolerances"], total_raw_tolerance=c["raw_total_tolerance"],
            consecutive_required=c["consecutive_raw_iterations"],
            checkpoint_iterations=c["checkpoint_iterations"],
            checkpoint_interval=c["checkpoint_interval"],
            checkpoint_callback=checkpoint, resume_progress=resume,
            condition_limit=c["condition_limit"],
            coefficient_norm_limit=c["coefficient_norm_limit"])
        meta={"stage":stage, "network_id":network, "My":my, "method":method,
              "anderson_memory":memory, "anderson_target":target}
        model=wc.restore(c, data, progress["state"], seed+500, "HS")
        metric_meta={**meta, "checkpoint":"final",
            "iteration":progress["accepted_outer_iterations"],
            "genuinely_converged":progress["genuinely_converged"]}
        Arow, Brow, Qrow, Nrow, Lrow=wc.recovery_frames(c, model, data, metric_meta)
        pca=wc.lambda_pca(progress, meta); scores=pca.pop("PC1_scores", np.asarray([]))
        pca_scores=pd.DataFrame([{**meta, "late_index":i, "PC1_score":value}
                                 for i, value in enumerate(scores)])
        trace=pd.DataFrame(progress["trace"]); blocks=pd.DataFrame(progress["block_trace"])
        comparable=trace[trace.F_evaluations.le(c["max_outer_iterations"])]
        comparable_residual=(comparable.iloc[-1].normalized_raw_total_residual
                             if len(comparable) else np.nan)
        attempts=pd.DataFrame(progress["attempt_trace"]); coefficients=pd.DataFrame(progress["coefficient_trace"])
        for frame in (trace, blocks, attempts, coefficients):
            for index, (key, value) in enumerate(meta.items()):
                frame.insert(index, key, value)
        safeguard=pd.DataFrame([{**meta, **row} for row in summarize_safeguards(progress["attempt_trace"])])
        convergence={**meta, "genuinely_converged":progress["genuinely_converged"],
            "genuine_convergence_iteration":progress["genuine_convergence_iteration"],
            "accepted_outer_iterations":progress["accepted_outer_iterations"],
            "F_evaluations":progress["F_evaluations"],
            "F_evaluations_to_genuine_convergence":progress["F_evaluations_to_genuine_convergence"],
            "walltime_to_genuine_convergence":progress["walltime_to_genuine_convergence"],
            "final_raw_residual":progress["final_raw_residual"],
            "raw_residual_at_H0_Feval_budget":comparable_residual,
            "run_status":progress["run_status"], "runtime_seconds":progress["elapsed_seconds"],
            "smoother_calls":progress["smoother_calls"],
            "kalman_filter_calls":progress["kalman_filter_calls"],
            "scale_optimizer_calls":progress["scale_optimizer_calls"],
            "anderson_attempts":progress["anderson_attempts"],
            "accepted_proposals":progress["accepted_proposals"],
            "rejected_proposals":progress["rejected_proposals"],
            "acceptance_fraction":progress["accepted_proposals"]/max(progress["anderson_attempts"], 1),
            "history_restarts":progress["history_restarts"],
            "restart_fraction":progress["history_restarts"]/max(progress["anderson_attempts"], 1),
            "numerical_solve_failures":progress["numerical_solve_failures"],
            "invalid_state_rejections":progress["invalid_state_rejections"],
            "invalid_proposal_fraction":progress["invalid_state_rejections"]/max(progress["anderson_attempts"], 1),
            "VAR_safeguard_rejections":progress["VAR_safeguard_rejections"]}
        restart=pd.DataFrame([{**meta, "anderson_attempts":progress["anderson_attempts"],
            "history_restarts":progress["history_restarts"],
            "numerical_solve_failures":progress["numerical_solve_failures"],
            "invalid_state_rejections":progress["invalid_state_rejections"],
            "VAR_safeguard_rejections":progress["VAR_safeguard_rejections"]}])
        initialization=pd.DataFrame([{**meta, "initialization_hash":state_hash(initial),
            "H0_reference_initialization_hash":source_hash,
            "initialization_matches_H0":True,
            "first_raw_proposal_hash":progress["first_raw_proposal_hash"]}])
        result={"run_status":"success", "progress":progress,
            "final_state":progress["state"], "trace":trace, "blocks":blocks,
            "reference_scale_ELBO":float(progress["trace"][-1]["scale_ELBO"]),
            "attempts":attempts, "coefficients":coefficients,
            "safeguard":safeguard, "restart":restart,
            "convergence":pd.DataFrame([convergence]), "initialization":initialization,
            "pca":pd.DataFrame([pca]), "pca_scores":pca_scores,
            "A":pd.DataFrame([Arow]), "B":pd.DataFrame([Brow]),
            "Q":pd.DataFrame([Qrow]), "network":pd.DataFrame([Nrow]),
            "latent":pd.DataFrame([Lrow]), "runtime_seconds":time.perf_counter()-started}
    except Exception as error:
        result={"run_status":"failed", "stage":stage, "network_id":network,
            "My":my, "method":method, "error_type":type(error).__name__,
            "error_message":str(error), "traceback":traceback.format_exc(),
            "runtime_seconds":time.perf_counter()-started}
    atomic_pickle(result, path); return str(path)


def run_tasks(tasks, c, label):
    progress=Progress(len(tasks), label)
    if c["workers"] == 1:
        for task in tasks:
            run_method_worker(task); progress.update()
    else:
        with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
            futures=[pool.submit(run_method_worker, task) for task in tasks]
            for future in as_completed(futures):
                future.result(); progress.update()


def load_results(paths):
    results=[]; failures=[]
    for path in paths:
        item=read_pickle(path)
        if item.get("run_status") == "success":
            results.append(item)
        else:
            failures.append(item)
    if failures:
        raise RuntimeError("; ".join(
            f"{x.get('stage')} {x.get('network_id')} My{x.get('My')} {x.get('method')}: {x.get('error_type')} {x.get('error_message')}"
            for x in failures))
    return results


def source_h0_result(c, network, my):
    stage=read_pickle(SOURCE_34WC/"checkpoints/stageA"/f"net{network}_My{my}.pkl")
    source=source_progress(network, my); method="H0"
    meta={"stage":"stageA", "network_id":network, "My":my, "method":method,
          "anderson_memory":0, "anderson_target":"none"}
    trace=stage["trace"][stage["trace"].method.eq("H0")].copy()
    summary=stage["convergence"][stage["convergence"].method.eq("H0")].iloc[0]
    stop_iteration=(int(summary.genuine_convergence_iteration)
                    if bool(summary.genuinely_converged) else int(summary.final_iteration))
    trace=trace[trace.iteration.le(stop_iteration)].copy()
    trace["F_evaluations"]=trace["iteration"]
    trace["walltime_seconds"]=trace["iteration_runtime_seconds"].cumsum()
    trace["accepted_outer_iterations_before_step"]=trace["iteration"]-1
    trace["observed_log_likelihood"]=trace["applied_observed_log_likelihood"]
    blocks=stage["blocks"][stage["blocks"].method.eq("H0")].copy()
    blocks=blocks[blocks.iteration.le(stop_iteration)].copy()
    blocks["F_evaluations"]=blocks["iteration"]
    reference_state=copy.deepcopy(source["saved_states"][stop_iteration])
    progress=copy.deepcopy(source)
    progress["state"]=reference_state
    progress["last_iteration"]=stop_iteration
    progress["trace"]=progress["trace"][:stop_iteration]
    progress["block_trace"]=[row for row in progress["block_trace"] if row["iteration"] <= stop_iteration]
    progress["lambda_trajectory"]=progress["lambda_trajectory"][:stop_iteration]
    final_raw=float(trace.iloc[-1].normalized_raw_total_residual)
    effective_runtime=(float(summary.walltime_to_genuine_convergence)
                       if bool(summary.genuinely_converged) else float(summary.runtime_seconds))
    convergence=pd.DataFrame([{**meta, "genuinely_converged":bool(summary.genuinely_converged),
        "genuine_convergence_iteration":summary.genuine_convergence_iteration,
        "accepted_outer_iterations":stop_iteration,
        "F_evaluations":stop_iteration,
        "F_evaluations_to_genuine_convergence":summary.genuine_convergence_iteration,
        "walltime_to_genuine_convergence":summary.walltime_to_genuine_convergence,
        "final_raw_residual":final_raw,
        "raw_residual_at_H0_Feval_budget":final_raw,
        "run_status":"genuinely_converged" if summary.genuinely_converged else "max_outer_iterations",
        "runtime_seconds":effective_runtime, "smoother_calls":3*stop_iteration,
        "kalman_filter_calls":3*stop_iteration,
        "scale_optimizer_calls":stop_iteration, "anderson_attempts":0,
        "accepted_proposals":0, "rejected_proposals":0, "acceptance_fraction":np.nan,
        "history_restarts":0, "restart_fraction":np.nan,
        "numerical_solve_failures":0, "invalid_state_rejections":0,
        "invalid_proposal_fraction":np.nan, "VAR_safeguard_rejections":0}])
    initialization=stage["initialization"].copy()
    initialization=initialization[["stage", "network_id", "My", "H0_initialization_hash"]].rename(columns={"H0_initialization_hash":"initialization_hash"})
    initialization["method"]="H0"; initialization["anderson_memory"]=0
    initialization["anderson_target"]="none"
    initialization["H0_reference_initialization_hash"]=initialization.initialization_hash
    initialization["initialization_matches_H0"]=True
    initialization["first_raw_proposal_hash"]=source["first_raw_proposal_hash"]
    data,seed=v.observed_data(c,network,my)
    model=wc.restore(c,data,reference_state,seed+500,"HS")
    metric_meta={**meta,"checkpoint":"genuine_convergence" if summary.genuinely_converged else "final",
                 "iteration":stop_iteration,
                 "genuinely_converged":bool(summary.genuinely_converged)}
    Arow,Brow,Qrow,Nrow,Lrow=wc.recovery_frames(c,model,data,metric_meta)
    pca_row=wc.lambda_pca(progress,meta); pca_values=pca_row.pop("PC1_scores",np.asarray([]))
    pca=pd.DataFrame([pca_row])
    pca_scores=pd.DataFrame([{**meta,"late_index":i,"PC1_score":value}
                             for i,value in enumerate(pca_values)])
    return {"run_status":"success", "progress":progress, "final_state":reference_state,
        "reference_scale_ELBO":float(progress["trace"][-1]["scale_ELBO"]),
        "trace":trace, "blocks":blocks, "attempts":pd.DataFrame(),
        "coefficients":pd.DataFrame(), "safeguard":pd.DataFrame(),
        "restart":pd.DataFrame([{**meta, "anderson_attempts":0, "history_restarts":0,
            "numerical_solve_failures":0, "invalid_state_rejections":0,
            "VAR_safeguard_rejections":0}]), "convergence":convergence,
        "initialization":initialization, "pca":pca, "pca_scores":pca_scores,
        "A":pd.DataFrame([Arow]), "B":pd.DataFrame([Brow]), "Q":pd.DataFrame([Qrow]),
        "network":pd.DataFrame([Nrow]), "latent":pd.DataFrame([Lrow])}


def combine(results, key):
    frames=[item[key] for item in results if key in item and isinstance(item[key], pd.DataFrame) and len(item[key])]
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def computational_method_summary(convergence, method, my):
    q=convergence[(convergence.method.eq(method)) & convergence.My.eq(my)]
    converged=q[q.genuinely_converged.astype(bool)]
    nonconverged=q[~q.genuinely_converged.astype(bool)]
    return {
        "method":method, "My":my, "n_runs":len(q),
        "genuine_convergence_fraction":q.genuinely_converged.mean(),
        "median_F_evaluations_to_convergence":converged.F_evaluations_to_genuine_convergence.median(),
        "median_walltime_to_convergence":converged.walltime_to_genuine_convergence.median(),
        "median_final_raw_residual":q.final_raw_residual.median(),
        "median_nonconverged_final_raw_residual":nonconverged.final_raw_residual.median(),
        "acceptance_fraction":q.accepted_proposals.sum()/max(q.anderson_attempts.sum(), 1),
        "restart_fraction":q.history_restarts.sum()/max(q.anderson_attempts.sum(), 1),
        "invalid_proposal_fraction":q.invalid_state_rejections.sum()/max(q.anderson_attempts.sum(), 1),
        "numerical_solve_failures":q.numerical_solve_failures.sum(),
    }


def select_lambda_method(c, convergence):
    rows=[]
    for method in PRIMARY_METHODS:
        for my in c["M_y_values"]:
            rows.append(computational_method_summary(convergence, method, my))
    frame=pd.DataFrame(rows)
    scores=[]
    for method in PRIMARY_METHODS:
        q=convergence[convergence.method.eq(method)]
        converged=q[q.genuinely_converged.astype(bool)]
        nonconverged=q[~q.genuinely_converged.astype(bool)]
        scores.append((method, int(q.genuinely_converged.sum()),
            converged.F_evaluations_to_genuine_convergence.median(),
            converged.walltime_to_genuine_convergence.median(),
            nonconverged.final_raw_residual.median()))
    def key(value):
        method, count, feval, wall, residual=value
        return (-count, np.inf if not np.isfinite(feval) else feval,
                np.inf if not np.isfinite(wall) else wall,
                np.inf if not np.isfinite(residual) else residual,
                3 if method == "AA3" else 5)
    selected=min(scores, key=key)[0]
    frame["selected_lambda_only_method"]=frame.method.eq(selected)
    return selected, frame


def my15_evidence(c, convergence, method):
    my15=c["M_y_values"][1]
    aa=convergence[(convergence.method.eq(method)) & convergence.My.eq(my15)]
    h0=convergence[(convergence.method.eq("H0")) & convergence.My.eq(my15)]
    return bool(aa.genuinely_converged.sum() >= 2 or
                aa.raw_residual_at_H0_Feval_budget.median() <= .5*h0.raw_residual_at_H0_Feval_budget.median())


def stageA_gate(c, convergence, selected):
    my40, my15=c["M_y_values"]
    h40=convergence[(convergence.method.eq("H0")) & convergence.My.eq(my40)]
    a40=convergence[(convergence.method.eq(selected)) & convergence.My.eq(my40)]
    h15=convergence[(convergence.method.eq("H0")) & convergence.My.eq(my15)]
    a15=convergence[(convergence.method.eq(selected)) & convergence.My.eq(my15)]
    reference_ids=set(h40.loc[h40.genuinely_converged.astype(bool), "network_id"])
    sanity=int(a40[a40.network_id.isin(reference_ids)].genuinely_converged.sum()) >= 5
    h40c=h40[h40.genuinely_converged.astype(bool)]; a40c=a40[a40.genuinely_converged.astype(bool)]
    feval_ratio=a40c.F_evaluations_to_genuine_convergence.median()/max(h40c.F_evaluations_to_genuine_convergence.median(), 1)
    wall_ratio=a40c.walltime_to_genuine_convergence.median()/max(h40c.walltime_to_genuine_convergence.median(), 1e-300)
    efficiency=bool(feval_ratio <= .75 or wall_ratio <= .75)
    evidence=bool(a15.genuinely_converged.sum() >= 2 or a15.raw_residual_at_H0_Feval_budget.median() <= .5*h15.raw_residual_at_H0_Feval_budget.median())
    attempts=max(a40.anderson_attempts.sum()+a15.anderson_attempts.sum(), 1)
    invalid=(a40.invalid_state_rejections.sum()+a15.invalid_state_rejections.sum())/attempts
    finite=bool(np.isfinite(pd.concat([a40, a15]).final_raw_residual).all())
    stability=bool(invalid <= .10 and finite and not pd.concat([a40, a15]).run_status.eq("failed").any())
    passed=bool(sanity and efficiency and evidence and stability)
    row={"selected_method":selected, "My40_same_solution_sanity_pass":sanity,
        "My40_selected_converged_count_on_H0_reference":int(a40[a40.network_id.isin(reference_ids)].genuinely_converged.sum()),
        "My40_Feval_ratio_AA_over_H0":feval_ratio,
        "My40_walltime_ratio_AA_over_H0":wall_ratio,
        "efficiency_pass":efficiency, "My15_evidence_pass":evidence,
        "My15_selected_converged_count":int(a15.genuinely_converged.sum()),
        "My15_comparable_budget_raw_residual_ratio_AA_over_H0":a15.raw_residual_at_H0_Feval_budget.median()/max(h15.raw_residual_at_H0_Feval_budget.median(), 1e-300),
        "invalid_proposal_fraction":invalid, "stability_pass":stability,
        "stageA_gate_passed":passed}
    return pd.DataFrame([row]), passed


def fixed_point_rows(c, results, selected, stage):
    rows=[]; by={(int(x["convergence"].network_id.iloc[0]), int(x["convergence"].My.iloc[0]), x["convergence"].method.iloc[0]):x for x in results}
    networks=sorted({key[0] for key in by}); tolerances=c["same_fixed_point_tolerances"]
    for network in networks:
        for my in c["M_y_values"]:
            h0=by.get((network, my, "H0")); aa=by.get((network, my, selected))
            if h0 is None or aa is None:
                continue
            b0, b1=state_blocks(h0["final_state"]), state_blocks(aa["final_state"])
            joint=bool(h0["convergence"].genuinely_converged.iloc[0] and aa["convergence"].genuinely_converged.iloc[0])
            values={"A_relative_difference":relative(b1["A"], b0["A"]),
                "B_relative_difference":relative(b1["B"], b0["B"]),
                "Q_relative_difference":relative(b1["Q"], b0["Q"]),
                "mu_tau_absolute_difference":abs(b1["mu_tau"][0]-b0["mu_tau"][0]),
                "s_tau_absolute_difference":abs(b1["s_tau"][0]-b0["s_tau"][0]),
                "lambda_state_relative_difference":relative(np.r_[b1["mu_lambda"], b1["s_lambda"]], np.r_[b0["mu_lambda"], b0["s_lambda"]]),
                "loglike_difference_per_T":abs(aa["final_state"]["objective"]-h0["final_state"]["objective"])/c["T"],
                "scale_ELBO_absolute_difference":abs(aa["reference_scale_ELBO"]-h0["reference_scale_ELBO"])}
            passes={"A_pass":values["A_relative_difference"] <= tolerances["A"],
                "B_pass":values["B_relative_difference"] <= tolerances["B"],
                "Q_pass":values["Q_relative_difference"] <= tolerances["Q"],
                "tau_pass":max(values["mu_tau_absolute_difference"], values["s_tau_absolute_difference"]) <= tolerances["mu_tau"],
                "lambda_pass":values["lambda_state_relative_difference"] <= tolerances["lambda"],
                "objective_pass":values["loglike_difference_per_T"] <= tolerances["loglike_per_T"]}
            rows.append({"stage":stage, "network_id":network, "My":my,
                "anderson_method":selected, "jointly_genuinely_converged":joint,
                **values, **passes, "all_equivalence_checks_pass":bool(joint and all(passes.values()))})
    return pd.DataFrame(rows)


def replay_checks(c, output, results, selected, stage):
    rows=[]; by={(int(x["convergence"].network_id.iloc[0]), int(x["convergence"].My.iloc[0]), x["convergence"].method.iloc[0]):x for x in results}
    my15=c["M_y_values"][1]
    candidates=[]
    for network in sorted({key[0] for key in by}):
        h0=by.get((network, my15, "H0")); aa=by.get((network, my15, selected))
        if h0 is None or aa is None or not aa["convergence"].genuinely_converged.iloc[0] or h0["convergence"].genuinely_converged.iloc[0]:
            continue
        candidates.append((network,h0,aa))
    progress_bar=Progress(len(candidates),f"34WD {stage} fixed-point replay") if candidates else None
    for network,h0,aa in candidates:
        path=Path(output)/"checkpoints/replay"/stage/f"net{network}_My{my15}.pkl"
        if path.exists():
            replay=read_pickle(path)
        else:
            data, seed=v.observed_data(c, network, my15)
            replay=run_safeguarded_anderson(model_factory(c, data, seed), data["y"], data["u"], aa["final_state"],
                memory=0, max_outer_iterations=10, max_F_evaluations=10,
                tolerances=c["tolerances"], total_raw_tolerance=c["raw_total_tolerance"],
                consecutive_required=100)
            atomic_pickle(replay, path)
        trace=pd.DataFrame(replay["trace"]); passed=bool(len(trace) == 10 and trace.normalized_raw_total_residual.max() <= c["raw_total_tolerance"] and trace.iloc[-1].raw_A_relative <= c["tolerances"]["A"] and trace.iloc[-1].raw_B_relative <= c["tolerances"]["B"] and trace.iloc[-1].raw_Q_relative <= c["tolerances"]["Q"] and trace.iloc[-1].raw_prior_relative <= c["tolerances"]["prior"])
        rows.append({"stage":stage, "network_id":network, "My":my15,
            "anderson_method":selected, "ordinary_replay_iterations":len(trace),
            "initial_raw_residual":trace.iloc[0].normalized_raw_total_residual,
            "final_raw_residual":trace.iloc[-1].normalized_raw_total_residual,
            "maximum_raw_residual":trace.normalized_raw_total_residual.max(),
            "fixed_point_replay_pass":passed})
        progress_bar.update()
    return pd.DataFrame(rows)


def uq_consistency(c, results, selected, stage):
    rows=[]; by={(int(x["convergence"].network_id.iloc[0]), int(x["convergence"].My.iloc[0]), x["convergence"].method.iloc[0]):x for x in results}
    my40=c["M_y_values"][0]
    candidates=[]
    for network in sorted({key[0] for key in by}):
        h0=by.get((network, my40, "H0")); aa=by.get((network, my40, selected))
        if h0 is None or aa is None or not (h0["convergence"].genuinely_converged.iloc[0] and aa["convergence"].genuinely_converged.iloc[0]):
            continue
        candidates.append((network,h0,aa))
    progress_bar=Progress(2*len(candidates),f"34WD {stage} UQ consistency") if candidates else None
    for network,h0,aa in candidates:
        data, seed=v.observed_data(c, network, my40)
        summaries={}
        for method, item in (("H0", h0), (selected, aa)):
            model=wc.restore(c, data, item["final_state"], seed+500, "HS")
            cal,_=wc.uncertainty_frames(c, model, data, {"stage":stage,
                "network_id":network, "My":my40, "method":method,
                "checkpoint":"final", "iteration":item["convergence"].accepted_outer_iterations.iloc[0]}, seed+2700)
            summaries[method]=cal[cal.covariance_method.eq("stabilized_Louis")]
            progress_bar.update()
        for coefficient_type in ("active_offdiag", "zero_offdiag"):
            left=summaries["H0"]; right=summaries[selected]
            left=left[left.coefficient_type.eq(coefficient_type)]
            right=right[right.coefficient_type.eq(coefficient_type)]
            if len(left) and len(right):
                rows.append({"stage":stage, "network_id":network, "My":my40,
                    "anderson_method":selected, "coefficient_type":coefficient_type,
                    "H0_coverage_95":left.coverage_95.iloc[0],
                    "AA_coverage_95":right.coverage_95.iloc[0],
                    "coverage_absolute_difference":abs(left.coverage_95.iloc[0]-right.coverage_95.iloc[0]),
                    "H0_SD_z":left.SD_z.iloc[0], "AA_SD_z":right.SD_z.iloc[0],
                    "SD_z_absolute_difference":abs(left.SD_z.iloc[0]-right.SD_z.iloc[0])})
    return pd.DataFrame(rows)


def paired_bootstrap(c, convergence, stage, selected):
    if not len(convergence):
        return pd.DataFrame()
    rng=np.random.default_rng(348213); rows=[]
    for my in c["M_y_values"]:
        q=convergence[(convergence.My.eq(my)) & convergence.method.isin(["H0", selected])]
        for metric in ("genuinely_converged", "F_evaluations_to_genuine_convergence",
                       "walltime_to_genuine_convergence", "final_raw_residual"):
            pivot=q.pivot(index="network_id", columns="method", values=metric).dropna()
            if not len(pivot) or "H0" not in pivot or selected not in pivot:
                continue
            values=(pivot[selected].astype(float)-pivot["H0"].astype(float)).to_numpy()
            draws=np.asarray([np.mean(rng.choice(values, len(values), replace=True))
                              for _ in range(c["bootstrap_resamples"])])
            rows.append({"stage":stage, "My":my, "metric":metric,
                "n_networks":len(values), "anderson_method":selected,
                "mean_paired_difference_AA_minus_H0":np.mean(values),
                "median_paired_difference_AA_minus_H0":np.median(values),
                "bootstrap_CI95_lower":np.quantile(draws, .025),
                "bootstrap_CI95_upper":np.quantile(draws, .975),
                "bootstrap_resamples":c["bootstrap_resamples"]})
    return pd.DataFrame(rows)


def stageB_summary(c, convergence, equivalence, replay, selected):
    if not len(convergence):
        return pd.DataFrame(), False
    rows=[]
    for my in c["M_y_values"]:
        for method in ("H0", selected):
            rows.append(computational_method_summary(convergence, method, my))
    my40, my15=c["M_y_values"]
    h40=convergence[(convergence.My.eq(my40)) & convergence.method.eq("H0")]
    a40=convergence[(convergence.My.eq(my40)) & convergence.method.eq(selected)]
    h15=convergence[(convergence.My.eq(my15)) & convergence.method.eq("H0")]
    a15=convergence[(convergence.My.eq(my15)) & convergence.method.eq(selected)]
    reliability=bool(a40.genuinely_converged.sum() >= 5 and
        (a15.genuinely_converged.mean() >= h15.genuinely_converged.mean()+2/6 or a15.genuinely_converged.sum() >= 4))
    joint40=equivalence[(equivalence.My.eq(my40)) & equivalence.jointly_genuinely_converged.astype(bool)]
    same=bool(len(joint40) and joint40.all_equivalence_checks_pass.mean() >= .90)
    replay_ok=bool(not len(replay) or replay.fixed_point_replay_pass.all())
    h40c=h40[h40.genuinely_converged.astype(bool)]; a40c=a40[a40.genuinely_converged.astype(bool)]
    feval_ratio=a40c.F_evaluations_to_genuine_convergence.median()/max(h40c.F_evaluations_to_genuine_convergence.median(), 1)
    wall_ratio=a40c.walltime_to_genuine_convergence.median()/max(h40c.walltime_to_genuine_convergence.median(), 1e-300)
    efficiency=bool(feval_ratio <= .67 or wall_ratio <= .75)
    invalid=a40.invalid_state_rejections.sum()+a15.invalid_state_rejections.sum()
    attempts=max(a40.anderson_attempts.sum()+a15.anderson_attempts.sum(), 1)
    stability=bool(invalid/attempts <= .10 and (a40.VAR_safeguard_rejections.sum()+a15.VAR_safeguard_rejections.sum()) == 0)
    passed=bool(reliability and same and replay_ok and efficiency and stability)
    frame=pd.DataFrame(rows); frame["reliability_pass"]=reliability
    frame["same_fixed_point_pass"]=same; frame["My15_replay_pass"]=replay_ok
    frame["efficiency_pass"]=efficiency; frame["stability_pass"]=stability
    frame["stageB_gate_passed"]=passed
    return frame, passed


def local_scale_audit(output):
    text="""# Local-scale root-solver feasibility audit

`local_scale_update_separable = true` conditionally.

With q(A), the smoother sufficient statistics, Q, and the global scale tau
held fixed, the regularized-group-horseshoe scale objective is a sum over
off-diagonal edge groups. Each local pair `(mu_lambda_g, rho_lambda_g)` then
depends on that group's posterior second moment, the fixed global tau state,
and the fixed slab parameter, but not on another group's local coordinates.
The two coordinates within a group remain coupled. In the production outer
map the groups are indirectly coupled again through q(A), Q, and the next
Kalman smoother update. Thus independent per-group inner root solves are
feasible as a future conditional numerical step, not as a replacement for
the full outer fixed-point problem. No Newton or secant solver is implemented
in Experiment 34WD.
"""
    path=Path(output)/"local_scale_separability_audit.md"
    tmp=Path(str(path)+f".{os.getpid()}.tmp"); tmp.write_text(text, encoding="utf8")
    atomic_replace(tmp, path)


def decision(c, stageA_convergence, selection, selected, lambda_sufficient,
             fallback_tested, fallback_better, gateA, stageB_convergence,
             equivalence, replay, gateB):
    row={"stageA_completed":True, "stageA_selected_method":selected,
         "stageA_selected_memory":method_spec(selected)[0],
         "stageA_gate_passed":gateA}
    for method in PRIMARY_METHODS:
        for my, label in zip(c["M_y_values"], ("My40", "My15")):
            q=stageA_convergence[(stageA_convergence.method.eq(method)) & stageA_convergence.My.eq(my)]
            conv=q[q.genuinely_converged.astype(bool)]
            row[f"{method}_{label}_raw_convergence_fraction"]=q.genuinely_converged.mean()
            if label == "My40":
                row[f"{method}_{label}_median_Fevals_to_convergence"]=conv.F_evaluations_to_genuine_convergence.median()
                row[f"{method}_{label}_median_walltime_to_convergence"]=conv.walltime_to_genuine_convergence.median()
            else:
                row[f"{method}_{label}_median_final_raw_residual"]=q.final_raw_residual.median()
    selected_rows=stageA_convergence[stageA_convergence.method.eq(selected)]
    attempts=max(selected_rows.anderson_attempts.sum(), 1)
    row.update({"selected_anderson_acceptance_fraction":selected_rows.accepted_proposals.sum()/attempts,
        "selected_anderson_restart_fraction":selected_rows.history_restarts.sum()/attempts,
        "selected_invalid_proposal_fraction":selected_rows.invalid_state_rejections.sum()/attempts,
        "lambda_only_anderson_sufficient":lambda_sufficient,
        "lambda_tau_fallback_tested":fallback_tested,
        "lambda_tau_fallback_better":fallback_better,
        "stageB_completed":bool(len(stageB_convergence))})
    primary=stageB_convergence if len(stageB_convergence) else stageA_convergence
    primary_selected=selected
    for my, label in zip(c["M_y_values"], ("My40", "My15")):
        for method, prefix in (("H0", "H0"), (primary_selected, "AA")):
            q=primary[(primary.My.eq(my)) & primary.method.eq(method)]
            conv=q[q.genuinely_converged.astype(bool)]
            row[f"{prefix}_{label}_raw_convergence_fraction"]=q.genuinely_converged.mean()
            row[f"{prefix}_{label}_median_Fevals_to_convergence"]=conv.F_evaluations_to_genuine_convergence.median()
            row[f"{prefix}_{label}_median_walltime_to_convergence"]=conv.walltime_to_genuine_convergence.median()
        row[f"{label}_Feval_speedup"]=row[f"H0_{label}_median_Fevals_to_convergence"]/max(row[f"AA_{label}_median_Fevals_to_convergence"], 1)
        row[f"{label}_walltime_speedup"]=row[f"H0_{label}_median_walltime_to_convergence"]/max(row[f"AA_{label}_median_walltime_to_convergence"], 1e-300)
    joint=equivalence[equivalence.jointly_genuinely_converged.astype(bool)] if len(equivalence) else pd.DataFrame()
    for block in ("A", "B", "Q", "tau", "lambda", "objective"):
        column=f"{block}_pass"; row[f"same_fixed_point_{block}_pass"]=bool(len(joint) and joint[column].all())
    replay_pass=bool(not len(replay) or replay.fixed_point_replay_pass.all())
    validated=bool(len(stageB_convergence) and gateB)
    row.update({"My15_fixed_point_replay_pass":replay_pass,
        "anderson_validated":validated,
        "horseshoe_computational_convergence_solved":validated,
        "local_scale_update_separable":True,
        "ready_to_adopt_anderson":validated,
        "ready_for_squarem":not validated,
        "ready_for_local_scale_root_solver":not validated,
        "ready_for_34WE_UQ_decomposition":True,
        "ready_to_proceed_to_spike_slab":False,
        "recommended_next_experiment":("34WE horseshoe UQ failure decomposition; adopt safeguarded Anderson computationally" if validated else "SQUAREM or a conditional local-scale root solver")})
    return pd.DataFrame([row])


def write_outputs(output, all_results, fixed, replay, selection, gateA,
                  stageB_summary_frame, uq, bootstrap, decision_frame):
    mapping={"trace":"raw_residual_trace.csv", "blocks":"block_raw_residual_trace.csv",
             "attempts":"anderson_attempt_trace.csv", "coefficients":"anderson_coefficients.csv",
             "safeguard":"anderson_safeguard_summary.csv", "restart":"anderson_restart_summary.csv",
             "pca":"lambda_trajectory_pca_summary.csv", "convergence":"convergence_summary.csv",
             "A":"A_recovery_summary.csv", "B":"B_recovery_summary.csv",
             "Q":"Q_recovery_summary.csv", "latent":"latent_state_recovery_summary.csv",
             "network":"network_recovery_summary.csv", "initialization":"initialization_match_checks.csv"}
    tables={key:combine(all_results, key) for key in mapping}
    tables["pca_scores"]=combine(all_results, "pca_scores")
    for key, name in mapping.items():
        if key == "initialization" and len(tables[key]):
            h0=tables[key][tables[key].method.eq("H0")][["stage","network_id","My","first_raw_proposal_hash"]].rename(columns={"first_raw_proposal_hash":"H0_first_raw_proposal_hash"})
            tables[key]=tables[key].merge(h0,on=["stage","network_id","My"],how="left")
            tables[key]["first_raw_map_matches_H0"]=tables[key].first_raw_proposal_hash.eq(tables[key].H0_first_raw_proposal_hash)
        atomic_csv(tables[key], str(Path(output)/name))
    runtime_columns=[x for x in tables["convergence"].columns if x in (
        "stage", "network_id", "My", "method", "anderson_memory", "anderson_target",
        "accepted_outer_iterations", "F_evaluations", "smoother_calls",
        "kalman_filter_calls",
        "scale_optimizer_calls", "anderson_attempts", "runtime_seconds",
        "walltime_to_genuine_convergence", "run_status")]
    atomic_csv(tables["convergence"][runtime_columns], str(Path(output)/"runtime_summary.csv"))
    atomic_csv(fixed, str(Path(output)/"fixed_point_equivalence.csv"))
    atomic_csv(replay, str(Path(output)/"fixed_point_replay_checks.csv"))
    atomic_csv(selection, str(Path(output)/"stageA_method_selection.csv"))
    atomic_csv(gateA, str(Path(output)/"stageA_gate_summary.csv"))
    atomic_csv(stageB_summary_frame, str(Path(output)/"stageB_confirmation_summary.csv"))
    atomic_csv(uq, str(Path(output)/"uq_consistency_summary.csv"))
    atomic_csv(bootstrap, str(Path(output)/"paired_network_bootstrap.csv"))
    atomic_csv(decision_frame, str(Path(output)/"decision_summary.csv"))
    return tables


def plots(output, tables, fixed, replay, stageB, uq, selected):
    path=Path(output)/"plots"; trace=tables["trace"]; blocks=tables["blocks"]
    attempts=tables["attempts"]; convergence=tables["convergence"]
    def line(frame, x, y, name, subset=None, log=True):
        fig, ax=plt.subplots(); q=frame if subset is None else frame[subset(frame)]
        if len(q) and x in q and y in q:
            for method, group in q.groupby("method"):
                values=group.groupby(x)[y].median(); ax.plot(values.index, values.values, label=method)
            ax.legend()
        ax.set(xlabel=x, ylabel=y); ax.set_yscale("log" if log else "linear")
        fig.tight_layout(); fig.savefig(path/name); plt.close(fig)
    line(trace, "F_evaluations", "normalized_raw_total_residual", "01_raw_vs_Feval.png")
    line(trace, "walltime_seconds", "normalized_raw_total_residual", "02_raw_vs_walltime.png")
    line(trace, "F_evaluations", "normalized_raw_total_residual", "03_My40_raw.png", lambda x:x.My.eq(max(x.My)))
    line(trace, "F_evaluations", "normalized_raw_total_residual", "04_My15_raw.png", lambda x:x.My.eq(min(x.My)))
    for index, block in enumerate(("A", "B", "Q", "mu_tau", "mu_lambda"), start=5):
        line(blocks[blocks.block.eq(block)], "F_evaluations", "raw_normalized_residual", f"{index:02d}_block_{block}.png")
    line(attempts, "iteration", "R_AA_over_R_FP", "10_safeguard_ratio.png", log=False)
    fig, ax=plt.subplots()
    if len(attempts):
        for method, group in attempts.groupby("method"):
            group=group.sort_values("iteration"); ax.plot(group.iteration, group.accepted.astype(float).expanding().mean(), label=method)
        ax.legend()
    ax.set(xlabel="iteration", ylabel="cumulative acceptance fraction"); fig.tight_layout(); fig.savefig(path/"11_acceptance.png"); plt.close(fig)
    fig, ax=plt.subplots()
    if len(attempts):
        ax.scatter(attempts.regularized_gram_condition_number, attempts.coefficient_norm, s=6)
        ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel="regularized Gram condition", ylabel="coefficient norm"); fig.tight_layout(); fig.savefig(path/"12_condition_coefficients.png"); plt.close(fig)
    scores=tables["pca_scores"]; line(scores, "late_index", "PC1_score", "13_lambda_PC1.png", log=False)
    pca=tables["pca"]; box_data=[g.PC1_step_amplitude.dropna() for _,g in pca.groupby("method")]; labels=[str(k) for k,_ in pca.groupby("method")]
    fig, ax=plt.subplots();
    if box_data: ax.boxplot(box_data, tick_labels=labels)
    ax.set_ylabel("PC1 step amplitude"); fig.tight_layout(); fig.savefig(path/"14_PC1_step.png"); plt.close(fig)
    def box(column, name):
        fig, ax=plt.subplots(); groups=[g[column].dropna() for _,g in convergence.groupby("method")]; labels=[str(k) for k,_ in convergence.groupby("method")]
        if groups: ax.boxplot(groups, tick_labels=labels)
        ax.set_ylabel(column); fig.tight_layout(); fig.savefig(path/name); plt.close(fig)
    box("F_evaluations_to_genuine_convergence", "15_Feval_to_convergence.png")
    box("walltime_to_genuine_convergence", "16_walltime_to_convergence.png")
    for column, name in (("A_relative_difference", "17_fixed_A.png"), ("lambda_state_relative_difference", "18_fixed_lambda.png")):
        fig, ax=plt.subplots();
        if len(fixed): ax.scatter(fixed.My, fixed[column], s=10)
        ax.set(xlabel="My", ylabel=column)
        if len(fixed) and np.any(pd.to_numeric(fixed[column], errors="coerce") > 0): ax.set_yscale("log")
        fig.tight_layout(); fig.savefig(path/name); plt.close(fig)
    fig, ax=plt.subplots(); pivot=convergence[convergence.method.isin(["H0", selected])].pivot_table(index=["stage","network_id","My"], columns="method", values="final_raw_residual")
    if len(pivot) and "H0" in pivot and selected in pivot:
        for _, row in pivot.dropna().iterrows(): ax.plot([0,1], [row.H0,row[selected]], color=".6", alpha=.5)
    ax.set_xticks([0,1], ["H0",selected]); ax.set_yscale("log"); ax.set_ylabel("final raw residual"); fig.tight_layout(); fig.savefig(path/"19_final_raw_paired.png"); plt.close(fig)
    fig, ax=plt.subplots(); my15=min(convergence.My); q=convergence[convergence.My.eq(my15)].groupby("method").genuinely_converged.mean(); ax.bar(q.index,q.values); ax.set_ylabel("My15 convergence fraction"); fig.tight_layout(); fig.savefig(path/"20_My15_convergence.png"); plt.close(fig)
    fig, ax=plt.subplots();
    if len(stageB):
        q=stageB.groupby("method").median_F_evaluations_to_convergence.median(); ax.bar(q.index,q.values)
    ax.set_ylabel("Stage-B median F evaluations"); fig.tight_layout(); fig.savefig(path/"21_stageB_speedup.png"); plt.close(fig)
    network=tables["network"]; fig, ax=plt.subplots();
    if len(network):
        groups=[g.AUPRC.dropna() for _,g in network.groupby("method")]; labels=[str(k) for k,_ in network.groupby("method")]; ax.boxplot(groups,tick_labels=labels)
    ax.set_ylabel("AUPRC"); fig.tight_layout(); fig.savefig(path/"22_AUPRC_consistency.png"); plt.close(fig)
    fig, ax=plt.subplots();
    if len(uq):
        ax.scatter(uq.H0_coverage_95, uq.AA_coverage_95); ax.plot([0,1],[0,1],color="k",linewidth=.8)
    ax.set(xlabel="H0 stabilized-Louis coverage", ylabel="AA coverage"); fig.tight_layout(); fig.savefig(path/"23_UQ_consistency.png"); plt.close(fig)


def manifests(c, output):
    source_rows=[]
    if c["reuse_34WC_H0"]:
        for name in ("experiment_config.json", "decision_summary.csv", "_COMPLETED.json"):
            path=SOURCE_34WC/name; source_rows.append({"source_file":str(path), "source_kind":"experiment_control", "network_id":np.nan, "My":np.nan, "size_bytes":path.stat().st_size, "last_write_time":path.stat().st_mtime, "state_hash":np.nan, "genuinely_converged":np.nan})
        for network in c["stageA_network_ids"]:
            for my in c["M_y_values"]:
                path=SOURCE_34WC/"checkpoints/method_progress/stageA"/f"net{network}_My{my}_H0/progress.pkl"
                progress=read_pickle(path); stop=(int(progress["genuine_convergence_iteration"]) if progress["genuinely_converged"] else int(progress["last_iteration"]))
                source_rows.append({"source_file":str(path), "source_kind":"H0_checkpoint", "network_id":network, "My":my, "size_bytes":path.stat().st_size, "last_write_time":path.stat().st_mtime, "state_hash":state_hash(progress["saved_states"][stop]), "genuinely_converged":progress["genuinely_converged"], "reference_iteration":stop})
    else:
        source_rows.append({"source_file":"smoke_H0_generated_in_34WD", "source_kind":"smoke_control", "network_id":np.nan, "My":np.nan, "size_bytes":np.nan, "last_write_time":np.nan, "state_hash":np.nan, "genuinely_converged":np.nan})
    atomic_csv(pd.DataFrame(source_rows), str(Path(output)/"source_34wc_manifest.csv"))
    development=[]
    for network in c["stageA_network_ids"]:
        for my in c["M_y_values"]:
            data,_=v.observed_data(c, network, my)
            development.append({"stage":"stageA_development", "network_id":network,
                "My":my, "consumed_in_34WC":not c["smoke_test"],
                "latent_checksum":float(np.sum(data["x"])),
                "n_true_edges":int(data["mask"].sum()),
                "C_condition_number":float(np.linalg.cond(data["C"]))})
    atomic_csv(pd.DataFrame(development), str(Path(output)/"development_network_manifest.csv"))
    prospective=pd.DataFrame([{"stage":"stageB_prospective", "network_id":network,
        "My":my, "generated_after_stageA_gate":False, "latent_checksum":np.nan,
        "n_true_edges":np.nan, "C_condition_number":np.nan}
        for network in c["stageB_network_ids"] for my in c["M_y_values"]])
    atomic_csv(prospective, str(Path(output)/"prospective_network_manifest.csv"))
    return prospective


def main():
    c=configuration(parse_args()); output, complete=initialize(c)
    if complete:
        Progress(1, "34WD complete").update(); return
    try:
        validate_source(c); prospective=manifests(c, output); local_scale_audit(output)
        if c["reuse_34WC_H0"]:
            h0A=[source_h0_result(c,n,my) for n in c["stageA_network_ids"] for my in c["M_y_values"]]
            methodsA=list(PRIMARY_METHODS)
        else:
            h0A=[]; methodsA=["H0", *PRIMARY_METHODS]
        tasks=[(c,str(output),"stageA",n,my,method) for n in c["stageA_network_ids"] for my in c["M_y_values"] for method in methodsA]
        run_tasks(tasks,c,"34WD-A Anderson development")
        paths=[output/"checkpoints/stageA"/method/f"net{n}_My{my}.pkl" for n in c["stageA_network_ids"] for my in c["M_y_values"] for method in methodsA]
        resultsA=h0A+load_results(paths); convergenceA=combine(resultsA,"convergence")
        selected_lambda, selection=select_lambda_method(c, convergenceA)
        # The secondary lambda+tau diagnostic is permitted only when both
        # prespecified lambda-only memories fail the My15 evidence criterion.
        lambda_sufficient=any(my15_evidence(c, convergenceA, method)
                              for method in PRIMARY_METHODS)
        fallback_tested=not lambda_sufficient; fallback_better=False; selected=selected_lambda
        if fallback_tested:
            memory=method_spec(selected_lambda)[0]; fallback=f"AA_scale_m{memory}"
            tasks=[(c,str(output),"stageA",n,my,fallback) for n in c["stageA_network_ids"] for my in c["M_y_values"]]
            run_tasks(tasks,c,"34WD-A lambda+tau fallback")
            paths=[output/"checkpoints/stageA"/fallback/f"net{n}_My{my}.pkl" for n in c["stageA_network_ids"] for my in c["M_y_values"]]
            fallback_results=load_results(paths); resultsA.extend(fallback_results)
            convergenceA=combine(resultsA,"convergence")
            primary=convergenceA[convergenceA.method.eq(selected_lambda)]; alternative=convergenceA[convergenceA.method.eq(fallback)]
            pcount=int(primary.genuinely_converged.sum()); acount=int(alternative.genuinely_converged.sum())
            pres=primary[~primary.genuinely_converged.astype(bool)].final_raw_residual.median(); ares=alternative[~alternative.genuinely_converged.astype(bool)].final_raw_residual.median()
            fallback_better=bool(acount>pcount or (acount==pcount and ares<pres))
            if fallback_better: selected=fallback
            for my in c["M_y_values"]: selection=pd.concat([selection,pd.DataFrame([computational_method_summary(convergenceA,fallback,my)])],ignore_index=True)
        selection["final_selected_method"]=selected; selection["selection_used_truth"]=False
        gateA, passedA=stageA_gate(c,convergenceA,selected)
        resultsB=[]; stageBframe=pd.DataFrame(); passedB=False
        if passedA:
            for index,row in prospective.iterrows():
                data,_=v.observed_data(c,int(row.network_id),int(row.My))
                prospective.loc[index,["generated_after_stageA_gate","latent_checksum","n_true_edges","C_condition_number"]]=[True,float(np.sum(data["x"])),int(data["mask"].sum()),float(np.linalg.cond(data["C"]))]
            atomic_csv(prospective,str(output/"prospective_network_manifest.csv"))
            tasks=[(c,str(output),"stageB",n,my,method) for n in c["stageB_network_ids"] for my in c["M_y_values"] for method in ("H0",selected)]
            run_tasks(tasks,c,"34WD-B prospective confirmation")
            paths=[output/"checkpoints/stageB"/method/f"net{n}_My{my}.pkl" for n in c["stageB_network_ids"] for my in c["M_y_values"] for method in ("H0",selected)]
            resultsB=load_results(paths)
        fixedA=fixed_point_rows(c,resultsA,selected,"stageA")
        replayA=replay_checks(c,output,resultsA,selected,"stageA")
        fixedB=fixed_point_rows(c,resultsB,selected,"stageB") if resultsB else pd.DataFrame()
        replayB=replay_checks(c,output,resultsB,selected,"stageB") if resultsB else pd.DataFrame()
        convergenceB=combine(resultsB,"convergence")
        if resultsB: stageBframe,passedB=stageB_summary(c,convergenceB,fixedB,replayB,selected)
        fixed=pd.concat([fixedA,fixedB],ignore_index=True,sort=False)
        replay=pd.concat([replayA,replayB],ignore_index=True,sort=False)
        primary_results=resultsB if resultsB else resultsA
        uq=uq_consistency(c,primary_results,selected,"stageB" if resultsB else "stageA")
        bootstrap=paired_bootstrap(c,convergenceB,"stageB",selected) if len(convergenceB) else pd.DataFrame()
        decision_fixed=fixedB if len(convergenceB) else fixedA
        decision_replay=replayB if len(convergenceB) else replayA
        dec=decision(c,convergenceA,selection,selected,lambda_sufficient,fallback_tested,fallback_better,passedA,convergenceB,decision_fixed,decision_replay,passedB)
        all_results=resultsA+resultsB
        tables=write_outputs(output,all_results,fixed,replay,selection,gateA,stageBframe,uq,bootstrap,dec)
        plots(output,tables,fixed,replay,stageBframe,uq,selected)
        for name in REQUIRED:
            if not (output/name).exists():
                atomic_csv(pd.DataFrame(),str(output/name))
        atomic_json({"completed":True,"completed_at":time.time(),
            "stageA_selected_method":selected,"stageA_gate_passed":passedA,
            "stageB_completed":bool(resultsB),"anderson_validated":bool(dec.iloc[0].anderson_validated),
            "legacy_stageB_used":False,"full_LRVB_used":False,"spike_slab_used":False},output/"_COMPLETED.json")
        (output/"_FAILED.json").unlink(missing_ok=True)
        for tmp in output.rglob("*.tmp"):
            try: tmp.unlink()
            except PermissionError: pass
    except Exception as error:
        atomic_json({"completed":False,"error_type":type(error).__name__,
            "error_message":str(error),"traceback":traceback.format_exc(),
            "failed_at":time.time()},output/"_FAILED.json")
        raise


if __name__ == "__main__":
    main()
