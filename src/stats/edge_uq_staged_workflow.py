"""Revised 36A orchestration. Original config and completed artifacts are read-only.

New base fits use a separate namespace below the same results root. No automatic
full-refit bootstrap/LRVB calls occur in the screening path. Audit functions are
explicitly opt-in and remain subject to scientific gates and hard budgets.
"""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2

from src.utils.edge_uq_experiment_support import (
    atomic_json, atomic_csv, checkpoint_load, checkpoint_save, configuration_digest,
    initialize_directory, measured)
from src.utils.research_progress import Progress
from src.stats.edge_uq_reporting import (
    evaluate_method, correlation, paired_network_bootstrap, compare_covariances)
from src.stats.edge_uq_screening import metrics, screen_and_select, null_diagnostic, threshold_metrics
from src.stats.edge_score_multiplier import (
    edge_influences, block_sums, multiplier_draws, draw_summaries, validate_cuda)


def _stop(root):
    if (root / "STOP_REQUESTED").exists():
        raise InterruptedError("36A paused at a checkpoint boundary; remove STOP_REQUESTED to resume")


def _jobs(tasks, worker, workers, progress, root):
    """Only active work is submitted. A stop request cannot leave 16 queued fits."""
    pending = iter(tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        active = {}
        for _ in range(min(workers, len(tasks))):
            _stop(root)
            task = next(pending)
            active[pool.submit(worker, *task)] = task
        while active:
            finished, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
            for future in finished:
                del active[future]
                yield future.result()
                progress.update()
                # Drain only already running work when the user requests a pause.
                if not (root / "STOP_REQUESTED").exists():
                    task = next(pending, None)
                    if task is not None:
                        active[pool.submit(worker, *task)] = task
        _stop(root)


def _plan(root, original):
    # Source checks on every reusable numerical component, independent of the
    # changed orchestration script. A workflow change must not disable checks.
    for name, expected in original["source_hashes"].items():
        if Path(name).name == "experiment_36a_scalable_edge_uq.py":
            continue
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Numerical source changed since completed fits: {name}")
    files = [Path(__file__), Path("src/stats/edge_uq_screening.py"),
             Path("src/stats/edge_score_multiplier.py"), Path("src/utils/research_progress.py"),
             Path("experiments/experiment_36a_scalable_edge_uq.py")]
    plan = {"experiment": "36A", "workflow": "revised_staged_screening", "version": 1,
        "original_configuration_digest": configuration_digest(original),
        "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "primary_HAC_bandwidth": 10, "development_HAC_bandwidths": [0, 5, 10, 20],
        "confirmation_HAC_bandwidths": [10], "block_length": 10,
        "development_block_lengths": [5, 10, 20], "B_multiplier": 5000,
        "multiplier_nested_counts": [250, 500, 1000, 2000, 5000],
        "bootstrap_batch": 250, "edge_batch": 32,
        "Mahalanobis_material_error_reduction": .25,
        "Mahalanobis_threshold_authorized_by_user": True,
        "primary_screen_center": "A_VB; test zero FPR for both A_VB and beta_db",
        "selection": "development-only paired loss, simpler indistinguishable eligible scope",
        "development_empirical_null_truth_based": True,
        "parametric_audit_requires_opt_in_and_gate": True,
        "LRVB_audit_requires_opt_in_and_gate": True,
        "max_audit_successful_refits": 64, "max_audit_networks": 2,
        "max_audit_LRVB_directions": 40,
        "original_bootstrap_files": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "artifacts/bootstrap").glob("network_*/replicate_*.pkl"))},
        "original_root_files": sorted(p.name for p in root.iterdir() if p.is_file())}
    path = root / "revised_experiment_plan.json"
    if path.exists():
        old = json.loads(path.read_text())
        plan["original_root_files"] = old["original_root_files"]
        plan["original_bootstrap_files"] = old["original_bootstrap_files"]
        if configuration_digest(old) != configuration_digest(plan):
            if not (root / "network_iteration_budget_extensions.json").exists():
                raise ValueError("Revised plan/source configuration mismatch; retained checkpoints untouched")
            from src.utils.edge_uq_network_extension import validate_workflow_extension
            validate_workflow_extension(root, old, plan)
        return old
    atomic_json(plan, path)
    return plan


def _write(root, plan, name, rows):
    path = root / (name + ".csv")
    if path.name in plan["original_root_files"] and path.exists():
        backup = root / "revised_work" / "original_outputs" / path.name
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(path.read_bytes())
    atomic_csv(rows, path)


def _bundle_location(root, original, network, split, plan_digest):
    from src.utils.edge_uq_network_extension import network_extension_location
    extended = network_extension_location(root, original, network, split, plan_digest)
    if extended is not None:
        return extended
    old = root / "artifacts" / f"network_{network}.pkl"
    if old.exists():
        return old, configuration_digest(original), None
    cfg = copy.deepcopy(original)
    cfg["results_directory"] = str(root / "revised_work" / split)
    cfg["HAC_bandwidths"] = [0, 5, 10, 20] if split == "development" else [10]
    cfg["revised_plan_digest"] = plan_digest
    return Path(cfg["results_directory"]) / "artifacts" / f"network_{network}.pkl", configuration_digest(cfg), cfg


def _manifest(root, cfg, plan_digest):
    rows = []
    for split in ("development", "confirmation"):
        for network in cfg[split+"_network_ids"]:
            path, digest, _ = _bundle_location(root, cfg, network, split, plan_digest)
            rows.append({"true_network_id": network, "split": split,
                "base_and_local_uq_complete": path.exists(), "artifact": str(path),
                "reused_original_network": (root / "artifacts" / f"network_{network}.pkl").exists(),
                "existing_parametric_bootstrap_slots": len(list((root / "artifacts/bootstrap" / f"network_{network}").glob("replicate_*.pkl"))),
                "original_configuration_unchanged": True})
    return rows


def _evaluate(bundle, split):
    out = {}
    for name, method in bundle["methods"].items():
        if split == "confirmation" and name.startswith("M2-") and "-L" in name:
            continue
        out[name] = evaluate_method(bundle["data"], np.asarray(bundle["model"].A_mean_matrices_),
            method["covariance"], method["center"], name, bundle["meta"])
    return out


def _multiplier(bundle, scope, block_length, plan, digest, root, backend):
    network = bundle["meta"]["true_network_id"]
    path = root / "revised_work/multiplier" / f"network_{network}_block_{block_length}.pkl"
    cached = checkpoint_load(path, digest)
    if cached is not None:
        return cached
    pairs, influence, information = edge_influences(bundle, scope, return_information=True)
    effective = np.einsum("etp,eqp->etq", influence, information)
    blocked = block_sums(effective, block_length)
    counts = plan["multiplier_nested_counts"]
    rng = np.random.default_rng(network + 360030 + block_length)
    xi = rng.normal(size=(plan["B_multiplier"], blocked.shape[1]))
    method = bundle["methods"]["M2-"+scope+"-db"]
    edge_rows, stability = [], []
    covariance = np.full_like(method["covariance"], np.nan)
    lo, hi = np.full_like(method["center"], np.nan), np.full_like(method["center"], np.nan)
    with measured("multiplier_bootstrap", **bundle["meta"], backend=backend, block_length=block_length,
                  bootstrap_batch=plan["bootstrap_batch"], edge_batch=plan["edge_batch"]) as timing:
        with Progress(f"Multiplier net={network}, block={block_length}", len(pairs)) as progress:
            for start in range(0, len(pairs), plan["edge_batch"]):
                _stop(root)
                group = pairs[start:start+plan["edge_batch"]]
                valid = [k for k, (i, j) in enumerate(group) if np.isfinite(blocked[start+k]).all()
                         and np.isfinite(method["covariance"][i, j]).all()
                         and np.linalg.eigvalsh(method["covariance"][i, j])[0] > 0]
                if valid:
                    chosen = [group[k] for k in valid]
                    cov = np.array([method["covariance"][i, j] for i, j in chosen])
                    center = np.array([method["center"][:, i, j] for i, j in chosen])
                    draws = multiplier_draws(blocked[start+np.array(valid)], xi, backend, plan["bootstrap_batch"],
                                             information=information[start+np.array(valid)])
                    summaries = draw_summaries(draws, cov, center, counts)
                    for k, (i, j) in enumerate(chosen):
                        stat = summaries[counts[-1]]
                        centered = draws[:, k]-draws[:, k].mean(axis=0)
                        covariance[i, j] = centered.T @ centered/(len(draws)-1)
                        lo[:, i, j], hi[:, i, j] = stat["lower"][k], stat["upper"][k]
                        wald = float(center[k] @ np.linalg.solve(cov[k], center[k]))
                        edge_rows.append({**bundle["meta"], "target": i, "source": j,
                            "block_length": block_length, "true_link": bool(bundle["data"]["mask"][i, j]),
                            "Wald_statistic": wald, "chi2_p_value": float(chi2.sf(wald, len(center[k]))),
                            "chi2_threshold": float(chi2.ppf(.95, len(center[k]))),
                            "multiplier_threshold": float(stat["critical"][k]),
                            "detected_multiplier": bool(wald > stat["critical"][k]),
                            "multiplier_median_SE": float(np.median(stat["SE"][k])),
                            "sandwich_median_SE": float(np.median(np.sqrt(np.diag(cov[k]))))})
                        for count, stats in summaries.items():
                            stability.append({**bundle["meta"], "target": i, "source": j,
                                "block_length": block_length, "B": count,
                                "true_link": bool(bundle["data"]["mask"][i, j]),
                                "median_SE": float(np.median(stats["SE"][k])),
                                "critical_value": float(stats["critical"][k]),
                                "interval_width": float(np.mean(stats["upper"][k]-stats["lower"][k])),
                                "interval_width_relative_to_5000": float(np.mean(stats["upper"][k]-stats["lower"][k])
                                    /np.mean(stat["upper"][k]-stat["lower"][k])),
                                "SE_relative_to_5000": float(np.median(stats["SE"][k]/stat["SE"][k])),
                                "critical_relative_to_5000": float(stats["critical"][k]/stat["critical"][k])})
                progress.update(len(group))
    result = {"edges": edge_rows, "stability": stability, "runtime": timing,
        "evaluation": evaluate_method(bundle["data"], np.asarray(bundle["model"].A_mean_matrices_),
            covariance, method["center"], "M2-multiplier-db", bundle["meta"], (lo, hi)),
        "covariance": covariance}
    checkpoint_save(result, path, digest)
    return result


def _pilot(root, cfg, locations, selected, plan):
    rows, summaries = [], []
    digest = configuration_digest(cfg)
    for network in cfg["development_network_ids"]:
        files = sorted((root / "artifacts/bootstrap" / f"network_{network}").glob("replicate_*.pkl"),
                       key=lambda p: int(p.stem.split("_")[-1]))
        files = [p for p in files if str(p.relative_to(root)) in plan["original_bootstrap_files"]]
        if not files:
            continue
        records = [checkpoint_load(p, digest) for p in files]
        bundle = checkpoint_load(*locations[network])
        active = bundle["data"]["mask"]
        reference = bundle["methods"]["M2-"+selected]["covariance"]
        for record in records:
            rows.append({**record["record"], "label": "pilot_parametric_bootstrap_only",
                         "warm_cold_agreement": record["pilot"].get("warm_start_agreement_passed")
                         if record["pilot"] else None})
        successes = [record for record in records if record["record"]["success"]]
        full_se = None
        for count in reversed([k for k in (4, 8, 12, 16) if k <= len(successes)]):
            A = np.asarray([r["A"] for r in successes[:count]])
            se = A.std(axis=0, ddof=1)
            full_se = se if full_se is None else full_se
            boot_variances = np.moveaxis(se**2, 0, -1)[active]
            sandwich_variances = np.diagonal(reference, axis1=-2, axis2=-1)[active]
            summaries.append({"true_network_id": network, "B": count,
                "label": "pilot_parametric_bootstrap_only", "definitive_reference": False,
                "active_median_SE": float(np.median(se[:, active])),
                "active_mean_covariance_trace": float(np.mean(np.sum(se[:, active]**2, axis=0))),
                "SE_ranking_vs_largest_prefix": correlation(se[:, active], full_se[:, active], True),
                "sandwich_bootstrap_SE_spearman": correlation(np.sqrt(sandwich_variances), np.sqrt(boot_variances), True),
                "sandwich_bootstrap_variance_ratio": float(np.median(sandwich_variances/boot_variances))})
    return rows, summaries


def run_revised(root, inspect_only=False):
    import experiments.experiment_36a_scalable_edge_uq as legacy
    root = Path(root)
    config_path = root / "experiment_config.json"
    if not config_path.exists():
        raise ValueError("Revised 36A requires the existing experiment configuration")
    original_bytes = config_path.read_bytes()
    cfg = json.loads(original_bytes)
    for key in ("WORKERS", "BOOTSTRAP_WORKERS", "LRVB_WORKERS"):
        os.environ.setdefault("EXPERIMENT_36A_"+key, str(max(1, min(2, os.cpu_count() or 1))))
    plan = _plan(root, cfg)
    digest = configuration_digest(plan)
    existing = _manifest(root, cfg, digest)
    if not (root / "existing_progress_manifest.csv").exists():
        _write(root, plan, "existing_progress_manifest", existing)
    if inspect_only:
        print(f"36A revised screening: {sum(r['base_and_local_uq_complete'] for r in existing)}/{len(existing)} networks reused; "
              f"{sum(r['existing_parametric_bootstrap_slots'] for r in existing)} saved parametric slots preserved. "
              "No model fits launched.", flush=True)
        return
    if ((root / "_REVISED_COMPLETED.json").exists()
            and not any(os.environ.get("EXPERIMENT_36A_FORCE_"+key, "0") == "1"
                        for key in ("PARAM_BOOTSTRAP", "LRVB"))):
        print("Revised 36A already completed with matching plan; no work repeated", flush=True)
        return
    _stop(root)
    start = time.perf_counter()
    locations, tasks, durations = {}, [], []
    for row in existing:
        n, split = row["true_network_id"], row["split"]
        path, file_digest, new_cfg = _bundle_location(root, cfg, n, split, digest)
        locations[n] = (path, file_digest)
        if path.exists():
            saved = checkpoint_load(path, file_digest)
            durations.append(sum(t["wall_seconds"] for t in saved["runtime"] if t["operation"] == "base_model_fit"))
            del saved
            continue
        new_output, new_digest = initialize_directory(new_cfg)
        # Import partial base/bread/method checkpoints without modifying originals.
        old_checkpoint = root / "checkpoints" / f"network_{n}"
        for source in old_checkpoint.glob("*.pkl"):
            target = new_output / "checkpoints" / f"network_{n}" / source.name
            if not target.exists():
                checkpoint_save(checkpoint_load(source, configuration_digest(cfg)), target, new_digest)
        tasks.append((new_cfg, new_digest, n, split, ["A", "AB", "ABQ"]))
    workers = max(1, int(os.environ["EXPERIMENT_36A_WORKERS"]))
    with Progress("Stage 1: base fits + local UQ", len(existing), len(existing)-len(tasks),
                  float(np.mean(durations)) if durations else None, workers) as progress:
        for _ in _jobs(tasks, legacy.network_work, workers, progress, root):
            _write(root, plan, "base_fit_completion_summary", _manifest(root, cfg, digest))
    _write(root, plan, "base_fit_completion_summary", _manifest(root, cfg, digest))
    evaluations, bread, runtime = {}, {}, []
    coefficient, group, detection, bandwidth = [], [], [], []
    with Progress("Collect cheap UQ (all methods)", len(locations)) as progress:
        for n, location in locations.items():
            _stop(root)
            bundle = checkpoint_load(*location)
            split = bundle["meta"]["split"]
            evaluations[n] = _evaluate(bundle, split)
            bread[n] = bundle["bread"]
            runtime.extend(bundle["runtime"])
            for name, evaluation in evaluations[n].items():
                coefficient.extend(evaluation["coefficient_calibration"])
                group.extend(evaluation["group_calibration"])
                detection.extend(evaluation["edge_detection"])
                if split == "development" and name.startswith("M2-") and "-L" in name:
                    bandwidth.extend(evaluation["coefficient_calibration"])
            del bundle
            progress.update()
    _write(root, plan, "local_uq_screening_summary", coefficient)
    _write(root, plan, "revised_group_calibration", group)
    _write(root, plan, "revised_edge_detection", detection)
    _write(root, plan, "revised_bread_conditioning", [r for rows in bread.values() for r in rows])
    _write(root, plan, "revised_HAC_bandwidth_sensitivity", bandwidth)
    development = {n: evaluations[n] for n in cfg["development_network_ids"]}
    selected, selection, screen = screen_and_select(development, bread)
    for row in selection:
        times = [r["wall_seconds"] for r in runtime if r["operation"] == "all_edge_sandwich"
                 and r.get("scope") == row["scope"] and r.get("split") == "development"]
        conditions = [r.get("row_condition_number", np.nan) for n in development for r in bread[n]
                      if r["scope"] == row["scope"]]
        row["mean_sandwich_runtime_seconds"] = float(np.mean(times)) if times else np.nan
        row["maximum_row_condition_number"] = float(np.max(conditions)) if conditions else np.nan
    _write(root, plan, "development_sandwich_comparison", selection)
    method = "M2-"+selected
    dev_null = [null_diagnostic(development[n][method+"-db"]["group_details"], n, "development")
                for n in cfg["development_network_ids"]]
    empirical = float(np.median([r["q95_W_null"] for r in dev_null]))
    pooled = [r["Wald_statistic"] for n in development for r in development[n][method+"-db"]["group_details"]
              if not r["true_link"] and np.isfinite(r["Wald_statistic"])]
    freeze = {"configuration_digest": digest, "scope": selected, "HAC_bandwidth": 10,
        "chi2_threshold": float(chi2.ppf(.95, 5)), "development_empirical_threshold": empirical,
        "development_empirical_null_truth_based": True, "deployable_real_data_threshold": False,
        "sandwich_screen_pass": screen, "selection_uses_confirmation": False}
    freeze_path = root / "selected_sandwich_method.json"
    if freeze_path.exists() and configuration_digest(json.loads(freeze_path.read_text())) != configuration_digest(freeze):
        raise ValueError("Frozen development selection changed; confirmation not retuned")
    atomic_json(freeze, freeze_path)
    _write(root, plan, "chi_square_null_calibration", dev_null)
    _write(root, plan, "development_empirical_null", [{**r, "c95_dev": empirical,
        "pooled_null_q95_secondary": float(np.quantile(pooled, .95)) if pooled else np.nan,
        "truth_based_oracle_diagnostic": True} for r in dev_null])
    analytical, paired = [], []
    with measured("chi_square_and_empirical_null_testing") as analytical_time:
        for n in cfg["confirmation_network_ids"]:
            for name in ("M0-VB", "M1-Louis", method, method+"-db"):
                groups = evaluations[n][name]["group_details"]
                for threshold_name, threshold in (("chi2", freeze["chi2_threshold"]), ("development_empirical", empirical)):
                    analytical.append(threshold_metrics(groups, threshold, {"true_network_id": n,
                        "covariance_estimator": name, "threshold_name": threshold_name,
                        "threshold": threshold, "development_empirical_null_truth_based": threshold_name != "chi2"}))
        for key in metrics(evaluations[cfg["confirmation_network_ids"][0]][method]):
            a = [metrics(evaluations[n][method])[key] for n in cfg["confirmation_network_ids"]]
            b = [metrics(evaluations[n]["M1-Louis"])[key] for n in cfg["confirmation_network_ids"]]
            paired.append(paired_network_bootstrap(a, b, key))
    runtime.append(analytical_time)
    _write(root, plan, "confirmation_analytical_test_summary", analytical)
    _write(root, plan, "revised_network_bootstrap_summary", paired)
    print(f"36A screen {'PASS' if screen else 'FAIL'}, selected scope={selected}, HAC=10; "
          f"multiplier {'enabled' if screen else 'skipped'}; full-refit/LRVB not launched by default", flush=True)
    multiplier_results, gpu_rows = {}, []
    use_cuda = False
    if screen:
        cases = []
        for n in cfg["development_network_ids"][:2]:
            bundle = checkpoint_load(*locations[n])
            pairs, influence, information = edge_influences(bundle, selected, return_information=True)
            cases.append((n, influence, information))
            del bundle
        use_cuda, gpu_rows = validate_cuda(cases)
        del cases
        atomic_json({**{k: plan[k] for k in ("B_multiplier", "block_length", "bootstrap_batch", "edge_batch", "multiplier_nested_counts")},
                     "backend": "cuda" if use_cuda else "numpy", "dtype": "float64"}, root / "multiplier_bootstrap_config.json")
        tasks_count = 3*len(development)+len(cfg["confirmation_network_ids"])
        with Progress("Stage 3: multiplier network/block units", tasks_count) as progress:
            for n, location in locations.items():
                bundle = checkpoint_load(*location)
                lengths = [5, 10, 20] if n in development else [10]
                for length in lengths:
                    multiplier_results[n, length] = _multiplier(bundle, selected, length, plan, digest, root,
                                                               "cuda" if use_cuda else "numpy")
                    progress.update()
                del bundle
    else:
        gpu_rows = [{"status": "skipped_screen_failed", "equivalence_pass": False, "CUDA_used": False}]
        atomic_json({"run": False, "reason": "sandwich_screen_failed", "B_multiplier": 5000,
                     "block_length": 10}, root / "multiplier_bootstrap_config.json")
    _write(root, plan, "cpu_gpu_equivalence", gpu_rows)
    _write(root, plan, "cpu_gpu_runtime", gpu_rows)
    mult_summary, mult_edges, mult_stability, mult_calibration = [], [], [], []
    for (n, length), result in multiplier_results.items():
        mult_edges.extend(result["edges"])
        mult_stability.extend(result["stability"])
        runtime.append(result["runtime"])
        groups = evaluations[n][method+"-db"]["group_details"]
        threshold_by_pair = {(r["target"], r["source"]): r["multiplier_threshold"] for r in result["edges"]}
        thresholds = np.array([threshold_by_pair.get((r["target"], r["source"]), np.nan) for r in groups])
        summary = threshold_metrics(groups, thresholds, {"true_network_id": n, "block_length": length,
            "split": "development" if n in development else "confirmation", "threshold_name": "multiplier"})
        mult_summary.append(summary)
        mult_calibration.extend(result["evaluation"]["coefficient_calibration"])
    for name, data in (("multiplier_bootstrap_summary", mult_summary), ("multiplier_bootstrap_edge_level", mult_edges),
                       ("multiplier_bootstrap_stability", mult_stability), ("multiplier_coefficient_calibration", mult_calibration)):
        _write(root, plan, name, data)
    pilot_records, pilot_summary = _pilot(root, cfg, locations, selected, plan)
    _write(root, plan, "existing_parametric_bootstrap_manifest", pilot_records)
    _write(root, plan, "existing_parametric_bootstrap_pilot", pilot_summary)
    runtime.extend({"operation": "existing_parametric_bootstrap", "wall_seconds": r["runtime_seconds"],
                    "true_network_id": r["true_network_id"]} for r in pilot_records)
    decision = _decide(cfg, evaluations, method, screen, analytical, mult_summary, multiplier_results,
                       pilot_records, pilot_summary, gpu_rows, runtime, empirical)
    # Opt-in flags cannot bypass a failed scientific gate or the reduced hard budgets.
    decision.update(_audits(root, cfg, locations, selected, digest, decision, legacy, multiplier_results))
    for key in ("targeted_parametric_bootstrap", "targeted_lrvb"):
        if key+"_wall_seconds" in decision:
            runtime.append({"operation": key, "wall_seconds": decision[key+"_wall_seconds"]})
    decision["revised_session_wall_seconds"] = time.perf_counter()-start
    _write(root, plan, "revised_decision_summary", [decision])
    _write(root, plan, "staged_runtime_summary", runtime)
    _report(root, plan, coefficient, decision, pilot_summary)
    if config_path.read_bytes() != original_bytes:
        raise AssertionError("Original experiment configuration was changed")
    for name, expected in plan["original_bootstrap_files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Original bootstrap artifact changed: {name}")
    atomic_json({"experiment": "36A", "workflow": plan["workflow"], "configuration_digest": digest,
        "networks_completed": list(locations), "sandwich_screen_pass": screen,
        "original_configuration_unchanged": True, "original_artifacts_preserved": True,
        "network_iteration_budget_addendum": "network_iteration_budget_extensions.json"
            if (root / "network_iteration_budget_extensions.json").exists() else None,
        "status": "revised_screening_completed"}, root / "_REVISED_COMPLETED.json")
    print(f"Revised 36A complete; report: {root / 'revised_execution_report.md'}", flush=True)


def _decide(cfg, evaluations, method, screen, analytical, mult_summary, multiplier_results,
            pilot_records, pilot_summary, gpu_rows, runtime, empirical):
    ids = cfg["confirmation_network_ids"]
    def avg(name, key):
        return float(np.mean([metrics(evaluations[n][name])[key] for n in ids]))
    def fpr(threshold):
        return float(np.mean([r["fpr"] for r in analytical
            if r["covariance_estimator"] == method+"-db" and r["threshold_name"] == threshold]))
    chi_fpr, empirical_fpr = fpr("chi2"), fpr("development_empirical")
    chi_promising = screen and chi_fpr <= .10
    mult_confirmation = [r for r in mult_summary if r["split"] == "confirmation" and r["block_length"] == 10]
    mult_fpr = float(np.mean([r["fpr"] for r in mult_confirmation])) if mult_confirmation else np.nan
    mult_promising = bool(screen and mult_confirmation and mult_fpr <= .10
        and all(r["finite_fraction"] >= .99 for r in mult_confirmation))
    agreement = []
    for n in ids:
        result = multiplier_results.get((n, 10))
        if result:
            edges = result["edges"]
            ratios = [(r["multiplier_median_SE"]/r["sandwich_median_SE"])**2 for r in edges]
            agreement.append(.5 <= np.median(ratios) <= 2 and correlation(
                [r["multiplier_median_SE"] for r in edges], [r["sandwich_median_SE"] for r in edges], True) >= .7)
    mult_agrees = bool(agreement and all(agreement))
    pilot_latest = [r for r in pilot_summary if r["B"] == max(x["B"] for x in pilot_summary
                    if x["true_network_id"] == r["true_network_id"])]
    discrepancy = bool(pilot_latest and any(not (.5 <= r["sandwich_bootstrap_variance_ratio"] <= 2
                         and r["sandwich_bootstrap_SE_spearman"] >= .7) for r in pilot_latest))
    confirmation_promising = bool(screen and chi_fpr <= .10 and avg(method, "active_coverage") >= .85
                                   and .75 <= avg(method, "active_zSD") <= 1.5)
    louis_discrepancy = bool(abs(avg("M1-Louis", "active_coverage")-avg(method, "active_coverage")) >= .10)
    base_time = sum(r["wall_seconds"] for r in runtime if r["operation"] == "base_model_fit")
    mult_cpu = sum(r["wall_seconds"] for r in runtime if r["operation"] == "multiplier_bootstrap" and r.get("backend") == "numpy")
    mult_gpu = sum(r["wall_seconds"] for r in runtime if r["operation"] == "multiplier_bootstrap" and r.get("backend") == "cuda")
    ordinary = [r["runtime_seconds"] for r in pilot_records if r.get("replicate", 0) >= 10]
    projected_boot = 768*float(np.mean(ordinary))/cfg["bootstrap_workers"] if ordinary else np.nan
    observed_iterations = [r["n_iter"] for r in pilot_records if r.get("replicate", 0) >= 10 and r["success"]]
    per_iteration = float(np.mean([s/i for s, i in zip(ordinary, observed_iterations)])) if observed_iterations and len(ordinary) == len(observed_iterations) else np.nan
    return {"n_base_fits_completed": len(evaluations), "n_existing_parametric_bootstrap_replicates": len(pilot_records),
        "n_new_parametric_bootstrap_replicates": 0, "n_LRVB_directions_run": 0,
        "selected_sandwich_scope": method[3:], "selected_HAC_bandwidth": 10, "sandwich_screen_pass": bool(screen),
        "VB_active_coverage": avg("M0-VB", "active_coverage"),
        "Louis_active_coverage": avg("M1-Louis", "active_coverage"),
        "sandwich_active_coverage": avg(method, "active_coverage"),
        "sandwich_db_active_coverage": avg(method+"-db", "active_coverage"),
        "Louis_active_zSD": avg("M1-Louis", "active_zSD"), "sandwich_active_zSD": avg(method, "active_zSD"),
        "sandwich_db_active_zSD": avg(method+"-db", "active_zSD"),
        "Louis_active_group_coverage": avg("M1-Louis", "active_group_coverage"),
        "sandwich_active_group_coverage": avg(method, "active_group_coverage"),
        "Louis_zero_FPR_chi2": avg("M1-Louis", "zero_FPR"),
        "sandwich_zero_FPR_chi2": avg(method, "zero_FPR"), "sandwich_db_zero_FPR_chi2": chi_fpr,
        "chi_square_calibration_promising": bool(chi_promising), "development_empirical_threshold": empirical,
        "confirmation_FPR_chi2": chi_fpr, "confirmation_FPR_dev_empirical": empirical_fpr,
        "multiplier_bootstrap_completed": bool(mult_confirmation), "multiplier_bootstrap_block_length": 10,
        "multiplier_bootstrap_replicates": 5000 if mult_confirmation else 0,
        "confirmation_FPR_multiplier": mult_fpr, "multiplier_bootstrap_promising": mult_promising,
        "multiplier_sandwich_covariance_agreement": mult_agrees,
        "CPU_multiplier_runtime": mult_cpu, "GPU_multiplier_runtime": mult_gpu,
        "GPU_equivalence_pass": bool(len(gpu_rows) == 2 and all(r.get("equivalence_pass") for r in gpu_rows)),
        "GPU_speedup": float(np.mean([r["speedup"] for r in gpu_rows if "speedup" in r])) if any("speedup" in r for r in gpu_rows) else np.nan,
        "existing_parametric_bootstrap_pilot_usable": len(pilot_records) >= 4,
        "parametric_bootstrap_audit_needed": bool(confirmation_promising and mult_agrees and discrepancy),
        "targeted_parametric_bootstrap_completed": False,
        "lrvb_audit_needed": bool(confirmation_promising and mult_promising and louis_discrepancy),
        "targeted_lrvb_completed": False, "scalable_UQ_candidate_identified": bool(chi_promising or mult_promising),
        "preferred_UQ_method": method if chi_promising else "sandwich+multiplier" if mult_promising else "none_passed",
        "full_parametric_bootstrap_needed_now": False, "full_LRVB_needed_now": False,
        "ready_for_scaled_Mx80_My100_experiment": False,
        "recommended_next_experiment": "36B: validate realistic observation geometry after independent small audit"
            if confirmation_promising else "36B: diagnose local information and smoother-feedback approximation before scale-up",
        "base_fit_runtime_seconds": base_time, "projected_768_refit_bootstrap_wall_seconds": projected_boot,
        "projected_180_direction_LRVB_wall_seconds_at_30_iterations": 180*60*per_iteration/cfg["lrvb_workers"],
        "projected_180_direction_LRVB_wall_seconds_with_rescues": 180*160*per_iteration/cfg["lrvb_workers"],
        "runtime_projection_not_measured_LRVB": True,
        "projected_bootstrap_wall_seconds_avoided": projected_boot,
        "confirmation_promising": confirmation_promising}


def _audits(root, cfg, locations, selected, plan_digest, decision, legacy, multiplier_results):
    param = (os.environ.get("EXPERIMENT_36A_FORCE_PARAM_BOOTSTRAP", "0") == "1"
             and decision["parametric_bootstrap_audit_needed"])
    lrvb = (os.environ.get("EXPERIMENT_36A_FORCE_LRVB", "0") == "1" and decision["lrvb_audit_needed"])
    if not param and not lrvb:
        return {"audit_execution": "deferred_opt_in_required_or_scientific_gate_failed"}
    audit = copy.deepcopy(cfg)
    audit.update(results_directory=str(root / "revised_work/audits"), B_boot=32,
                 LRVB_active_groups=2, LRVB_zero_groups=2, revised_plan_digest=plan_digest)
    output, digest = initialize_directory(audit)
    new_count, direction_count, completed = 0, 0, []
    param_wall, lrvb_wall = 0., 0.
    bootstrap_rows, lrvb_rows = [], []
    for network in cfg["development_network_ids"][:2]:
        _stop(root)
        bundle = checkpoint_load(*locations[network])
        baseline = legacy.bundle_path(audit, network)
        if not baseline.exists():
            checkpoint_save(bundle, baseline, digest)
        if param:
            audit_start = time.perf_counter()
            successes = []
            initial = list((root / "artifacts/bootstrap" / f"network_{network}").glob("replicate_*.pkl"))
            for source in initial:
                target = output / "artifacts/bootstrap" / f"network_{network}" / source.name
                if not target.exists():
                    checkpoint_save(checkpoint_load(source, configuration_digest(cfg)), target, digest)
            pending = [replicate for replicate in range(32) if not (output / "artifacts/bootstrap" /
                       f"network_{network}" / f"replicate_{replicate}.pkl").exists()]
            jobs = []
            if pending:
                from src.stats.edge_orthogonal_uq import simulate_bootstrap_batch
                data, model = bundle["data"], bundle["model"]
                seeds = [network*1000+replicate+360000000 for replicate in pending]
                simulated = simulate_bootstrap_batch(model.A_mean_matrices_, model.B_matrices,
                    model.Q, data["C"], data["R"], data["u"], seeds)
                jobs = [(audit, digest, network, replicate, simulated["y"][k], False)
                        for k, replicate in enumerate(pending)]
            with Progress(f"Targeted full-refit audit net={network}", 32, 32-len(pending)) as progress:
                for _ in _jobs(jobs, legacy.bootstrap_fit_job, max(1, int(os.environ["EXPERIMENT_36A_BOOTSTRAP_WORKERS"])), progress, root):
                    pass
            for replicate in range(32):
                saved = checkpoint_load(output / "artifacts/bootstrap" / f"network_{network}" /
                                        f"replicate_{replicate}.pkl", digest)
                bootstrap_rows.append({**saved["record"], "label": "targeted_parametric_bootstrap_audit"})
                if saved["record"]["success"]:
                    successes.append(saved["A"])
            new_count += max(0, len(successes)-sum(checkpoint_load(p, configuration_digest(cfg))["record"]["success"] for p in initial))
            completed.append(len(successes) == 32)
            if len(successes) >= 4:
                arr = np.asarray(successes)
                bootcov = np.zeros_like(bundle["methods"]["M2-"+selected]["covariance"])
                for i in range(cfg["M_x"]):
                    for j in range(cfg["M_x"]):
                        bootcov[i, j] = np.cov(arr[:, :, i, j], rowvar=False)
                comparisons, summary = compare_covariances(bundle["methods"]["M2-"+selected]["covariance"], bootcov,
                    bundle["methods"]["M0-VB"]["covariance"], "sandwich", "targeted_full_refit_audit", bundle["meta"])
                atomic_csv(comparisons+[summary], output / f"bootstrap_comparison_{network}.csv")
                multiplier = multiplier_results.get((network, 10))
                if multiplier:
                    comparisons, summary = compare_covariances(multiplier["covariance"], bootcov,
                        bundle["methods"]["M0-VB"]["covariance"], "multiplier", "targeted_full_refit_audit", bundle["meta"])
                    atomic_csv(comparisons+[summary], output / f"multiplier_comparison_{network}.csv")
            param_wall += time.perf_counter()-audit_start
        if lrvb:
            audit_start = time.perf_counter()
            rng = np.random.default_rng(network+900)
            pairs = []
            mask = bundle["data"]["mask"]
            for active in (True, False):
                candidates = [(i, j) for i in range(cfg["M_x"]) for j in range(cfg["M_x"])
                              if i != j and bool(mask[i, j]) == active]
                pairs.extend(candidates[k] for k in rng.choice(len(candidates), 2, replace=False))
            jobs = [(audit, digest, network, i, j) for i, j in pairs]
            with Progress(f"Tiny LRVB audit net={network} (5 directions/group)", len(jobs)) as progress:
                for _ in _jobs(jobs, legacy.lrvb_group_job, max(1, int(os.environ["EXPERIMENT_36A_LRVB_WORKERS"])), progress, root):
                    pass
            covariance = np.full_like(bundle["methods"]["M2-"+selected]["covariance"], np.nan)
            for i, j in pairs:
                group = checkpoint_load(output / "artifacts/lrvb" / f"network_{network}" / f"group_{i}_{j}.pkl", digest)
                lrvb_rows.extend(group["records"])
                direction_count += len(group["records"])
                covariance[i, j] = group["covariance"]
            comparisons, summary = compare_covariances(bundle["methods"]["M2-"+selected]["covariance"], covariance,
                bundle["methods"]["M0-VB"]["covariance"], "sandwich", "oracle_tiny_LRVB_panel", bundle["meta"], pairs)
            atomic_csv(comparisons+[summary], output / f"LRVB_comparison_{network}.csv")
            lrvb_wall += time.perf_counter()-audit_start
        del bundle
    if param:
        atomic_csv(bootstrap_rows, root / "targeted_parametric_bootstrap_audit.csv")
    if lrvb:
        atomic_csv(lrvb_rows, root / "targeted_lrvb_audit.csv")
    if new_count+decision["n_existing_parametric_bootstrap_replicates"] > 64 or direction_count > 40:
        raise AssertionError("Revised audit hard budget exceeded")
    return {"n_new_parametric_bootstrap_replicates": new_count, "n_LRVB_directions_run": direction_count,
            "targeted_parametric_bootstrap_completed": bool(param and all(completed)),
            "targeted_lrvb_completed": bool(lrvb and direction_count == 40),
            "targeted_parametric_bootstrap_wall_seconds": param_wall,
            "targeted_lrvb_wall_seconds": lrvb_wall}


def _report(root, plan, coefficient, decision, pilot):
    frame = pd.DataFrame(coefficient)
    active = frame.loc[(frame.coefficient_type == "offdiag_nonzero")
                       & ~frame.covariance_estimator.str.contains("-L[0-9]", regex=True)]
    means = active.groupby(["split", "covariance_estimator"])[
        ["coverage_95", "SD_z", "robust_z_scale", "mean_interval_width"]].mean()
    text = ["# Revised Experiment 36A execution report", "",
        "Original network IDs, model, seeds, p=5 and A_VB production estimates were preserved.",
        "Each table row summarizes independent base networks; coefficients are not Monte Carlo replicates.",
        "The development empirical-null threshold uses oracle truth and is not deployable on real data.",
        "The existing parametric bootstrap is a 16-slot pilot, not a definitive covariance reference.", "",
        "## Network-mean coefficient calibration", "", means.to_string(), "",
        "## Decision and runtime", "", json.dumps(decision, indent=2), "",
        "All group calibration, Mahalanobis, null FPR, detection and paired network comparisons are in the companion CSVs.",
        "HAC and multiplier block-length sensitivities use development networks only.",
        "New full-refit and LRVB audits require both their scientific gate and explicit opt-in.",
        "No validated realistic lead-field is available; an Mx80/My100 study is not authorized by screening alone.", ""]
    path = root / "revised_execution_report.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(text), encoding="utf8")
    os.replace(temporary, path)
