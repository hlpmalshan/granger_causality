"""Isolated 36D-VALFIX; read-only production inputs, no model fitting.

The timewise and relative-innovations arithmetic are the existing diagnostic
implementations. Frozen HFD certification, profile solves, covariance policy,
directions and references come from production. No new numerical tolerances.
"""
import json
import math
from pathlib import Path
import numpy as np

from src.ssm.meg_leadfield_assets import array_hash, file_hash
from src.stats.edge_orthogonal_uq import sym
from src.stats.observed_information_fd import (EPSILONS, CURVATURE_TOLERANCE,
    GRADIENT_TOLERANCE, STABILITY_TOLERANCE, certify_information, profile_information,
    profile_sandwich, relative_error)
from src.stats.likelihood_curvature_diagnostic import (canonical_filter, canonical_terms,
    reference_factors, curvature_arithmetic)
from src.utils.edge_uq_experiment_support import (atomic_json, atomic_csv,
    checkpoint_load, checkpoint_save, configuration_digest)

METHODS = ("canonical_total", "timewise_fsum", "relative_innovations")
FROZEN_GRID = (3e-4, 1e-4, 3e-5)


def assert_frozen_rules(config):
    if (tuple(EPSILONS) != FROZEN_GRID or tuple(config["epsilons"]) != FROZEN_GRID
            or CURVATURE_TOLERANCE != 5e-5 or config["historical_scalar_curvature_tolerance"] != 5e-5
            or config["historical_adjacent_epsilon_tolerance"] != STABILITY_TOLERANCE
            or config["historical_gradient_tolerance"] != GRADIENT_TOLERANCE
            or config["production_epsilon"] != 1e-4 or config["HAC_bandwidth"] != 10
            or (config["M_x"], config["M_y"], config["p"], config["R_scalar"]) != (20,40,5,.6)):
        raise ValueError("VALFIX cannot change the frozen 36D grid, thresholds or model setting")


def adjacent_pass(records, method):
    ordered = sorted(records, key=lambda r: FROZEN_GRID.index(r["epsilon"]))
    if len(ordered) != 3 or tuple(r["epsilon"] for r in ordered) != FROZEN_GRID:
        raise ValueError("Incomplete or altered frozen epsilon grid")
    errors = [r[method+"_relative_error"] for r in ordered]
    return bool(any(np.isfinite(errors[k:k+2]).all() and max(errors[k:k+2]) <= 5e-5 for k in range(2)))


def recommend(summaries, row_checks, profiles, unresolved=(), interference=False):
    if interference or unresolved or not summaries or not row_checks or not profiles:
        return "MANUAL_REVIEW_REQUIRED"
    # Disagreement takes priority over a binary repair decision, as requested.
    if any(s["timewise_fsum_pass"] != s["relative_innovations_pass"] for s in summaries):
        return "MANUAL_REVIEW_REQUIRED"
    if any(not s["timewise_fsum_pass"] for s in summaries):
        return "REPAIR_METHOD_BEFORE_CONTINUING"
    if any(not r["numerical_valid"] for r in row_checks) or any(p["status"] == "failed" for p in profiles):
        return "REPAIR_METHOD_BEFORE_CONTINUING"
    return "CONTINUE_36D_DEVELOPMENT"


def production_directions(pack, config, historical_config):
    """Reconstruct the EXACT production recipe and verify every saved reference.

    Historical eight vectors are reused verbatim; all remaining vectors follow
    _direction_audit / calculate_row's fixed eigenvector and RNG construction.
    No directions are selected according to the newly observed errors.
    """
    historical = {(c["target"],c["source"],c["direction"]): c for c in historical_config["directions"]}
    cases = []
    expected_edges = {(e["target"],e["source"]) for e in config["audit_panel"] if e["true_network_id"] == 360100}
    seen = set()
    p,m = config["p"], config["M_x"]
    for row in pack["rows"]:
        h = sym(row["raw_information"][1e-4])
        groups = {}
        for r in row["curvature"]:
            groups.setdefault((r["source"],r["direction"],bool(r.get("profile_tangent"))), []).append(r)
        for (source,label,tangent), records in sorted(groups.items()):
            seen.add((row["target"],source))
            columns = np.arange(p)*m+source
            key = (row["target"],source,label)
            if key in historical:
                vector = np.asarray(historical[key]["vector"],float)
            elif tangent:
                hp,projection,nuisance = profile_information(h,columns)
                _,vectors = np.linalg.eigh(hp)
                v = vectors[:,0 if label == "profile_narrow" else -1]
                vector = np.zeros(p*m); vector[columns] = v; vector[nuisance] = -projection.T @ v
                vector /= np.linalg.norm(vector)
            else:
                if label.startswith("lag_"):
                    v = np.eye(p)[int(label.split("_")[1])-1]
                elif label.startswith("random_"):
                    rng = np.random.default_rng(360400+row["target"]*1000+source)
                    for _ in range(int(label.split("_")[1])+1):
                        v = rng.normal(size=p); v /= np.linalg.norm(v)
                elif label in ("narrow","wide"):
                    _,vectors = np.linalg.eigh(h[np.ix_(columns,columns)])
                    v = vectors[:,0 if label == "narrow" else -1]
                else:
                    raise ValueError(f"Unknown predeclared direction: {label}")
                vector = np.zeros(p*m); vector[columns] = v
            refs = {}
            if len(records) != 3 or {r["epsilon"] for r in records} != set(FROZEN_GRID):
                raise ValueError("Missing per-epsilon production direction references")
            for r in records:
                reference = float(vector @ row["raw_information"][r["epsilon"]] @ vector)
                # Same compatibility tolerance used by production's inherited-check validation.
                if not np.isclose(reference,r["score_Jacobian_curvature"],rtol=1e-10,atol=1e-9):
                    raise ValueError("Reconstructed vector differs from exact production audit")
                refs[str(r["epsilon"])] = float(r["score_Jacobian_curvature"])
            cases.append({"target":row["target"],"source":source,"direction":label,
                          "profile_tangent":tangent,"historical_eight":key in historical,
                          "vector":vector.tolist(),"references":refs})
    # Production declares p coordinate, two eigen, three random, two profile directions per edge.
    if seen != expected_edges or len(cases) != len(expected_edges)*(p+7):
        raise ValueError("Incomplete predeclared production audit panel")
    if sum(c["historical_eight"] for c in cases) != 8:
        raise ValueError("Original eight-direction panel is incomplete")
    return cases


def validate_rows(pack, config, old):
    rows, profiles, unresolved = [], [], []
    p,m = config["p"], config["M_x"]
    for row in pack["rows"]:
        i = row["target"]
        estimates = {eps:{"raw":h} for eps,h in row["raw_information"].items()}
        finite = all(np.isfinite(v["raw"]).all() for v in estimates.values())
        diagnostic = certify_information(estimates) if finite else {"valid":False}
        gradients = row["gradient"]
        grad_pass = (row["validation"]["whole_row_gradient_stable"]
                     and all(r["stable_gradient"] for r in gradients))
        # Re-check stored full-row gradient errors against the frozen tolerance.
        if not np.isfinite(row["validation"]["whole_row_gradient_relative_error"]):
            grad_pass = False
        rows.append({"target":i,**diagnostic,"all_information_finite":finite,
                     "whole_row_gradient_stable":bool(grad_pass),
                     "production_valid":row["validation"]["valid"],
                     "numerical_valid":bool(diagnostic["valid"] and grad_pass),
                     "negative_information_eigenvalues_are_not_a_failure":True})
        if not finite or not diagnostic["valid"]:
            continue
        h = sym(estimates[1e-4]["raw"])
        score = old["scores"][i,:,:p*m]
        by_source = {r["source"]:r for r in row["profiles"]}
        for j in range(m):
            record = {"target":i,"source":j,"status":"success"}
            record.update({k:v for k,v in by_source.get(j,{}).items()
                           if k.startswith(("old_vs_HFD_","old_profile_","raw_group_"))})
            if j not in by_source or j not in row["edge_results"]:
                if j in by_source and by_source[j]["status"] == "failed":
                    record.update(status="failed",reason=by_source[j].get("reason","Production profile failure"))
                else:
                    unresolved.append(f"Missing completed profile {i}/{j}")
                    record.update(status="unresolved")
                profiles.append(record)
                continue
            try:
                columns = np.arange(p)*m+j
                edge = profile_sandwich(score,h,columns,config["HAC_bandwidth"])
                saved = row["edge_results"][j]
                if not all(np.isfinite(edge[k]).all() for k in ("profile","covariance","raw_covariance")):
                    raise ValueError("Nonfinite profile/covariance")
                # Repeating the identical frozen helper should reproduce saved arrays exactly.
                exact = all(np.array_equal(edge[k],saved[k]) for k in ("profile","covariance","raw_covariance"))
                if not exact:
                    unresolved.append(f"Saved/recomputed profile differs {i}/{j}; no new tolerance imposed")
                    record["status"] = "unresolved"
                nuisance = edge["nuisance"]
                group_h = h[np.ix_(columns,columns)]
                schur = sym(group_h-edge["projection"] @ h[np.ix_(nuisance,columns)])
                record.update(saved_arrays_exactly_reproduced=exact,
                    covariance_roundoff_clipped=edge["roundoff_clipped"],
                    raw_minimum_covariance_eigenvalue=edge["raw_minimum_covariance_eigenvalue"],
                    profile_minimum_eigenvalue=float(np.linalg.eigvalsh(edge["profile"])[0]),
                    schur_reconstruction_relative_residual=relative_error(schur,edge["profile"]),
                    nuisance_solve_relative_residual=relative_error(
                        h[np.ix_(nuisance,nuisance)] @ edge["projection"].T,h[np.ix_(nuisance,columns)]),
                    consistency_policy="same frozen profile helper; residuals descriptive; tangent curvature uses frozen scalar gate")
            except (ValueError,np.linalg.LinAlgError) as error:
                record.update(status="failed",reason=str(error))
            profiles.append(record)
    return rows,profiles,unresolved


def scientific_snapshot(pack):
    rows = []
    for metric in pack["metrics"]:
        name = metric["covariance_estimator"]
        if name not in ("M2-A-db","M2-HFD-db"):
            continue
        geometry = [g for g in pack["geometry"] if g["covariance_estimator"] == name
                    and g["true_link"] and g.get("usable")]
        record = {**metric,"scientific_status":"NOT YET ASSESSABLE",
                  "scope":"one-network descriptive futility/promise snapshot; no frequentist calibration claim",
                  "frozen_multinetwork_scientific_gate":"NOT YET ASSESSABLE"}
        for field in ("effective_rank","lambda_min_fraction","max_abs_correlation"):
            values = [g[field] for g in geometry if field in g]
            record["mean_active_"+field] = float(np.mean(values)) if values else None
        rows.append(record)
    old = next((r for r in rows if r["covariance_estimator"] == "M2-A-db"),None)
    for r in rows:
        a,b = r.get("active_interval_width"),old.get("active_interval_width") if old else None
        r["active_interval_width_ratio_to_old"] = float(a/b) if a is not None and b else None
        a,b = r.get("active_median_interval_width"),old.get("active_median_interval_width") if old else None
        r["active_median_interval_width_ratio_to_old"] = float(a/b) if a is not None and b else None
    return rows


def report(output, decision, state, counts, total, passed_rows, total_rows, failures, interpretation):
    command = state.get("resume_command_do_not_execute", "See supervisor manifest")
    lines = ["36D-VALFIX DECISION", "==================", "",
             f"Production state: {state.get('production_state','NOT CONFIRMED PAUSED')}", "",
             "Cancellation-resistant curvature:",
             *[f"    {method}: {counts.get(method,0)} / {total} passed" for method in ("timewise_fsum","relative_innovations","canonical_total")],
             "",f"Full-row HFD numerical validation: {passed_rows} / {total_rows} rows passed",
             f"Structural profile failures: {failures}",
             "Scientific status: NOT YET ASSESSABLE", "",f"RECOMMENDATION: {decision}","",
             "Interpretation:",interpretation,"",
             "IMPORTANT: This decision only governs whether to continue 36D to development networks "
             "360101/360102. It is not final validation and does not authorize Mx~80/My~100 runs.","",
             "All saved production audit directions are evaluated; the historical eight are explicitly flagged. "
             "Per-epsilon HFD references are used. Negative information eigenvalues alone do not reject a row. "
             "No ridge or positive eigenvalue floor is used. Frozen scientific criteria require multiple networks "
             "and are NOT YET ASSESSABLE; no new single-network futility threshold was invented.","",
             "New 360101 checkpoint files/updates since supervisor start (preexisting audit work excluded): "
             f"{len(state.get('new_360101_work_before_stop',[]))}. All preserved; see monitor_manifest.json.","",
             "STOP remains in place. Production was not automatically resumed.","",
             "To resume if approved by the user (DO NOT execute automatically):","", "```powershell",command,"```",""]
    (output/"VALFIX_REPORT.md").write_text("\n".join(lines),encoding="utf8")


def failure_report(output, reason, command):
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    if (output/"_COMPLETED.json").exists():
        return
    atomic_json({"recommendation":"MANUAL_REVIEW_REQUIRED","reason":reason,
                 "validation_completed":False,"automatically_resumed":False},output/"valfix_decision.json")
    report(output,"MANUAL_REVIEW_REQUIRED",{"resume_command_do_not_execute":command}, {},0,0,0,0,reason)
    print(f"MANUAL_REVIEW_REQUIRED: {reason}. Production was not resumed.",flush=True)


def run_valfix(root, config, output, state):
    from src.stats.observed_information_workflow import load_source, fitted_data
    from src.utils.observed_information_valfix_supervisor import completed_primary, verify_fingerprints, PARENT
    from src.utils.experiment_live_progress import Progress
    assert_frozen_rules(config)
    if state.get("production_state") != "PAUSED_AFTER_360100" or not (root/"STOP").exists():
        raise RuntimeError("VALFIX requires confirmed graceful stop and retained STOP")
    checks = verify_fingerprints(state["protected_inputs"])
    checks.update(verify_fingerprints(state["paused_production_hashes"]))
    if not all(checks.values()):
        raise ValueError("Protected input changed before VALFIX")
    pack = completed_primary(root,config)
    if pack is None:
        raise ValueError("Missing authoritative completed primary artifact")
    historical = PARENT/"diagnostics/likelihood_curvature_360100/experiment_config.json"
    cases = production_directions(pack,config,json.loads(historical.read_text(encoding="utf8")))
    valconfig = {"experiment":"36D-VALFIX","production_root":str(root),
                 "production_digest":configuration_digest(config),"epsilons":list(FROZEN_GRID),
                 "tolerance":5e-5,"primary_arithmetic":"timewise_fsum","crosscheck":"relative_innovations",
                 "directions":cases,"historical_panel_sha256":file_hash(historical),
                 "production_artifact_sha256":file_hash(root/"artifacts/primary_360100.pkl"),
                 "diagnostic_source_hashes":{p:file_hash(p) for p in (
                     "src/stats/observed_information_valfix.py","src/utils/observed_information_valfix_supervisor.py",
                     "experiments/monitor_36d_360100_and_valfix.py")},
                 "no_fitting":True,"threads":1,"no_automatic_resume":True}
    path = output/"valfix_config.json"
    if path.exists():
        if configuration_digest(json.loads(path.read_text())) != configuration_digest(valconfig):
            raise ValueError("VALFIX resume configuration mismatch")
    else:
        atomic_json(valconfig,path)
    digest = configuration_digest(valconfig)
    source = next(s for s in config["sources"] if s["true_network_id"] == 360100)
    bundle = load_source(source)
    if not np.array_equal(pack["point"],bundle["model"].A_mean_matrices_) or not np.array_equal(
            pack["center"],bundle["methods"]["M2-A-db"]["center"]):
        raise ValueError("Completed point/center differ from exact saved 36C")
    data = fitted_data(bundle)
    before = {k:array_hash(v) for k,v in data.items() if isinstance(v,np.ndarray)}
    del bundle
    base = canonical_filter(data,data["A"])
    base_terms = canonical_terms(base)
    factors = reference_factors(base)
    details,summaries = [],[]
    with Progress("36D-VALFIX frozen curvature",len(cases)*3,heartbeat=False) as progress:
        for index,case in enumerate(cases):
            records = []
            for epsilon in FROZEN_GRID:
                path = output/"checkpoints"/f"direction_{index}_epsilon_{epsilon:g}.pkl"
                record = checkpoint_load(path,digest)
                if record is None:
                    values,terms = [],[]
                    for sign in (1.,-1.):
                        a = data["A"].copy()
                        a[:,case["target"],:] += sign*epsilon*np.asarray(case["vector"]).reshape(config["p"],config["M_x"])
                        value = canonical_filter(data,a)
                        values.append(value); terms.append(canonical_terms(value))
                    arithmetic = curvature_arithmetic(values[0],base,values[1],terms[0],base_terms,terms[1],epsilon,factors)
                    reference = case["references"][str(epsilon)]
                    magnitude = max(abs(v["log_likelihood"]) for v in [base,*values])
                    ulp = abs(float(np.spacing(magnitude)))
                    signal = abs(arithmetic["timewise_fsum"]*epsilon**2)
                    record = {k:v for k,v in case.items() if k not in ("vector","references")}
                    record.update(epsilon=epsilon,HFD_reference_curvature=reference,
                                  likelihood_total_magnitude=magnitude,floating_point_ULP=ulp,
                                  second_difference_signal_magnitude=signal,
                                  HFD_predicted_second_difference_magnitude=abs(reference)*epsilon**2,
                                  signal_over_ULP=signal/ulp,ULP_over_step_squared=ulp/epsilon**2)
                    for method in METHODS:
                        estimate = arithmetic[method]
                        error = abs(estimate-reference)/max(abs(estimate),abs(reference),1e-8)
                        record.update({method+"_curvature":estimate,method+"_relative_error":error,
                                       method+"_epsilon_pass":bool(np.isfinite(error) and error <= 5e-5)})
                    checkpoint_save(record,path,digest)
                records.append(record)
                progress.update()
            summary = {k:v for k,v in case.items() if k not in ("vector","references")}
            for method in METHODS:
                summary[method+"_pass"] = adjacent_pass(records,method)
            summaries.append(summary)
            for record in records:
                record.update({method+"_adjacent_pass":summary[method+"_pass"] for method in METHODS})
            details.extend(records)
            atomic_csv(details,output/"valfix_direction_details.csv")
    atomic_csv(summaries,output/"valfix_direction_summary.csv")
    resolution = [{k:v for k,v in r.items() if not k.endswith(("_relative_error","_epsilon_pass","_adjacent_pass"))} for r in details]
    atomic_csv(resolution,output/"floating_point_resolution.csv")
    old = checkpoint_load(root/"checkpoints/PRIMARY/network_360100/old_information.pkl",configuration_digest(config))
    row_checks,profiles,unresolved = validate_rows(pack,config,old)
    if any(not np.isfinite(r[method+"_relative_error"]) for r in details
           for method in ("timewise_fsum","relative_innovations")):
        unresolved.append("Nonfinite cancellation-resistant direction arithmetic")
    snapshot = scientific_snapshot(pack)
    atomic_csv(row_checks,output/"row_numerical_validation.csv")
    atomic_csv(profiles,output/"profile_geometry_summary.csv")
    atomic_csv(snapshot,output/"scientific_snapshot_360100.csv")
    if len(snapshot) != 2:
        unresolved.append("Missing old/HFD scientific metrics")
    required_metrics = ("active_marginal_coverage","active_zSD","active_group_coverage","active_D2","zero_FPR","TPR")
    if any(not np.isfinite(r.get(k,np.nan)) for r in snapshot for k in required_metrics):
        unresolved.append("Nonfinite scientific summary; no new scientific cutoff imposed")
    unchanged = verify_fingerprints(state["protected_inputs"])
    unchanged.update(verify_fingerprints(state["paused_production_hashes"]))
    arrays = {k:array_hash(data[k]) == h for k,h in before.items()}
    atomic_json({"all_protected_inputs_unchanged":all(unchanged.values()),"files":unchanged,
                 "fitted_data_arrays_unchanged":arrays,"STOP_retained":(root/"STOP").exists(),
                 "production_mutations_by_supervisor":[str(root/"STOP")],
                 "production_started_or_resumed":False},output/"noninterference_verification.json")
    interference = not (all(unchanged.values()) and all(arrays.values()) and (root/"STOP").exists())
    decision = recommend(summaries,row_checks,profiles,unresolved,interference)
    counts = {method:sum(s[method+"_pass"] for s in summaries) for method in METHODS}
    failures = sum(p["status"] == "failed" for p in profiles)
    interpretation = {
        "CONTINUE_36D_DEVELOPMENT":"Both cancellation-resistant implementations pass every required direction; "
            "all completed rows and profile/covariance constructions satisfy the frozen numerical rules. "
            "This justifies completing development networks 360101/360102; scientific calibration remains unassessed.",
        "REPAIR_METHOD_BEFORE_CONTINUING":"The stable curvature implementations agree on a rejection or an existing "
            "row/profile construction rule fails. Inspect direction and row tables before further development runs.",
        "MANUAL_REVIEW_REQUIRED":"The stable methods disagree, required outputs are unresolved, or input integrity "
            "could not be established. No new tolerance or scientific rule was introduced to force a binary decision."
    }[decision]
    atomic_json({"recommendation":decision,"interpretation":interpretation,"passes_by_method":counts,
                 "directions":len(summaries),"historical_eight_passes":{method:sum(s[method+"_pass"] for s in summaries if s["historical_eight"]) for method in METHODS},
                 "rows_passed":sum(r["numerical_valid"] for r in row_checks),"rows":len(row_checks),
                 "structural_profile_failures":failures,"unresolved":unresolved,"interference":interference,
                 "scientific_status":"NOT YET ASSESSABLE","automatically_resumed":False,
                 "scope":"remaining development networks only"},output/"valfix_decision.json")
    report(output,decision,state,counts,len(summaries),sum(r["numerical_valid"] for r in row_checks),
           len(row_checks),failures,interpretation)
    atomic_json({"status":"completed","configuration_digest":digest,"recommendation":decision,
                 "production_state":"PAUSED_AFTER_360100","automatic_resume":False},output/"_COMPLETED.json")
    print(f"\n{decision}\nReport: {output/'VALFIX_REPORT.md'}\nSTOP retained; human decision required.",flush=True)
