"""Direct likelihood information for a local A row (36D's frozen M2-A scope).

Each perturbation recomputes the canonical Kalman/RTS posterior. No penalties,
information regularizers, covariance floors, or point-estimator updates occur.
"""
from pathlib import Path
import threading
import math
import copy
import numpy as np
from scipy.linalg import solve

from src.stats.edge_orthogonal_uq import fisher_row_moments, sym, conditioning, hac_meat
from src.stats.edge_uq_validation import smooth_at
from src.utils.edge_uq_experiment_support import checkpoint_load, checkpoint_save, measured

EPSILONS = (3e-4, 1e-4, 3e-5)
GRADIENT_TOLERANCE = 1e-4  # 36A validate_fisher_scores
STABILITY_TOLERANCE = 1e-3  # 36B bread validation
CURVATURE_TOLERANCE = 5e-5  # 36B scalar curvature test: ratio equal to 1 at 4 places
CANCEL_REQUESTED = threading.Event()


def relative_error(a, b):
    return float(np.linalg.norm(np.asarray(a)-b)/max(np.linalg.norm(b), 1e-8))


def check_stop(root):
    if CANCEL_REQUESTED.is_set() or (root is not None and (Path(root)/"STOP").exists()):
        raise InterruptedError("36D STOP requested; completed work is checkpointed. Remove STOP to resume.")


def cached(path, digest, calculate, root=None):
    check_stop(root)
    value = checkpoint_load(path, digest)
    if value is None:
        value = calculate()
        checkpoint_save(value, path, digest)
    return value


def score_at(data, target, A):
    posterior = smooth_at(data, A=A)
    scores = fisher_row_moments(posterior, data["u"], A, data["B"], data["Q"])["scores"]
    return scores[target, :, :A.shape[0]*A.shape[1]].sum(axis=0), float(posterior["log_likelihood"])


def likelihood_at(data, A):
    """Independent scalar observed likelihood, using only the canonical filter."""
    from src.ssm.kalman_varx_p import kalman_filter_varx_p_companion
    from src.ssm.ssm_varx_p_simulator import (build_var_companion_matrix,
        build_varx_companion_input_matrix, build_companion_process_covariance,
        build_companion_observation_matrix)
    p, m = A.shape[:2]
    result = kalman_filter_varx_p_companion(data["y"], data["u"],
        build_var_companion_matrix(A), build_varx_companion_input_matrix(data["B"], m, p),
        build_companion_process_covariance(data["Q"], p), data["R"],
        build_companion_observation_matrix(data["C"], p), len(data["B"]))
    return float(result["log_likelihood"])


def row_column(data, target, column, epsilon):
    A = np.asarray(data["A"], dtype=np.float64)
    lag, source = divmod(column, A.shape[1])
    step = epsilon*max(1., abs(A[lag, target, source]))
    values = []
    with measured("HFD_direction", target=target, column=column, epsilon=epsilon) as timing:
        for sign in (1., -1.):
            perturbed = A.copy()
            perturbed[lag, target, source] += sign*step
            values.append(score_at(data, target, perturbed))
    return {"column": -(values[0][0]-values[1][0])/(2*step),
        "likelihood_gradient": (values[0][1]-values[1][1])/(2*step),
        "step": step, "runtime": timing}


def row_information(data, target, epsilon, folder=None, digest=None, progress=None, root=None):
    d = data["A"].shape[0]*data["A"].shape[1]
    values = []
    for column in range(d):
        if progress is not None and getattr(progress,"cancel_requested",False):
            raise InterruptedError("Interrupted after saving the current HFD direction")
        path = None if folder is None else Path(folder)/f"eps_{epsilon:g}_column_{column}.pkl"
        already_saved = path is not None and path.exists()
        calculate = lambda: row_column(data, target, column, epsilon)
        value = calculate() if folder is None else cached(
            path, digest, calculate, root)
        values.append(value)
        if progress is not None and not (already_saved and getattr(progress,"reuse_counted",False)):
            progress.update()
    raw = np.column_stack([v["column"] for v in values])
    return {"raw": raw, "likelihood_gradient": np.array([v["likelihood_gradient"] for v in values]),
        "runtime": [v["runtime"] for v in values]}


def certify_information(estimates):
    """A posteriori symmetry budget, derived from step variation and roundoff.

    No new asymmetry threshold is fitted. The antisymmetric part must fit inside
    the observed adjacent-step uncertainty, plus a floating-point cancellation
    bound. Raw errors and budgets are retained even when certification fails.
    """
    central, fine = estimates[1e-4]["raw"], estimates[3e-5]["raw"]
    norm = max(np.linalg.norm(central), 1e-30)
    variation = np.linalg.norm(central-fine)
    roundoff = 64*np.finfo(float).eps*max(norm, 1.)/3e-5
    asymmetry = np.linalg.norm(central-central.T)
    stability = variation/norm
    passed = bool(np.isfinite(central).all() and stability <= STABILITY_TOLERANCE
                  and asymmetry <= 2*variation+roundoff)
    return {"valid": passed, "asymmetry_relative": float(asymmetry/norm),
        "asymmetry_uncertainty_budget": float((2*variation+roundoff)/norm),
        "adjacent_epsilon_relative_difference": float(stability),
        **conditioning(central)}


def profile_information(information, group):
    h = sym(np.asarray(information, float))
    group = np.asarray(group, int)
    nuisance = np.setdiff1d(np.arange(len(h)), group)
    hn, hng = h[np.ix_(nuisance, nuisance)], h[np.ix_(nuisance, group)]
    diagnostics = conditioning(hn)
    if diagnostics["numerical_rank"] != len(hn):
        raise np.linalg.LinAlgError("Singular local nuisance information; no ridge permitted")
    projection = solve(hn, hng, assume_a="sym").T
    profile = sym(h[np.ix_(group, group)]-projection @ hng)
    if conditioning(profile)["numerical_rank"] != len(group):
        raise np.linalg.LinAlgError("Singular profile information; no ridge permitted")
    return profile, projection, nuisance


def profile_sandwich(scores, information, group, bandwidth=10):
    profile, projection, nuisance = profile_information(information, group)
    effective = scores[:, group]-scores[:, nuisance] @ projection.T
    meat = hac_meat(effective, bandwidth)
    left = solve(profile, meat, assume_a="sym")
    raw = sym(solve(profile, left.T, assume_a="sym").T)
    eigen, vectors = np.linalg.eigh(raw)
    # Same 36A relative/absolute roundoff scale, but never floor positive values.
    budget = max(1e-14, 1e-12*max(float(np.max(abs(eigen))), 1e-30))
    if eigen[0] < -budget:
        raise np.linalg.LinAlgError("Substantive negative sandwich eigenvalue")
    covariance = sym((vectors*np.maximum(eigen, 0.)) @ vectors.T) if eigen[0] < 0 else raw
    return {"covariance": covariance, "raw_covariance": raw, "profile": profile,
        "projection": projection, "effective_scores": effective, "meat": meat,
        "nuisance": nuisance, "roundoff_clipped": int(np.sum(eigen < 0)),
        "raw_minimum_covariance_eigenvalue": float(eigen[0])}


def _direction_audit(data, target, group, estimates, total_score, folder=None, digest=None, root=None,
                    supplied_directions=None, likelihood_arithmetic="total", inherited=None,
                    precision_context=None, audit_progress=None):
    """Independent innovations curvature, including narrow/wide/random directions."""
    h = sym(estimates[1e-4]["raw"][np.ix_(group, group)])
    _, eigenvectors = np.linalg.eigh(h)
    rng = np.random.default_rng(360400+target*1000+int(group[0]))
    directions = [(f"lag_{k+1}", v) for k, v in enumerate(np.eye(len(group)))]
    directions += [("narrow", eigenvectors[:, 0]), ("wide", eigenvectors[:, -1])]
    for k in range(3):
        v = rng.normal(size=len(group)); v /= np.linalg.norm(v)
        directions.append((f"random_{k}", v))
    if supplied_directions is not None:
        directions = supplied_directions
    if likelihood_arithmetic not in ("total","stable_innovations"):
        raise ValueError("Unknown likelihood arithmetic")
    base_ll = likelihood_at(data, data["A"]) if likelihood_arithmetic == "total" else None
    precision_context = {} if precision_context is None else precision_context
    curvature, gradient = [], []
    for name, vector in directions:
        # Reuse only checks that already passed BOTH frozen tests, with exactly
        # matching directional references. Failed checks are always recomputed.
        if inherited is not None:
            cc = [r for r in inherited[0] if r["direction"] == name]
            gg = [r for r in inherited[1] if r["direction"] == name]
            compatible = (len(cc) == len(gg) == len(EPSILONS)
                and {r["epsilon"] for r in cc} == set(EPSILONS)
                and all(r["stable_curvature"] for r in cc) and all(r["stable_gradient"] for r in gg))
            if compatible:
                compatible = all(np.isclose(r["score_Jacobian_curvature"],float(vector @
                    estimates[r["epsilon"]]["raw"][np.ix_(group,group)] @ vector),rtol=1e-10,atol=1e-9) for r in cc)
            if compatible:
                for source, destination in ((cc,curvature),(gg,gradient)):
                    for old in source:
                        record = copy.deepcopy(old)
                        record.update(likelihood_arithmetic="inherited_validated_total",reused_validated_check=True)
                        record["runtime"] = {"operation":"reuse_validated_likelihood_direction","wall_seconds":0.,
                            "historical_wall_seconds":old["runtime"]["wall_seconds"]}
                        destination.append(record)
                if audit_progress is not None:
                    audit_progress.update(len(EPSILONS))
                continue
        records = []
        for eps in EPSILONS:
            def calculate():
                with measured("independent_likelihood_direction", target=target, direction=name,
                              epsilon=eps) as timing:
                    values = []
                    if likelihood_arithmetic == "stable_innovations":
                        # Promote the unchanged, independently tested diagnostic
                        # helpers; the filter, its jitter/pinv policy and model
                        # remain the canonical implementations.
                        from src.stats.likelihood_curvature_diagnostic import (
                            canonical_filter,reference_factors,stable_likelihood_difference_terms)
                        if "base" not in precision_context:
                            precision_context["base"] = canonical_filter(data,data["A"])
                            precision_context["factors"] = reference_factors(precision_context["base"])
                    for sign in (1., -1.):
                        A = data["A"].copy()
                        for col, value in zip(group, vector):
                            lag, source = divmod(int(col), A.shape[1])
                            A[lag, target, source] += sign*eps*value
                        if likelihood_arithmetic == "total":
                            values.append(likelihood_at(data,A))
                        else:
                            filtered = canonical_filter(data,A)
                            values.append(stable_likelihood_difference_terms(filtered,
                                precision_context["base"],precision_context["factors"]))
                if likelihood_arithmetic == "total":
                    return {"plus":values[0],"minus":values[1],"runtime":timing}
                second = -math.fsum(math.fsum((float(a),float(b))) for a,b in zip(*values))/eps**2
                first = math.fsum(math.fsum((float(a),-float(b))) for a,b in zip(*values))/(2*eps)
                return {"curvature":second,"gradient":first,"runtime":timing}
            values = calculate() if folder is None else cached(
                Path(folder)/f"{int(group[0])}_{name}_{eps:g}.pkl", digest, calculate, root)
            finite = (-(values["plus"]-2*base_ll+values["minus"])/eps**2
                      if likelihood_arithmetic == "total" else values["curvature"])
            jacobian = float(vector @ estimates[eps]["raw"][np.ix_(group, group)] @ vector)
            analytic_gradient = float(vector @ total_score[group])
            fd_gradient = ((values["plus"]-values["minus"])/(2*eps)
                           if likelihood_arithmetic == "total" else values["gradient"])
            records.append({"direction": name, "epsilon": eps, "score_Jacobian_curvature": jacobian,
                "scalar_likelihood_curvature": finite,
                "curvature_relative_error": abs(jacobian-finite)/max(abs(jacobian), abs(finite), 1e-8),
                "Fisher_score": analytic_gradient, "likelihood_gradient": fd_gradient,
                "relative_gradient_error": abs(analytic_gradient-fd_gradient)/max(abs(analytic_gradient), abs(fd_gradient), 1e-8),
                "runtime": values["runtime"],"likelihood_arithmetic":likelihood_arithmetic,
                "reused_validated_check":False})
            if audit_progress is not None:
                audit_progress.update()
        for record in records:
            record["stable_curvature"] = any(
                records[k]["curvature_relative_error"] <= CURVATURE_TOLERANCE
                and records[k+1]["curvature_relative_error"] <= CURVATURE_TOLERANCE for k in range(2))
            record["stable_gradient"] = any(
                records[k]["relative_gradient_error"] <= GRADIENT_TOLERANCE
                and records[k+1]["relative_gradient_error"] <= GRADIENT_TOLERANCE for k in range(2))
            curvature.append({k:v for k,v in record.items() if k not in ("Fisher_score", "likelihood_gradient", "relative_gradient_error")})
            gradient.append({k:v for k,v in record.items() if k not in ("score_Jacobian_curvature", "scalar_likelihood_curvature", "curvature_relative_error")})
    return curvature, gradient


def direction_audit(data, target, group, estimates, total_score, folder=None, digest=None, root=None,
                    supplied_directions=None, likelihood_arithmetic="total", inherited=None,
                    precision_context=None):
    kwargs = dict(folder=folder,digest=digest,root=root,supplied_directions=supplied_directions,
        likelihood_arithmetic=likelihood_arithmetic,inherited=inherited,precision_context=precision_context)
    if likelihood_arithmetic == "total":
        return _direction_audit(data,target,group,estimates,total_score,**kwargs)
    from src.utils.experiment_live_progress import Progress
    count = len(supplied_directions) if supplied_directions is not None else len(group)+5
    with Progress(f"36D row {target}: likelihood validation",count*len(EPSILONS)) as progress:
        return _direction_audit(data,target,group,estimates,total_score,audit_progress=progress,**kwargs)
