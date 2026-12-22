"""Isolated scalar-curvature arithmetic diagnostics; never imported by 36D.

The canonical filter is reused verbatim. This module only compares ways of
evaluating/summing Gaussian innovations likelihoods from its saved outputs.
No fit, score definition, threshold, or production checkpoint is modified.
"""
import math
import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular


def canonical_filter(data, A):
    from src.ssm.kalman_varx_p import kalman_filter_varx_p_companion
    from src.ssm.ssm_varx_p_simulator import (build_var_companion_matrix,
        build_varx_companion_input_matrix, build_companion_process_covariance,
        build_companion_observation_matrix)
    p,m = A.shape[:2]
    result = kalman_filter_varx_p_companion(data["y"],data["u"],
        build_var_companion_matrix(A),build_varx_companion_input_matrix(data["B"],m,p),
        build_companion_process_covariance(data["Q"],p),data["R"],
        build_companion_observation_matrix(data["C"],p),len(data["B"]))
    # Discard the large state covariance arrays promptly. Curvature diagnostics
    # need only the innovations, their covariances, and the canonical total.
    return {k:result[k] for k in ("innovations","innovation_covariances","log_likelihood")}


def canonical_terms(result):
    """Exactly the scalar expression and pinv policy used inside the filter."""
    observations = result["innovations"]
    covariances = result["innovation_covariances"]
    constant = observations.shape[1]*np.log(2.*np.pi)
    values = np.array([-.5*(constant+float(np.linalg.slogdet(S)[1])
        +float(v.T @ np.linalg.pinv(S) @ v)) for v,S in zip(observations,covariances)])
    # Validate the expression before attributing an error to aggregation.
    sequential = 0.
    for value in values:
        sequential += value
    if sequential != result["log_likelihood"]:
        raise ArithmeticError("Reconstructed canonical per-time terms differ from filter accumulation")
    return values


def timewise_second_difference(plus, base, minus, step):
    return -math.fsum(math.fsum((float(p),-float(b),-float(b),float(n)))
                      for p,b,n in zip(plus,base,minus))/step**2


def reference_factors(result):
    factors = []
    for v,S in zip(result["innovations"],result["innovation_covariances"]):
        L = cholesky(S,lower=True)
        precision_v = solve(S,v,assume_a="pos")
        factors.append((L,precision_v))
    return factors


def stable_likelihood_difference_terms(result, base, factors):
    """Algebraic differences before subtracting large likelihood terms.

    log|S+dS|-log|S| = sum log1p(eig(L^-1 dS L^-T)).
    q(v+dv,S+dS)-q(v,S) is expanded using the inverse-difference identity.
    SPD solves replace pinv only for this diagnostic scalar evaluation; the
    canonical filter and all its state updates remain unchanged.
    """
    terms = []
    for v,S,v0,S0,(L,p0) in zip(result["innovations"],result["innovation_covariances"],
            base["innovations"],base["innovation_covariances"],factors):
        delta_S,delta_v = S-S0,v-v0
        left = solve_triangular(L,delta_S,lower=True)
        whitened = solve_triangular(L,left.T,lower=True).T
        eigen = np.linalg.eigvalsh(.5*(whitened+whitened.T))
        if np.min(eigen) <= -1:
            raise ArithmeticError("Perturbed innovation covariance is not positive definite")
        logdet_difference = math.fsum(np.log1p(eigen))
        precision = solve(S,np.column_stack((v+v0,v0)),assume_a="pos")
        quad_difference = math.fsum((float(delta_v @ precision[:,0]),
                                    -float(p0 @ delta_S @ precision[:,1])))
        terms.append(-.5*math.fsum((logdet_difference,quad_difference)))
    return np.array(terms)


def curvature_arithmetic(plus, base, minus, plus_terms, base_terms, minus_terms, step, factors):
    naive = -(plus["log_likelihood"]-2*base["log_likelihood"]+minus["log_likelihood"])/step**2
    totals = [math.fsum(v) for v in (plus_terms,base_terms,minus_terms)]
    total_fsum = -math.fsum((totals[0],-totals[1],-totals[1],totals[2]))/step**2
    timewise = timewise_second_difference(plus_terms,base_terms,minus_terms,step)
    differences = [stable_likelihood_difference_terms(v,base,factors) for v in (plus,minus)]
    relative = -math.fsum(math.fsum((float(p),float(n))) for p,n in zip(*differences))/step**2
    return {"canonical_total":float(naive),"fsum_totals":float(total_fsum),
        "timewise_fsum":float(timewise),"relative_innovations":float(relative),
        "base_sequential_minus_fsum":float(base["log_likelihood"]-totals[1]),
        "plus_sequential_minus_fsum":float(plus["log_likelihood"]-totals[0]),
        "minus_sequential_minus_fsum":float(minus["log_likelihood"]-totals[2]),
        "sum_accumulation_curvature_shift":float(naive-total_fsum),
        "second_difference_signal":float(-naive*step**2)}
