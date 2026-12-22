"""Small conditional observed-score and innovations audits for 36B.

No VB fitting or estimator changes. Raw H_gg is compared with derivatives
holding nuisance parameters fixed. A frozen projection is audited separately,
never confused with the raw group block.
"""
from pathlib import Path
import numpy as np

from src.stats.edge_orthogonal_uq import fisher_row_moments, sym, hac_meat
from src.stats.edge_uq_validation import smooth_at
from src.stats.joint_edge_geometry import row_inverse, geometry_difference
from src.utils.edge_uq_experiment_support import checkpoint_load, checkpoint_save, measured


def diagnostic_panel(bundle, seed):
    truth = bundle["data"]["mask"]
    strength = np.linalg.norm(np.asarray(bundle["model"].A_mean_matrices_), axis=0)
    active = sorted(zip(*np.where(truth)), key=lambda ij: (-strength[ij], ij))[:2]
    zero = [(i,j) for i in range(len(truth)) for j in range(len(truth)) if i != j and not truth[i,j]]
    rng = np.random.default_rng(seed)
    return active+[zero[k] for k in rng.choice(len(zero), 2, replace=False)]


def fitted_data(bundle):
    model = bundle["model"]
    return {**bundle["data"], "A": np.asarray(model.A_mean_matrices_),
            "B": np.asarray(model.B_matrices), "Q": model.Q}


def group_bread_audit(source_path, source_digest, network, i, j, output, digest):
    bundle = checkpoint_load(source_path, source_digest)
    data = fitted_data(bundle)
    model = bundle["model"]
    p, m = model.na, model.n_states
    cols = np.arange(p)*m+j
    h = bundle["inference"]["information"][i, :p*m, :p*m]
    w = row_inverse(h)
    heff = sym(np.linalg.solve(w[np.ix_(cols,cols)],np.eye(p)))
    projection = heff @ w[cols]
    results, previous = [], None
    for eps in (3e-4, 1e-4, 3e-5):
        raw_columns, effective_columns, times = [], [], []
        for lag in range(p):
            path = Path(output)/"bread"/f"network_{network}"/f"group_{i}_{j}_eps_{eps}_lag_{lag}.pkl"
            saved = checkpoint_load(path, digest)
            if saved is None:
                with measured("finite_difference_bread_direction", true_network_id=network,
                              target=i, source=j, lag=lag+1, epsilon=eps) as timing:
                    scores = []
                    for sign in (1.,-1.):
                        A = data["A"].copy()
                        A[lag,i,j] += sign*eps
                        sm = smooth_at(data, A=A)
                        score = fisher_row_moments(sm, data["u"], A, data["B"], data["Q"])["scores"][i,:,:p*m].sum(axis=0)
                        scores.append(score)
                        del sm
                    derivative = -(scores[0]-scores[1])/(2*eps)
                saved = {"raw": derivative[cols], "effective": projection @ derivative, "runtime": timing}
                checkpoint_save(saved,path,digest)
            raw_columns.append(saved["raw"])
            effective_columns.append(saved["effective"])
            times.append(saved["runtime"])
        raw = np.column_stack(raw_columns)
        effective = np.column_stack(effective_columns)
        stable = float(np.linalg.norm(raw-previous)/max(np.linalg.norm(raw),1e-30)) if previous is not None else np.nan
        record = {"true_network_id": network, "target": i, "source": j, "epsilon": eps,
            "true_link": bool(bundle["data"]["mask"][i,j]), "oracle_diagnostic_panel": True,
            "other_parameters_fixed": True, "raw_FD_symmetry_error": float(np.linalg.norm(raw-raw.T)/max(np.linalg.norm(raw),1e-30)),
            "adjacent_epsilon_relative_difference": stable,
            **geometry_difference(h[np.ix_(cols,cols)],sym(raw)),
            **{"profile_"+k:v for k,v in geometry_difference(heff,sym(effective)).items()}}
        for a in range(p):
            for b in range(p):
                record[f"H_model_{a+1}_{b+1}"] = float(h[cols[a],cols[b]])
                record[f"H_FD_{a+1}_{b+1}"] = float(raw[a,b])
        results.append({"record":record,"runtime":times})
        previous = raw
    path = Path(output)/"bread"/f"network_{network}"/f"group_{i}_{j}_summary.pkl"
    checkpoint_save(results,path,digest)
    return str(path)


def innovation_log_terms(data, A):
    from src.ssm.kalman_varx_p import kalman_filter_varx_p_companion
    from src.ssm.ssm_varx_p_simulator import (build_var_companion_matrix, build_varx_companion_input_matrix,
        build_companion_process_covariance, build_companion_observation_matrix)
    p,m = len(A),len(data["Q"])
    result = kalman_filter_varx_p_companion(data["y"],data["u"],build_var_companion_matrix(A),
        build_varx_companion_input_matrix(data["B"],m,p), build_companion_process_covariance(data["Q"],p),
        data["R"],build_companion_observation_matrix(data["C"],p),len(data["B"]))
    v,S = result["innovations"],result["innovation_covariances"]
    terms = -.5*(v.shape[1]*np.log(2*np.pi)+np.linalg.slogdet(S)[1]
                  +np.einsum("ti,tij,tj->t",v,np.linalg.pinv(S),v))
    if not np.isclose(terms.sum(),result["log_likelihood"],rtol=1e-12,atol=1e-8):
        raise ValueError("Innovation log terms do not reproduce the canonical filter likelihood")
    return terms


def innovations_group_audit(bundle, i, j, output, digest):
    """Central differences of additive innovations terms, CPU float64.

    This is a raw five-direction audit with all nuisance parameters fixed,
    not a replacement orthogonal score process. Both totals must validate
    before any temporal/HAC comparison is accepted.
    """
    model = bundle["model"]
    p,m = model.na,model.n_states
    data = fitted_data(bundle)
    cols = np.arange(p)*m+j
    fisher = bundle["inference"]["moments"]["scores"][i,:,cols].T
    rows, sequences = [], []
    for eps in (1e-4,3e-5):
        directions = []
        for lag in range(p):
            path = Path(output)/"innovations"/f"group_{i}_{j}_eps_{eps}_lag_{lag}.pkl"
            saved = checkpoint_load(path,digest)
            if saved is None:
                with measured("innovations_finite_difference_direction",target=i,source=j,lag=lag+1,epsilon=eps) as timing:
                    terms = []
                    for sign in (1.,-1.):
                        A = data["A"].copy()
                        A[lag,i,j] += sign*eps
                        terms.append(innovation_log_terms(data,A))
                    sequence = (terms[0]-terms[1])/(2*eps)
                saved = {"score_sequence":sequence,"runtime":timing}
                checkpoint_save(saved,path,digest)
            directions.append(saved["score_sequence"])
        scores = np.asarray(directions).T
        total_error = np.linalg.norm(scores.sum(axis=0)-fisher.sum(axis=0))/max(np.linalg.norm(fisher.sum(axis=0)),1e-8)
        rows.append({"target":i,"source":j,"epsilon":eps,"total_gradient_relative_error":float(total_error),
            "total_gradient_pass":bool(total_error <= 1e-6),"score_scope":"raw_group_fixed_nuisances",
            "implementation":"CPU float64 central differences of canonical innovations log terms"})
        sequences.append(scores)
    if all(r["total_gradient_pass"] for r in rows):
        a,b = hac_meat(sequences[-1],10),hac_meat(fisher,10)
        rows[-1].update({"temporal_comparison_accepted":True,
                        **{"HAC_"+k:v for k,v in geometry_difference(a,b).items()}})
    else:
        rows[-1]["temporal_comparison_accepted"] = False
    return rows


def lrvb_direction_job(path,source_digest,network,i,j,lag,output,digest):
    from src.stats.lrvb_stageB_smoother_feedback import global_index,sensitivity_column
    target = Path(output)/"lrvb"/f"network_{network}"/f"group_{i}_{j}_lag_{lag}.pkl"
    if checkpoint_load(target,digest) is not None:
        return str(target)
    bundle = checkpoint_load(path,source_digest)
    model,data = bundle["model"],bundle["data"]
    index = global_index(i,lag,j,model.n_states,model.na)
    record = {"true_network_id":network,"target":i,"source":j,"lag":lag+1,
              "oracle_diagnostic_panel":True,"LRVB_is_ground_truth":False,"valid":False,"rescue_used":False}
    with measured("tiny_LRVB_direction",**record) as timing:
        try:
            column,plus,minus = sensitivity_column(model,data["y"],data["u"],index,1e-4,
                max_iter=30,convergence_tol=1e-4,min_iter=5)
            if not (plus.converged and minus.converged):
                record["rescue_used"] = True
                column,plus,minus = sensitivity_column(model,data["y"],data["u"],index,1e-4,
                    max_iter=50,convergence_tol=1e-4,min_iter=5)
            record.update(valid=bool(plus.converged and minus.converged and np.isfinite(column).all()),
                          plus_iterations=plus.n_iter,minus_iterations=minus.n_iter)
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as error:
            column = np.full(model.n_states**2*model.na,np.nan)
            record["error"] = str(error)
    checkpoint_save({"record":record,"column":column,"runtime":timing},target,digest)
    return str(target)
