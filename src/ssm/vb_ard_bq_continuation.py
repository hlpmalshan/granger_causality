"""Continue canonical VB-ARD B/Q iterations without reinitializing a saved fit.

The update order and stopping rule follow vb_ard_varx_ssm_bq_controls.fit.
Historical estimators keep their original behavior. Split-run equivalence is
tested against that estimator, including the likelihood change at the join.
"""
import numpy as np

from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.vb_ard_varx_ssm_bq_controls import HybridVBARDVARXSSMKnownCWithBQControls


def continue_vb_ard_bq_fit(model, y, u, total_max_iter):
    """Continue in place to an absolute iteration cap; retain every old history."""
    if not isinstance(model, HybridVBARDVARXSSMKnownCWithBQControls):
        raise TypeError("Continuation requires a canonical fitted VB-ARD B/Q model")
    completed = model.n_iter_
    if total_max_iter < completed:
        raise ValueError("The total iteration cap cannot decrease below completed work")
    if model.converged_ or total_max_iter == completed:
        return model
    y, u = np.asarray(y, float), np.asarray(u, float)
    if u.ndim == 1:
        u = u[:, None]
    if len(y) != len(u) or y.shape[1] != model.C.shape[0]:
        raise ValueError("y and u dimensions are incompatible")
    model.max_iter = int(total_max_iter)
    A = [matrix.copy() for matrix in model.A_mean_matrices_]
    previous_objective = model.objective_history_[-1]
    offdiag = ~np.eye(model.n_states, dtype=bool)
    for iteration in range(completed, model.max_iter):
        smooth_result = model.smooth(y, u, A)
        stats = model._compute_posterior_sufficient_statistics(smooth_result, u)
        old_beta = model._pack_A(A)
        old_B, old_Q, old_alpha = np.asarray(model.B_matrices).copy(), model.Q.copy(), model.alpha_mean_.copy()
        model._update_q_A(stats)
        radius_before = var_companion_spectral_radius(model.A_mean_matrices_)
        rescaled = radius_before >= .98
        radius_after, scale = radius_before, 1.
        if rescaled:
            model.A_mean_matrices_, radius_after, scale = stabilize_A_matrices_if_needed(
                model.A_mean_matrices_, target_radius=.90)
            model._beta_means_ = model._pack_A(model.A_mean_matrices_)
        model._update_q_alpha()
        model._update_B(smooth_result, u)
        candidate, Q_after = model._update_Q(smooth_result, u)
        A = [matrix.copy() for matrix in model.A_mean_matrices_]
        model.smooth_result_ = model.smooth(y, u, A)
        objective = float(model.smooth_result_["log_likelihood"])
        absolute = (float(np.linalg.norm(model._beta_means_ - old_beta)),
                    float(np.linalg.norm(np.asarray(model.B_matrices) - old_B)),
                    float(np.linalg.norm(model.Q - old_Q)),
                    float(np.linalg.norm(model.alpha_mean_[offdiag] - old_alpha[offdiag])))
        changes = tuple(value / max(np.linalg.norm(old), 1e-12)
                        for value, old in zip(absolute, (old_beta, old_B, old_Q, old_alpha[offdiag])))
        ll_abs = abs(objective - previous_objective)
        ll_rel = ll_abs / max(abs(previous_objective), 1.)
        model.objective_history_.append(objective)
        for key, change, value in zip(("A", "B", "Q", "alpha"), changes, absolute):
            getattr(model, key + "_change_history_").append(float(change))
            getattr(model, key + "_absolute_change_history_").append(value)
        model.loglike_absolute_change_history_.append(ll_abs)
        model.loglike_relative_change_history_.append(ll_rel)
        model.A_mean_history_.append(np.asarray(A).copy())
        model.B_matrices_history_.append(np.asarray(model.B_matrices).copy())
        model.Q_candidate_history_.append(candidate.copy())
        model.Q_history_.append(Q_after.copy())
        model.alpha_mean_history_.append(model.alpha_mean_.copy())
        model.spectral_radius_history_.append(var_companion_spectral_radius(A))
        model.rescaling_history_.append(bool(rescaled))
        model.spectral_radius_before_rescaling_history_.append(float(radius_before))
        model.spectral_radius_after_rescaling_history_.append(float(radius_after))
        model.rescaling_factor_history_.append(float(scale))
        model.expected_transition_sse_history_.append(model._expected_transition_sse(stats))
        model.n_iter_ = iteration + 1
        Q_ok = not model.estimate_Q or changes[2] < model.tol_Q_change
        if (changes[0] < model.tol_A_change and changes[1] < model.tol_B_change
                and Q_ok and changes[3] < model.tol_alpha_change and ll_rel < model.tol_objective):
            model.converged_ = True
            break
        previous_objective = objective
    model.filtered_state_mean_ = model.smooth_result_["filter"]["x_filt"][:, :model.n_states]
    model.smoothed_state_mean_ = model.smooth_result_["smoother"]["x_smooth"][:, :model.n_states]
    model._refresh_derived()
    model.diagnostics_ = model.get_diagnostics()
    model.diagnostics_.update({"Q_update_mode": model.Q_update_mode,
        "Q_initialization_mode": model.Q_initialization_mode_,
        "final_Q_change_norm": model.Q_change_history_[-1],
        "Q_update_damping": model.Q_update_damping,
        "include_A_posterior_uncertainty_in_Q": model.include_A_posterior_uncertainty_in_Q})
    return model
