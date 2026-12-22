"""Frozen IND support and identically initialized IND/GP latent refits."""
import hashlib
import numpy as np
from src.ssm.gp_moment_meg import MomentMEG
from src.ssm.gp_group_ard import lag_kernel


def array_hash(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def select_support(alpha, selector_A, candidates=None):
    """Selection uses IND alpha only. Truth and spectral scores are not inputs."""
    alpha, A = np.asarray(alpha), np.asarray(selector_A)
    m = len(alpha)
    if alpha.shape != (m, m) or A.shape != (5, m, m):
        raise ValueError("Invalid IND selector state")
    k = int(np.ceil(.20*(m-1)))
    sources, scores = [], np.full((m, m), -np.inf)
    retained = np.eye(m, dtype=bool)
    for target in range(m):
        available = [s for s in (range(m) if candidates is None else candidates[target]) if s != target]
        if len(available) < k or len(set(available)) != len(available):
            raise ValueError("Not enough distinct IND candidate groups for the frozen 20% rule")
        values = alpha[target, available]
        if not np.all(np.isfinite(values)&(values > 0)):
            raise ValueError("Support selection requires finite positive converged IND alpha values")
        scores[target, available] = -np.log(values)
        chosen = sorted(available, key=lambda s: (-scores[target, s], s))[:k]
        sources.append([target, *chosen])
        retained[target, chosen] = True
    initial_A = A.copy()
    initial_A[:, ~retained] = 0.
    initial_alpha = np.full_like(alpha, np.nan, dtype=float)
    off_selected = retained & ~np.eye(m, dtype=bool)
    initial_alpha[off_selected] = alpha[off_selected]
    return {"sources": np.asarray(sources, int), "retained": retained, "scores": scores,
        "offdiag_per_target": k, "maximum_row_dimension": 5*(k+1), "fraction": .20,
        "initial_A": initial_A, "initial_alpha": initial_alpha,
        "initial_A_SHA256": array_hash(initial_A), "initial_alpha_SHA256": array_hash(initial_alpha),
        "selector_alpha_SHA256": array_hash(alpha), "truth_used_in_selection": False,
        "tie_break": "ascending source index"}


def support_audit(support, truth_mask):
    truth = np.asarray(truth_mask, bool)
    selected = support["retained"] & ~np.eye(len(truth), dtype=bool)
    retained = int(np.sum(selected&truth))
    total, count = int(truth.sum()), int(selected.sum())
    return {"active_retained": retained, "active_total": total, "selected_offdiag": count,
        "recall": retained/max(total, 1), "precision": retained/max(count, 1),
        "support_size_per_target": support["offdiag_per_target"], "truth_used_in_selection": False}


class HybridGPRefit(MomentMEG):
    def __init__(self, *args, support, **kwargs):
        self.refit_initial_alpha_ = np.array(support["initial_alpha"], copy=True)
        self.refit_initial_A_ = np.array(support["initial_A"], copy=True)
        sources = np.array(support["sources"], copy=True)
        sources.setflags(write=False)
        super().__init__(*args, active_sources=sources, init_A_matrices=self.refit_initial_A_, **kwargs)
        if self.refit_initial_alpha_.shape != (self.n_states, self.n_states):
            raise ValueError("Restricted initial alpha shape mismatch")
        self.initialization_hashes_ = {"A": array_hash(self.refit_initial_A_), "alpha": array_hash(self.refit_initial_alpha_)}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.active_sources.setflags(write=False)

    def initialize_regression(self):
        super().initialize_regression()
        self.alpha_mean_ = self.refit_initial_alpha_.copy()
        for target, sources in enumerate(self.active_sources):
            values = self.alpha_mean_[target, [s for s in sources if s != target]]
            if not np.all(np.isfinite(values)&(values > 0)):
                raise ValueError("Invalid selected IND initialization precision")


def make_model(data, method, config, support=None, coarse_sources=None):
    gp = method in ("GP-DENSE", "HYBRID-GP", "HYBRID-GP-16")
    kwargs = {"na": 5, "nb": 3, "C": data["C"], "B_matrices": data["B"], "Q": data["Q"], "R": data["R"],
        "kernel": lag_kernel(5, 4., .6) if gp else None, "max_iter": config["maximum_iterations"],
        "tol_A_change": 1e-4, "tol_alpha_change": 1e-4, "tol_objective": 1e-4,
        "a0": .001, "b0": .001, "diagonal_prior_precision": 1e-4, "posterior_jitter": 1e-8}
    restricted = method in ("IND-HARD-REFIT", "HYBRID-GP", "IND-16-REFIT", "HYBRID-GP-16")
    if restricted:
        if support is None:
            raise ValueError("Restricted refit requires the frozen common IND support and initialization")
        return HybridGPRefit(support=support, **kwargs)
    if method not in ("IND-DENSE", "GP-DENSE", "IND-24"):
        raise ValueError("Unknown 37D estimator")
    if method == "IND-24" and coarse_sources is None:
        raise ValueError("IND-24 requires the common observation-based coarse screen")
    return MomentMEG(active_sources=coarse_sources, **kwargs)
