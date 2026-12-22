"""Unchanged 37D refit equations with ragged, unpadded UNION source lists."""
import numpy as np
from src.ssm.hybrid_gp_refit import HybridGPRefit, array_hash, make_model as historical_model
from src.ssm.gp_moment_meg import MomentMEG
from src.ssm.gp_group_ard import lag_kernel
from src.ssm.multiscore_screens import retained_mask


class MultiscoreGPRefit(HybridGPRefit):
    def __init__(self, *args, support, **kwargs):
        self.refit_initial_alpha_ = np.array(support["initial_alpha"], copy=True)
        self.refit_initial_A_ = np.array(support["initial_A"], copy=True)
        # MomentMEG's algebra already iterates row lists. Only its rectangular
        # constructor restriction is bypassed; no update equation changes.
        MomentMEG.__init__(self, *args, active_sources=None, init_A_matrices=self.refit_initial_A_, **kwargs)
        sources = tuple(np.array(row, dtype=int, copy=True) for row in support["sources"])
        mask = retained_mask(sources)
        if len(sources) != self.n_states or any(len(row)-1 > 16 for row in sources) or not np.array_equal(mask, support["retained"]):
            raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE")
        for row in sources:
            row.setflags(write=False)
        self.active_sources = sources
        self.initialization_hashes_ = {"A": array_hash(self.refit_initial_A_), "alpha": array_hash(self.refit_initial_alpha_)}
        self.rule_SHA256_ = support["rule_SHA256"]

    def __setstate__(self, state):
        self.__dict__.update(state)
        for row in self.active_sources:
            row.setflags(write=False)


def make_model(data, method, config, support=None, coarse_sources=None):
    if method == "IND-DENSE":
        return historical_model(data, method, config)
    if method not in ("IND-HARD-REFIT", "HYBRID-GP") or support is None:
        raise ValueError("37F allows only IND-DENSE and its two frozen-support refits")
    return MultiscoreGPRefit(na=5, nb=3, C=data["C"], B_matrices=data["B"], Q=data["Q"], R=data["R"], support=support,
        kernel=lag_kernel(5, 4., .6) if method == "HYBRID-GP" else None, max_iter=config["maximum_iterations"],
        tol_A_change=1e-4, tol_alpha_change=1e-4, tol_objective=1e-4, a0=.001, b0=.001,
        diagonal_prior_precision=1e-4, posterior_jitter=1e-8)
