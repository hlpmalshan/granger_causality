"""Historical fixed-B/Q Kalman/RTS iteration with GP lag-group row updates."""
from __future__ import annotations

import time
import numpy as np
from src.ssm.gp_group_ard import GPGroupARD


class GPGroupARDLatent(GPGroupARD):
    def fit_latent(self, y, u, checkpoint=None):
        """Two smoother calls per iteration, identically for IND and GP.

        Uses the unchanged production posterior moments (including lag-one
        covariance). No estimate of B or Q and no extra GP smoother passes.
        Checkpoints occur after a complete smooth/row/alpha/resmooth iteration.
        """
        if not hasattr(self, "history_"):
            self.initialize_regression()
            self.A_mean_matrices_ = self._unpack_A(self._beta_means_)
            self.fit_wall_seconds_, self.fit_CPU_seconds_ = 0., 0.
        while len(self.history_) < self.max_iter and not self.converged_:
            wall, cpu = time.perf_counter(), time.process_time()
            sm_start = time.perf_counter()
            smooth = self.smooth(y, u, self.A_mean_matrices_)
            stats = self._compute_posterior_sufficient_statistics(smooth, u)
            smoother_seconds = time.perf_counter()-sm_start
            del smooth
            row = self.regression_step(stats)
            sm_start = time.perf_counter()
            smooth = self.smooth(y, u, self.A_mean_matrices_)
            smoother_seconds += time.perf_counter()-sm_start
            objective = float(smooth["log_likelihood"])
            old = self.history_[-2]["observed_log_likelihood"] if len(self.history_) > 1 else None
            relative = abs(objective-old)/max(abs(old), 1.) if old is not None else np.inf
            self.converged_ = bool(row["A_relative_change"] < self.tol_A_change and
                                   row["alpha_relative_change"] < self.tol_alpha_change and relative < self.tol_objective)
            row.update(observed_log_likelihood=objective, observed_log_likelihood_relative_change=float(relative),
                       objective_kind="conditional regression ELBO, not an observed-data ELBO",
                       Kalman_RTS_seconds=smoother_seconds, smoother_calls=2)
            self.smoothed_state_mean_ = smooth["smoother"]["x_smooth"][:, :self.n_states].copy()
            self.filtered_state_mean_ = smooth["filter"]["x_filt"][:, :self.n_states].copy()
            del smooth
            self.fit_wall_seconds_ += time.perf_counter()-wall
            self.fit_CPU_seconds_ += time.process_time()-cpu
            self.n_iter_ = len(self.history_)
            if checkpoint is not None:
                checkpoint(self)
        return self
