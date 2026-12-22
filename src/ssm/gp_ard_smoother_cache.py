"""Exact memoization of the repeated production smoother at identical A.

Only the final smoother of iteration k is reused as the first smoother of
iteration k+1. Numerical operations and sufficient statistics are unchanged.
The large cache is omitted from checkpoints and reconstructed after resume.
"""
import numpy as np
from src.ssm.gp_group_ard_latent import GPGroupARDLatent
from src.ssm.gp_ard_kalman import kalman_smooth_cholesky


class CachedGPGroupARDLatent(GPGroupARDLatent):
    def smooth(self, y, u, A_matrices):
        A = np.asarray(A_matrices)
        result = getattr(self, "_smooth_cache_result", None)
        same_data = (getattr(self, "_smooth_cache_y", None) is y and
                     getattr(self, "_smooth_cache_u", None) is u)
        if result is not None and same_data and np.array_equal(A, self._smooth_cache_A):
            self.smoother_cache_hits_ = getattr(self, "smoother_cache_hits_", 0)+1
            return result
        self._smooth_cache_result = None
        self._refresh_companion(A_matrices)
        result = kalman_smooth_cholesky(y, u, self.F, self.G, self.Q_aug, self.R, self.C_aug, self.nb)
        self._smooth_cache_A = A.copy()
        self._smooth_cache_y, self._smooth_cache_u = y, u
        self._smooth_cache_result = result
        self.actual_smoother_calls_ = getattr(self, "actual_smoother_calls_", 0)+1
        self.smoother_Cholesky_fallbacks_ = getattr(self, "smoother_Cholesky_fallbacks_", 0)+result["SPD_Cholesky_fallback_count"]
        return result

    def fit_latent(self, y, u, checkpoint=None):
        result = super().fit_latent(y, u, checkpoint)
        # A completed fit retains means and row covariances, not a T*d*d cache.
        self._smooth_cache_result = None
        return result

    def __getstate__(self):
        return {key: value for key, value in self.__dict__.items() if not key.startswith("_smooth_cache_")}

    @classmethod
    def from_checkpoint(cls, original):
        if isinstance(original, cls):
            return original
        instance = cls.__new__(cls)
        instance.__dict__.update(original.__dict__)
        return instance
