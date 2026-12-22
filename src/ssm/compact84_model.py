"""37K compact moments; all parameter updates and convergence inherit 37H/G."""
import hashlib
import time
import numpy as np
from src.ssm.scale84_model import MonitoringMixin
from src.ssm.gp_moment_meg import MomentMEG
from src.ssm.multiscore_refit import MultiscoreGPRefit
from src.ssm.compact84_smoother import compact_smoother
from src.ssm.vb_ard_varx_ssm import HybridVBARDVARXSSMFixedBKnownC


def moment_key(model, y, u, A):
    """Content key also invalidates in-place data/known-parameter mutations."""
    digest = hashlib.sha256()
    for value in (y, u, A, model.C, model.Q, model.R, *model.B_matrices):
        value = np.ascontiguousarray(value, dtype=float)
        digest.update(str(value.shape).encode())
        digest.update(value.data)
    digest.update(str((model.na, model.nb)).encode())
    return digest.hexdigest()


class CompactMomentsMixin(MonitoringMixin):
    def __getstate__(self):
        return {key: value for key, value in super().__getstate__().items()
                if not key.startswith('_compact_cache_')}

    def smooth(self, y, u, A_matrices):
        key = moment_key(self, y, u, A_matrices)
        cached = getattr(self, '_compact_cache_result', None)
        if cached is not None and key == self._compact_cache_key:
            self.smoother_cache_hits_ = getattr(self, 'smoother_cache_hits_', 0)+1
            return cached
        self._compact_cache_result = None
        del cached
        self._refresh_companion(A_matrices)
        raw = compact_smoother(y, u, self.F, self.G, self.Q_aug, self.R, self.C_aug,
            self.nb, self.n_states, self._pipeline_monitor, self._pipeline_prefix,
            getattr(self, 'monitor_iteration_', 0), self._pipeline_guard)
        # Invoke the original ascending accumulation verbatim, including every
        # covariance term. The retained cache has O(d^2+Td) rather than O(Td^2).
        with self._timed('SUFFICIENT_STATISTICS'):
            started = time.perf_counter()
            stats = HybridVBARDVARXSSMFixedBKnownC._compute_posterior_sufficient_statistics(self, raw, u)
            self._add_time('sufficient_statistics_seconds', time.perf_counter()-started)
        result = {name: raw[name] for name in ('log_likelihood', 'timing', 'SPD_Cholesky_fallback_count')}
        result.update(filter={'x_filt': raw['filter']['x_filt']},
            smoother={'x_smooth': raw['smoother']['x_smooth']}, sufficient_statistics=stats)
        self._compact_cache_key, self._compact_cache_result = key, result
        self.actual_smoother_calls_ = getattr(self, 'actual_smoother_calls_', 0)+1
        self.smoother_Cholesky_fallbacks_ = getattr(self, 'smoother_Cholesky_fallbacks_', 0)+raw['SPD_Cholesky_fallback_count']
        for name, seconds in raw['timing'].items():
            self._add_time(name, seconds)
        return result

    def _compute_posterior_sufficient_statistics(self, smooth_result, u):
        return smooth_result['sufficient_statistics']


class Compact84Dense(CompactMomentsMixin, MomentMEG):
    pass


class Compact84Refit(CompactMomentsMixin, MultiscoreGPRefit):
    pass


def make_model(data, method, config, monitor, support=None, guard=None):
    kwargs = dict(na=5, nb=3, C=data['C'], B_matrices=data['B'], Q=data['Q'], R=data['R'],
        max_iter=config['maximum_iterations'], tol_A_change=1e-4, tol_alpha_change=1e-4, tol_objective=1e-4,
        a0=.001, b0=.001, diagonal_prior_precision=1e-4, posterior_jitter=1e-8)
    if method == 'IND-DENSE':
        model = Compact84Dense(kernel=None, **kwargs)
    elif method in ('IND-HARD-REFIT', 'G2_TDC_025') and support is not None:
        model = Compact84Refit(support=support,
            kernel=None if method == 'IND-HARD-REFIT' else np.asarray(config['kernel_matrix']), **kwargs)
    else:
        raise ValueError('37K requires the three frozen 37J methods and fixed refit support')
    model.attach_monitor(monitor, {'IND-DENSE': 'IND_DENSE', 'IND-HARD-REFIT': 'IND_HARD_REFIT',
        'G2_TDC_025': 'G2_TDC_025_REFIT'}[method], guard)
    return model
