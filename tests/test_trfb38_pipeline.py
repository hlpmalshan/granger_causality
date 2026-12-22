from src.utils.qshrink38_environment import configure
configure()
import tempfile
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from src.ssm.trfb38_model import make_model
from src.ssm.trfb38_joint_mstep import basis_moments, conditional_theta
from src.ssm.trfb38_basis import reconstruct_B
from src.ssm.trfb38_basis import trf_features
from src.ssm.trfb38_joint_mstep import observed_moments
from src.ssm.bq38_moments import centered_statistics
from src.stats.trfb38_metrics import evaluate
from src.stats.trfb38_inventory import PARENT
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.ssm.bq38_moments import residual_covariance
from src.stats.scale84_smoke import tiny_data
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_model_checkpoint import save_model, load_model


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = tiny_data()
        self.monitor = OptimizationMonitor(self.root/'disabled', enabled=False)
        self.config = dict(maximum_iterations=4, kernel_matrix=np.eye(5).tolist())

    def model(self, q='Q_RAW'):
        return make_model(self.data, 'IND-DENSE', self.config, q, self.monitor)

    def test_complete_iteration_and_resume(self):
        full = self.model().fit_latent(self.data['y'], self.data['u'], step_limit=4)
        partial = self.model().fit_latent(self.data['y'], self.data['u'], step_limit=2)
        save_model(partial, self.root/'fit.pkl', 'fixture')
        resumed = load_model(self.root/'fit.pkl', 'fixture')
        resumed.attach_monitor(self.monitor, 'resumed')
        resumed.fit_latent(self.data['y'], self.data['u'], step_limit=2)
        for name in ('A_mean_matrices_', 'Theta_', 'B_reconstructed_', 'alpha_mean_', 'Q', 'smoothed_state_mean_'):
            np.testing.assert_array_equal(getattr(full, name), getattr(resumed, name))
        np.testing.assert_allclose(full.B_reconstructed_, reconstruct_B(full.Theta_, full.trf_basis_), atol=0, rtol=0)
        self.assertEqual(full.nb, 21)
        self.assertEqual(full.history_[-1]['N_eff'], len(self.data['y'])-1)
        with self.assertRaises(ValueError):
            load_model(self.root/'fit.pkl', 'different-configuration')

    def test_projection_recenters_theta_before_Q(self):
        model = self.model('Q_FIX_010')
        model.initialize_regression(); model.A_mean_matrices_ = model._unpack_A(model._beta_means_)
        raw = model.smooth(self.data['y'], self.data['u'], model.A_mean_matrices_)
        moments = raw['sufficient_statistics']['raw_moments']
        def project(A, target_radius):
            return [a*.8 for a in A], 1.1, .8
        with patch('src.ssm.trfb38_model.var_companion_spectral_radius', return_value=1.1), patch(
                'src.ssm.trfb38_model.stabilize_A_matrices_if_needed', side_effect=project):
            row = model.regression_step(raw['sufficient_statistics'])
        theta, _ = conditional_theta(moments, model._beta_means_)
        np.testing.assert_allclose(model.Theta_.reshape(model.n_states, -1), theta, atol=1e-12, rtol=1e-12)
        Sw = residual_covariance(moments, model._beta_means_, theta)
        expected = diagonal_shrinkage(Sw, moments['N_eff'], 'Q_FIX_010')['Q']
        np.testing.assert_allclose(model.Q, expected, atol=1e-12, rtol=1e-12)
        self.assertTrue(row['stability_projection'])
        self.assertEqual(len(model.projection_trace_), 1)

    def test_oracle_fit_metrics_and_transition_count(self):
        model = self.model()
        model.initialize_regression(); model.A_mean_matrices_ = model._unpack_A(model._beta_means_)
        phi = trf_features(self.data['u'], model.trf_basis_)
        moments = observed_moments(self.data['x'], phi)
        for _ in range(2):
            row = model.regression_step({'raw_moments':moments})
            row.update(observed_log_likelihood=-100., observed_log_likelihood_relative_change=1.)
        model.n_iter_ = 2
        model.oracle_stats_ = centered_statistics(moments, model.Theta_.reshape(model.n_states, -1))
        rule = json.loads((PARENT/'frozen_screen_rule.json').read_text())
        result = evaluate(model, self.data, {**self.config, 'n_frequencies':128}, rule, oracle=True)
        self.assertEqual(result['row']['iteration'], 2)
        self.assertEqual(result['row']['N_eff'], len(self.data['x'])-5)
        self.assertTrue(np.isfinite(result['row']['Theta_RMSE']))
        self.assertTrue(np.isfinite(result['row']['H_u_NRMSE']))


if __name__ == '__main__':
    unittest.main()
