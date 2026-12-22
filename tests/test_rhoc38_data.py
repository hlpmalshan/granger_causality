from src.utils.rhoc38_environment import configure
configure()
import unittest
import numpy as np
from src.stats.rhoc38_support import configuration
from src.stats.rhoc38_data import paired_input, dataset


class PersistenceDataTests(unittest.TestCase):
    def test_constant_stationary_power_and_common_innovations(self):
        target = 1/(1-.95**2)
        residuals = []
        for rho in (0., .5, .8, .95):
            u = paired_input(100000, rho, target, 3884100)[:, 0]
            self.assertTrue(np.isfinite(u).all())
            self.assertLess(abs(np.var(u)/target-1), .06)
            self.assertLess(abs(np.corrcoef(u[:-1], u[1:])[0, 1]-rho), .015)
            residuals.append((u[1:]-rho*u[:-1])/np.sqrt((1-rho*rho)*target))
        for residual in residuals[1:]:
            np.testing.assert_allclose(residual, residuals[0], rtol=1e-11, atol=1e-11)

    def test_exact_baseline_and_paired_truth_noise(self):
        config = configuration()
        low, high = dataset(370106, 0, 0., config), dataset(370106, 0, .95, config)
        self.assertTrue(high['audit']['rho_095_bitwise_38B'])
        for field in ('frozen_array_SHA256', 'stimulus_base_white_SHA256', 'measurement_noise_SHA256', 'process_stream_identity'):
            self.assertEqual(low['audit'][field], high['audit'][field])
        self.assertFalse(np.array_equal(low['data']['x'], high['data']['x']))
        self.assertEqual(config['observed_likelihood_tolerance'], 1e-6)
        self.assertEqual(config['Q_rules'], ['Q_FIX_010'])


if __name__ == '__main__':
    unittest.main()
