from src.utils.rhoc38_environment import configure
configure()
import unittest
import numpy as np
from src.stats.rhoc38_support import configuration
from src.stats.rhoc38_data import dataset
from src.stats.rhoc38_metrics import mean_geometry, evaluate
from src.stats.rhoc38_workflow import reuse_38b, metadata


class PersistenceMetricsTests(unittest.TestCase):
    def test_local_CCA_and_singular_values_against_direct_projection(self):
        rng = np.random.default_rng(3884101)
        x = rng.normal(size=(200, 2))
        phi = np.column_stack((np.r_[0., x[:-1, 0]]+.2*rng.normal(size=200), rng.normal(size=200)))
        result = mean_geometry(x, phi, 'TRUE', p=2)[0]
        D = np.column_stack((x[1:-1, 0], x[:-2, 0], phi[2:]))
        D = (D-D.mean(axis=0))/D.std(axis=0)
        singular = np.linalg.svd(D, compute_uv=False)
        left, _ = np.linalg.qr(D[:, :2]); right, _ = np.linalg.qr(D[:, 2:])
        rho = np.linalg.svd(left.T@right, compute_uv=False)[0]
        self.assertAlmostEqual(result['canonical_correlation'], rho, places=12)
        self.assertAlmostEqual(result['condition_number'], singular[0]/singular[-1], places=12)
        self.assertAlmostEqual(result['smallest_singular_value'], singular[-1], places=12)
        self.assertAlmostEqual(result['gram_condition_number'], result['condition_number']**2, places=10)

    def test_reused_baseline_preserves_all_existing_scores(self):
        config = configuration(); value = dataset(370106, 0, .95, config)
        for branch in ('ORACLE', 'LATENT'):
            core, cost = reuse_38b(value, 370106, 0, .95, branch, config)
            result = evaluate(core, value['data'], metadata(value, 370106, 0, .95, branch), config)
            for field in ('A_AUPRC', 'GC_AUPRC', 'B_RMSE', 'H_u_NRMSE', 'Theta_RMSE'):
                self.assertEqual(result['row'][field], core['row'][field])
            self.assertEqual(result['row']['GC_NRMSE'], core['row']['active_spectral_gc_NRMSE'])
            if branch == 'LATENT':
                self.assertEqual(result['row']['state_MSE'], core['row']['smoothed_state_MSE'])
                self.assertAlmostEqual(result['row']['state_NRMSE']**2, core['row']['normalized_state_MSE'])
                self.assertEqual(len(result['geometry']), 40)
            else:
                self.assertTrue(np.isnan(result['row']['state_MSE']))


if __name__ == '__main__':
    unittest.main()
