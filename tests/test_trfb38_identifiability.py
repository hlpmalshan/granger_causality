import unittest
import numpy as np
from src.stats.trfb38_identifiability import local_geometry


class GeometryTests(unittest.TestCase):
    def test_known_population_canonical_correlation_and_ridge(self):
        cross = np.zeros((5, 4)); cross[0, 0] = .8
        moments = dict(S_XX=100*np.eye(5), S_XU=100*cross, S_UU=100*np.eye(4), N_eff=100)
        row = local_geometry(moments, np.zeros((100, 5)), np.zeros((100, 4)), 1)[0]
        self.assertAlmostEqual(row['canonical_correlation'], .8)
        self.assertAlmostEqual(row['condition_number'], 9)
        self.assertAlmostEqual(row['minimum_eigenvalue'], .2)
        self.assertAlmostEqual(row['ridge_vector_self_fraction'], .5)
        self.assertAlmostEqual(row['ridge_vector_TRF_fraction'], .5)


if __name__ == '__main__':
    unittest.main()
