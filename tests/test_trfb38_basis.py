import unittest
import numpy as np
from src.ssm.trfb38_basis import gaussian_basis, trf_features, reconstruct_B, trf_drive
from src.ssm.restart38_drive import lagged_input_features, compute_exogenous_drive


class BasisTests(unittest.TestCase):
    def test_frozen_basis(self):
        G = gaussian_basis()
        self.assertEqual(G.shape, (21, 4))
        self.assertEqual(np.linalg.matrix_rank(G), 4)
        np.testing.assert_allclose(np.linalg.norm(G, axis=0), 1, atol=1e-15)
        np.testing.assert_array_equal(G, gaussian_basis())
        self.assertTrue(np.isfinite(G).all())

    def test_drive_single_multiple_inputs_and_states(self):
        rng = np.random.default_rng(3882100)
        G = gaussian_basis()
        for m in (1, 20):
            for du in (1, 3):
                u = rng.normal(size=(80, du))
                theta = rng.normal(size=(m, du, 4))
                B = reconstruct_B(theta, G)
                explicit = compute_exogenous_drive(B, lagged_input_features(u, 21))
                basis_drive = trf_drive(theta, trf_features(u, G))
                self.assertEqual(explicit.shape, (80, m))
                self.assertLess(np.max(abs(explicit-basis_drive)), 1e-10)


if __name__ == '__main__':
    unittest.main()
