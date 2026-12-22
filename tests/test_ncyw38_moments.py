from src.utils.ncyw38_environment import configure
configure()
import unittest
from unittest.mock import patch
import numpy as np
from src.varx.ncyw38_moments import *
from src.stats.ncyw38_qualification import increasing_noise_check,controlled_case,proxy_noise_diagnostics
from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor


class MomentTests(unittest.TestCase):
    def test_GLS_left_inverse_covariance_and_rank_without_explicit_inverse(self):
        rng=np.random.default_rng(389010); C=rng.normal(size=(8,4)); M=rng.normal(size=(8,8)); R=M@M.T+.5*np.eye(8)
        y=rng.normal(size=(100,8))
        with patch.object(np.linalg,'inv',side_effect=AssertionError('No explicit inverse')):
            value=gls_projection(y,C,R)
        np.testing.assert_allclose(value['W']@C,np.eye(4),rtol=0,atol=2e-14)
        np.testing.assert_allclose(value['V'],value['V_information'],rtol=2e-14,atol=2e-14)
        np.testing.assert_array_equal(value['z'],y@value['W'].T)
        with self.assertRaises(ValueError):
            gls_projection(y,np.column_stack((C[:,:3],C[:,0])),R)

    def test_observed_boundary_no_padding_and_historical_TRF_orientation(self):
        rng=np.random.default_rng(389011); z=rng.normal(size=(50,4)); u=rng.normal(size=(70,2)); theta=rng.normal(size=(4,2,4))
        phi=features(u[20:],u[:20]); B=reconstruct_B(theta,gaussian_basis())
        direct=np.array([np.hstack(B)@make_exogenous_regressor(u,t,21) for t in range(20,70)])
        np.testing.assert_allclose(phi@theta.reshape(4,-1).T,direct,atol=1e-13,rtol=1e-13)
        value=design(z,phi,2,4,True)
        np.testing.assert_array_equal(value['regressors'][0,:8],np.r_[z[3],z[2]])
        np.testing.assert_array_equal(value['instruments'][0,:8],np.r_[z[1],z[0]])
        self.assertEqual(value['N_eff'],46)
        with self.assertRaises(ValueError):
            design(z,phi,2,3,True)

    def test_correction_only_changes_lag_diagonal_blocks_and_gram_repair_is_visible(self):
        rng=np.random.default_rng(389012); z=rng.normal(size=(150,4)); phi=rng.normal(size=(150,4)); V=np.diag([.1,.2,.3,.4])
        naive=fit_moments(z,phi,V,2,4,NAIVE); nc=fit_moments(z,phi,V,2,4,NC)
        np.testing.assert_array_equal(naive['S_zr'],nc['S_zr'])
        np.testing.assert_array_equal(nc['D_V'][:8,:8],np.kron(np.eye(2),V))
        np.testing.assert_array_equal(nc['D_V'][8:],0.)
        repaired=symmetric_solve(np.eye(3),np.ones((2,3)),np.diag([2.,0.,0.]))
        self.assertLess(repaired['row']['raw_min_eigenvalue'],0)
        self.assertTrue(repaired['row']['CORRECTED_GRAM_GEOMETRY_WEAK'])
        self.assertEqual(repaired['row']['n_floored_eigenvalues'],1)
        self.assertGreater(np.linalg.eigvalsh(repaired['stabilized_gram']).min(),0)

    def test_nonsymmetric_IV_solve_matches_direct_pseudoinverse(self):
        rng=np.random.default_rng(389013); z=rng.normal(size=(400,4)); phi=rng.normal(size=(400,4))
        value=fit_moments(z,phi,np.eye(4),2,4,HOYW)
        expected=value['S_zh']@np.linalg.pinv(value['S_rh'],rcond=1e-10)
        np.testing.assert_allclose(value['theta'],expected,rtol=1e-12,atol=1e-12)
        self.assertGreater(np.linalg.norm(value['S_rh']-value['S_rh'].T),.01)

    def test_negative_corrected_Q_is_saved_then_fixed_shrinkage_and_floor_applied(self):
        value=corrected_Q(np.zeros((30,4)),np.zeros((30,4)),np.eye(4),np.zeros((2,4,4)),np.zeros((4,4)),2,4)
        np.testing.assert_array_equal(value['S_w_corrected'],-np.eye(4))
        np.testing.assert_array_equal(value['Q'],1e-8*np.eye(4))
        self.assertEqual(value['row']['Q_corrected_negative_diag_count'],4)
        self.assertEqual(value['row']['Q_fix010_floor_count'],4)

    def test_fixed_noise_sequence_oracle_LS_and_zero_noise_identity(self):
        check=increasing_noise_check()
        self.assertTrue(check['passed'],check)
        data=controlled_case(T=5000,seed=380900); proxy=gls_projection(data['y_clean']+data['noise'],data['C'],np.eye(8))
        result=proxy_noise_diagnostics(proxy,data['x'])
        self.assertTrue(result['row']['covariance_check_pass'])
        self.assertTrue(result['row']['white_noise_check_pass'])


if __name__=='__main__':
    unittest.main()
