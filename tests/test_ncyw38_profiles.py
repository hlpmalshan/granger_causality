from src.utils.ncyw38_environment import configure
configure()
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from src.stats.ncyw38_profiles import profile_direction,likelihood_cache
from src.stats.ncyw38_qualification import controlled_case
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.ssm.kalman_varx_p import kalman_filter_varx_p_companion
from src.ssm.ssm_varx_p_simulator import build_var_companion_matrix,build_companion_process_covariance,build_companion_observation_matrix

OPTIONS=dict(xatol=1e-6,maxiter=96,maximum_upper_expansions=4,flat_relative_likelihood_tolerance=1e-8)


class ProfileTests(unittest.TestCase):
    def args(self):
        A=np.zeros((2,4,4)); A[0]=.3*np.eye(4)
        return [np.zeros((10,8)),np.zeros((10,4)),A,np.ones((8,4)),np.eye(4),np.eye(8),1,0,np.array([.08,0.]),OPTIONS]

    def test_bounded_profile_and_cached_evaluations_resume_without_recomputing_filters(self):
        calls=[]
        def loglik(y,g,A,C,Q,R,guard):
            c=A[0,1,0]; calls.append(c); return 100-100*(c-.07)**2
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'evaluations.pkl'; identity=dict(case='fixed')
            cache=likelihood_cache(path,'fixed',identity)
            a=profile_direction(*self.args(),cache=cache,likelihood=loglik)
            self.assertAlmostEqual(a['profile_c_hat'],.07,places=5)
            self.assertGreater(a['profile_delta_loglik'],a['profile_evidence_tolerance'])
            count=len(calls); cache=likelihood_cache(path,'fixed',identity)
            b=profile_direction(*self.args(),cache=cache,likelihood=loglik)
            self.assertEqual(count,len(calls)); self.assertEqual(a['profile_c_hat'],b['profile_c_hat'])
            with self.assertRaises(ValueError):
                likelihood_cache(path,'changed',identity)

    def test_upper_endpoint_is_explicit_and_only_it_opens_expansion(self):
        def loglik(y,g,A,C,Q,R,guard):
            return 100+A[0,1,0]
        args=self.args(); original=args[2].copy(); result=profile_direction(*args,likelihood=loglik)
        self.assertEqual(result['profile_upper_expansions'],4)
        self.assertEqual(result['profile_c_hat'],.16*16)
        self.assertTrue(result['profile_boundary_limited']); np.testing.assert_array_equal(original,args[2])

    def test_unstable_points_are_rejected_without_projection(self):
        args=self.args()
        def radius(A):
            return 1.1 if A[0,1,0]>.09 else .7
        def loglik(y,g,A,C,Q,R,guard):
            self.assertLessEqual(A[0,1,0],.09); return 100-(A[0,1,0]-.15)**2
        with patch('src.stats.ncyw38_profiles.var_companion_spectral_radius',side_effect=radius):
            result=profile_direction(*args,likelihood=loglik)
        self.assertGreater(result['profile_unstable_evaluations'],0)
        self.assertLessEqual(result['profile_c_hat'],.09)
        np.testing.assert_array_equal(args[2][:,1,0],0.)

    def test_filter_only_likelihood_matches_canonical_initialization_and_jitter(self):
        d=controlled_case(T=45,seed=380920); R=.5*np.eye(8); y=d['y_clean']+np.sqrt(.5)*d['noise']
        drive=d['phi']@d['Theta'].reshape(4,-1).T
        actual=observed_loglikelihood(y,drive,d['A'],d['C'],d['Q'],R)
        G=np.zeros((8,4)); G[:4]=np.eye(4)
        reference=kalman_filter_varx_p_companion(y,drive,build_var_companion_matrix(d['A']),G,
            build_companion_process_covariance(d['Q'],2),R,build_companion_observation_matrix(d['C'],2),1)['log_likelihood']
        self.assertAlmostEqual(actual,reference,places=8)


if __name__=='__main__':
    unittest.main()
