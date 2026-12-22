"""36EC-D exact data derivative, including posterior-covariance/ARD/Q paths."""
import unittest
import numpy as np
from scipy.linalg import lu_factor
from src.ssm import vb_fixed_point_tangent as fp
from src.ssm.vb_fixed_point_data_tangent import DataLinearization,jvp_data_T,implicit_data_response
from src.stats.fixed_point_ad_reference import reduced_fixture


class DataTangentTests(unittest.TestCase):
    def test_data_JVP_matches_independent_central_map_differences(self):
        eta,c=reduced_fixture();cache=DataLinearization(eta,c);rng=np.random.default_rng(360510)
        for dy in [rng.normal(size=c['y'].shape),np.ones_like(c['y'])]:
            analytic=cache.apply(dy)
            eps=1e-5
            plus=fp.primal_T(eta,dict(c,y=c['y']+eps*dy))
            minus=fp.primal_T(eta,dict(c,y=c['y']-eps*dy))
            np.testing.assert_allclose(analytic,(plus-minus)/(2*eps),rtol=1e-7,atol=1e-8)
            self.assertTrue(np.linalg.norm(analytic[-2:])>0)

    def test_linear_zero_and_implicit_sign(self):
        eta,c=reduced_fixture();cache=DataLinearization(eta,c);rng=np.random.default_rng(360511)
        a,b=rng.normal(size=(2,*c['y'].shape))
        np.testing.assert_array_equal(cache.apply(np.zeros_like(a)),np.zeros_like(eta))
        np.testing.assert_allclose(cache.apply(a+2*b),cache.apply(a)+2*cache.apply(b),rtol=1e-11,atol=1e-11)
        G=np.column_stack([fp.jvp_F(eta,np.eye(len(eta))[:,k],c) for k in range(len(eta))])
        response=implicit_data_response(a,cache,lu_factor(G))
        np.testing.assert_allclose(G@response,cache.apply(a),rtol=1e-11,atol=1e-11)
        with self.assertRaises(ValueError): jvp_data_T(eta,a,c,DataLinearization(eta,dict(c)))

    def test_first_observation_perturbation_and_production_reduced_dimensions(self):
        rng=np.random.default_rng(360512);m,p,T=4,5,18
        A=np.zeros((m,p*m));A[:,:m]=.3*np.eye(m)
        c=dict(m=m,p=p,nb=3,n_inputs=1,C=rng.normal(size=(40,m)),R=.6*np.eye(40),
            y=rng.normal(size=(T,40)),u=rng.normal(size=(T,1)),regressors=rng.normal(size=(T,3)),
            a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=1e-8,
            Q_shrinkage_rho=.25,Q_update_damping=.5,Q_floor_mode='none',Q_floor_value=0.)
        eta=np.r_[A.ravel(),np.zeros(12),.5*np.ones(4),5*np.ones(12)]
        self.assertEqual(fp.layout(c)['dimension'],108)
        dy=np.zeros_like(c['y']);dy[0]=rng.normal(size=40)
        analytic=DataLinearization(eta,c).apply(dy);eps=3e-5
        expected=(fp.primal_T(eta,dict(c,y=c['y']+eps*dy))-fp.primal_T(eta,dict(c,y=c['y']-eps*dy)))/(2*eps)
        np.testing.assert_allclose(analytic,expected,rtol=1e-7,atol=1e-8)


if __name__=='__main__': unittest.main()
