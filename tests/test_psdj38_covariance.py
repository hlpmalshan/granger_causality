from src.utils.psdj38_environment import configure
configure()
import unittest
import numpy as np
from scipy.linalg import solve_triangular
from src.varx.psdj38_covariance import *
from src.stats.joint_edge_geometry import pilot_covariance
from src.ssm.qshrink38_covariance import diagonal_shrinkage


class CovarianceTests(unittest.TestCase):
    def test_residual_whitening_and_Schur_identities_and_clean_blocks(self):
        rng=np.random.default_rng(381010); z=rng.normal(size=(250,4)); phi=rng.normal(size=(250,4))
        V=np.diag([.1,.2,.3,.4]); part=prepare(z,phi,V,2,4)
        self.assertLess(part['row']['residualization_relative_error'],1e-12)
        self.assertLess(part['row']['whitening_identity_error'],1e-12)
        self.assertLess(part['row']['raw_Schur_reconstruction_relative_error'],1e-12)
        f=fit(part,PSD)
        np.testing.assert_array_equal(f['gram'][-4:,-4:],part['F'])
        np.testing.assert_array_equal(f['gram'][:-4,-4:],part['C_phi'])
        self.assertGreater(np.linalg.eigvalsh(f['gram'])[0],0)
        np.testing.assert_allclose(f['theta']@f['gram'],part['Szr'],rtol=1e-10,atol=1e-10)
        self.assertFalse(f['row']['A_projection_used'])

    def test_OAS_matches_trusted_exact_finite_d_implementation_on_identical_scale(self):
        rng=np.random.default_rng(381011); samples=rng.normal(size=(180,20))*np.geomspace(.2,3,20)
        samples-=samples.mean(axis=0)
        raw,trusted,rho=pilot_covariance(samples)
        S=samples.T@samples/len(samples); actual=formula_rho(S,len(samples),OAS)
        estimate=(1-actual)*S+actual*np.trace(S)/20*np.eye(20)
        expected=trusted*(len(samples)-1)/len(samples)
        self.assertLess(relative(estimate,expected),1e-10)
        self.assertAlmostEqual(actual,rho,places=14)

    def test_RBLW_reference_limiting_behavior_and_exact_original_formula(self):
        S=np.diag(np.linspace(.4,5,20)); coefficients=[]
        for n in (100,300,1000,5000,1000000):
            rho=formula_rho(S,n,RBLW); coefficients.append(rho)
            old=diagonal_shrinkage(S,n,'Q_RBLW')['lambda_value']
            self.assertAlmostEqual(rho,old,places=14)
            matrix=(1-rho)*S+rho*np.trace(S)/20*np.eye(20)
            self.assertGreaterEqual(rho,0); self.assertLessEqual(rho,1)
            np.testing.assert_array_equal(matrix,matrix.T)
            self.assertGreater(np.linalg.eigvalsh(matrix)[0],0)
        self.assertTrue(np.all(np.diff(coefficients)<0)); self.assertLess(coefficients[-1],1e-4)
        self.assertEqual(formula_rho(np.eye(20),100,OAS),1.)
        self.assertEqual(formula_rho(np.eye(20),100,RBLW),1.)

    def test_safety_floors_only_latent_eigenvalues_and_bounds_condition(self):
        raw=np.diag([-3.,0.,1.,20.]); out,row=safety(raw)
        np.testing.assert_allclose(np.diag(out),[.002,.002,1.,20.])
        self.assertEqual(row['n_repaired_eigenvalues'],2)
        self.assertLessEqual(np.linalg.cond(out),1e4*(1+1e-12))
        good=np.diag([1.,4.,10.]); result,row=safety(good)
        np.testing.assert_array_equal(result,good); self.assertFalse(row['psd_repair_used'])

    def test_CV_uses_training_projection_and_exact_guard_and_one_SE_rule(self):
        rng=np.random.default_rng(381012); n=300; phi=rng.normal(size=(n,4))
        L=2*rng.normal(size=(n,12))+phi@rng.normal(size=(4,12)); LD=np.eye(12)
        for diagonal in (False,True):
            cv=blocked_cv(L,phi,LD,diagonal); self.assertEqual(len(cv['losses']),505)
            for f,train,val,lo,hi in folds(n):
                self.assertFalse(np.intersect1d(train,np.arange(lo,hi)).size)
                self.assertEqual(len(val),60)
                part=residualize(L[train],phi[train]); qt=part['q']; qv=L[val]-phi[val]@part['M_phi'].T
                S=qt.T@qt/len(train); Sv=qv.T@qv/len(val); rho=cv['rho']; T=target(S,diagonal,True)
                total=(1-rho)*S+rho*T
                row=next(r for r in cv['losses'] if r['fold']==f and r['rho']==rho)
                self.assertAlmostEqual(row['loss'],np.sum((total-Sv)**2)/np.sum(Sv**2),places=13)
                self.assertTrue(row['admissible'])
            eligible=[r for r in cv['summary'] if r['globally_admissible'] and r['mean_loss']<=cv['one_SE_threshold']]
            self.assertEqual(cv['rho'],max(r['rho'] for r in eligible))

    def test_full_data_BCV_failure_is_not_repaired(self):
        # Fold CV is necessarily admissible at rho=1 due to its 1+1e-8
        # target floor, but an artificially mismatched full geometry must fail.
        from unittest.mock import patch
        rng=np.random.default_rng(381013); z=rng.normal(size=(200,4)); phi=rng.normal(size=(200,4))
        part=prepare(z,phi,np.eye(4),2,4)
        with patch('src.varx.psdj38_covariance.blocked_cv',return_value=dict(rho=0.,status='SELECTED')):
            result=fit(part,ISO)
        self.assertEqual(result['row']['status'],'BCV_FULL_GEOMETRY_FAILURE')
        self.assertIsNone(result['gram']); self.assertFalse(result['row']['coefficients_finite'])

    def test_diagonal_target_can_have_no_admissible_geometry_and_is_reported(self):
        # A diagonal entry below the physical floor, together with another
        # above it, need not admit any rho within the fixed condition bound.
        rng=np.random.default_rng(381014); L=rng.normal(size=(300,8))*np.array([.1,.2,.3,1,2,3,4,5])
        result=blocked_cv(L,np.empty((300,0)),np.eye(8),diagonal=True)
        self.assertEqual(result['status'],'BCV_NO_ADMISSIBLE_RHO'); self.assertTrue(np.isnan(result['rho']))

    def test_controlled_covariance_study_retains_failed_candidates_without_inventing_values(self):
        from src.stats.psdj38_qualification import controlled_covariances
        result=controlled_covariances()
        self.assertTrue(result['passed']); self.assertEqual(len(result['results']),72)
        failed=[r for r in result['results'] if r['status']!='FINITE']
        self.assertEqual(len(failed),result['n_geometry_failures'])
        self.assertTrue(all(np.isnan(r['Frobenius_error']) for r in failed))


if __name__=='__main__':
    unittest.main()
