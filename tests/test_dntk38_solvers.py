from src.utils.dntk38_environment import configure
configure()
import unittest
import numpy as np
from src.varx.dntk38_solvers import *
from src.varx.dntk38_profile import profile,unpack,standardized_reference
from src.varx.dntk38_path import path
from src.stats.dntk38_support import OPTIONS


class SolverTests(unittest.TestCase):
    def test_Dantzig_approaches_exact_sparse_quadratic_solution(self):
        rng=np.random.default_rng(381100); X=rng.normal(size=(50,12)); G=X.T@X/50+np.eye(12)
        planted=np.zeros(12); planted[[0,3,8]]=[.3,-.4,.5]; h=G@planted; groups=[np.arange(k,12,3) for k in range(3)]
        for method in DANTZIGS:
            result=solve(G,h,groups,method,1e-8,OPTIONS)
            self.assertLess(np.linalg.norm(result['theta']-planted),1e-6)
            self.assertLessEqual(result['row']['relative_constraint_violation'],1e-6)

    def test_identity_problem_agrees_with_independent_closed_forms(self):
        h=np.array([.8,-.7,.2,0.,.4,-.3]); groups=[np.arange(0,6,2),np.arange(1,6,2)]; tau=.15
        for method in (LASSO,DANTZIG):
            result=solve(np.eye(6),h,groups,method,tau,OPTIONS)
            np.testing.assert_allclose(result['theta'],np.sign(h)*np.maximum(abs(h)-tau,0),atol=1e-8)
        expected=h.copy()
        for g in groups:
            expected[g]*=max(0,1-tau/np.linalg.norm(h[g]))
        for method in (GLASSO,GDANTZIG):
            result=solve(np.eye(6),h,groups,method,tau,OPTIONS)
            np.testing.assert_allclose(result['theta'],expected,atol=2e-7)

    def test_maximum_regularization_zero_feasibility_and_exact_objective(self):
        h=np.arange(10)/10; groups=[np.arange(k,10,2) for k in range(2)]
        for method in SPARSE:
            upper=maximum(h,groups,method); result=solve(np.eye(10),h,groups,method,upper,OPTIONS)
            np.testing.assert_array_equal(result['theta'],np.zeros(10))
            self.assertEqual(result['row']['primal_objective'],0.)
            if method==DANTZIG:
                self.assertLessEqual(np.max(abs(h)),upper)
            elif method==GDANTZIG:
                self.assertLessEqual(max(np.linalg.norm(h[g]) for g in groups),upper)

    def test_nuisance_profile_replays_full_OLS_and_correct_interlaced_groups(self):
        rng=np.random.default_rng(381101); p,m=5,4; X=rng.normal(size=(90,p*m+4)); G=X.T@X/90+np.eye(p*m+4); h=rng.normal(size=p*m+4)
        problem=profile(G,h,2,p,m); direct=np.linalg.solve(G,h)
        actual=unpack(problem,np.linalg.solve(problem['Gs'],problem['hs']))
        self.assertLess(np.linalg.norm(actual-direct)/np.linalg.norm(direct),1e-10)
        self.assertLess(problem['row']['nuisance_profile_replay_error'],1e-10)
        self.assertEqual(len(problem['groups']),3)
        for g,j in zip(problem['groups'],problem['sources']):
            np.testing.assert_array_equal(problem['cross_columns'][g],np.arange(p)*m+j)

    def test_positive_predictor_rescaling_preserves_physical_Dantzig_estimates(self):
        rng=np.random.default_rng(381102); m,p=4,2; d=m*p+4
        X=rng.normal(size=(80,d)); G=X.T@X/80+np.eye(d); h=rng.normal(size=d); scaling=np.geomspace(.1,10,d)
        a=profile(G,h,1,p,m); b=profile(G*np.outer(scaling,scaling),h*scaling,1,p,m)
        np.testing.assert_allclose(a['Gs'],b['Gs'],atol=1e-14)
        np.testing.assert_allclose(a['hs'],b['hs'],atol=1e-14)
        for method in DANTZIGS:
            tau=.25*maximum(a['hs'],a['groups'],method)
            x=unpack(a,solve(a['Gs'],a['hs'],a['groups'],method,tau,OPTIONS)['theta'])
            y=unpack(b,solve(b['Gs'],b['hs'],b['groups'],method,tau,OPTIONS)['theta'])*scaling
            np.testing.assert_allclose(x,y,rtol=1e-7,atol=1e-8)

    def test_bounded_truth_free_path_and_default_support_threshold(self):
        rng=np.random.default_rng(381103); groups=[np.arange(k,15,3) for k in range(3)]; G=np.eye(15); h=rng.normal(size=15)
        result=path(G,h,groups,GLASSO,2,OPTIONS)
        self.assertLessEqual(len(result['points']),15); self.assertGreaterEqual(len(result['points']),9)
        selected=min(result['points'],key=lambda r:(abs(r['support_size']-2),-r['fraction'],r['coefficient_norm'],r['row']['solver_name']))
        self.assertEqual(selected['fraction'],result['selected']['fraction'])
        expected=np.zeros(3)
        for point in result['points']:
            expected[point['active']]=np.maximum(expected[point['active']],point['fraction'])
        np.testing.assert_array_equal(result['path_entry_score'],expected)
        mask,eps=support(np.array([1e-9]*5+[1.]*5),[np.arange(5),np.arange(5,10)])
        np.testing.assert_array_equal(mask,[False,True]); self.assertAlmostEqual(eps,1e-5*np.sqrt(5))

    def test_pressure_reference_converts_physical_to_standardized_coordinates(self):
        G=np.diag(np.arange(1.,13.)); h=np.arange(12.)/10; m,p=4,2; target=1
        a=profile(G,h,target,p,m); A=np.arange(p*m*m).reshape(p,m,m)/100
        ref=standardized_reference(a,A,target)
        expected=a['scales']*np.hstack(A)[target,a['cross_columns']]
        np.testing.assert_array_equal(ref,expected)


if __name__=='__main__':
    unittest.main()
