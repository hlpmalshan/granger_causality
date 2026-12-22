import math
import unittest
import numpy as np
from src.stats.edge_uq_validation import small_score_case
from src.stats.likelihood_curvature_diagnostic import (canonical_filter,canonical_terms,
    reference_factors,stable_likelihood_difference_terms,timewise_second_difference)


class CurvatureDiagnosticTests(unittest.TestCase):
    def test_canonical_terms_reproduce_sequential_filter_total(self):
        data = small_score_case(p=2,T=25)
        result = canonical_filter(data,data["A"])
        terms = canonical_terms(result)
        total = 0.
        for term in terms:
            total += term
        self.assertEqual(total,result["log_likelihood"])

    def test_relative_innovation_likelihood_identity(self):
        rng = np.random.default_rng(36401)
        v = rng.normal(size=(4,3)); a = rng.normal(size=(4,3,3))
        S = a @ a.swapaxes(-1,-2)+np.eye(3)
        base = {"innovations":v,"innovation_covariances":S}
        changed = {"innovations":v+.02*rng.normal(size=v.shape),"innovation_covariances":S+.01*np.eye(3)}
        actual = stable_likelihood_difference_terms(changed,base,reference_factors(base))
        expected = []
        for x,s,x0,s0 in zip(changed["innovations"],changed["innovation_covariances"],v,S):
            expected.append(-.5*(np.linalg.slogdet(s)[1]-np.linalg.slogdet(s0)[1]
                                +x @ np.linalg.solve(s,x)-x0 @ np.linalg.solve(s0,x0)))
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-14)
        np.testing.assert_array_equal(stable_likelihood_difference_terms(base,base,reference_factors(base)),np.zeros(4))

    def test_timewise_difference_avoids_loss_from_large_constant_total(self):
        # Constant terms independent of theta must cancel before aggregation.
        step = 1e-4
        base = np.r_[np.full(1000,-1e6),0.]
        plus = base.copy(); minus = base.copy()
        plus[-1] = minus[-1] = -.5*step**2
        self.assertEqual(-(float(plus.sum())-2*float(base.sum())+float(minus.sum()))/step**2,0.)
        self.assertAlmostEqual(timewise_second_difference(plus,base,minus,step),1.,places=15)


if __name__ == "__main__":
    unittest.main()
