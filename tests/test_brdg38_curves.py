import unittest
import numpy as np
from src.stats.brdg38_curves import interpolate_states,state_error,gap_fraction,matched_error_points
from src.stats.brdg38_reporting import classify_fractions


class BridgeCurveTests(unittest.TestCase):
    def test_exact_endpoints_and_error_scaling(self):
        rng=np.random.default_rng(3885100); truth=rng.normal(size=(70,3)); mean=truth+rng.normal(size=truth.shape)*.3
        np.testing.assert_array_equal(interpolate_states(truth,mean,0.),truth)
        np.testing.assert_array_equal(interpolate_states(truth,mean,1.),mean)
        endpoint=state_error(mean,truth)['state_error_MSE']
        for alpha in (0.,.25,.5,.75,1.):
            bridge=interpolate_states(truth,mean,alpha)
            self.assertAlmostEqual(state_error(bridge,truth)['state_error_MSE'],alpha**2*endpoint,places=14)

    def test_unbounded_fractions_and_negligible_denominator(self):
        self.assertAlmostEqual(gap_fraction(.3,.1,.2),2.)
        self.assertAlmostEqual(gap_fraction(.05,.1,.2),-.5)
        self.assertAlmostEqual(gap_fraction(.5,.9,.7,True),2.)
        self.assertTrue(np.isnan(gap_fraction(.3,.1,.1)))

    def test_interpolation_never_extrapolates(self):
        a=[dict(state_error_MSE=x,A_self_RMSE=2*x) for x in (0.,1.,4.)]
        b=[dict(state_error_MSE=x,A_self_RMSE=3*x) for x in (0.,.5,2.)]
        rows=matched_error_points(a,b,['A_self_RMSE'])
        self.assertTrue(all(0<=r['state_error_MSE']<=2 for r in rows))
        for row in rows:
            self.assertAlmostEqual(row['delta_A_self_RMSE'],row['state_error_MSE'])

    def test_diagnosis_precedence_and_both_primary_metrics(self):
        cfg=dict(near_oracle_fraction=.2,large_fraction=.7,minor_fraction=.3)
        def row(value):
            return dict(gap_fraction_A_self=value,gap_fraction_GC_AUPRC=value)
        cases=[(.9,.1,.2,'STATE_ERROR_NOT_SUFFICIENT'),(.9,.1,1.,'POSTERIOR_MEAN_APPROXIMATION_DOMINANT'),
            (.1,.1,.9,'EM_PARAMETER_FEEDBACK_DOMINANT'),(.9,.9,1.,'INTRINSIC_POSTERIOR_UNCERTAINTY_DOMINANT'),
            (.4,.4,.9,'MIXED_POSTERIOR_AND_EM_FEEDBACK')]
        for a,b,c,expected in cases:
            self.assertEqual(classify_fractions(row(a),row(b),row(c),cfg)[0],expected)
        inconsistent=row(.1); inconsistent['gap_fraction_GC_AUPRC']=.9
        self.assertEqual(classify_fractions(inconsistent,inconsistent,row(.5),cfg)[0],'INCONCLUSIVE')


if __name__=='__main__':
    unittest.main()
