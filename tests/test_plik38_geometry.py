from src.utils.plik38_environment import configure
configure()
import unittest
import numpy as np
from src.stats.plik38_geometry import *
from src.stats.plik38_support import choose_stratified


def curve(center=1.,scale=40):
    return [dict(alpha=a,observed_loglik=-scale*(a-center)**2,T=1000,start_label='S0_IND',converged=True,nuisance_vector=np.zeros(3)) for a in GRID]


class GeometryTests(unittest.TestCase):
    def test_grid_loss_curvature_and_descriptive_classification(self):
        result=summarize(curve())
        self.assertEqual(result['alpha_hat_grid'],1); self.assertAlmostEqual(result['profile_curvature'],80)
        self.assertEqual(result['profile_classification'],'PROFILE_TRUTH_SUPPORTED')
        self.assertEqual(summarize(curve(0))['profile_classification'],'PROFILE_ATTENUATION_SUPPORTED')
        self.assertEqual(summarize(curve(.5,.01))['profile_classification'],'PROFILE_WEAKLY_IDENTIFIED')

    def test_unconverged_high_likelihood_cannot_win_or_fake_reliable_profile(self):
        rows=curve(); rows.append(dict(rows[0],observed_loglik=1e6,converged=False))
        self.assertEqual(summarize(rows)['alpha_hat_grid'],1)
        rows[2]['converged']=False
        self.assertFalse(summarize(rows)['reliable'])

    def test_local_basin_requires_likelihood_and_nuisance_separation(self):
        rows=curve(); rows.append(dict(rows[4],start_label='S2_TRUTH',observed_loglik=3.,nuisance_vector=np.ones(3)))
        self.assertTrue(summarize(rows)['local_basin_dependent'])
        rows[-1]['nuisance_vector']=np.zeros(3)
        self.assertFalse(summarize(rows)['local_basin_dependent'])

    def test_prospective_selection_is_deterministic_and_exact_count(self):
        rows=[dict(network_seed=1+i%3,replicate=i%3,rho_u=.95*(i%2),target=i%5,source=i,
            fixed_38L_loglik_delta=-100+i) for i in range(18)]
        a=choose_stratified(rows,[2,2,2]); b=choose_stratified(list(reversed(rows)),[2,2,2])
        self.assertEqual(a,b); self.assertEqual(len(a),6); self.assertEqual(len({r['network_seed'] for r in a}),3)

    def test_pipeline_strict_majority_and_failures_are_not_scientific_negatives(self):
        good='OBSERVED_PROFILE_PREFERS_ATTENUATION_COMPLETE_SUPPORTS_TRUTH'
        rows=[dict(mechanism=good)]*4+[dict(mechanism='INCONCLUSIVE')]*2
        self.assertEqual(pipeline(rows,True),'OBSERVED_LIKELIHOOD_MISALIGNED_WITH_TRUE_EDGE')
        rows=[dict(mechanism='PROFILE_OPTIMIZATION_FAILURE')]*3+[dict(mechanism=good)]*3
        self.assertEqual(pipeline(rows,True),'PROFILE_OPTIMIZATION_UNRELIABLE')
        self.assertEqual(pipeline(rows,False),'INCONCLUSIVE')


if __name__=='__main__':
    unittest.main()
