import unittest
from src.stats.long38_support import panel
from src.stats.long38_metrics import endpoint,decision,contraction


class MetricsTests(unittest.TestCase):
    def rows(self,delta=0.,gap=1.):
        return [dict(item,observed_loglik=-100+item['alpha']*delta+(gap if item['start_label']=='S2_TRUTH' else 0.),
                     trajectory_status='STRICTLY_CONVERGED',strict_convergence=True,final_iteration=1000)
                for item in panel()]

    def test_four_frozen_work_units_in_priority_order(self):
        self.assertEqual([(x['alpha'],x['start_label']) for x in panel()],
                         [(0.,'S2_TRUTH'),(1.,'S2_TRUTH'),(0.,'S0_IND'),(1.,'S0_IND')])
        self.assertEqual({(x['network_seed'],x['replicate'],x['target'],x['source'],x['T']) for x in panel()},
                         {(370102,1,15,0,1000)})

    def test_inclusive_equivalence_boundary_and_distinct_best_start(self):
        for delta,contrast in ((-2.,'ENDPOINTS_LIKELIHOOD_EQUIVALENT'),(2.,'ENDPOINTS_LIKELIHOOD_EQUIVALENT'),
                              (-2.1,'ATTENUATION_FAVORED_AFTER_FULL_L3_PROFILING'),(2.1,'TRUTH_FAVORED_AFTER_FULL_L3_PROFILING')):
            rows=self.rows(delta,gap=2.);ends=[endpoint(a,rows) for a in (0.,1.)]
            self.assertEqual(ends[0]['endpoint_status'],'RELIABLE_SAME_BASIN')
            self.assertEqual(decision(ends,rows,True)['primary_contrast'],contrast)
        rows=self.rows(3.,gap=3.);ends=[endpoint(a,rows) for a in (0.,1.)]
        self.assertEqual(ends[0]['best_validated_profile_likelihood'],-97.)
        self.assertEqual(decision(ends,rows,True)['primary_diagnosis'],'DISTINCT_CONVERGED_BASINS_COMPLICATE_PROFILE')
        self.assertEqual(decision(ends,rows,True)['delta_L3'],3.)

    def test_provisional_excluded_even_if_unconverged_likelihood_high(self):
        rows=self.rows();rows[0].update(trajectory_status='STILL_PROGRESSING_AT_1600',strict_convergence=False,
                                     final_iteration=1600,observed_loglik=1000.)
        ends=[endpoint(a,rows) for a in (0.,1.)]
        self.assertEqual(ends[0]['endpoint_status'],'PROVISIONAL_ONE_START_CONVERGED')
        self.assertIsNone(ends[0]['best_validated_profile_likelihood'])
        result=decision(ends,rows,True)
        self.assertIsNone(result['delta_L3'])
        self.assertEqual(result['NEXT_EXPERIMENT'],'FULL_MAP_L3_ACCELERATION_DIAGNOSTIC')

    def test_known_geometric_contraction_never_changes_cap(self):
        rows=[dict(iteration=i,delta_loglik=.98**i,R_loglik_20=1e-4) for i in range(301,351)]
        result=contraction(rows)
        self.assertAlmostEqual(result['estimated_local_contraction_rho'],.98)
        self.assertAlmostEqual(result['median_positive_increment_ratio'],.98)
        self.assertGreater(result['projected_iterations_to_plateau'],0)
        self.assertFalse(result['projection_changes_iteration_cap'])


if __name__=='__main__':unittest.main()
