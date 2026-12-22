import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.stats.end38_rates import rolling_rates,retained_history
from src.ssm.end38_continuation import continue_endpoint
from test_end38_continuation import example


class RateTests(unittest.TestCase):
    def test_known_geometric_rates_projection_and_twenty_positive_value_window(self):
        history=[dict(relative_loglik_change=2e-8*.99995**k,fixed_point_residual=2e-5*.99**k) for k in range(20)]
        result=rolling_rates(history[:-1],history[-1])
        self.assertAlmostEqual(result['local_likelihood_contraction_rate'],.99995)
        self.assertAlmostEqual(result['local_residual_contraction_rate'],.99)
        self.assertTrue(result['EXTREME_LOCAL_SLOWDOWN'])
        expected=math.ceil(math.log(1e-8/history[-1]['relative_loglik_change'])/math.log(.99995))
        self.assertEqual(result['projected_ordinary_sweeps'],expected)
        self.assertIsNone(rolling_rates(history[:18],history[18])['local_likelihood_contraction_rate'])
        invalid=dict(relative_loglik_change=0.,fixed_point_residual=float('nan'))
        self.assertIsNone(rolling_rates(history,invalid)['projected_ordinary_sweeps'])
        kept=retained_history(history,invalid)
        self.assertEqual(len(kept),20)
        increasing=[dict(relative_loglik_change=2e-8*1.01**k,fixed_point_residual=1e-5) for k in range(20)]
        self.assertIsNone(rolling_rates(increasing[:-1],increasing[-1])['projected_ordinary_sweeps'])
        below=[dict(relative_loglik_change=5e-9*.9**k,fixed_point_residual=1e-6) for k in range(20)]
        self.assertEqual(rolling_rates(below[:-1],below[-1])['projected_ordinary_sweeps'],0)

    def test_rate_seed_cannot_change_optimization_stopping_or_budget(self):
        ll,ordinary,evaluate,assess=example()
        seed=[dict(relative_loglik_change=2e-8*.99995**k,fixed_point_residual=2e-5*.9999**k) for k in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            plain=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,evaluate,assess,Path(tmp)/'plain.pkl','test',{},40,True)
            seeded=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,evaluate,assess,Path(tmp)/'seeded.pkl','test',{},40,True,rate_seed=seed)
            np.testing.assert_array_equal(plain.x,seeded.x)
            self.assertEqual(plain.used,seeded.used);self.assertEqual(plain.stationary,seeded.stationary)
            self.assertEqual(plain.verification_streak,seeded.verification_streak)


if __name__=='__main__':unittest.main()
