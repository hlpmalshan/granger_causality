from src.utils.dntk38_environment import configure
configure()
import unittest
import numpy as np
from src.stats.ncyw38_qualification import controlled_case
from src.ssm.dntk38_moments import smooth,ReplayFailure
from src.ssm.bq38_moments import posterior_moments
from src.ssm.restart38_kalman import drive_smoother
from src.varx.ncyw38_moments import features


class MomentTests(unittest.TestCase):
    def test_frozen_full_moments_preserve_999_style_boundary_and_covariances(self):
        d=controlled_case(T=160,seed=381104); y=d['y_clean']+np.sqrt(.5)*d['noise']; R=.5*np.eye(8)
        cfg=dict(historical_N_eff=159,solver='BLOCK_FILTER_STRUCTURED_RTS',replay_tolerance=1e-8)
        post=smooth(y,d['u'],d['input_prehistory'],d['A'],d['Theta'],d['B'],d['Q'],d['C'],R,cfg)
        arrays=post['arrays']; check=post['info']['diagnostics']
        self.assertEqual(int(arrays['N_eff']),159); self.assertEqual(arrays['cross_covariances_1to5'].shape,(160,2,4,4))
        self.assertTrue(np.isnan(arrays['cross_covariances_1to5'][0,-1]).all())
        np.testing.assert_array_equal(arrays['cross_covariances_1to5'][0,0],arrays['initial_companion_covariance'][:4,4:8])
        self.assertLess(check['historical_replay_error'],1e-8)
        self.assertLess(check['direct_expected_quadratic_error'],1e-8)
        previous=arrays['companion_mean'][:-1]
        mean_only=previous.T@previous/159
        difference=arrays['G'][:8,:8]-mean_only
        self.assertGreater(np.trace(difference),0.)
        self.assertGreaterEqual(np.linalg.eigvalsh(difference)[0],-1e-12)
        np.testing.assert_array_equal(arrays['S_UU']/159,arrays['G'][-4:,-4:])
        self.assertFalse(post['info']['true_states_supplied_to_smoother'])

    def test_saved_mean_replay_failure_stops_before_Mstep(self):
        d=controlled_case(T=100,seed=381105); R=.5*np.eye(8); y=d['y_clean']+np.sqrt(.5)*d['noise']
        cfg=dict(historical_N_eff=99,solver='BLOCK_FILTER_STRUCTURED_RTS',replay_tolerance=1e-8)
        with self.assertRaises(ReplayFailure):
            smooth(y,d['u'],d['input_prehistory'],d['A'],d['Theta'],d['B'],d['Q'],d['C'],R,cfg,saved_mean=np.full((100,4),100.))


if __name__=='__main__':
    unittest.main()
