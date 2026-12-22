from src.utils.hfdg38_environment import configure
configure()
import unittest
import numpy as np
from src.stats.hfdg38_fusion import ranks,fuse,support_comparison
from src.ssm.tempered_screen import frozen_screen_scores,make_support
import json
from src.stats.hfdg38_support import PARENT


class FusionTests(unittest.TestCase):
    def test_exact_cardinality_and_invalid_scores_remain_na(self):
        m=20; alpha=np.ones((m,m)); np.fill_diagonal(alpha,np.nan)
        rng=np.random.default_rng(38); A=rng.normal(size=(5,m,m))
        score=frozen_screen_scores(alpha,np.eye(100),rng.normal(size=(100,20)))
        rule=json.loads((PARENT/'frozen_screen_rule.json').read_text())
        old=make_support(alpha,A,score,rule,'fixed'); hfd=rng.normal(size=(m,m)); hfd[0,1]=np.nan
        result=fuse(alpha,A,old,score,hfd); support=result['support']
        np.testing.assert_array_equal(support['retained'].sum(axis=1),old['retained'].sum(axis=1))
        self.assertTrue(np.isnan(result['raw_scores']['HFD'][0,1]))
        self.assertEqual(result['ranks']['HFD'][0,1],19)
        self.assertTrue(np.diag(support['retained']).all())
        np.testing.assert_array_equal(support['initial_A'][:,~support['retained']],0.)
        self.assertFalse(support['truth_used_in_selection'])

    def test_ties_and_rescue_demotion(self):
        r,R=ranks(np.ones((3,3)))
        self.assertEqual(r[0,1],1); self.assertEqual(r[0,2],2)
        self.assertEqual(R[0,1],1); self.assertEqual(R[0,2],0)
        old=np.eye(3,dtype=bool); old[0,1]=True
        new=np.eye(3,dtype=bool); new[0,2]=True
        truth=np.zeros((3,3),bool); truth[0,2]=True
        energy=np.zeros((3,3)); energy[0,1]=1
        result=support_comparison(old,new,truth,energy)
        self.assertEqual(result['transitions'][0,1],'DEMOTE_NULL')
        self.assertEqual(result['transitions'][0,2],'RESCUE_ACTIVE')
        self.assertEqual(result['transition_summary']['HFD_MISSED_ACTIVE_RESCUE_RATE'],1.)
        self.assertEqual(result['transition_summary']['FP95_demotion_rate'],1.)


if __name__=='__main__':
    unittest.main()
