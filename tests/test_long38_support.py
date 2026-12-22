import copy
import unittest
from unittest.mock import patch
from test_long38_continuation import seed_for
from src.stats.long38_support import validate_state,CheckpointFailure
import numpy as np


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.item=dict(target=0,source=1,alpha=0.,T=1000)
        self.param=dict(A=np.zeros((1,2,2)),Theta=np.zeros((2,1,4)),Q=np.eye(2))
        self.seed=seed_for(self.param,-100.)
        self.seed.identity=dict(trajectory={k:v for k,v in self.item.items() if k!='T'},numerical_config='parent')
        self.committed=copy.deepcopy(self.seed)

    def check(self):
        return validate_state(self.item,self.seed,self.committed,self.param,self.param,'parent')

    def test_valid_identity_state_likelihood_and_constraint(self):
        with patch('src.stats.long38_support.innovations',return_value=-100.):
            self.assertTrue(self.check()['passed'])
        with patch('src.stats.long38_support.innovations',return_value=-99.):
            with self.assertRaisesRegex(CheckpointFailure,'likelihood'):self.check()
        with patch('src.stats.long38_support.innovations',return_value=np.nan):
            with self.assertRaises(CheckpointFailure):self.check()

    def test_invalid_identity_and_optimizer_counter_rejected(self):
        self.seed.identity['numerical_config']='other'
        with self.assertRaisesRegex(CheckpointFailure,'identity'):self.check()
        self.seed.identity['numerical_config']='parent';self.seed.consecutive=1
        with self.assertRaisesRegex(CheckpointFailure,'Optimizer state'):self.check()

    def test_missing_iteration_or_changed_state_rejected(self):
        self.seed.history_.pop()
        with self.assertRaisesRegex(CheckpointFailure,'iteration300'):self.check()
        self.seed=copy.deepcopy(self.committed);self.seed.param['A'][0,0,1]=1e-4
        with self.assertRaisesRegex(CheckpointFailure,'committed'):self.check()


if __name__=='__main__':unittest.main()
