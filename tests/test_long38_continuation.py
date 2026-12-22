from src.utils.long38_environment import configure
configure()
import copy
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from test_dntk38_pipeline import controlled
from test_ridge38_metrics import history
from src.stats.ridge38_metrics import from_history
from src.stats.long38_metrics import augment
from src.stats.long38_support import MAJOR
from src.ssm.long38_continuation import run
from src.ssm import plik38_profile as original
from src.ssm.plik38_likelihood import innovations
from src.stats.gp_moment_meg_support import filesystem_path
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model
from src.utils.qshrink38_io import unit


def seed_for(param,ll):
    h=history(300,increment=0.)
    for row in h:row.update(observed_loglik=ll,previous_observed_loglik=ll)
    diagnostics=from_history(h)
    for row in diagnostics:
        row.update(A_change_norm=.001,B_change_norm=.001,Q_change_norm=.001,total_change_norm=.003)
    return SimpleNamespace(identity={'source':'validated300'},param=copy.deepcopy(param),observed_loglik=ll,
        best_param=copy.deepcopy(param),best_ll=ll,history_=h,diagnostic_history=diagnostics,
        consecutive=0,finished=True,converged=False,status='MAX_TOTAL_ITERATIONS_REACHED',
        fit_wall_seconds_=0.,fit_CPU_seconds_=0.)


CFG=dict(absolute_maximum_iteration=1600,major_checkpoints=list(MAJOR),checkpoint_interval=10,contraction_window=50)
ITEM=dict(target=0,source=1)


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,*_=controlled();configure()
        cls.param=dict(A=cls.data['A']*.8,Theta=cls.data['Theta_true']*.8,Q=cls.data['Q']*1.1)
        cls.seed=seed_for(cls.param,innovations(cls.data,cls.param))

    def test_exact_original_map_and_interrupted_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=filesystem_path(tmp);reference=copy.deepcopy(self.seed);reference.finished=False;reference.status=None
            save_model(reference,root/'ref.pkl','ref')
            original.optimize(self.data,self.param,0,1,self.param['A'][:,0,1],3,
                              dict(profile_max_iterations=303),root/'ref.pkl','ref',reference.identity)
            expected=load_model(root/'ref.pkl','ref')
            actual=run(self.data,self.seed,ITEM,CFG,root/'direct.pkl','test',{},test_steps=3)['state']
            self.assertEqual(actual.history_,expected.history_)
            self.assertEqual(actual.consecutive,expected.consecutive)
            for key in self.param:np.testing.assert_array_equal(actual.param[key],expected.param[key])
            callback=original.save_model
            def stop(message):
                if '302/' in message:raise RuntimeError('controlled stop')
            with self.assertRaisesRegex(RuntimeError,'controlled stop'):
                run(self.data,self.seed,ITEM,CFG,root/'resume.pkl','test',{},progress=stop)
            self.assertIs(original.save_model,callback)
            self.assertEqual(len(load_model(root/'resume.pkl','test').history_),301)
            resumed=run(self.data,self.seed,ITEM,CFG,root/'resume.pkl','test',{},test_steps=2)['state']
            self.assertEqual(resumed.history_,actual.history_)
            for key in self.param:np.testing.assert_array_equal(self.seed.param[key],self.param[key])
            with self.assertRaisesRegex(ValueError,'identity changed'):
                run(self.data,self.seed,ITEM,CFG,root/'resume.pkl','test',{'changed':True})

    def mock_run(self,root,move,steps=None,seed=None):
        param=dict(A=np.zeros((1,2,2)),Theta=np.zeros((2,1,4)),Q=np.eye(2))
        data=dict(u=np.zeros((10,1)),input_prehistory=np.zeros((20,1)),y=np.zeros((10,2)))
        def propose(stats,p,*args):
            q=copy.deepcopy(p);q['Theta']+=move;return q
        with (patch.object(original,'innovations',return_value=0.),
              patch.object(original,'expectation',return_value=dict(observed_loglik=0.)),
              patch.object(original,'propose',side_effect=propose)):
            return run(data,seed or seed_for(param,0.),ITEM,CFG,root/'model.pkl','test',{},test_steps=steps)

    def test_plateau_never_stops_and_major_checkpoint_is_durable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=filesystem_path(tmp);value=self.mock_run(root,.001,steps=201)
            self.assertFalse(value['completed']);self.assertEqual(len(value['state'].history_),501)
            self.assertTrue(value['state'].long_history[-1]['diagnostic_likelihood_plateau'])
            major=unit(root/'analysis_checkpoints','test','ITER_0500')
            self.assertEqual(len(major.history_),500)
            self.assertEqual(len(value['state'].major_summaries),1)

    def test_strict_stops_immediately_and_completed_resume_skips_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=filesystem_path(tmp);value=self.mock_run(root,0.)
            self.assertTrue(value['completed']);self.assertTrue(value['state'].converged)
            self.assertEqual(len(value['state'].history_),303)
            with patch.object(original,'optimize',side_effect=AssertionError('must skip')):
                repeated=self.mock_run(root,0.)
            self.assertEqual(repeated['state'].history_,value['state'].history_)

    def test_absolute_cap_final_analysis_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=filesystem_path(tmp);value=self.mock_run(root,.001,steps=1);state=value['state']
            # Controlled fixture near cap: no expensive numerical work is replayed.
            last=copy.deepcopy(state.history_[-1])
            for iteration in range(302,1600):
                state.history_.append(dict(last,iteration=iteration))
            state.long_diagnostics=from_history(state.history_)
            state.long_history=[augment(dict(state.long_history[-1],iteration=1599),state.long_diagnostics)]
            save_model(state,root/'model.pkl','test')
            final=self.mock_run(root,.001)
            self.assertTrue(final['completed']);self.assertFalse(final['state'].converged)
            self.assertEqual(len(final['state'].history_),1600)
            major=unit(root/'analysis_checkpoints','test','ITER_1600')
            self.assertTrue(major.finished);self.assertEqual(len(major.history_),1600)
            repeated=self.mock_run(root,.001)
            self.assertEqual(len(repeated['state'].history_),1600)


if __name__=='__main__':unittest.main()
