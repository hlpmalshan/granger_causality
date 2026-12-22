from src.utils.ridge38_environment import configure,native
configure()
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from test_dntk38_pipeline import controlled
from test_ridge38_metrics import history,defaults
from src.ssm.plik38_likelihood import innovations
from src.ssm.plik38_profile import optimize
from src.ssm.ridge38_continuation import continue_fit,CONFIRMED
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model


def seed_for(param,ll=0.):
    h=history(increment=0.)
    for row in h:row['observed_loglik']=ll;row['previous_observed_loglik']=ll
    return SimpleNamespace(identity={'original':True},param=copy.deepcopy(param),observed_loglik=ll,
        best_param=copy.deepcopy(param),best_ll=ll,history_=h,fit_wall_seconds_=0.,fit_CPU_seconds_=0.,
        consecutive=0,finished=True,converged=False,status='L3_MAXITER_REACHED')


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,*_=controlled();configure()
        cls.param=dict(A=cls.data['A']*.8,Theta=cls.data['Theta_true']*.8,Q=cls.data['Q']*1.1)
        cls.seed=seed_for(cls.param,innovations(cls.data,cls.param))
        cls.item=dict(edge_kind='MISSED',alpha=0.,start_label='S0_IND',target=0,source=1)

    def test_exact_original_38M_steps_and_deterministic_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=native(tmp);cfg=dict(defaults(),max_total_iterations=103)
            original=copy.deepcopy(self.seed);original.finished=False;original.status=None
            save_model(original,root/'reference.pkl','reference')
            expected=optimize(self.data,self.param,0,1,self.param['A'][:,0,1],3,
                              dict(profile_max_iterations=103),root/'reference.pkl','reference',original.identity)
            identity=dict(source='same_saved100')
            result=continue_fit(self.data,self.seed,self.item,cfg,root/'new'/'model.pkl','new',identity)
            np.testing.assert_allclose(result['state'].param['A'],expected['param']['A'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(result['state'].param['Theta'],expected['param']['Theta'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(result['state'].param['Q'],expected['param']['Q'],rtol=0,atol=1e-12)
            self.assertEqual(result['state'].history_,expected['history'])
            original_bytes=copy.deepcopy(self.seed.param)
            def stop(message):
                if '102/' in message:raise RuntimeError('safe interruption')
            with self.assertRaisesRegex(RuntimeError,'safe interruption'):
                continue_fit(self.data,self.seed,self.item,cfg,root/'resumed'/'model.pkl','resume',identity,progress=stop)
            self.assertEqual(len(load_model(root/'resumed'/'model.pkl','resume').history_),101)
            resumed=continue_fit(self.data,self.seed,self.item,cfg,root/'resumed'/'model.pkl','resume',identity)
            self.assertEqual(resumed['state'].history_,result['state'].history_)
            for k in self.param:np.testing.assert_array_equal(self.seed.param[k],original_bytes[k])
            with self.assertRaisesRegex(ValueError,'identity changed'):
                continue_fit(self.data,self.seed,self.item,cfg,root/'resumed'/'model.pkl','resume',{'changed':True})

    def test_plateau_cannot_stop_before_150_or_claim_strict_convergence(self):
        param=dict(A=np.zeros((1,2,2)),Theta=np.zeros((2,1,4)),Q=np.eye(2))
        seed=seed_for(param);data=dict(u=np.zeros((10,1)),input_prehistory=np.zeros((20,1)),y=np.zeros((10,2)))
        def propose(stats,p,*args):
            q=copy.deepcopy(p);q['Theta']+=.001;return q
        with tempfile.TemporaryDirectory() as tmp:
            with (patch('src.ssm.ridge38_continuation.innovations',return_value=0.),
                  patch('src.ssm.ridge38_continuation.expectation',return_value=dict(observed_loglik=0.)),
                  patch('src.ssm.ridge38_continuation.propose',side_effect=propose)):
                value=continue_fit(data,seed,self.item,defaults(),native(tmp)/'model.pkl','test',{})
        self.assertEqual(value['n_iterations'],150)
        self.assertEqual(value['status'],CONFIRMED)
        self.assertFalse(value['strict_converged'])
        self.assertEqual(len(value['state'].recent_params),11)

    def test_original_convergence_may_stop_before_50_extra_steps(self):
        param=dict(A=np.zeros((1,2,2)),Theta=np.zeros((2,1,4)),Q=np.eye(2))
        seed=seed_for(param);data=dict(u=np.zeros((10,1)),input_prehistory=np.zeros((20,1)),y=np.zeros((10,2)))
        with tempfile.TemporaryDirectory() as tmp:
            with (patch('src.ssm.ridge38_continuation.innovations',return_value=0.),
                  patch('src.ssm.ridge38_continuation.expectation',return_value=dict(observed_loglik=0.)),
                  patch('src.ssm.ridge38_continuation.propose',return_value=param)):
                value=continue_fit(data,seed,self.item,defaults(),native(tmp)/'model.pkl','test',{})
        self.assertEqual(value['n_iterations'],103)
        self.assertTrue(value['strict_converged'])


if __name__=='__main__':unittest.main()
