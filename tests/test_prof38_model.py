import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from test_geom38_map import example
from src.ssm.prof38_model import sweep,likelihood,nuisance_mask,assess
from src.ssm.align38_model import initial_distribution
from src.ssm.plik38_likelihood import features
from src.stats.prof38_jobs import Context,fit
from src.stats.prof38_support import unit,endpoint,name
from src.utils.geom38_cache import Memo
from src.ssm.end38_continuation import continue_endpoint, anderson_candidate
from unittest.mock import patch


class ModelTests(unittest.TestCase):
    def test_all_restricted_sweeps_preserve_complement_edge_and_aligned_ascent(self):
        data,param,layout=example();initial=initial_distribution(param,features(data));old=likelihood(data,param,initial)
        for level in (1,2,3):
            new,meta=sweep(data,param,initial,layout,level)
            mask=nuisance_mask(layout,level)
            np.testing.assert_array_equal(layout.pack(new)[~mask],layout.pack(param)[~mask])
            np.testing.assert_array_equal(new['A'][:,0,1],param['A'][:,0,1])
            self.assertGreaterEqual(meta['observed_loglik'],old-1e-8*max(1,abs(old)))
            self.assertEqual(meta['observed_loglik'],likelihood(data,new,initial))
        tiny=copy.deepcopy(param)
        self.assertFalse(assess(param,tiny,layout,old,old,param['A'][:,0,1],undamped=False)['passed'])

    def test_aligned_checkpoint_resume_is_exact_and_completed_maps_reused(self):
        data,param,layout=example();initial=initial_distribution(param,features(data))
        item=dict(endpoint(0.,'S0_IND'),target=0,source=1,T=len(data['y']))
        cfg=dict(acceleration_budget=8,profile_budgets={'1':200,'2':250,'3':400},center_budget=50)
        with tempfile.TemporaryDirectory() as tmp:
            roots=[Path(tmp)/label for label in ('full','resume')]
            for root in roots:
                unit(root,'test','DATA',lambda:dict(data=data,anchor=param))
                unit(root,'test','FIXED_INITIAL',lambda:initial)
                unit(root,'test','SEED_S0_a0',lambda:dict(param=param))
            expected=fit(roots[0],'test',cfg,item)
            def pause(message):
                if message.startswith('38R '):raise RuntimeError('controlled pause after atomic state commit')
            with self.assertRaisesRegex(RuntimeError,'controlled pause'):fit(roots[1],'test',cfg,item,progress=pause)
            actual=fit(roots[1],'test',cfg,item)
            for k in param:np.testing.assert_array_equal(actual['param'][k],expected['param'][k])
            self.assertEqual(actual['state'].history_,expected['state'].history_)
            self.assertEqual(actual['state'].used,actual['state'].map_evaluations+actual['state'].anderson_evaluations)
            repeated=fit(roots[1],'test',cfg,item)
            self.assertEqual(repeated['state'].history_,actual['state'].history_)
            with self.assertRaises(ValueError):fit(roots[1],'wrong_digest',cfg,item)
            ctx=Context(roots[1],'test',item,param);x=ctx.base[ctx.mask]
            before=ctx.evaluate(x)
            def no_compute():raise AssertionError('Repeated completed likelihood')
            self.assertEqual(ctx.memo.get('LL',[x],no_compute),before)

    def test_anderson_generation_rejection_caps_and_dedicated_verification(self):
        ll=lambda x:-float(np.sum((x-1)**2))
        def ordinary(x):
            y=.9*x+.1;return y,dict(observed_loglik=ll(y))
        def evaluate(x):return True,dict(observed_loglik=ll(x),model_evaluated=True)
        def assessment(x,y,a,b):
            r=float(np.linalg.norm(y-x)/(1+np.linalg.norm(x)))
            return dict(fixed_point_residual=r,passed=r<1e-5 and abs(b-a)/(1+abs(a))<1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            state=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,evaluate,assessment,root/'state.pkl','test',{},30,True)
            self.assertTrue(state.stationary);self.assertEqual(state.verification_streak,5)
            self.assertEqual(state.used,state.map_evaluations+state.anderson_evaluations)
            self.assertTrue(all(r['is_verification_sweep'] and not r['accelerated_proposal'] for r in state.history_[-5:]))
            settled=continue_endpoint(np.ones(3),0.,ordinary,evaluate,assessment,root/'settled.pkl','test',{},30,True)
            self.assertEqual(settled.used,6);self.assertTrue(settled.history_[0]['verification_trigger'])
            for charged in (False,True):
                def reject(x):return False,dict(reason='CONTROLLED_REJECTION',model_evaluated=charged)
                limited=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,reject,assessment,root/f'limit{charged}.pkl','test',{},8,True)
                self.assertEqual(limited.used,8);self.assertGreater(limited.rejected,0);self.assertFalse(limited.stationary)
                self.assertEqual(limited.anderson_evaluations>0,charged)
            with patch('src.ssm.end38_continuation.np.linalg.lstsq',side_effect=np.linalg.LinAlgError('test')):
                failed=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,evaluate,assessment,root/'failed.pkl','test',{},8,True)
            self.assertEqual(failed.memory,5);self.assertTrue(failed.memory_retry)
            x=np.zeros(3);y=.9*x+.1;z=.9*y+.1
            np.testing.assert_allclose(anderson_candidate([x,y],[y-x,z-y],z,z-y),np.ones(3),atol=1e-14)
            calls=0
            def occasionally_fail(*args):
                nonlocal calls
                calls+=1;return dict(fixed_point_residual=0.,passed=calls!=3)
            reset=continue_endpoint(np.ones(3),0.,ordinary,evaluate,occasionally_fail,root/'reset.pkl','test',{},20,True)
            self.assertEqual(reset.used,9);self.assertEqual(reset.verification_streak,5)


if __name__=='__main__':unittest.main()
