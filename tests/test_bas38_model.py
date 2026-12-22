import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from src.utils.bas38_environment import configure
configure()
from test_geom38_map import example
from src.ssm.align38_model import initial_distribution
from src.ssm.plik38_likelihood import features
from src.ssm.end38_continuation import continue_endpoint,anderson_candidate
from src.stats.bas38_support import unit,direct_job
from src.stats.bas38_jobs import fit
from src.stats.bas38_checkpoints import export_stationary,FIELDS
configure()


def verified_state(param):
    row=dict(is_verification_sweep=True,passed=True,undamped_ordinary=True,accelerated_proposal=False,
        fixed_point_residual=1e-6,A_change=1e-6,B_change=1e-6,Q_change=1e-6,
        relative_loglik_change=1e-9,tested_edge_constraint_error=0.,spectral_radius=.8,Q_min=.1)
    return SimpleNamespace(stationary=True,verification_streak=5,history_=[dict(row) for _ in range(5)],used=6)


class ModelTests(unittest.TestCase):
    def test_exact_resume_and_completed_maps_are_not_recomputed(self):
        data,param,layout=example();initial=initial_distribution(param,features(data))
        item=dict(direct_job(),target=0,source=1,T=len(data['y']),alpha=0.,budget=8)
        with tempfile.TemporaryDirectory() as tmp:
            roots=[Path(tmp)/label for label in ('full','resume')]
            for root in roots:
                unit(root,'test','DATA',lambda:dict(data=data,anchor=param))
                unit(root,'test','FIXED_INITIAL',lambda:initial)
                unit(root,'test','SEED_DIRECT_A1',lambda:dict(param=param))
            expected=fit(roots[0],'test',{},item)
            def pause(message):
                if message.startswith('38T '):raise RuntimeError('pause after atomic commit')
            with self.assertRaisesRegex(RuntimeError,'pause'):fit(roots[1],'test',{},item,progress=pause)
            actual=fit(roots[1],'test',{},item)
            for key in param:np.testing.assert_array_equal(actual['param'][key],expected['param'][key])
            self.assertEqual(actual['state'].history_,expected['state'].history_)
            with patch('src.stats.prof38_jobs.sweep',side_effect=AssertionError('Repeated map')),patch('src.stats.prof38_jobs.likelihood',side_effect=AssertionError('Repeated likelihood')):
                reused=fit(roots[1],'test',{},item)
            self.assertEqual(reused['state'].used,actual['state'].used)
            with self.assertRaises(ValueError):fit(roots[1],'changed',{},item)

    def test_anderson_fallback_budget_and_five_dedicated_sweeps(self):
        ll=lambda x:-float(np.sum((x-1)**2))
        def ordinary(x):
            y=.9*x+.1;return y,dict(observed_loglik=ll(y))
        def assess(x,y,a,b):
            r=float(np.linalg.norm(y-x)/(1+np.linalg.norm(x)))
            return dict(fixed_point_residual=r,passed=r<1e-5 and abs(b-a)/(1+abs(a))<1e-8)
        def evaluate(x):return True,dict(observed_loglik=ll(x),model_evaluated=True)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            actual=continue_endpoint(np.ones(2),0.,ordinary,evaluate,assess,root/'settled.pkl','test',{},20,True)
            self.assertEqual(actual.used,6);self.assertEqual(actual.verification_streak,5)
            self.assertTrue(actual.history_[0]['verification_trigger'])
            self.assertTrue(all(r['is_verification_sweep'] and not r['accelerated_proposal'] for r in actual.history_[-5:]))
            success=continue_endpoint(np.zeros(2),-2.,ordinary,evaluate,assess,root/'success.pkl','test',{},40,True)
            self.assertTrue(success.stationary);self.assertGreater(success.accepted,0)
            for evaluated in (False,True):
                def reject(x):return False,dict(reason='CONTROLLED_REJECTION',model_evaluated=evaluated)
                rejected=continue_endpoint(np.zeros(2),-2.,ordinary,reject,assess,root/f'reject{evaluated}.pkl','test',{},8,True)
                self.assertEqual(rejected.used,8);self.assertGreater(rejected.rejected,0)
                self.assertEqual(rejected.anderson_evaluations>0,evaluated)
            with patch('src.ssm.end38_continuation.np.linalg.lstsq',side_effect=np.linalg.LinAlgError('controlled')):
                failed=continue_endpoint(np.zeros(2),-2.,ordinary,evaluate,assess,root/'lstsq.pkl','test',{},8,True)
            self.assertEqual(failed.memory,5);self.assertTrue(failed.memory_retry)
            x=np.zeros(2);y=.9*x+.1;z=.9*y+.1
            np.testing.assert_allclose(anderson_candidate([x,y],[y-x,z-y],z,z-y),np.ones(2),atol=1e-14)
            calls=0
            def intermittent(*args):
                nonlocal calls
                calls+=1;return dict(fixed_point_residual=0.,passed=calls!=3)
            reset=continue_endpoint(np.ones(2),0.,ordinary,evaluate,intermittent,root/'reset.pkl','test',{},20,True)
            self.assertEqual(reset.used,9);self.assertEqual(reset.verification_streak,5)

    def test_stationary_export_requires_intact_five_sweep_evidence(self):
        param=dict(A=np.zeros((5,20,20)),Theta=np.zeros((20,1,4)),Q=np.eye(20))
        state=verified_state(param);initial=dict(mean=np.zeros(100),covariance=np.eye(100))
        value=dict(item=dict(alpha=.5,branch='HIGH'),state=state,param=param,
            summary=dict(stationary=True,observed_loglik=-100.,charged_evaluations=6))
        with tempfile.TemporaryDirectory() as tmp:
            path=export_stationary(tmp,'test','HIGH',.5,value,initial)
            self.assertTrue(Path(path).name=='alpha_0p50.npz')
            with np.load(path) as saved:self.assertEqual(saved['verification_values'].shape,(5,len(FIELDS)))
            self.assertEqual(path,export_stationary(tmp,'test','HIGH',.5,value,initial))
            state.verification_streak=4
            with self.assertRaises(ValueError):export_stationary(tmp,'test','LOW',.5,value,initial)
            self.assertFalse((Path(tmp)/'checkpoints/low/alpha_0p50.npz').exists())
            state.verification_streak=5;state.history_[-1]['accelerated_proposal']=True
            with self.assertRaises(ValueError):export_stationary(tmp,'test','LOW',.5,value,initial)
            value['summary']['stationary']=False
            self.assertIsNone(export_stationary(tmp,'test','LOW',.5,value,initial))


if __name__=='__main__':unittest.main()
