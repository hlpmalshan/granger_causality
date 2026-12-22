import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.utils.topo39_environment import configure
configure()
from test_geom38_map import example
from test_bas38_model import ModelTests as HistoricalCoreTests,verified_state
from src.ssm.topo39_predictor import predict
from src.ssm.geom38_map import Layout
from src.ssm.align38_model import initial_distribution
from src.ssm.plik38_likelihood import features
from src.stats.topo39_checkpoints import export_stationary
from src.stats.topo39_support import unit,job
from src.stats.topo39_jobs import fit
configure()


class InheritedCorrectorTests(HistoricalCoreTests):pass
del HistoricalCoreTests


class PredictorTests(unittest.TestCase):
    def value(self,alpha):
        return dict(param=dict(A=np.zeros((1,2,2)),Theta=np.zeros((2,1,4)),Q=np.eye(2)),
            summary=dict(branch='HIGH_FORWARD',alpha=alpha,stationary=True))

    def test_secant_formula_fallback_and_family_isolation(self):
        a,b=self.value(0.),self.value(.25);b['param']['Theta'][:]=.1
        p,r=predict(b,a,.5,np.array([.01]),np.array([.02]),0,1)
        np.testing.assert_allclose(p['Theta'],.2);np.testing.assert_array_equal(p['A'][:,0,1],np.array([.02]))
        self.assertEqual(r['predictor'],'SECANT')
        a['param']['A'][0]=.1*np.eye(2);b['param']['A'][0]=.6*np.eye(2)
        p,r=predict(b,a,.5,np.array([0.]),np.array([0.]),0,1)
        self.assertTrue(r['predictor_fallback']);self.assertTrue(r['initial_constraints_valid'])
        np.testing.assert_array_equal(p['A'],b['param']['A'])
        a['summary']['branch']='LOW_38T'
        with self.assertRaisesRegex(ValueError,'Cross-family'):predict(b,a,.5,np.zeros(1),np.zeros(1),0,1)

    def test_new_corrector_exact_resume_with_predictor_identity(self):
        data,param,layout=example();initial=initial_distribution(param,features(data))
        item=dict(job('HIGH_FORWARD','GLOBAL',0.,'seed',None,1,8,'TEST'),target=0,source=1,T=len(data['y']))
        with tempfile.TemporaryDirectory() as tmp:
            roots=[Path(tmp)/s for s in ('full','resume')]
            for root in roots:
                unit(root,'test','DATA',lambda:dict(data=data,anchor=param));unit(root,'test','FIXED_INITIAL',lambda:initial)
                unit(root,'test','seed',lambda:dict(param=param,summary=dict(branch='HIGH_FORWARD',alpha=-.1,stationary=True)))
            expected=fit(roots[0],'test',{},item)
            def pause(message):
                if message.startswith('39A '):raise RuntimeError('pause after commit')
            with self.assertRaisesRegex(RuntimeError,'pause'):fit(roots[1],'test',{},item,progress=pause)
            actual=fit(roots[1],'test',{},item)
            self.assertEqual(expected['state'].history_,actual['state'].history_)
            for key in param:np.testing.assert_array_equal(expected['param'][key],actual['param'][key])
            with self.assertRaises(ValueError):fit(roots[1],'changed',{},item)

    def test_fractional_exports_and_outward_return_are_distinct(self):
        param=dict(A=np.zeros((5,20,20)),Theta=np.zeros((20,1,4)),Q=np.eye(20));state=verified_state(param)
        initial=dict(mean=np.zeros(100),covariance=np.eye(100));value=dict(item=dict(phase='OUT'),param=param,state=state,
            summary=dict(stationary=True,observed_loglik=-100.,charged_evaluations=6))
        with tempfile.TemporaryDirectory() as tmp:
            first=export_stationary(tmp,'test','LOCAL_TRUTH_LOWER',.03125,value,initial)
            self.assertEqual(Path(first).name,'alpha_0p03125.npz')
            value['item']['phase']='RETURN';second=export_stationary(tmp,'test','LOCAL_TRUTH_LOWER',.03125,value,initial)
            self.assertNotEqual(first,second)
            state.verification_streak=4
            with self.assertRaises(ValueError):export_stationary(tmp,'test','HIGH_FORWARD',.3125,value,initial)


if __name__=='__main__':unittest.main()
