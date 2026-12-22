import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.ssm.geom38_anderson import accelerate
from src.stats.geom38_numerics import eigenmodes,implicit_response,overlap
from src.stats.geom38_profile import complete_curvature,curvature
from src.ssm.plik38_profile import complete_profile
from test_geom38_map import example


CFG=dict(krylov_products=500,direction_seed=3801600,eigen_residual=1e-5,gmres_error=1e-6)


class NumericalTests(unittest.TestCase):
    def test_local_profile_spot_check_accepts_exact_response_and_rejects_wrong_path(self):
        data,param,layout=example();x0=layout.pack(param);s=np.zeros_like(x0);s[0]=1.
        alpha=.5
        def evaluate(x,a):
            residual=x-x0-(a-alpha)*s
            return dict(valid=True,observed_loglik=-100.-.5*(4*(a-alpha)**2+residual@residual))
        def reoptimize(x,a,level):
            optimum=x0+(a-alpha)*s
            return optimum,dict(observed_loglik=evaluate(optimum,a)['observed_loglik'])
        cfg=dict(curvature_steps=[.005,.01,.02],curvature_agreement=.1,spot_sweeps=20,spot_gain_fraction=.05)
        fixed=param['A'][:,0,1]
        result=curvature(data,param,layout,fixed,np.zeros_like(fixed),alpha,s,evaluate,reoptimize,cfg,5,True)
        self.assertTrue(result['reliable']);self.assertAlmostEqual(result['estimate'],4.,places=7)
        failed=curvature(data,param,layout,fixed,np.zeros_like(fixed),alpha,np.zeros_like(s),evaluate,reoptimize,cfg,5,True)
        self.assertFalse(failed['reliable']);self.assertEqual(failed['reason'],'LINEAR_PROFILE_RESPONSE_INADEQUATE')

    def test_analytic_complete_profile_curvature(self):
        data,param,layout=example();anchor=data['A']*.8
        anchor[:,0,1]=data['A'][:,0,1]-.03
        for alpha in (0.,1.):
            result=complete_curvature(data,0,1,anchor,alpha);eps=1e-3
            direction=data['A'][:,0,1]-anchor[:,0,1]
            ll=[complete_profile(data,0,1,anchor[:,0,1]+(alpha+s*eps)*direction)['observed_loglik'] for s in (-1,0,1)]
            fd=-(ll[0]-2*ll[1]+ll[2])/eps**2
            self.assertAlmostEqual(result['curvature'],fd,delta=1e-5)

    def test_matrix_free_spectrum_response_and_similarity(self):
        diagonal=np.linspace(.1,.999,20);scale=np.linspace(1,3,20)
        result=eigenmodes(lambda v:diagonal*v,len(diagonal),CFG)
        self.assertTrue(result['complete']);self.assertAlmostEqual(result['estimated_spectral_radius'],.999,places=6)
        g=np.ones(20);sol=implicit_response(lambda v:diagonal*v,g,CFG)
        self.assertTrue(sol['passed']);np.testing.assert_allclose(sol['solution'],g/(1-diagonal),rtol=1e-5)
        similar=eigenmodes(lambda v:(diagonal*(v*scale))/scale,len(diagonal),CFG)
        np.testing.assert_allclose(np.sort(abs(result['values'])),np.sort(abs(similar['values'])),atol=1e-7)
        failed=implicit_response(lambda v:v,g,dict(CFG,krylov_products=5))
        self.assertFalse(failed['passed'])
        self.assertAlmostEqual(overlap(np.array([1,1j]),np.array([1.,0.])),1.)

    def test_anderson_safeguard_budget_verification_and_resume(self):
        ll=lambda x:-float(np.sum((x-1)**2))
        def ordinary(x):
            y=.9*x+.1;return y,dict(observed_loglik=ll(y))
        def evaluate(x):return True,dict(observed_loglik=ll(x))
        def assess(x,y,a,b):
            r=np.linalg.norm(y-x)/(1+np.linalg.norm(x));return dict(fixed_point_residual=r,passed=r<1e-5 and abs(b-a)/(1+abs(a))<1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);args=(np.zeros(3),ll(np.zeros(3)),ordinary,evaluate,assess)
            result=accelerate(*args,root/'full.pkl','test',{},30)
            self.assertTrue(result.stationary);self.assertEqual(result.verification_streak,5)
            self.assertLessEqual(result.used,30);self.assertEqual(result.used,result.map_evaluations+result.proposals)
            self.assertTrue(all(r['observed_loglik']>=r['ordinary_loglik']-1e-8*max(1,abs(r['ordinary_loglik'])) for r in result.history_))
            def stop(message):raise RuntimeError('pause')
            with self.assertRaisesRegex(RuntimeError,'pause'):accelerate(*args,root/'resume.pkl','test',{},30,progress=stop)
            resumed=accelerate(*args,root/'resume.pkl','test',{},30)
            np.testing.assert_array_equal(resumed.x,result.x);self.assertEqual(resumed.history_,result.history_)
            limited=accelerate(*args,root/'limit.pkl','test',{},3)
            self.assertFalse(limited.stationary);self.assertEqual(limited.used,3)
            def reject(x):return False,dict(reason='INVALID_TEST_CANDIDATE')
            rejected=accelerate(args[0],args[1],ordinary,reject,assess,root/'reject.pkl','test',{},10)
            self.assertEqual(rejected.accepted,0);self.assertGreater(rejected.rejected,0)
            self.assertEqual(rejected.used,rejected.map_evaluations+rejected.proposals)


if __name__=='__main__':unittest.main()
