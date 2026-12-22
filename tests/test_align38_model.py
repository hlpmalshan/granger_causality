import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import copy
import unittest
import numpy as np
from test_geom38_map import example
from src.ssm.align38_model import evaluate,historical_posterior,initial_distribution,auxiliary,auxiliary_change,scores,score_directions
from src.ssm.plik38_likelihood import innovations,features,expectation
from src.ssm.plik38_profile import propose,packed,residual_energy


class ModelTests(unittest.TestCase):
    def test_exact_historical_likelihood_and_posterior_replay(self):
        data,param,layout=example();post=evaluate(data,param,smooth=True);original=historical_posterior(data,param)
        self.assertEqual(evaluate(data,param),innovations(data,param))
        for k in ('G','H','s','initial_mean','initial_variance'):np.testing.assert_array_equal(post[k],original[k])
        expected=expectation(data,param)
        for k in ('G','H','s'):np.testing.assert_array_equal(post[k],expected[k])

    def test_fisher_and_analytic_auxiliary_scores_all_directions(self):
        data,param,layout=example();x=layout.pack(param);post=historical_posterior(data,param);gradient=scores(param,post,layout)
        for label,v in score_directions(layout,param,3801600,6):
            for eps in (3e-4,1e-4,3e-5):
                ps=[layout.unpack(x+s*eps*v,param) for s in (-1,1)];a=[auxiliary_change(p,param,post) for p in ps]
                base=auxiliary(param,post)
                for candidate,change in zip(ps,a):
                    direct=auxiliary(candidate,post)
                    for part in ('init','trans','full'):self.assertAlmostEqual(change[part],direct[part]-base[part],places=9)
                fd=(innovations(data,ps[1])-innovations(data,ps[0]))/(2*eps)
                full=(a[1]['full']-a[0]['full'])/(2*eps)
                self.assertLessEqual(abs(fd-full)/(1+abs(fd)+abs(full)),1e-4)
                for part in ('init','trans','full'):
                    derivative=(a[1][part]-a[0][part])/(2*eps)
                    if eps<=1e-4:
                        self.assertLess(abs(derivative-gradient[part]@v)/(1+abs(derivative)+abs(gradient[part]@v)),1e-6)
                if label in ('target_A','other_A'):self.assertEqual(a[1]['init'],a[0]['init'])

    def test_transition_mstep_normal_equations(self):
        data,param,layout=example();post=historical_posterior(data,param)
        result=propose(post,param,0,1,param['A'][:,0,1],3);beta=packed(result)
        self.assertLess(np.linalg.norm((post['H'].T-beta@post['G'])[layout.mask]),1e-10)
        np.testing.assert_allclose(np.diag(result['Q']),residual_energy(post,beta),rtol=0,atol=1e-12)

    def test_small_variance_score_probes_keep_relative_steps(self):
        data,param,layout=example();param['Q']*=1e-3
        x=layout.pack(param);post=historical_posterior(data,param);gradient=scores(param,post,layout)
        panel=score_directions(layout,param,3801600,6)
        for label,v in (panel[0],panel[-1]):
            self.assertLessEqual(np.max(abs(v[layout.groups['Q']]/np.diag(param['Q']))),1.)
            for eps in (3e-4,1e-4,3e-5):
                ps=[layout.unpack(x+s*eps*v,param) for s in (-1,1)];a=[auxiliary_change(p,param,post) for p in ps]
                fd=(innovations(data,ps[1])-innovations(data,ps[0]))/(2*eps)
                full=(a[1]['full']-a[0]['full'])/(2*eps)
                self.assertLessEqual(abs(fd-full)/(1+abs(fd)+abs(full)),1e-4)
                if eps<=1e-4:self.assertLess(abs(full-gradient['full']@v)/(1+abs(full)+abs(gradient['full']@v)),1e-6)

    def test_fixed_initial_distribution_removes_all_parameter_dependence_at_t0(self):
        data,param,layout=example();one=dict(data,y=data['y'][:1],u=data['u'][:1]);phi=features(one)
        fixed=initial_distribution(param,phi);changed=copy.deepcopy(param)
        changed['A']*=.5;changed['Theta']*=2;changed['Q']*=2
        self.assertEqual(evaluate(one,param,fixed,False),evaluate(one,changed,fixed,False))
        self.assertNotEqual(evaluate(one,param,None,False),evaluate(one,changed,None,False))
        a=copy.deepcopy(param);a['A']*=.5
        np.testing.assert_array_equal(initial_distribution(a,phi)['mean'],fixed['mean'])
        np.testing.assert_array_equal(initial_distribution(a,phi)['covariance'],fixed['covariance'])

    def test_fixed_initial_no_jitter_em_is_monotone(self):
        data,param,layout=example();fixed=initial_distribution(param,features(data))
        edge=param['A'][:,0,1].copy()
        for _ in range(3):
            post=evaluate(data,param,fixed,False,True)
            param=propose(post,param,0,1,edge,3)
            self.assertGreaterEqual(evaluate(data,param,fixed,False),post['observed_loglik']-1e-8*max(1,abs(post['observed_loglik'])))


if __name__=='__main__':unittest.main()
