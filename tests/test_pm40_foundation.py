from src.utils.pm40_environment import configure
configure()
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.ssm.pm40_moments import from_smoother,recurrent_statistics
from src.ssm.pm40_initialization import initializations,for_stage
from src.ssm.pm40_iteration import iterate,stable_step


class MomentTests(unittest.TestCase):
    def test_posterior_covariances_and_lag_covariances_against_ensemble(self):
        rng=np.random.default_rng(400100);draws=rng.normal(size=(30,11,10));means=draws.mean(axis=0);centered=draws-means
        cov=np.einsum('ntd,nte->tde',centered,centered)/len(draws)
        lag=np.zeros((11,2,10));lag[1:]=np.einsum('ntm,ntd->tmd',centered[:,1:,:2],centered[:,:-1])/len(draws)
        phi=rng.normal(size=(11,4));theta=rng.normal(size=(2,1,4))
        raw=dict(smoother=dict(x_smooth=means,P_smooth=cov,P_lag_one=lag),log_likelihood=-1.)
        post=from_smoother(raw,phi,2);G,H=recurrent_statistics(post['moments'],theta)
        X=draws[:,:-1];residual=draws[:,1:,:2]-phi[1:]@theta.reshape(2,4).T
        np.testing.assert_allclose(G,np.einsum('ntd,nte->de',X,X)/len(draws),rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(H,np.einsum('ntm,ntd->md',residual,X)/len(draws),rtol=1e-13,atol=1e-13)
        self.assertGreater(np.linalg.norm(G-means[:-1].T@means[:-1]),1.)

    def test_controlled_initializations_and_stage_oracles(self):
        a,records=initializations();b,_=initializations()
        for x,y,r in zip(a,b,records):
            np.testing.assert_array_equal(x['A'],y['A']);self.assertLess(r['spectral_radius'],.95)
        for r in records[1:]:self.assertAlmostEqual(r['actual_relative_perturbation'],.05)
        oracle=dict(Theta=np.ones((20,1,4)),Q=np.eye(20))
        for start in range(3):
            known=for_stage(a,'I',start,oracle);estimated=for_stage(a,'II',start)
            np.testing.assert_array_equal(known['A'],estimated['A']);np.testing.assert_array_equal(known['Theta'],oracle['Theta'])
            self.assertFalse(np.any(estimated['Theta']));np.testing.assert_array_equal(estimated['Q'],.5*np.eye(20))


class ScheduleTests(unittest.TestCase):
    cfg=dict(maximum_sweeps={'I':2,'II':2},eta=dict(A=1.,B=.25,C=.25,D=.25),minimum_relative_step=1/64,
        nuisance_period=dict(A=1,B=4,C=4,D=1))
    def test_each_row_refresh_nuisance_boundary_and_exact_resume(self):
        initial=initializations(p=5,m=2)[0][0];spec=dict(stage='II',arm='D',start=0)
        def callbacks(log):
            def smoother(observed,param,guard):
                log.append(('smooth',param['A'].copy(),param['Theta'].copy()))
                return dict(moments={},state_mean=np.zeros((3,2)),observed_loglik=-1.)
            def candidate(param,moments,target,arm,guard):
                log.append(('row',target,param['Theta'].copy()));A=param['A'].copy();A[0,target,target]+=.001
                return A,{}
            def nuisance(moments,param):
                log.append(('nuisance',));return dict(param,Theta=param['Theta']+.001),{}
            return candidate,smoother,nuisance
        with tempfile.TemporaryDirectory() as tmp:
            full_log=[];part_log=[];path=Path(tmp)
            full=iterate({},initial,spec,self.cfg,path/'full.pkl','test',*callbacks(full_log))
            def pause(message):
                if 'sweep 0 row 1' in message:raise RuntimeError('controlled row pause')
            with self.assertRaisesRegex(RuntimeError,'controlled row pause'):
                iterate({},initial,spec,self.cfg,path/'part.pkl','test',*callbacks(part_log),progress=pause)
            resumed=iterate({},initial,spec,self.cfg,path/'part.pkl','test',*callbacks(part_log))
            self.assertEqual(full.history_,resumed.history_);self.assertEqual(full.updates,resumed.updates)
            for k in initial:np.testing.assert_array_equal(full.param[k],resumed.param[k])
            self.assertEqual([r[0] for r in full_log],[r[0] for r in part_log])
            self.assertEqual(full.smoother_calls,7)
            self.assertEqual([r['after_rows'] for r in full.nuisance_trace],[2,2])
            for r in full.updates:self.assertEqual(r['posterior_call_after'],r['posterior_call_before']+1)
            expected=['smooth','row','smooth','row','smooth','nuisance','smooth','row','smooth','row','smooth','nuisance','smooth']
            self.assertEqual([r[0] for r in full_log],expected)
            with self.assertRaises(ValueError):iterate({},initial,dict(spec,start=1),self.cfg,path/'part.pkl','test',*callbacks([]))

    def test_stability_fraction_backtracks_and_rejects_without_clipping(self):
        current=np.zeros((5,2,2));candidate=current.copy();candidate[0]=2*np.eye(2)
        actual,row=stable_step(current,candidate,1.,1/64)
        self.assertTrue(row['accepted']);self.assertLess(row['eta'],1.)
        np.testing.assert_array_equal(actual,current+row['eta']*(candidate-current))
        candidate[0]=10000*np.eye(2);actual,row=stable_step(current,candidate,1.,1/64)
        self.assertFalse(row['accepted']);np.testing.assert_array_equal(actual,current)


if __name__=='__main__':unittest.main()
