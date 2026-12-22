"""38A mathematical moments, frozen C00 equivalence and nuisance-state restart."""
from src.utils.bq38_environment import configure
configure()
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src.ssm.bq38_moments import posterior_moments,centered_statistics,update_B,residual_diagonal,residual_covariance
from src.ssm.bq38_model import make_model
from src.ssm.tempered_refit import make_model as historical_model
from src.stats.scale84_smoke import tiny_data
from src.stats.scale84_support import frozen_inputs,SCREEN_SHA
from src.ssm.tempered_screen import frozen_screen_scores,make_support
from src.utils.prod84_monitor import ProductionMonitor
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model
configure()


class MomentTests(unittest.TestCase):
    def test_posterior_statistics_and_residuals_match_direct_ensemble_expectations(self):
        rng=np.random.default_rng(3881900)
        draws=rng.normal(size=(11,7,4))
        means=draws.mean(axis=0)
        centered=draws-means
        covs=np.einsum('ntd,nte->tde',centered,centered)/len(draws)
        lag=np.zeros((7,2,4))
        lag[1:]=np.einsum('ntm,ntd->tmd',centered[:,1:,:2],centered[:,:-1])/len(draws)
        raw={'smoother':dict(x_smooth=means,P_smooth=covs,P_lag_one=lag)}
        u=rng.normal(size=(7,1))
        moments=posterior_moments(raw,u,3,2)
        U=moments['U'][1:]
        X,x=draws[:,:-1],draws[:,1:,:2]
        expected=dict(S_XX=np.einsum('ntd,nte->de',X,X)/len(draws),
            S_Xx=np.einsum('ntd,ntm->dm',X,x)/len(draws),
            S_xx=np.einsum('ntm,ntk->mk',x,x)/len(draws),
            S_XU=np.einsum('ntd,tu->du',X,U)/len(draws),
            S_Ux=np.einsum('tu,ntm->um',U,x)/len(draws),S_UU=U.T@U)
        for key,value in expected.items():
            np.testing.assert_allclose(moments[key],value,rtol=1e-13,atol=1e-13)
        self.assertEqual(moments['N_eff'],6)
        A,B=rng.normal(size=(2,4)),rng.normal(size=(2,3))
        residual=x-X@A.T-U@B.T
        expected_cov=np.einsum('ntm,ntk->mk',residual,residual)/(len(draws)*6)
        np.testing.assert_allclose(residual_covariance(moments,A,B),expected_cov,rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(residual_diagonal(moments,A,B),np.diag(expected_cov),rtol=1e-13,atol=1e-13)
        self.assertGreater(np.linalg.norm(expected_cov-(residual.mean(axis=0).T@residual.mean(axis=0))/6),1.)

    def test_B_conditional_least_squares_and_only_machine_ridge(self):
        rng=np.random.default_rng(3881901)
        X,U=rng.normal(size=(30,4)),rng.normal(size=(30,3))
        A,B=rng.normal(size=(2,4)),rng.normal(size=(2,3))
        x=X@A.T+U@B.T
        moments=dict(S_UU=U.T@U,S_Ux=U.T@x,S_XU=X.T@U)
        estimated,condition,epsilon=update_B(moments,A)
        np.testing.assert_allclose(estimated,B,rtol=1e-13,atol=1e-13)
        self.assertEqual(epsilon,0.)
        self.assertTrue(np.isfinite(condition))
        U[:,1]=U[:,0]
        moments=dict(S_UU=U.T@U,S_Ux=U.T@x,S_XU=X.T@U)
        estimated,_,epsilon=update_B(moments,A)
        self.assertEqual(epsilon,1e-10*np.trace(moments['S_UU'])/3)
        self.assertTrue(np.all(np.isfinite(estimated)))


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.monitor=ProductionMonitor(self.root/'disabled',enabled=False)
        self.data=tiny_data()
        old,rule,_,selected=frozen_inputs()
        self.old={**old,'maximum_iterations':3}
        self.config={**self.old,'kernel_matrix':selected['core_kernel']}
        import json
        self.rule=json.loads(rule.read_text())

    def test_C00_all_three_methods_bitwise_match_37G(self):
        old=historical_model(self.data,'IND-DENSE',self.old).fit_latent(self.data['y'],self.data['u'])
        new=make_model(self.data,'IND-DENSE','BKNOWN_QKNOWN',self.config,self.monitor).fit_latent(self.data['y'],self.data['u'])
        for key in ('A_mean_matrices_','alpha_mean_','smoothed_state_mean_','filtered_state_mean_','A_row_covariances_'):
            np.testing.assert_array_equal(getattr(old,key),getattr(new,key))
        raw=old.smooth(self.data['y'],self.data['u'],old.A_mean_matrices_)
        stats=old._compute_posterior_sufficient_statistics(raw,self.data['u'])
        values=frozen_screen_scores(old.alpha_mean_,stats['S_zz'],stats['S_zx'])
        support=make_support(old.alpha_mean_,np.asarray(old.A_mean_matrices_),values,self.rule,SCREEN_SHA)
        for method in ('IND-HARD-REFIT','G2_TDC_025'):
            old_method='G0_IDENTITY' if method=='IND-HARD-REFIT' else method
            a=historical_model(self.data,old_method,self.old,support=support,coarse_sources=support['sources'])
            b=make_model(self.data,method,'BKNOWN_QKNOWN',self.config,self.monitor,support)
            a.fit_latent(self.data['y'],self.data['u'])
            b.fit_latent(self.data['y'],self.data['u'])
            for key in ('A_mean_matrices_','alpha_mean_','smoothed_state_mean_','A_row_covariances_'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            self.assertEqual(a.n_iter_,b.n_iter_)
            self.assertEqual(a.converged_,b.converged_)

    def test_estimated_parameters_start_without_truth_and_known_parameters_stay_exact(self):
        for cell in ('BEST_QKNOWN','BKNOWN_QEST','BEST_QEST'):
            model=make_model(self.data,'IND-DENSE',cell,self.config,self.monitor)
            expected_B=np.zeros_like(self.data['B']) if cell.startswith('BEST_') else self.data['B']
            np.testing.assert_array_equal(model.B_matrices,expected_B)
            np.testing.assert_array_equal(model.Q,.5*np.eye(10))
            model.fit_latent(self.data['y'],self.data['u'])
            if not model.estimate_B_:
                np.testing.assert_array_equal(model.B_matrices,self.data['B'])
            if not model.estimate_Q_:
                np.testing.assert_array_equal(model.Q,self.data['Q'])
            self.assertTrue(np.all(np.diag(model.Q)>0))
            np.testing.assert_array_equal(model.Q,np.diag(np.diag(model.Q)))
        changed=copy.deepcopy(self.data)
        changed['B']=np.asarray(changed['B'])*1e4
        changed['Q']=4*np.eye(10)
        a=make_model(self.data,'IND-DENSE','BEST_QEST',self.config,self.monitor).fit_latent(self.data['y'],self.data['u'])
        b=make_model(changed,'IND-DENSE','BEST_QEST',self.config,self.monitor).fit_latent(changed['y'],changed['u'])
        for key in ('A_mean_matrices_','alpha_mean_','B_matrices','Q'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))

    def test_Q_is_row_specific_in_A_update(self):
        model=make_model(self.data,'IND-DENSE','BEST_QEST',self.config,self.monitor)
        model.initialize_regression()
        stats=model._compute_posterior_sufficient_statistics(model.smooth(self.data['y'],self.data['u'],model._initial_A()),self.data['u'])
        model.Q=np.diag(np.linspace(.2,1.1,10))
        model._update_q_A(stats)
        for i in (0,9):
            prior=np.tile(np.nan_to_num(model.alpha_mean_[i],nan=model.diagonal_prior_precision),5)
            precision=stats['S_zz']/model.Q[i,i]+np.diag(prior)+model.posterior_jitter*np.eye(50)
            expected=np.linalg.solve(precision,stats['S_zx'][:,i]/model.Q[i,i])
            np.testing.assert_allclose(model._beta_means_[i],expected,rtol=1e-11,atol=1e-12)

    def test_nuisance_checkpoint_restart_is_bitwise_identical(self):
        config={**self.config,'maximum_iterations':8}
        full=make_model(self.data,'IND-DENSE','BEST_QEST',config,self.monitor).fit_latent(self.data['y'],self.data['u'])
        partial=make_model(self.data,'IND-DENSE','BEST_QEST',{**config,'maximum_iterations':3},self.monitor)
        partial.fit_latent(self.data['y'],self.data['u'])
        path=self.root/'model.pkl'
        save_model(partial,path,'frozen-fixture')
        resumed=load_model(path,'frozen-fixture')
        self.assertFalse(any(k.startswith('_bq38_cache_') for k in resumed.__dict__))
        resumed.attach_monitor(self.monitor,'IND_DENSE')
        resumed.max_iter=8
        resumed.fit_latent(self.data['y'],self.data['u'])
        for key in ('A_mean_matrices_','alpha_mean_','B_matrices','Q','smoothed_state_mean_'):
            np.testing.assert_array_equal(getattr(full,key),getattr(resumed,key))

    def test_projection_occurs_after_B_and_Q_and_Q_has_only_lower_floor(self):
        model=make_model(self.data,'IND-DENSE','BEST_QEST',self.config,self.monitor)
        model.initialize_regression()
        stats=model._compute_posterior_sufficient_statistics(model.smooth(self.data['y'],self.data['u'],model._initial_A()),self.data['u'])
        original=model._update_q_A
        def unstable(values):
            original(values)
            A=np.zeros((5,10,10)); A[0]=1.2*np.eye(10)
            model.A_mean_matrices_=list(A)
            model._beta_means_=np.hstack(A)
        model._update_q_A=unstable
        received=[]
        from src.ssm.bq38_moments import update_B as solve_B
        def record_B(raw,A):
            received.append(A.copy())
            return solve_B(raw,A)
        def record_Q(raw,A,B):
            received.append(A.copy())
            return np.r_[-1.,25.,np.full(8,.5)]
        with patch('src.ssm.bq38_model.update_B',side_effect=record_B),patch('src.ssm.bq38_model.residual_diagonal',side_effect=record_Q):
            row=model.regression_step(stats)
        for A in received:
            np.testing.assert_array_equal(A[:,:10],1.2*np.eye(10))
        self.assertTrue(row['stability_projection'])
        self.assertEqual(model.Q[0,0],1e-8)
        self.assertEqual(model.Q[1,1],25.)
        self.assertEqual(row['Q_floor_count'],1)
        self.assertEqual(row['N_eff'],len(self.data['u'])-1)


if __name__=='__main__':
    unittest.main()
