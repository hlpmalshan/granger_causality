from src.utils.srh38_environment import configure
configure()
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.stats.edge_uq_validation import small_score_case
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.ssm.trfb38_basis import gaussian_basis,reconstruct_B
from src.ssm.intg38_model import make_model as baseline_model,M0
from src.ssm.spgp38_model import staged_model
from src.ssm.srh38_model import make_model,residual_with_A_uncertainty,Q_POLICY
from src.ssm.srh38_priors import precision_scales,row_prior
from src.ssm.bq38_moments import residual_covariance
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model


def fixture():
    old=small_score_case(T=55); rng=np.random.default_rng(380800)
    theta=rng.normal(0,.1,(3,2,4)); B=reconstruct_B(theta,gaussian_basis())
    u=rng.normal(size=(80,2))
    sim=generate_ssm_varx_p_data(old['A'],B,u,old['Q'],old['R'],C=old['C'],burn_in=25,random_seed=380801)
    return dict(old,B=B,Theta_true=theta,input_prehistory=u[5:25],
        **{key:sim[key] for key in ('u','x','y')},mask=np.any(old['A']!=0,axis=0)&~np.eye(3,dtype=bool))


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup); self.root=Path(self.temp.name)
        self.monitor=OptimizationMonitor(self.root/'off',enabled=False); self.data=fixture()
        self.cfg=dict(maximum_iterations=7,stage_caps=[1,1],Q_moment_policy=dict(policy=Q_POLICY),n_frequencies=16)
        self.anchor=baseline_model(self.data,M0,self.cfg,'Q_FIX_010',self.monitor)
        self.anchor.fit_latent(self.data['y'],self.data['u'],step_limit=2)
        # Algebraic fixture only: production checks use an actually converged
        # historical IND fit. This flag avoids a costly tiny-model EM study.
        self.anchor.converged_=True
        m=self.anchor.n_states; core=np.eye(m,dtype=bool); core[:,2]=True
        A=np.asarray(self.anchor.A_mean_matrices_).copy(); A[:,~core]=0
        alpha=self.anchor.alpha_mean_.copy(); alpha[~core]=np.nan
        self.support=dict(retained=core,sources=tuple(np.flatnonzero(row) for row in core),initial_A=A,initial_alpha=alpha)
        stats=self.anchor.smooth(self.data['y'],self.data['u'],self.anchor.A_mean_matrices_)['sufficient_statistics']
        self.normalization=precision_scales(stats['S_zz'],self.anchor.Q)

    def model(self,kappa=1.,initialization='IND_INIT_RESCUE'):
        return make_model(self.anchor,self.support,self.normalization,kappa,self.cfg,self.monitor,initialization=initialization)

    def test_three_prior_blocks_and_fixed_normalization(self):
        model=self.model(.5); P=model.prior_precision(1); m=model.n_states
        for j in range(m):
            g=np.arange(5)*m+j
            expected=1e-4*np.eye(5) if j==1 else model.alpha_mean_[1,j]*model.kernel_precision if model.core_mask_[1,j] else .5*model.rescue_d_[1,j]*np.eye(5)
            np.testing.assert_array_equal(P[np.ix_(g,g)],expected)
        diag=np.diag(self.normalization['S_zz']).reshape(5,m).mean(axis=0)
        np.testing.assert_allclose(self.normalization['d'],diag[None,:]/np.diag(self.anchor.Q)[:,None],rtol=1e-15)
        twice=precision_scales(self.normalization['S_zz'],self.anchor.Q/2)
        np.testing.assert_array_equal(twice['d'],2*self.normalization['d'])
        self.assertTrue(np.isnan(model.alpha_mean_[model.rescue_mask_]).all())
        with self.assertRaises(ValueError):
            row_prior(1,model.core_retained_,np.ones((m,m)),model.kernel_precision,model.rescue_d_,1.)

    def test_initialization_stages_and_full_covariance_Q(self):
        model=self.model(); rescue=model.rescue_mask_; precision=model.rescue_precision_.copy()
        np.testing.assert_array_equal(model.A_mean_matrices_,self.anchor.A_mean_matrices_)
        B=np.asarray(model.B_matrices).copy(); Q=model.Q.copy()
        model.fit_latent(self.data['y'],self.data['u'],step_limit=1)
        np.testing.assert_array_equal(model.B_matrices,B); np.testing.assert_array_equal(model.Q,Q)
        model.fit_latent(self.data['y'],self.data['u'],step_limit=1); np.testing.assert_array_equal(model.Q,Q)
        stats=model.smooth(self.data['y'],self.data['u'],model.A_mean_matrices_)['sufficient_statistics']
        model.fit_latent(self.data['y'],self.data['u'],step_limit=1)
        S,extra=residual_with_A_uncertainty(stats['raw_moments'],model._beta_means_,model.Theta_.reshape(3,-1),model.A_row_covariances_)
        expected=diagonal_shrinkage(S,54,'Q_FIX_010')['Q']; np.testing.assert_array_equal(model.Q,expected)
        self.assertTrue((extra>0).all()); self.assertTrue(np.isnan(model.alpha_mean_[rescue]).all())
        np.testing.assert_array_equal(precision,model.rescue_precision_)
        cov=model.A_row_covariances_[0]
        self.assertGreater(np.max(abs(cov-np.diag(np.diag(cov)))),1e-8)
        self.assertEqual([r['stage'] for r in model.history_],['A_ONLY','A_B','A_B_Q'])

    def test_cross_predictor_covariance_is_included_and_zero_cov_matches_old(self):
        model=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=2)
        stats=model.smooth(self.data['y'],self.data['u'],model.A_mean_matrices_)['sufficient_statistics']['raw_moments']
        S,extra=residual_with_A_uncertainty(stats,model._beta_means_,model.Theta_.reshape(3,-1),model.A_row_covariances_)
        diagonal_only=np.array([np.sum(np.diag(stats['S_XX'])*np.diag(c))/stats['N_eff'] for c in model.A_row_covariances_])
        self.assertGreater(np.linalg.norm(extra-diagonal_only),1e-6)
        old=residual_covariance(stats,model._beta_means_,model.Theta_.reshape(3,-1))
        zero,_=residual_with_A_uncertainty(stats,model._beta_means_,model.Theta_.reshape(3,-1),np.zeros_like(model.A_row_covariances_))
        np.testing.assert_array_equal(old,zero)
        np.testing.assert_allclose(np.diag(S-old),extra,atol=1e-15)

    def test_resume_and_zero_init_are_exact(self):
        full=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=4)
        partial=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=1)
        save_model(partial,self.root/'fit.pkl','fixed'); restored=load_model(self.root/'fit.pkl','fixed')
        restored.attach_monitor(self.monitor,'resume'); restored.fit_latent(self.data['y'],self.data['u'],step_limit=3)
        for name in ('A_mean_matrices_','A_row_covariances_','Theta_','Q','alpha_mean_','rescue_d_','rescue_precision_'):
            np.testing.assert_array_equal(getattr(full,name),getattr(restored,name))
        with self.assertRaises(ValueError):
            load_model(self.root/'fit.pkl','changed')
        zero=self.model(initialization='ZERO_INIT_RESCUE'); own=zero.core_retained_
        np.testing.assert_array_equal(np.asarray(zero.A_mean_matrices_)[:,~own],0.)
        np.testing.assert_array_equal(np.asarray(zero.A_mean_matrices_)[:,own],np.asarray(self.anchor.A_mean_matrices_)[:,own])
        np.testing.assert_array_equal(zero.Q,self.anchor.Q); np.testing.assert_array_equal(zero.Theta_,self.anchor.Theta_)

    def test_all_core_means_covariance_and_ARD_match_historical_solver(self):
        m=3; core=np.ones((m,m),bool)
        support=dict(retained=core,sources=tuple(np.arange(m) for _ in range(m)),
            initial_A=np.asarray(self.anchor.A_mean_matrices_),initial_alpha=self.anchor.alpha_mean_)
        soft=make_model(self.anchor,support,self.normalization,1.,self.cfg,self.monitor)
        hard=staged_model(self.anchor,support,.25,self.cfg,self.monitor)
        for stage in (0,1,2):
            # Stage C compares the identical A/Theta/ARD update before the
            # explicitly approved Q-uncertainty change can feed back.
            a,b=copy.deepcopy(soft),copy.deepcopy(hard); a.stage_index_=b.stage_index_=stage
            a.attach_monitor(self.monitor,'soft'); b.attach_monitor(self.monitor,'old')
            raw=a.smooth(self.data['y'],self.data['u'],a.A_mean_matrices_)['sufficient_statistics']
            a.regression_step(raw); b.regression_step(raw)
            for name in ('A_mean_matrices_','A_row_covariances_','Theta_','alpha_mean_'):
                np.testing.assert_allclose(getattr(a,name),getattr(b,name),rtol=2e-13,atol=2e-14)
            if stage<2:
                np.testing.assert_array_equal(a.Q,b.Q)
            else:
                self.assertTrue((np.diag(a.Q)>np.diag(b.Q)).all())


if __name__=='__main__':
    unittest.main()
