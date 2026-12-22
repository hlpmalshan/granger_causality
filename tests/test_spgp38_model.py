from src.utils.spgp38_environment import configure
configure()
import tempfile
from pathlib import Path
import copy
import unittest
import numpy as np
from src.stats.scale84_smoke import tiny_data
from src.ssm.intg38_model import make_model,M0
from src.ssm.spgp38_model import staged_model,kernel
from src.ssm.tempered_screen import frozen_screen_scores,make_support
from src.stats.spgp38_coverage import coverage
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model


class StagedTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.monitor=OptimizationMonitor(self.root/'off',enabled=False)
        self.data=tiny_data(); self.cfg=dict(maximum_iterations=8,kernel_matrix=np.eye(5).tolist(),stage_caps=[1,1])
        self.anchor=make_model(self.data,M0,self.cfg,'Q_FIX_010',self.monitor)
        self.anchor.fit_latent(self.data['y'],self.data['u'],step_limit=2); self.anchor.converged_=True
        m=self.anchor.n_states; retained=np.eye(m,dtype=bool)
        retained[:,0]=True
        sources=tuple(np.flatnonzero(row) for row in retained)
        A=np.asarray(self.anchor.A_mean_matrices_).copy(); A[:,~retained]=0
        alpha=self.anchor.alpha_mean_.copy(); alpha[~retained]=np.nan
        self.support=dict(sources=sources,retained=retained,initial_A=A,initial_alpha=alpha)

    def model(self):
        return staged_model(self.anchor,self.support,.5,self.cfg,self.monitor)

    def test_stages_hold_parameters_and_preserve_hard_support(self):
        model=self.model(); B=np.asarray(model.B_matrices).copy(); Q=model.Q.copy()
        model.fit_latent(self.data['y'],self.data['u'],step_limit=1)
        self.assertEqual(model.history_[-1]['stage'],'A_ONLY')
        np.testing.assert_array_equal(model.B_matrices,B); np.testing.assert_array_equal(model.Q,Q)
        model.fit_latent(self.data['y'],self.data['u'],step_limit=1)
        self.assertEqual(model.history_[-1]['stage'],'A_B'); np.testing.assert_array_equal(model.Q,Q)
        model.fit_latent(self.data['y'],self.data['u'],step_limit=1)
        self.assertEqual(model.history_[-1]['stage'],'A_B_Q')
        np.testing.assert_array_equal(np.asarray(model.A_mean_matrices_)[:,~model.retained_],0.)
        self.assertEqual(model.history_[-1]['N_eff'],len(self.data['y'])-1)

    def test_resume_at_stage_boundary_is_exact(self):
        full=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=4)
        partial=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=1)
        save_model(partial,self.root/'fit.pkl','fixed'); resumed=load_model(self.root/'fit.pkl','fixed')
        resumed.attach_monitor(self.monitor,'resume'); resumed.fit_latent(self.data['y'],self.data['u'],step_limit=3)
        for field in ('A_mean_matrices_','A_row_covariances_','alpha_mean_','Theta_','Q','smoothed_state_mean_'):
            np.testing.assert_array_equal(getattr(full,field),getattr(resumed,field))
        self.assertEqual([r['stage'] for r in full.history_],[r['stage'] for r in resumed.history_])

    def test_stage_C_matches_historical_joint_solver(self):
        from src.ssm.trfb38_model import TRFMixin
        model=self.model(); model.stage_index_=2
        other=copy.deepcopy(model); other.attach_monitor(self.monitor,'reference')
        raw=model.smooth(self.data['y'],self.data['u'],model.A_mean_matrices_)
        model.regression_step(raw['sufficient_statistics']); TRFMixin.regression_step(other,raw['sufficient_statistics'])
        for field in ('A_mean_matrices_','A_row_covariances_','alpha_mean_','Theta_','Q'):
            np.testing.assert_allclose(getattr(model,field),getattr(other,field),rtol=1e-13,atol=1e-14)

    def test_kernel_endpoints_and_support_point_mass(self):
        from src.ssm.gp_group_ard import lag_kernel
        np.testing.assert_array_equal(kernel(1.),lag_kernel(5,4.,.6))
        np.testing.assert_allclose(kernel(0.),np.diag(5*.6**np.arange(5)/sum(.6**np.arange(5)))+1e-8*np.eye(5))
        model=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=1)
        values,coeff,groups=coverage(model.A_mean_matrices_,model.A_row_covariances_,self.data,model.retained_)
        self.assertTrue(values['native_covariance_finite'])
        for r in groups:
            if not model.retained_[r['target'],r['source']]:
                self.assertEqual(r['solve_branch'],'DEGENERATE_HARD_SUPPORT_POINT_MASS')

    def test_exact_frozen_screen_formula_and_no_fill(self):
        m=20; alpha=np.ones((m,m)); np.fill_diagonal(alpha,np.nan)
        G=np.eye(5*m)*2; H=np.zeros((5*m,m))
        for source in range(m):
            H[np.arange(5)*m+source,:]=m-source
        values=frozen_screen_scores(alpha,G,H)
        self.assertAlmostEqual(values['scores']['MOMENT'][1,0],np.sqrt(5*400/(2+2e-8)))
        rule=dict(rule_id='UNION_ALPHA_MOMENT_ASYM_08_08',score_family='UNION',scores=['ALPHA','MOMENT'],budgets=[8,8],union_type='ASYM',support_size_bound=16,fill_union=False,tie_rule='ascending source index')
        support=make_support(alpha,np.zeros((5,m,m)),values,rule,'fixed')
        self.assertTrue(np.diag(support['retained']).all())
        self.assertTrue(all(len(row)==9 for row in support['sources']))


if __name__=='__main__':
    unittest.main()
