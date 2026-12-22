from src.utils.intg38_environment import configure
configure()
import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.ssm.intg38_model import make_model,M0,M1
from src.ssm.gp_group_ard import GPGroupARD,lag_kernel
from src.ssm.bq38_moments import centered_statistics
from src.stats.scale84_smoke import tiny_data
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model
from src.stats.intg38_coverage import coverage


class IntegratedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.data=tiny_data()
        self.cfg=dict(maximum_iterations=4,kernel_matrix=np.eye(5).tolist(),n_frequencies=128)
        self.monitor=OptimizationMonitor(self.root/'disabled',enabled=False)

    def model(self,method=M1):
        return make_model(self.data,method,self.cfg,'Q_FIX_010',self.monitor)

    def test_cold_initialization_and_kernel(self):
        a,b=self.model(M0),self.model(M1)
        for model in (a,b):
            model.initialize_regression()
        for field in ('_beta_means_','Theta_','B_reconstructed_','Q','alpha_mean_'):
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        np.testing.assert_array_equal(a.kernel,np.eye(5))
        np.testing.assert_array_equal(b.kernel,lag_kernel(5,4.,.6))
        self.assertGreater(np.linalg.eigvalsh(b.kernel).min(),0)
        self.assertAlmostEqual(np.trace(b.kernel),5+5e-8)
        self.assertEqual(b.diagonal_prior_precision,1e-4)

    def test_qualified_gp_mean_covariance_and_alpha(self):
        model=self.model(); model.initialize_regression()
        model.A_mean_matrices_=model._unpack_A(model._beta_means_)
        m=model.n_states; d=m*5
        rng=np.random.default_rng(38); design=rng.normal(size=(300,d)); gram=design.T@design
        raw=dict(S_XX=gram,S_Xx=rng.normal(size=(d,m))*.1,S_xx=np.eye(m)*300,
            S_XU=np.zeros((d,4)),S_Ux=np.zeros((4,m)),S_UU=np.eye(4)*300,N_eff=300,U=np.zeros((301,4)))
        reference=GPGroupARD(na=5,nb=21,C=model.C,B_matrices=model.B_matrices,Q=model.Q.copy(),R=model.R,
            kernel=lag_kernel(5,4.,.6),a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=model.posterior_jitter)
        reference.initialize_regression()
        stats=centered_statistics(raw,np.zeros((m,4)))
        reference._update_q_A(stats); reference._update_q_alpha()
        row=model.regression_step({'raw_moments':raw})
        self.assertFalse(row['stability_projection'])
        for field in ('_beta_means_','A_row_covariances_','alpha_mean_'):
            np.testing.assert_allclose(getattr(model,field),getattr(reference,field),rtol=1e-12,atol=1e-13)
        np.testing.assert_array_equal(model.Theta_,np.zeros_like(model.Theta_))

    def test_gp_resume_preserves_native_covariance_and_state(self):
        full=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=4)
        part=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=2)
        save_model(part,self.root/'gp.pkl','same'); resumed=load_model(self.root/'gp.pkl','same')
        resumed.attach_monitor(self.monitor,'resume'); resumed.fit_latent(self.data['y'],self.data['u'],step_limit=2)
        for field in ('A_mean_matrices_','A_row_covariances_','Theta_','Q','alpha_mean_','smoothed_state_mean_'):
            np.testing.assert_array_equal(getattr(full,field),getattr(resumed,field))
        with self.assertRaises(ValueError):
            load_model(self.root/'gp.pkl','changed')

    def test_native_coverage_packing_and_zero_definition(self):
        p,m=5,2; truth=np.zeros((p,m,m)); truth[0,0,1]=1.
        A=truth.copy(); A[0,0,1]+=3.; A[1,0,1]=3.
        rows=np.stack([np.eye(p*m),np.eye(p*m)])
        values,coeff,groups=coverage(A,rows,dict(A=truth,mask=np.array([[False,True],[False,False]])))
        self.assertEqual(values['A_coverage_95_active'],0.)
        self.assertEqual(next(r for r in coeff if r['coefficient_type']=='active')['n_coefficients'],1)
        self.assertEqual(next(r for r in coeff if r['coefficient_type']=='zero')['n_coefficients'],9)
        self.assertAlmostEqual(next(r for r in groups if r['target']==0 and r['source']==1)['D2'],18.)
        self.assertAlmostEqual(values['A_interval_width_all_mean'],3.92)
        rows[0,1,1]=0.
        _,coeff,groups=coverage(A,rows,dict(A=truth,mask=np.array([[False,True],[False,False]])))
        self.assertEqual(next(r for r in groups if r['target']==0 and r['source']==1)['effective_rank'],4)
        self.assertIn('RIDGE',next(r for r in groups if r['target']==0 and r['source']==1)['solve_branch'])


if __name__=='__main__':
    unittest.main()
