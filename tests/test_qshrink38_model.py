"""Finite-p coefficients, RAW identity, posterior moments and the q20 API."""
from src.utils.qshrink38_environment import configure
configure()
import json
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from src.ssm.qshrink38_covariance import diagonal_shrinkage,innovation_covariance,CANDIDATES
from src.stats.joint_edge_geometry import pilot_covariance
from src.ssm.qshrink38_model import make_model
from src.ssm.restart38_model import make_model as raw_model
from src.stats.scale84_smoke import tiny_data
from src.stats.scale84_support import frozen_inputs
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.qshrink38_io import atomic_json
from src.ssm.restart38_drive import lagged_input_features,basis_filtered_features,compute_exogenous_drive
configure()


class CovarianceTests(unittest.TestCase):
    def test_exact_coefficients_and_trace_preservation(self):
        rng=np.random.default_rng(3883000); w=rng.normal(size=(37,7))*np.linspace(.3,1.2,7)
        S=w.T@w/len(w); t1=np.trace(S); t2=np.trace(S@S); D=t2-t1*t1/7
        expected={'Q_OAS':min(1,((1-2/7)*t2+t1*t1)/((37+1-2/7)*D)),
            'Q_RBLW':min(1,(((37-2)/37)*t2+t1*t1)/((37+2)*D))}
        for method in CANDIDATES:
            result=diagonal_shrinkage(S,37,method)
            self.assertTrue(0<=result['lambda_value']<=1)
            self.assertGreater(np.diag(result['Q']).min(),0)
            np.testing.assert_allclose(result['trace_Q'],np.trace(S),rtol=1e-14,atol=1e-14)
            if method in expected:
                self.assertAlmostEqual(result['lambda_value'],expected[method],places=13)

    def test_OAS_matches_finite_p_36B_implementation_on_identical_scale(self):
        rng=np.random.default_rng(3883001)
        draws=rng.normal(size=(70,5))*np.linspace(.1,1,5)
        raw,shrunk,lam=pilot_covariance(draws)
        result=diagonal_shrinkage(raw,len(draws),'Q_OAS')
        self.assertAlmostEqual(result['lambda_value'],lam,places=14)
        np.testing.assert_allclose(result['Q'],np.diag(np.diag(shrunk)),rtol=1e-14,atol=1e-14)

    def test_spherical_extreme_and_degenerate_cases(self):
        S=np.diag([.1,.3,.5,.9])
        np.testing.assert_array_equal(diagonal_shrinkage(S,999,'Q_RAW')['Q'],S)
        np.testing.assert_allclose(diagonal_shrinkage(S,999,'fixed',fixed_lambda=1.)['Q'],.45*np.eye(4))
        for method in CANDIDATES:
            np.testing.assert_allclose(diagonal_shrinkage(.5*np.eye(4),999,method)['Q'],.5*np.eye(4))
        for method in ('Q_OAS','Q_RBLW'):
            self.assertEqual(diagonal_shrinkage(np.eye(1),999,method)['lambda_value'],1.)
            tiny=diagonal_shrinkage(np.zeros((4,4)),999,method)
            self.assertEqual(tiny['trace_before_floor'],0.)
            self.assertGreater(tiny['trace_floor_increment'],0.)
            self.assertEqual(len(tiny['floor_sources']),4)
        with self.assertRaises(FloatingPointError):
            diagonal_shrinkage(np.diag([-1.,2.]),999,'Q_OAS')

    def test_scale_invariant_adaptive_lambda(self):
        rng=np.random.default_rng(3883002); X=rng.normal(size=(90,10)); S=X.T@X/90
        for method in ('Q_OAS','Q_RBLW'):
            a=diagonal_shrinkage(S,90,method)
            b=diagonal_shrinkage(S*1e-12,90,method,floor=0.)
            self.assertAlmostEqual(a['lambda_value'],b['lambda_value'],places=13)

    def test_q20_direct_and_basis_drives_give_identical_innovation_Q_interface(self):
        rng=np.random.default_rng(3883003); u=rng.normal(size=(40,1)); basis=rng.normal(size=(21,4)); theta=rng.normal(size=(6,4))
        direct=np.einsum('mr,lr->lm',theta,basis)[:,:,None]
        g1=compute_exogenous_drive(direct,lagged_input_features(u,21))
        g2=compute_exogenous_drive(theta,basis_filtered_features(u,basis))
        np.testing.assert_allclose(g1,g2,rtol=1e-13,atol=1e-13)
        r1=rng.normal(size=(40,6))-g1; r2=r1+g1-g2
        a=diagonal_shrinkage(r1.T@r1/40,40,'Q_OAS')
        b=diagonal_shrinkage(r2.T@r2/40,40,'Q_OAS')
        np.testing.assert_allclose(a['Q'],b['Q'],rtol=1e-12,atol=1e-12)


class ModelTests(unittest.TestCase):
    def test_RAW_restricted_methods_keep_historical_equations_and_initialization(self):
        from src.ssm.tempered_screen import frozen_screen_scores,make_support
        from src.stats.scale84_support import SCREEN_SHA
        data=tiny_data(); old,rule,_,selected=frozen_inputs(); cfg={**old,'kernel_matrix':selected['core_kernel']}
        monitor=OptimizationMonitor(Path('.'),enabled=False)
        dense=raw_model(data,'IND-DENSE','BEST_QEST',cfg,'BLOCK_FILTER_STRUCTURED_RTS',monitor)
        dense.fit_latent(data['y'],data['u'],step_limit=3)
        stats=dense._compute_posterior_sufficient_statistics(dense.smooth(data['y'],data['u'],dense.A_mean_matrices_),data['u'])
        support=make_support(dense.alpha_mean_,np.asarray(dense.A_mean_matrices_),
            frozen_screen_scores(dense.alpha_mean_,stats['S_zz'],stats['S_zx']),json.loads(rule.read_text()),SCREEN_SHA)
        for method in ('IND-HARD-REFIT','G2_TDC_025'):
            a=raw_model(data,method,'BEST_QEST',cfg,'BLOCK_FILTER_STRUCTURED_RTS',monitor,support)
            b=make_model(data,method,'BEST_QEST',cfg,'Q_RAW',monitor,support)
            np.testing.assert_array_equal(b.B_matrices,np.zeros_like(data['B']))
            np.testing.assert_array_equal(b.Q,.5*np.eye(10))
            a.fit_latent(data['y'],data['u'],step_limit=3); b.fit_latent(data['y'],data['u'],step_limit=3)
            for key in ('A_mean_matrices_','alpha_mean_','B_matrices','Q','smoothed_state_mean_'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))

    def test_RAW_is_bitwise_historical_and_only_Q_update_changes(self):
        data=tiny_data(); old,_,_,selected=frozen_inputs()
        cfg={**old,'kernel_matrix':selected['core_kernel']}
        monitor=OptimizationMonitor(Path('.'),enabled=False)
        a=raw_model(data,'IND-DENSE','BEST_QEST',cfg,'BLOCK_FILTER_STRUCTURED_RTS',monitor)
        b=make_model(data,'IND-DENSE','BEST_QEST',cfg,'Q_RAW',monitor)
        a.fit_latent(data['y'],data['u'],step_limit=5); b.fit_latent(data['y'],data['u'],step_limit=5)
        for key in ('A_mean_matrices_','alpha_mean_','B_matrices','Q','smoothed_state_mean_'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        self.assertEqual(b.qshrink_trace_[-1]['N_eff'],len(data['u'])-1)
        self.assertEqual(len(b.qshrink_trace_),5)
        self.assertIn('Q_raw_relative_change',b.qshrink_trace_[-1])
        self.assertEqual(b.qshrink_trace_[-1]['lambda_value'],0.)
        c=make_model(data,'IND-DENSE','BEST_QEST',cfg,'Q_FIX_020',monitor)
        c.fit_latent(data['y'],data['u'],step_limit=5)
        self.assertTrue(all(v['lambda_value']==.2 for v in c.qshrink_trace_))
        self.assertTrue(np.all(np.diag(c.Q)>0))

    def test_unique_temporary_files_survive_concurrent_stop_writers(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'control.json'
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda i:atomic_json({'writer':i,'payload':[i]*100},path),range(80)))
            self.assertIn(json.loads(path.read_text())['writer'],range(80))
            self.assertEqual(list(path.parent.glob('*.tmp')),[])


if __name__=='__main__':
    unittest.main()
