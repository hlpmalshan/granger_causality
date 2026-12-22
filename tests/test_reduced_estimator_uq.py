"""36EC-D checks for estimator reuse, physical packing and decision discipline."""
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src.ssm import vb_fixed_point_tangent as fp
from src.stats import reduced_estimator_uq as num
from src.stats.reduced_estimator_uq_reporting import promotion_gates,decide,dataset_evaluation,METHODS
from src.stats.reduced_estimator_uq_workflow import Study,seed,development_bias
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.utils.reduced_estimator_uq_guard import reduced_guard


def fixture(T=14):
    rng=np.random.default_rng(365555);m,p=4,5
    A=np.zeros((p,m,m));A[0]=.3*np.eye(m);A[:,1,0]=[.12,.05,.04,.03,.03]
    B=rng.normal(0,.1,(3,m,1));C=rng.normal(0,.2,(40,m));u=rng.normal(size=(T,1))
    Q,R=.5*np.eye(m),.6*np.eye(40)
    data=dict(A=A,B=B,C=C,Q=Q,R=R,u=u,
        y=generate_ssm_varx_p_data(A,B,u,Q,R,C=C,random_seed=365556)['y'])
    c=dict(m=4,p=5,nb=3,n_inputs=1,C=C,R=R,y=data['y'],u=u,
        regressors=np.array([[u[t-k,0] if t>=k else 0. for k in range(3)] for t in range(T)]),
        a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=1e-8,
        Q_shrinkage_rho=.25,Q_update_damping=.5,Q_floor_mode='none',Q_floor_value=0.)
    eta=np.r_[np.hstack(A).ravel(),np.hstack(B).ravel(),np.diag(Q),5*np.ones(12)]
    return data,eta,c


class ReducedUQTests(unittest.TestCase):
    def test_physical_layout_and_deterministic_fitted_simulation(self):
        data,eta,c=fixture()
        A,B,Q=num.state_matrices(eta,c)
        for name,value in zip(('A','B','Q'),(A,B,Q)):np.testing.assert_array_equal(value,data[name])
        first=num.fitted_draw(eta,c,365600)
        np.testing.assert_array_equal(first,num.fitted_draw(eta,c,365600))
        zero=num.fitted_draw(eta,c,365600,True)
        expected=generate_ssm_varx_p_data(A,np.zeros_like(B),data['u'],Q,data['R'],C=data['C'],random_seed=365600)['y']
        np.testing.assert_allclose(zero,expected,rtol=0,atol=1e-14)

    def test_geometry_is_reproducible_geometry_only_and_preserves_scaling(self):
        rng=np.random.default_rng(365601);C=rng.normal(size=(40,20))*np.geomspace(.3,3.,20)
        selected,summary,details=num.select_geometry(C,.6*np.eye(40))
        indices=[r['original_column'] for r in details]
        np.testing.assert_array_equal(selected,C[:,indices])
        np.testing.assert_array_equal(num.select_geometry(C,.6*np.eye(40))[0],selected)
        self.assertTrue(summary['qualified']);self.assertEqual(summary['rank'],4)
        self.assertEqual(len(set((r['original_observability_rank']-1)//5 for r in details)),4)

    def test_dense_actions_and_projected_covariance(self):
        data,eta,c=fixture(T=8);d=len(eta)
        G=np.column_stack([fp.jvp_F(eta,np.eye(d)[:,k],c) for k in range(d)])
        inverse,checks,spectrum,L=num.dense_diagnostics(G,eta,c,365602)
        self.assertTrue(all(r['passed'] for r in checks),checks)
        rng=np.random.default_rng(365603);forcing=rng.normal(size=(300,d));response=forcing@inverse.T
        Sigma,V=num.perturbation_covariance(forcing,response,c)
        rows,edges=num.projection_checks(G,inverse,Sigma,V,c)
        self.assertEqual(len(rows),12);self.assertTrue(all(r['passed'] for r in rows))
        self.assertEqual(len(edges),12)

    def test_checkpointed_fit_reuses_canonical_estimator_without_reinitialization(self):
        from experiments.experiment_36a_scalable_edge_uq import fit_model
        data,eta,c=fixture(T=12)
        with tempfile.TemporaryDirectory() as folder:
            cfg=dict(experiment='unit-test',results_directory=folder,VB_MAX_ITER=4,fit_tolerance=1e-12,
                fit_checkpoint_iterations=2,p=5,nb=3,a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=1e-8)
            direct=fit_model(cfg,data,365604,max_iter=4)
            study=Study(cfg)
            with patch('sys.stderr',io.StringIO()):saved=study.fit(data,'tiny',365604)
            model=saved['model']
            np.testing.assert_array_equal(model.A_mean_matrices_,direct.A_mean_matrices_)
            np.testing.assert_array_equal(model.B_matrices,direct.B_matrices)
            np.testing.assert_array_equal(model.Q,direct.Q)
            np.testing.assert_array_equal(model.alpha_mean_,direct.alpha_mean_)
            np.testing.assert_array_equal(model.objective_history_,direct.objective_history_)
            with patch('experiments.experiment_36a_scalable_edge_uq.fit_model',side_effect=AssertionError('repeated fit')):
                reused=study.fit(data,'tiny',365604)
            np.testing.assert_array_equal(reused['eta'],saved['eta'])
            bad=dict(cfg,fit_tolerance=1e-8)
            with self.assertRaisesRegex(ValueError,'mismatch'):Study(bad)

    def test_seed_streams_and_nested_MC_selection(self):
        cfg=dict(seed_base=365200)
        values=[seed(cfg,365100,s,r,k,d) for s in ('development','confirmation') for r in range(10) for k in range(5) for d in range(4)]
        self.assertEqual(len(values),len(set(values)))
        self.assertEqual(seed(cfg,365100,'development',0,3,2),seed(cfg,365100,'development',0,3,2))
        rows=[dict(M=250,relative_covariance_change=.06,relative_edge_eigenvalue_change=.01),
              dict(M=500,relative_covariance_change=.04,relative_edge_eigenvalue_change=.04)]
        self.assertEqual(num.select_mc(rows,[250,500,1000,2000]),500)
        self.assertEqual(num.select_mc([], [250,500,1000,2000]),2000)

    def test_implicit_refit_gate_requires_improving_every_block(self):
        def panel(errors):
            return [dict(amplitude=a,relative_error=e,refit_valid=True) for a,e in zip((.02,.05,.1),errors)]
        self.assertTrue(num.implicit_validation_gate(panel([.02,.05,.10]))[0])
        self.assertFalse(num.implicit_validation_gate(panel([.06,.10,.20]))[0])
        self.assertFalse(num.implicit_validation_gate(panel([.02,.02,.02]))[0])
        self.assertFalse(num.implicit_validation_gate(panel([.02,.01,.10]))[0])
        self.assertTrue(num.implicit_validation_gate(panel([8e-7,2e-7,5e-7]))[0])
        invalid=panel([.02,.05,.10]);invalid[0]['refit_valid']=False
        self.assertFalse(num.implicit_validation_gate(invalid)[0])

    def test_promotion_requires_all_basic_and_two_material_gates(self):
        base=dict(FPR=.05,TPR=.8,coefficient_coverage=.95,coefficient_z_SD=1.,group_coverage=.9,
            mean_D2=5.,spectral_coverage=.95,spectral_z_SD=1.)
        hfd=dict(base,group_coverage=.95,mean_D2=5.,spectral_coverage=.95)
        self.assertTrue(promotion_gates(base,hfd)['promote'])
        self.assertFalse(promotion_gates(dict(base,FPR=.09),hfd)['promote'])
        self.assertFalse(promotion_gates(dict(base,TPR=.69),hfd)['promote'])
        self.assertFalse(promotion_gates(dict(base,coefficient_z_SD=1.3),hfd)['promote'])
        weak=dict(base,group_coverage=.74,mean_D2=11.,spectral_coverage=.81)
        self.assertFalse(promotion_gates(weak,hfd)['promote'])

    def test_diagnostic_methods_cannot_trigger_primary_promotion(self):
        base=dict(FPR=.05,TPR=.8,coefficient_coverage=.95,coefficient_z_SD=1.,group_coverage=.9,
            mean_D2=5.,spectral_coverage=.95,spectral_z_SD=1.)
        summaries=[dict(base,method=m,split='confirmation') for m in METHODS]
        summaries[2].update(coefficient_coverage=.7)
        cov=[dict(reference=ref,scope='edge',split='confirmation',method=m,relative_Frobenius_error=e)
            for ref in ('bootstrap','outer') for m,e in ((METHODS[1],.6),(METHODS[2],.2))]
        status,flags,rows=decide(summaries,cov,dict(otherwise_unclassified_failure='EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD'))
        self.assertEqual(status,'EA_COVARIANCE_PROMISING_CENTER_BIAS_UNRESOLVED')
        self.assertFalse(flags['EA_COMPLEXITY_SCIENTIFICALLY_JUSTIFIED'])

    def test_development_bias_keeps_truth_networks_separate_and_rejects_confirmation(self):
        records=[]
        for n,errors in ((365100,(1.,3.)),(365101,(10.,14.))):
            for error in errors:
                records.append((dict(split='development',true_network_id=n),
                    dict(valid=True,eta=np.full(108,error),truth_A=np.zeros((5,4,4)))))
        records.append((dict(split='development',true_network_id=365100),
            dict(valid=False,eta=np.full(108,100.),truth_A=np.zeros((5,4,4)))))
        bias=development_bias(records,[365100,365101],'per_network')
        self.assertEqual(set(bias),{'365100','365101'})
        np.testing.assert_array_equal(bias['365100'],np.full(80,2.))
        np.testing.assert_array_equal(bias['365101'],np.full(80,12.))
        confirmation=(dict(split='confirmation',true_network_id=365100),records[0][1])
        with self.assertRaisesRegex(ValueError,'development datasets only'):
            development_bias(records+[confirmation],[365100,365101],'per_network')

    def test_no_gain_label_explicitly_retains_failed_basic_validity(self):
        base=dict(FPR=.05,TPR=.8,coefficient_coverage=.85,coefficient_z_SD=1.3,
            group_coverage=.75,mean_D2=9.,spectral_coverage=.80,spectral_z_SD=1.3)
        summaries=[dict(base,method=m,split='confirmation') for m in METHODS]
        covariance=[dict(reference=ref,scope='edge',split='confirmation',method=m,relative_Frobenius_error=.4)
            for ref in ('bootstrap','outer') for m in METHODS[1:3]]
        status,flags,gates=decide(summaries,covariance,
            dict(otherwise_unclassified_failure='EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD',inferiority_rule='any_metric'))
        self.assertEqual(status,'EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD')
        self.assertFalse(flags['BASIC_INFERENCE_VALIDITY_ESTABLISHED'])
        self.assertFalse(flags['EA_COMPLEXITY_SCIENTIFICALLY_JUSTIFIED'])

    def test_user_approved_inferiority_thresholds_classify_each_failure(self):
        base=dict(FPR=.05,TPR=.8,coefficient_coverage=.85,coefficient_z_SD=1.3,
            group_coverage=.75,mean_D2=9.,spectral_coverage=.80,spectral_z_SD=1.3)
        for change in (dict(coefficient_coverage=.75),dict(TPR=.7),dict(FPR=.15),dict(mean_D2=10.)):
            with self.subTest(change=change):
                summaries=[dict(base,method=m,split='confirmation') for m in METHODS]
                summaries[2].update(change)
                status,flags,gates=decide(summaries,[],dict(
                    otherwise_unclassified_failure='EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD',inferiority_rule='any_metric'))
                self.assertEqual(status,'EA_UQ_INFERENTIALLY_WORSE_THAN_HFD')
                self.assertFalse(flags['EA_COMPLEXITY_SCIENTIFICALLY_JUSTIFIED'])
        summaries=[dict(base,method=m,split='confirmation') for m in METHODS]
        summaries[2]['FPR']=.15-1e-8
        status,flags,gates=decide(summaries,[],dict(
            otherwise_unclassified_failure='EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD',inferiority_rule='any_metric'))
        self.assertEqual(status,'EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD')

    def test_reduced_guard_rejects_large_data_derivatives(self):
        from src.ssm.vb_fixed_point_data_tangent import DataLinearization
        data,eta,c=fixture()
        with reduced_guard() as counts:
            cache=DataLinearization(eta,c);cache.apply(np.zeros_like(c['y']))
            self.assertEqual(counts['data_JVP'],1)
            with self.assertRaises(ValueError):DataLinearization(eta,dict(c,m=20))

    def test_hfd_reuses_validated_likelihood_definition_and_saved_columns(self):
        from src.utils.experiment_live_progress import Progress
        data,eta,c=fixture()
        with tempfile.TemporaryDirectory() as folder:
            with patch('sys.stderr',io.StringIO()):
                with Progress('tiny HFD',240,heartbeat=False) as progress:
                    first=num.hfd_benchmark(data,Path(folder),'test',Path(folder),progress)
            self.assertTrue(first['valid'],first['validation'])
            with patch('src.stats.observed_information_fd.row_column',side_effect=AssertionError('repeated HFD')):
                with patch('sys.stderr',io.StringIO()):
                    with Progress('tiny HFD resume',240,heartbeat=False) as progress:
                        second=num.hfd_benchmark(data,Path(folder),'test',Path(folder),progress)
            np.testing.assert_array_equal(first['A_covariance'],second['A_covariance'])
            np.testing.assert_array_equal(first['correction'],second['correction'])

    def test_spectral_center_and_active_only_delta_uncertainty(self):
        data,eta,c=fixture();mask=np.zeros((4,4),bool);mask[1,0]=True
        corrected=eta.copy();corrected[:80]+=.01
        result=dict(context=c,eta=eta,truth_A=data['A'],truth_Q=data['Q'],mask=mask,
            native=.001*np.eye(108),hfd_covariance=.002*np.eye(108),EA_covariance=.003*np.eye(108),
            hfd_center=corrected,meta=dict(split='confirmation',true_network_id=365100))
        # The full gradient calculation is tested separately against finite differences.
        def gradient(state,context,edges):
            return np.ones((len(edges),2,108))*.001,dict(derivative_valid=True)
        with patch.object(num,'spectral_gradient',side_effect=gradient):
            evaluated=dataset_evaluation(result,dict(bias={'365100':[.002]*80,'365101':[.012]*80}))
        self.assertTrue(evaluated['paired_valid'])
        self.assertEqual(len(evaluated['groups']),12*5)
        self.assertEqual(len(evaluated['spectral']),2*5)
        self.assertTrue(all(r['target']==1 and r['source']==0 for r in evaluated['spectral']))
        vb=[r['estimate'] for r in evaluated['spectral'] if r['method']=='EA-VBCENTER']
        hfd=[r['estimate'] for r in evaluated['spectral'] if r['method']=='HFD-CONSISTENT-DB']
        self.assertEqual(vb,hfd)
        ea_coef=[r['estimate'] for r in evaluated['coefficients'] if r['method']=='EA-VBCENTER']
        hfd_coef=[r['estimate'] for r in evaluated['coefficients'] if r['method']=='HFD-CONSISTENT-DB']
        np.testing.assert_allclose(np.array(hfd_coef)-ea_coef,.01)
        diagnostic_coef=[r['estimate'] for r in evaluated['coefficients'] if r['method']=='EA-DEVTRUTH-BIASCORR']
        np.testing.assert_allclose(np.array(ea_coef)-diagnostic_coef,.002)


if __name__=='__main__':unittest.main()
