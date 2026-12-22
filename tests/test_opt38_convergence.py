"""Scientific equivalence, safeguards, warm starts and resumable pilot workers."""
from src.utils.opt38_environment import configure
configure()
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from src.stats.opt38_support import configuration,parent_configuration,identify_hard_case,DIRECTORIES
from src.stats.opt38_metrics import evaluate,compare,alpha_diagnostic
from src.stats.opt38_jobs import run_job,ControlledStop,new_model
from src.utils.opt38_io import resumed_model,artifact
from src.utils.opt38_monitor import OptimizationMonitor
from src.ssm.bq38_model import make_model
from src.ssm.opt38_optimizer import (fit_optimized,parameter_state,conditional_cycle,acceptable,converged)
from src.stats.scale84_smoke import tiny_data
from src.ssm.tempered_screen import frozen_screen_scores,make_support
from src.stats.scale84_support import frozen_inputs,SCREEN_SHA
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_io import atomic_json
from src.stats.gp_ard_diagnostics import production_spectra


def state(model):
    model._opt38_state=dict(origin_iteration=getattr(model,'n_iter_',0),inner_trace=[],total_inner_cycles=0,inner_rejections=0)


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.monitor=OptimizationMonitor(self.root/'disabled',enabled=False)
        self.data=tiny_data()
        self.config={**parent_configuration(),'maximum_iterations':3}

    def model(self):
        return make_model(self.data,'IND-DENSE','BEST_QEST',self.config,self.monitor)

    def test_inner1_has_bitwise_original_updates_and_convergence_diagnostics(self):
        original=self.model().fit_latent(self.data['y'],self.data['u'])
        optimized=self.model()
        state(optimized)
        fit_optimized(optimized,self.data['y'],self.data['u'],1,1e-4,3,lambda model:None)
        for key in ('A_mean_matrices_','alpha_mean_','alpha_rate_','B_matrices','Q',
            'A_row_covariances_','smoothed_state_mean_','filtered_state_mean_'):
            np.testing.assert_array_equal(getattr(original,key),getattr(optimized,key))
        for a,b in zip(original.history_,optimized.history_):
            for key in ('ELBO','A_relative_change','alpha_relative_change','B_relative_change','Q_relative_change',
                'observed_log_likelihood','observed_log_likelihood_relative_change'):
                self.assertEqual(a[key],b[key],key)

    def test_multiple_cm_cycles_reuse_one_posterior_and_current_B(self):
        model=self.model()
        state(model)
        seen=[]
        original=model._update_q_A
        def update(stats):
            seen.append((id(stats['raw_moments']),stats['S_zx'].copy(),np.hstack(model.B_matrices).copy()))
            return original(stats)
        with patch.object(model,'_update_q_A',side_effect=update),patch('src.ssm.opt38_optimizer.acceptable',return_value=True):
            fit_optimized(model,self.data['y'],self.data['u'],5,1e-4,1,lambda model:None)
        self.assertEqual(len(seen),5)
        self.assertEqual(len({r[0] for r in seen}),1)
        self.assertEqual(model.actual_smoother_calls_,2)
        self.assertFalse(np.array_equal(seen[0][2],seen[1][2]))
        self.assertFalse(np.array_equal(seen[0][1],seen[1][1]))

    def test_gp_inner1_is_bitwise_original_in_all_estimated_nuisance_cells(self):
        dense=self.model().fit_latent(self.data['y'],self.data['u'])
        stats=dense.smooth(self.data['y'],self.data['u'],dense.A_mean_matrices_)['sufficient_statistics']
        scores=frozen_screen_scores(dense.alpha_mean_,stats['S_zz'],stats['S_zx'])
        _,rule_path,_,_=frozen_inputs()
        support=make_support(dense.alpha_mean_,np.asarray(dense.A_mean_matrices_),scores,json.loads(rule_path.read_text()),SCREEN_SHA)
        for cell in ('BEST_QKNOWN','BKNOWN_QEST','BEST_QEST'):
            a=make_model(self.data,'G2_TDC_025',cell,self.config,self.monitor,support)
            b=make_model(self.data,'G2_TDC_025',cell,self.config,self.monitor,support)
            a.fit_latent(self.data['y'],self.data['u'])
            state(b)
            fit_optimized(b,self.data['y'],self.data['u'],1,1e-4,3,lambda model:None)
            for key in (*parameter_state(a),'smoothed_state_mean_','filtered_state_mean_'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))

    def test_objective_rejection_restores_all_parameters_and_cannot_converge(self):
        model=self.model()
        model.max_iter=1
        model.fit_latent(self.data['y'],self.data['u'])
        before=parameter_state(model)
        state(model)
        with patch('src.ssm.opt38_optimizer.acceptable',return_value=False):
            fit_optimized(model,self.data['y'],self.data['u'],5,1e-4,2,lambda model:None)
        for key,value in before.items():
            np.testing.assert_array_equal(getattr(model,key),value)
        self.assertFalse(model.converged_)
        self.assertEqual(model.n_iter_,1)
        self.assertEqual(model._opt38_state['inner_rejections'],1)
        self.assertEqual(model.opt38_failure_,'CONDITIONAL_OBJECTIVE_SAFEGUARD_STALL')

    def test_rejected_squarem_is_exactly_one_ordinary_A_alpha_update(self):
        a=self.model()
        a.fit_latent(self.data['y'],self.data['u'])
        b=copy.deepcopy(a)
        b.attach_monitor(self.monitor,'test')
        stats=a.smooth(self.data['y'],self.data['u'],a.A_mean_matrices_)['sufficient_statistics']
        a.regression_step(stats)
        with patch('src.ssm.opt38_optimizer.acceptable',return_value=False):
            _,event=conditional_cycle(b,stats,True)
        self.assertEqual(event['squarem_rejected'],1)
        self.assertEqual(event['fallback_count'],1)
        for key in parameter_state(a):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        self.assertNotIn('_update_q_A',b.__dict__)

    def test_squarem_inner1_fallback_preserves_the_full_original_trajectory(self):
        reference=self.model().fit_latent(self.data['y'],self.data['u'])
        model=self.model()
        state(model)
        with patch('src.ssm.opt38_optimizer.acceptable',return_value=False):
            fit_optimized(model,self.data['y'],self.data['u'],1,1e-4,3,lambda model:None,use_squarem=True)
        for key in parameter_state(reference):
            np.testing.assert_array_equal(getattr(reference,key),getattr(model,key))
        self.assertEqual(model.n_iter_,reference.n_iter_)
        self.assertGreater(model._opt38_state['fallback_count'],0)

    def test_objective_tolerance_is_scale_relative(self):
        self.assertTrue(acceptable(-100-5e-9,-100,1e-10))
        self.assertFalse(acceptable(-100-2e-8,-100,1e-10))
        self.assertFalse(acceptable(float('nan'),-100,1e-10))

    def test_rank_patience_requires_twenty_observations_even_if_alpha_is_small(self):
        model=SimpleNamespace(estimate_B_=True,estimate_Q_=True,active_sources=None,opt38_rank_patience_=19)
        row=dict(A_relative_change=1e-5,B_relative_change=1e-5,Q_relative_change=1e-5,
            alpha_relative_change=1e-9,observed_log_likelihood_relative_change=1e-8)
        self.assertFalse(converged(row,model,2e-4,patience=True))
        model.opt38_rank_patience_=20
        self.assertTrue(converged(row,model,2e-4,patience=True))

    def test_warm_refit_keeps_support_and_copies_only_applicable_nuisances(self):
        dense=self.model().fit_latent(self.data['y'],self.data['u'])
        stats=dense.smooth(self.data['y'],self.data['u'],dense.A_mean_matrices_)['sufficient_statistics']
        scores=frozen_screen_scores(dense.alpha_mean_,stats['S_zz'],stats['S_zx'])
        _,rule_path,_,_=frozen_inputs()
        support=make_support(dense.alpha_mean_,np.asarray(dense.A_mean_matrices_),scores,json.loads(rule_path.read_text()),SCREEN_SHA)
        spec=dict(method='IND-HARD-REFIT',cell='BEST_QEST',support_name='test')
        with patch('src.stats.opt38_jobs.parent_unit',return_value={'support':support}):
            warm=new_model(spec,self.data,self.monitor,dense)
        np.testing.assert_array_equal(warm.B_matrices,dense.B_matrices)
        np.testing.assert_array_equal(warm.Q,dense.Q)
        for actual,expected in zip(warm.active_sources,support['sources']):
            np.testing.assert_array_equal(actual,expected)

    def test_truth_is_only_diagnostic_and_equivalence_gates_detect_drift(self):
        model=self.model().fit_latent(self.data['y'],self.data['u'])
        before=parameter_state(model)
        config=configuration()
        truth=production_spectra(self.data['A'],self.data['Q'],np.linspace(0,np.pi,128))
        _,rule_path,_,_=frozen_inputs()
        point=evaluate(model,self.data,truth,config,json.loads(rule_path.read_text()),SCREEN_SHA,'IND-DENSE')
        same,ranks=compare(point,point,self.data,True,True,'IND-DENSE')
        self.assertTrue(same['scientifically_equivalent'])
        self.assertTrue(same['screen_exact'])
        self.assertEqual(len(ranks),20)
        changed=copy.deepcopy(point)
        changed['A']*=1.01
        self.assertFalse(compare(changed,point,self.data,True,True,'IND-DENSE')[0]['scientifically_equivalent'])
        previous=model.alpha_mean_*.99
        summary,group=alpha_diagnostic(model,previous,self.data['mask'],3)
        self.assertIn('top1_fraction_of_squared_alpha_step',summary)
        self.assertTrue(group['diagnostic_only'])
        for key,value in before.items():
            np.testing.assert_array_equal(getattr(model,key),value)

    def test_optional_telemetry_errors_are_nonfatal_but_artifacts_are_strict(self):
        monitor=OptimizationMonitor(self.root/'profile',sample=False,status_path=self.root/'status.json')
        try:
            with patch('src.utils.bq38_monitor.os.replace',side_effect=OSError('telemetry unavailable')),patch('sys.stdout',new_callable=io.StringIO):
                self.assertFalse(monitor._write_live_status({'active':True}))
        finally:
            monitor.finalize()
        artifact(self.root,'test','value',lambda:{'A':np.eye(2)})
        path=self.root/'artifacts/value.pkl'
        path.write_bytes(path.read_bytes()+b'corruption')
        with self.assertRaisesRegex(ValueError,'integrity'):
            artifact(self.root,'test','value')


class WorkerTests(unittest.TestCase):
    def test_controlled_stop_resume_and_completed_job_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root,cache=Path(directory)/'results',Path(directory)/'cache'
            for folder in DIRECTORIES:
                (root/folder).mkdir(parents=True,exist_ok=True)
                (cache/folder).mkdir(parents=True,exist_ok=True)
            config=configuration()
            digest=configuration_digest(config)
            hard=identify_hard_case()
            spec=dict(data_name=hard['data_name'],method=hard['meta']['method'],cell=hard['meta']['cell'],
                support_name=hard['support_name'],hard_case=hard,optimizer='original',target_iteration=1201,checkpoint_interval=10)
            progress=SimpleNamespace(set=lambda *args:None)
            from src.stats import opt38_jobs
            original=opt38_jobs.subprocess.Popen
            def stop_after_launch(*args,**kwargs):
                process=original(*args,**kwargs)
                # The resource sampler also launches an optional GPU probe.
                # Only the scientific worker triggers this test's stop signal.
                if 'src.stats.opt38_jobs' in args[0]:
                    atomic_json({'reason':'unit test stop'},root/'GRACEFUL_STOP.json')
                return process
            with patch('src.stats.opt38_jobs.subprocess.Popen',side_effect=stop_after_launch):
                with self.assertRaises(ControlledStop):
                    run_job(root,cache,digest,config,'probe',spec,progress)
            checkpoint=resumed_model(cache,root,digest,'probe')
            self.assertEqual(checkpoint.n_iter_,1200)
            (root/'GRACEFUL_STOP.json').unlink()
            result=run_job(root,cache,digest,config,'probe',spec,progress)
            self.assertEqual(result['model'].n_iter_,1201)
            self.assertEqual(result['cost']['outer_iterations'],1)
            with patch('src.stats.opt38_jobs.subprocess.Popen',side_effect=AssertionError('duplicate work')):
                again=run_job(root,cache,digest,config,'probe',spec,progress)
            np.testing.assert_array_equal(result['model'].Q,again['model'].Q)


if __name__=='__main__':
    unittest.main()
