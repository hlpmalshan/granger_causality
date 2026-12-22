"""Selection discipline, resumable covariance draws and real worker boundaries."""
from src.utils.qshrink38_environment import configure
configure()
import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock
import threading
import numpy as np
from src.stats.qshrink38_selection import select,confirmation
from src.stats.qshrink38_execution import Executor
from src.utils.qshrink38_io import atomic_json,unit
from src.stats.qshrink38_scaling import covariance_ladder,proxy_inventory
from src.ssm.qshrink38_model import make_model,QShrinkMixin
from src.stats.scale84_smoke import tiny_data
from src.stats.scale84_support import frozen_inputs,SCREEN_SHA
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.opt38_io import resumed_model
configure()


def metric(method='Q_OAS',**changes):
    row=dict(q_method=method,network=370106,replicate=0,method='IND-DENSE',feasible=True,converged=True,
        failure_category=None,median_lambda=.1,Q_VARIANCE_COLLAPSE_WARNING=False,Q_VARIANCE_COLLAPSE_PATHOLOGY=False,
        active_RMSE=1.,B_RMSE=1.,smoothed_state_MSE=1.,active_spectral_gc_NRMSE=1.,A_AUPRC=.8,GC_AUPRC=.8,
        Q_diag_relative_error=.2,stable=True,repeated_Q_floor=False)
    row.update(changes)
    return row


class SelectionTests(unittest.TestCase):
    def test_adaptive_preference_recovery_and_least_shrinkage(self):
        rows=[metric('Q_FIX_0025',median_lambda=.025),metric('Q_OAS'),metric('Q_RBLW',median_lambda=.12)]
        self.assertEqual(select(rows)['selected'],['Q_OAS','Q_RBLW'])
        rows[1]['B_RMSE']=1.1
        self.assertEqual(select(rows)['selected'],['Q_RBLW','Q_FIX_0025'])
        self.assertEqual(select([metric(feasible=False)])['selected'],[])

    def test_ratio_warning_is_not_a_standalone_rejection(self):
        warning=metric(Q_VARIANCE_COLLAPSE_WARNING=True)
        self.assertEqual(select([warning])['selected'],['Q_OAS'])

    def test_confirmation_is_paired_and_does_not_relabel_numerical_failure(self):
        rows=[]
        for n in (370107,370108):
            for rep in range(3):
                rows.extend([metric('Q_RAW',network=n,replicate=rep,converged=False,failure_category='SCIENTIFIC_CONVERGENCE_FAILURE'),
                    metric(network=n,replicate=rep)])
        self.assertTrue(confirmation(rows)['passed'])
        for row in rows:
            if row['q_method']=='Q_RAW':
                row['failure_category']='NUMERICAL_LINEAR_ALGEBRA_FAILURE'
        result=confirmation(rows)
        self.assertFalse(result['passed']); self.assertEqual(result['RAW_failures'],0)

    def test_frozen_primary_cannot_be_changed_after_development(self):
        from src.stats.qshrink38_workflow import Study
        with tempfile.TemporaryDirectory() as directory:
            study=Study(Path(directory),{},'fixture',Path(directory),SimpleNamespace(workers=2),SimpleNamespace(set=lambda *a:None))
            rows=[metric('Q_RAW'),metric('Q_OAS'),metric('Q_RBLW',median_lambda=.2)]
            with patch.object(study,'batch',return_value=rows):
                study.scratch(['Q_OAS','Q_RBLW'])
                self.assertEqual(study.selected,'Q_OAS')
            changed=copy.deepcopy(rows); changed[1]['feasible']=False
            with patch.object(study,'batch',return_value=changed):
                with self.assertRaisesRegex(ValueError,'Frozen Q method changed'):
                    study.scratch(['Q_OAS','Q_RBLW'])


class ExecutionTests(unittest.TestCase):
    def test_empty_preflight_report_figures_are_explicit_placeholders(self):
        from src.stats.qshrink38_reporting import figures,FIGURES
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'plots').mkdir()
            figures(root,[],[])
            self.assertTrue(all((root/'plots'/(name+'.png')).stat().st_size>1000 for name in FIGURES))
    def test_TRF_interface_preserves_full_posterior_innovation_covariance(self):
        from src.stats.qshrink38_validation import trf_interface,gaussian_regression
        result=trf_interface()
        self.assertTrue(result['passed']); self.assertFalse(result['TRF_fitted'])
        self.assertEqual(len(gaussian_regression()),1200)

    def test_complete_scientific_and_computational_reports_render(self):
        from tests.test_bq38_pipeline import paired_fixture,support_fixture
        from src.stats.qshrink38_workflow import Study
        from src.stats.qshrink38_support import STAGES,parent_configuration
        from src.stats.qshrink38_reporting import finish,TABLES,FIGURES
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for folder in (*STAGES,'plots','resources','logs','artifacts','checkpoints','stage_3_aggregation'):
                (root/folder).mkdir(exist_ok=True)
            study=Study(root,parent_configuration(),'fixture',root/'local',SimpleNamespace(workers=2),SimpleNamespace(set=lambda *a:None))
            study.stage=9; study.selected='Q_OAS'; study.confirmation=dict(passed=True)
            study.scale=[dict(q_method='Q_OAS',scale_robust=True)]
            for row in paired_fixture().to_dict('records'):
                row.update(stage='P',q_method='Q_OAS')
                meta={k:row[k] for k in ('cell','method','network','replicate')}
                value=dict(row=row,q_hat=np.full(20,.5),attribution=[],
                    residual={**meta,'rho_off':.15,'max_abs_offdiag_correlation':.1})
                for key in ('latent','A_recovery','A_ranking','B_recovery','B_response','Q_recovery','spectral','GC_ranking'):
                    value[key]=dict(row)
                if row['cell'].endswith('QEST'):
                    value['attribution']=[{**meta,'spectral_variant':variant,'active_spectral_gc_NRMSE':.8} for variant in
                        ('production_Ahat_Qhat','A_error_only_Ahat_Qtrue','Q_error_only_Atrue_Qhat')]
                study.evaluations.append(value)
                study.fit_rows.append({**row,'name':str(len(study.fit_rows)),'wall_seconds':10.,'CPU_seconds':9.,'peak_RAM_bytes':100000000,
                    'fit_numerical_wall_seconds':9.,'fit_numerical_CPU_seconds':8.})
            study.support_rows=support_fixture().to_dict('records')
            study.support_stability=[dict(cell=c,support_Jaccard=.8) for c in paired_fixture().cell.unique()]
            for name in ('experiment_config.json','historical_input_hashes.json','input_integrity.json','frozen_screen_rule.json','frozen_kernel.json'):
                atomic_json(dict(fixture=True),root/name)
            (root/'source_manifest.csv').write_text('fixture\nTrue\n')
            result=finish(study,'COMPLETED')
            self.assertEqual(result['scientific_status'],'OAS_Q_SELECTED_CURRENT_AND_SCALE_ROBUST')
            for name in TABLES:
                self.assertGreater((root/(name+'.csv')).stat().st_size,0)
            for name in FIGURES:
                self.assertGreater((root/'plots'/(name+'.png')).stat().st_size,1000)
            self.assertTrue((root/STAGES[5]/'factorial_effects.csv').exists())
            self.assertIn('PROVISIONAL FOR TRF-B',(root/'scientific_report.md').read_text(encoding='utf8'))

    def test_first_failure_survives_secondary_control_io(self):
        executor=Executor.__new__(Executor)
        executor.lock=threading.RLock(); executor.reason=None; executor.first_failure=None
        executor.active={'one':{}}; executor.cache=Path('.')
        with patch('src.stats.qshrink38_execution.atomic_json',side_effect=PermissionError('secondary control write')):
            executor.request_stop('original resource failure','RESOURCE_STOP')
            executor.request_stop('later worker failure','WORKER_FAILURE')
        self.assertEqual(executor.first_failure['category'],'RESOURCE_STOP')
        self.assertEqual(executor.first_failure['reason'],'original resource failure')
        self.assertEqual(len(executor.first_failure['secondary_control_io_errors']),2)

    def test_operational_and_numerical_failure_categories_are_distinct(self):
        from src.stats.qshrink38_worker import failure_category,CoordinatorLost,ResourceStop
        self.assertEqual(failure_category(CoordinatorLost('parent exited')),'WORKER_FAILURE')
        self.assertEqual(failure_category(ResourceStop('RAM cap')),'RESOURCE_STOP')
        self.assertEqual(failure_category(PermissionError('checkpoint')),'CONTROL_FILE_IO_FAILURE')
        self.assertEqual(failure_category(np.linalg.LinAlgError('factorization')),'NUMERICAL_LINEAR_ALGEBRA_FAILURE')

    def test_fit_cap_is_a_scientific_outcome_not_a_worker_crash(self):
        from src.stats import qshrink38_worker as implementation
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'durable'; cache=Path(directory)/'local'
            (root/'logs').mkdir(parents=True); (cache/'logs').mkdir(parents=True)
            old,_,_,selected=frozen_inputs(); cfg={**old,'kernel_matrix':selected['core_kernel']}
            unit(root,'fixture','data',lambda:dict(data=tiny_data()))
            job=dict(root=str(root),cache=str(cache),config=cfg,digest='fixture',name='cap',started=time.perf_counter(),elapsed_before=0.,
                remaining_wall_seconds=3600.,spec=dict(kind='fit',method='IND-DENSE',q_method='Q_FIX_010',data_name='data',maximum=3,
                    input_hashes={},meta=dict(cell='BEST_QEST',method='IND-DENSE',operation='fit')))
            request=cache/'request.json'; atomic_json(job,request)
            with patch.object(implementation,'configuration',return_value=cfg),patch.object(implementation,'verify_threads',return_value=[]):
                implementation.worker(request)
            result=unit(root,'fixture','cap')
            self.assertEqual(result['n_iter'],3)
            self.assertFalse(result['converged'])
            self.assertEqual(result['failure_category'],'SCIENTIFIC_CONVERGENCE_FAILURE')
            from src.stats.qshrink38_metrics import evaluate
            from src.stats.gp_ard_diagnostics import production_spectra
            data=tiny_data(); truth=production_spectra(data['A'],data['Q'],np.linspace(0,np.pi,cfg['n_frequencies']))
            metrics=evaluate(data,result,dict(cell='BEST_QEST',method='IND-DENSE',network=1,replicate=0),truth,cfg,
                OptimizationMonitor(cache/'disabled',enabled=False))
            self.assertFalse(metrics['diagnostics']['feasible'])
            self.assertEqual(metrics['row']['failure_category'],'SCIENTIFIC_CONVERGENCE_FAILURE')
            self.assertIn('active_lag_vector_RMSE',metrics['A_recovery'])
            executor=Executor.__new__(Executor); executor.root=root; executor.digest='fixture'
            with patch.object(executor,'_process',side_effect=AssertionError('duplicated completed work')):
                again,cost=executor.run('cap',job['spec'])
            np.testing.assert_array_equal(again['Q'],result['Q'])

    def test_mid_iteration_stop_restores_complete_state_and_resumes(self):
        from src.stats import qshrink38_worker as implementation
        from src.ssm.restart38_model import RestartMixin
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'durable'; cache=Path(directory)/'local'
            (root/'logs').mkdir(parents=True); (cache/'logs').mkdir(parents=True)
            old,_,_,selected=frozen_inputs(); cfg={**old,'kernel_matrix':selected['core_kernel']}; data=tiny_data()
            unit(root,'fixture','data',lambda:dict(data=data))
            job=dict(root=str(root),cache=str(cache),config=cfg,digest='fixture',name='resume',started=time.perf_counter(),elapsed_before=0.,
                remaining_wall_seconds=3600.,spec=dict(kind='fit',method='IND-DENSE',q_method='Q_OAS',data_name='data',maximum=8,
                    input_hashes={},meta=dict(cell='BEST_QEST',method='IND-DENSE',operation='fit')))
            request=cache/'request.json'; atomic_json(job,request)
            original=RestartMixin.smooth
            def stop(model,*args):
                if getattr(model,'monitor_iteration_',0)==3:
                    atomic_json(dict(reason='test graceful stop'),cache/'logs/resume_control.json')
                return original(model,*args)
            with patch.object(implementation,'configuration',return_value=cfg),patch.object(implementation,'verify_threads',return_value=[]),\
                patch.object(RestartMixin,'smooth',new=stop):
                with self.assertRaises(implementation.ResourceStop):
                    implementation.worker(request)
            saved=resumed_model(cache,root,'fixture','resume')
            self.assertEqual(saved.n_iter_,2); self.assertEqual(len(saved.qshrink_trace_),2)
            (cache/'logs/resume_control.json').unlink()
            with patch.object(implementation,'configuration',return_value=cfg),patch.object(implementation,'verify_threads',return_value=[]):
                implementation.worker(request)
            actual=unit(root,'fixture','resume')
            reference=make_model(data,'IND-DENSE','BEST_QEST',cfg,'Q_OAS',OptimizationMonitor(cache/'disabled',enabled=False),maximum=8)
            reference.fit_latent(data['y'],data['u'])
            for actual_key,reference_key in (('A','A_mean_matrices_'),('B','B_matrices'),('Q','Q'),('alpha_mean','alpha_mean_'),('state_mean','smoothed_state_mean_')):
                np.testing.assert_array_equal(actual[actual_key],getattr(reference,reference_key))

    def test_covariance_blocks_resume_without_duplicate_random_draws(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'stage_6_covariance_scaling').mkdir()
            cfg=dict(scale=dict(dimensions=[20],samples=[250],scenarios=['S0','S1','S2'],replicates=2,
                base_seed=3883000,permutation_seed=3883100))
            first=covariance_ladder(root,'fixture',cfg,None,SimpleNamespace(set=lambda *a:None))
            with patch('src.stats.qshrink38_scaling.np.random.default_rng',side_effect=AssertionError('duplicate draws')):
                second=covariance_ladder(root,'fixture',cfg,None,SimpleNamespace(set=lambda *a:None))
            self.assertEqual(first,second)

    def test_frozen_geometry_tie_uses_36_not_a_new_40_source_geometry(self):
        records=proxy_inventory()
        self.assertEqual([r['M_x'] for r in records],[20,36,60,84])
        self.assertEqual([r['maximum'] for r in records],[400,200,50,10])


if __name__=='__main__':
    unittest.main()
