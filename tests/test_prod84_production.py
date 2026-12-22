"""37J frozen-model equivalence, data lineage, checkpoint and report safety."""
from src.utils.prod84_environment import configure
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
from src.stats.prod84_support import (configuration,unit,file_hash,atomic_json,atomic_csv,historical_data,
    C_SHA,SCREEN_SHA,KERNEL_SHA,STAGES)
from src.utils.prod84_monitor import ProductionMonitor
from src.ssm.scale84_model import make_model
from src.stats.scale84_smoke import tiny_data
from src.stats.scale84_support import frozen_inputs
from src.ssm.tempered_screen import frozen_screen_scores,make_support
from src.stats.prod84_metrics import evaluate,audit_support,describe
from src.stats.prod84_jobs import checkpoint_due,valid_model,ProductionFailure,run_job


class ProductionTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.cfg=configuration()
        self.null=ProductionMonitor(self.root/'disabled',enabled=False)

    def test_design_and_exact_kernel_identity(self):
        _,_,_,selected=frozen_inputs()
        self.assertEqual((self.cfg['M_x'],self.cfg['M_y'],self.cfg['p'],self.cfg['T']),(84,155,5,1000))
        self.assertEqual(self.cfg['bootstrap_seed'],4079000)
        self.assertEqual(self.cfg['maximum_iterations'],1200)
        self.assertEqual(self.cfg['checkpoint_every_iterations'],10)
        self.assertEqual(self.cfg['kernel_SHA256'],KERNEL_SHA)
        np.testing.assert_array_equal(self.cfg['kernel_matrix'],selected['core_kernel'])
        self.assertEqual(self.cfg['screen_SHA256'],SCREEN_SHA)
        self.assertIn('descriptive only',self.cfg['geometry_static_gate'])

    def test_load_exact_historical_dataset_and_oracle_without_simulation(self):
        with patch('src.ssm.oracle_boundary_smoother.oracle_smoother',side_effect=AssertionError('oracle rerun')), \
             patch('src.ssm.ssm_varx_p_simulator.generate_ssm_varx_p_data',side_effect=AssertionError('regenerated data')):
            context=historical_data(self.cfg,380100,0)
        self.assertEqual(context['data']['C'].shape,(155,84))
        self.assertEqual(context['data']['x'].shape,(1000,84))
        self.assertEqual(context['meta']['observation_seed'],3851000)
        self.assertEqual(set(context['array_hashes']),{'A','B','Q','C','R','x','u','y','mask'})
        self.assertAlmostEqual(context['oracle']['smoothed']['global_correlation'],.9584786357399164)

    def test_checkpoint_cadence_and_converged_boundary(self):
        for n in (0,10,20,600,1200):
            self.assertTrue(checkpoint_due(SimpleNamespace(n_iter_=n,converged_=False,max_iter=1200)))
        self.assertFalse(checkpoint_due(SimpleNamespace(n_iter_=9,converged_=False,max_iter=1200)))
        self.assertTrue(checkpoint_due(SimpleNamespace(n_iter_=23,converged_=True,max_iter=1200)))

    def test_enriched_monitor_does_not_change_dense_fit(self):
        data=tiny_data()
        cfg={**self.cfg,'maximum_iterations':5}
        expected=make_model(data,'IND-DENSE',cfg,self.null).fit_latent(data['y'],data['u'])
        with ProductionMonitor(self.root/'monitor',sample=False) as monitor:
            actual=make_model(data,'IND-DENSE',cfg,monitor)
            monitor.model=actual
            actual.fit_latent(data['y'],data['u'])
        np.testing.assert_array_equal(expected.A_mean_matrices_,actual.A_mean_matrices_)
        np.testing.assert_array_equal(expected.alpha_mean_,actual.alpha_mean_)
        self.assertEqual(expected.converged_,actual.converged_)
        import pandas as pd
        iterations=pd.read_csv(self.root/'monitor/iteration_timing.csv')
        for key in ('mean_alpha','median_alpha','number_effectively_active_groups','peak_RSS_GiB','CPU_core_equivalents','normalized_CPU_percent','objective_or_ELBO'):
            self.assertIn(key,iterations)
        projections=pd.read_csv(self.root/'monitor/runtime_projection.csv')
        self.assertEqual(list(projections.iteration),[5])
        self.assertFalse(projections.used_for_stopping.any())

    def test_restricted_methods_match_historical_37g(self):
        from src.ssm.tempered_refit import make_model as historical_model
        data=tiny_data()
        cfg={**self.cfg,'maximum_iterations':3}
        dense=make_model(data,'IND-DENSE',cfg,self.null).fit_latent(data['y'],data['u'])
        smooth=dense.smooth(data['y'],data['u'],dense.A_mean_matrices_)
        stats=dense._compute_posterior_sufficient_statistics(smooth,data['u'])
        values=frozen_screen_scores(dense.alpha_mean_,stats['S_zz'],stats['S_zx'])
        oldcfg,rule_path,_,_=frozen_inputs()
        oldcfg={**oldcfg,'maximum_iterations':3}
        support=make_support(dense.alpha_mean_,np.asarray(dense.A_mean_matrices_),values,json.loads(rule_path.read_text()),SCREEN_SHA)
        for method in ('IND-HARD-REFIT','G2_TDC_025'):
            actual=make_model(data,method,cfg,self.null,support).fit_latent(data['y'],data['u'])
            historical_method='G0_IDENTITY' if method=='IND-HARD-REFIT' else method
            reference=historical_model(data,historical_method,oldcfg,support=support,coarse_sources=support['sources'])
            reference.fit_latent(data['y'],data['u'])
            np.testing.assert_array_equal(actual.A_mean_matrices_,reference.A_mean_matrices_)
            np.testing.assert_array_equal(actual.alpha_mean_,reference.alpha_mean_)

    def test_model_checkpoint_resume_matches_uninterrupted_fit(self):
        from src.utils.gp_nonvar_model_checkpoint import save_model,load_model
        data=tiny_data()
        full=make_model(data,'IND-DENSE',{**self.cfg,'maximum_iterations':12},self.null).fit_latent(data['y'],data['u'])
        partial=make_model(data,'IND-DENSE',{**self.cfg,'maximum_iterations':10},self.null).fit_latent(data['y'],data['u'])
        path=self.root/'model.pkl'
        save_model(partial,path,'fixture')
        resumed=load_model(path,'fixture')
        resumed.attach_monitor(self.null,'IND_DENSE')
        resumed.max_iter=12
        resumed.fit_latent(data['y'],data['u'])
        np.testing.assert_array_equal(full.A_mean_matrices_,resumed.A_mean_matrices_)
        np.testing.assert_array_equal(full.alpha_mean_,resumed.alpha_mean_)

    def test_finite_guard_rejects_invalid_offdiagonal_precision(self):
        data=tiny_data()
        model=make_model(data,'IND-DENSE',{**self.cfg,'maximum_iterations':1},self.null).fit_latent(data['y'],data['u'])
        valid_model(model,None)
        model.alpha_mean_[0,1]=np.nan
        with self.assertRaises(FloatingPointError):
            valid_model(model,None)

    def test_new_metrics_match_historical_and_oracle_gap(self):
        from src.stats.scale84_metrics import evaluate as old_evaluate
        from src.stats.oracle_boundary_metrics import recovery
        data=tiny_data()
        model=make_model(data,'IND-DENSE',{**self.cfg,'maximum_iterations':2},self.null).fit_latent(data['y'],data['u'])
        m=len(data['Q'])
        fit={'A':np.asarray(model.A_mean_matrices_),'alpha_mean':model.alpha_mean_,'state_mean':model.smoothed_state_mean_,
            'retained':np.ones((m,m),bool),'converged':model.converged_,'n_iter':model.n_iter_,
            'last_iteration':model.history_[-1],'final_radius':.7}
        oracle,_p,_m=recovery(fit['state_mean'],data['x'])
        meta={'network':1,'replicate':0,'method':'IND-DENSE'}
        old=old_evaluate(data,fit,meta,None,self.cfg,self.null)
        new=evaluate(data,fit,{'smoothed':oracle},meta,None,self.cfg,self.null)
        for table in ('A_recovery','ranking_A','spectral','gc_ranking'):
            self.assertEqual(new[table],old[table])
        self.assertEqual(new['oracle_gap']['delta_r_oracle'],0.)
        self.assertEqual(new['oracle_gap']['MSE_ratio_to_oracle'],1.)
        self.assertAlmostEqual(new['latent']['normalized_state_MSE'],oracle['normalized_state_MSE'])

    def test_support_capacity_and_zero_degree(self):
        m=20
        truth=np.zeros((m,m),bool)
        truth[0,1:19]=True
        sources=tuple(np.array([i,*[j for j in range(m) if j!=i][:16]]) for i in range(m))
        retained=np.zeros((m,m),bool)
        for i,row in enumerate(sources):
            retained[i,row]=True
        provenance=np.zeros((m,m),int)
        provenance[retained]=1
        np.fill_diagonal(provenance,0)
        summary,targets,capacity=audit_support({'sources':sources,'retained':retained,'provenance':provenance},truth,{})
        self.assertEqual(capacity['unavoidable_missed_edges_at_cap_16'],2)
        self.assertEqual(capacity['number_targets_true_in_degree_gt_16'],1)
        self.assertEqual(targets[1]['target_recall'],1.)
        self.assertIn('fraction_targets_with_any_missed_active_edge',summary)

    def test_failure_labels_and_no_pilot_accuracy_gate(self):
        import inspect
        from src.stats.prod84_workflow import Study,pilot_failure_status
        self.assertEqual(pilot_failure_status('IND-DENSE','compute','fit'),'37J_PILOT_IND_DENSE_COMPUTE_FAILURE')
        self.assertEqual(pilot_failure_status('G2_TDC_025','numerical','fit'),'37J_PILOT_RESTRICTED_REFIT_FAILURE')
        self.assertEqual(pilot_failure_status('G2_TDC_025','spectral','spectral'),'37J_PILOT_SPECTRAL_FAILURE')
        source=inspect.getsource(Study.run)
        before_full=source[:source.index("with self.monitor.stage('STAGE_2_FULL_SCALE')")]
        self.assertNotIn('describe(',before_full)
        self.assertNotIn('support_gate(',before_full)

    def test_final_status_precedence(self):
        from src.stats.scale84_benchmark import BENCHMARK
        result={'method_means':{'G2_TDC_025':{'active_RMSE':.01,'zero_RMSE':.001,'active_spectral_gc_NRMSE':.1,
            'A_norm_AUPRC':.9,'GC_AUPRC':.9,'global_correlation':.99}},'checks':{'incremental_value':False},'passed':False}
        with patch('src.stats.prod84_metrics.assess',return_value=result),patch('src.stats.prod84_metrics.support_gate',return_value={'passed':False}):
            status,_=describe([],[],BENCHMARK)
        self.assertEqual(status,'SCALE_84X155_SCREEN_DEGRADED')
        with patch('src.stats.prod84_metrics.assess',return_value=copy.deepcopy(result)),patch('src.stats.prod84_metrics.support_gate',return_value={'passed':True}):
            status,_=describe([],[],BENCHMARK)
        self.assertEqual(status,'SCALE_84X155_GP_INCREMENTAL_VALUE_LOST')

    def test_cached_compute_failure_cannot_reset_budget(self):
        for name in ('artifacts','logs'):
            (self.root/name).mkdir()
        unit(self.root,'fixture','fit',lambda:42)
        atomic_json({'configuration_digest':'fixture','failure_kind':'compute','reason':'hard wall time'},self.root/'logs/fit_resources.json')
        with patch('src.stats.prod84_jobs.verify_job'),self.assertRaises(ProductionFailure):
            run_job(self.root,'fixture','fit',{},None,None)

    def test_truth_worker_subprocess_and_cache(self):
        for name in ('artifacts','logs','checkpoints','resources'):
            (self.root/name).mkdir()
        unit(self.root,'fixture','data',lambda:{'data':tiny_data()})
        job={'kind':'truth_gc','config':self.cfg,'data_name':'data','meta':{'network':1,'replicate':0,'dataset_id':'fixture','method':'TRUTH_GC'},
            'input_hashes':{str(self.root/'artifacts/data.pkl'):file_hash(self.root/'artifacts/data.pkl')}}
        class Quiet:
            def set(self,*args):
                pass
        with ProductionMonitor(self.root/'resources/coordinator',status_path=self.root/'monitor_live.json',follow_status=True) as monitor:
            value,cost=run_job(self.root,'fixture','truth',job,monitor,Quiet())
            self.assertEqual(value.shape,(128,10,10))
            self.assertGreater(cost['CPU_seconds'],0)
            paths=list((self.root/'resources').iterdir())
            again,_=run_job(self.root,'fixture','truth',job,monitor,Quiet())
            np.testing.assert_array_equal(value,again)
            self.assertEqual(paths,list((self.root/'resources').iterdir()))

    def test_single_updating_progress_line(self):
        from src.utils.prod84_progress import ProductionProgress
        stream=io.StringIO()
        with ProductionProgress(self.root,stream=stream) as progress:
            progress.set('first',1)
            progress.set('second',2)
        self.assertEqual(stream.getvalue().count('\n'),1)
        self.assertIn('37J',stream.getvalue())

    def test_full_report_fixture_bootstrap_and_integrity(self):
        from src.stats.prod84_workflow import Study
        from src.stats.prod84_reporting import finish,refresh_and_integrity,SCIENCE,COMPUTE,FIGURES
        from src.utils.pipeline_resource_monitor import aggregate_resource_sessions
        from src.stats.scale84_benchmark import BENCHMARK
        from src.stats.oracle_boundary_metrics import recovery
        for name in STAGES+('artifacts','checkpoints','logs','resources','plots'):
            (self.root/name).mkdir()
        data=tiny_data()
        model=make_model(data,'IND-DENSE',{**self.cfg,'maximum_iterations':2},self.null).fit_latent(data['y'],data['u'])
        m=len(data['Q'])
        fit={'A':np.asarray(model.A_mean_matrices_),'alpha_mean':model.alpha_mean_,'state_mean':model.smoothed_state_mean_,
            'retained':np.ones((m,m),bool),'converged':True,'n_iter':2,'last_iteration':model.history_[-1],'final_radius':.7}
        oracle,_,_=recovery(fit['state_mean'],data['x'])
        base=evaluate(data,fit,{'smoothed':oracle},{'network':380100,'replicate':0,'method':'IND-DENSE'},None,self.cfg,self.null)
        with ProductionMonitor(self.root/'resources/coordinator',sample=False,
                metadata={'network':380100,'replicate':0,'method':'IND-DENSE'}) as monitor:
            with monitor.stage('RUN'):
                with monitor.stage('METHOD_WORK_UNIT',network=380100,replicate=0,method='IND-DENSE'):
                    with monitor.timer('IND_DENSE/FINAL_SMOOTHER'):
                        with monitor.timer('IND_DENSE/KALMAN_FILTER'):
                            pass
                monitor.iteration(iteration=1,iteration_wall_seconds=.01,objective=1.,relative_parameter_change=.1,
                    spectral_radius=.7,number_active_groups=90)
        study=Study(self.root,self.cfg,'fixture',monitor,None)
        study.status='SCALE_84X155_ESTIMATOR_ACCURACY_DEGRADED'
        study.benchmark=BENCHMARK
        for ni,n in enumerate(self.cfg['networks']):
            for r in range(3):
                for method in self.cfg['methods']:
                    e=copy.deepcopy(base)
                    for key in ('row','latent','A_recovery','ranking_A','gc_ranking','spectral','oracle_gap'):
                        e[key].update(network=n,replicate=r,method=method)
                    e['A_recovery']['active_RMSE']+=ni*.01
                    study.records['evaluations'].append(e)
                    study.records['fits'].append({'network':n,'replicate':r,'method':method,'wall_seconds':1.,'CPU_seconds':.5,
                        'peak_RAM_bytes':100000000,'n_iter':2,'actual_smoother_calls':3,'filter_seconds':.1,'RTS_seconds':.2})
        for name in ('experiment_config','input_hashes','network_hashes','data_hashes','geometry_hash','screen_hash','kernel_hash','software_versions'):
            atomic_json({},self.root/(name+'.json'))
        atomic_csv([{'path':p,'SHA256':h} for p,h in self.cfg['implementation_hashes'].items()],self.root/'source_manifest.csv')
        resources=aggregate_resource_sessions(self.root)
        # Fake metrics exercise report structure only, never a production fit.
        finish(study,resources)
        refresh_and_integrity(study,resources)
        self.assertTrue(all((self.root/(name+'.csv')).exists() for name in SCIENCE+COMPUTE))
        self.assertEqual(len(list((self.root/'plots').glob('*.png'))),len(FIGURES))
        report=(self.root/'execution_report.md').read_text(encoding='utf8')
        self.assertTrue(report.strip().endswith('84-source, 155-sensor MEG setting.'))
        self.assertTrue(json.loads((self.root/'output_integrity.json').read_text())['passed'])
        import pandas as pd
        bootstrap=pd.read_csv(self.root/'cluster_bootstrap_summary.csv')
        self.assertEqual(set(bootstrap.seed),{4079000})
        self.assertEqual(set(bootstrap.resamples),{5000})
        self.assertFalse((self.root/'_COMPLETED.json').exists())

    def test_failed_pilot_does_not_launch_remaining_datasets(self):
        from src.stats.prod84_workflow import Study
        study=Study(self.root,self.cfg,'fixture',self.null,None)
        study.preflight=lambda:None
        study.save=lambda:None
        calls=[]
        def dataset(n,r):
            calls.append((n,r))
            raise ProductionFailure('compute','fixture hard limit','fit')
        study.dataset=dataset
        with self.assertRaises(ProductionFailure):
            study.run()
        self.assertEqual(calls,[(380100,0)])
        self.assertFalse(study.pilot['continue_to_full_scale'])

    def test_exclusive_leaf_timing_does_not_double_count_smoother(self):
        import time
        with ProductionMonitor(self.root/'monitor',sample=False) as monitor:
            with monitor.timer('IND_DENSE/FINAL_SMOOTHER',method='IND-DENSE'):
                with monitor.timer('IND_DENSE/KALMAN_FILTER',method='IND-DENSE'):
                    time.sleep(.01)
                with monitor.timer('IND_DENSE/RTS_SMOOTHER',method='IND-DENSE'):
                    time.sleep(.01)
        inclusive=next(r['wall_seconds'] for r in monitor.timings.values() if r['stage'].endswith('FINAL_SMOOTHER'))
        exclusive=sum(r['exclusive_wall_seconds'] for r in monitor.leaf_rows.values())
        self.assertLess(abs(exclusive-inclusive),.01)


if __name__=='__main__':
    unittest.main()
