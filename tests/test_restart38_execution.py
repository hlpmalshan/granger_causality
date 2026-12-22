"""Exact solver arithmetic, strict continuation and resumable execution contracts."""
from src.utils.restart38_environment import configure
configure()
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
import numpy as np
from src.ssm.restart38_drive import lagged_input_features,compute_exogenous_drive,basis_filtered_features
from src.ssm.restart38_kalman import drive_smoother,SOLVERS
from src.ssm.restart38_model import make_model,strict_converged,extension_gate,ConvergenceFailure
from src.ssm.bq38_model import make_model as historical_model
from src.stats.restart38_validation import raw_step,outer_once,parameter_errors
from src.stats.scale84_smoke import tiny_data
from src.stats.scale84_support import frozen_inputs,SCREEN_SHA
from src.ssm.tempered_screen import frozen_screen_scores,make_support
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.opt38_io import save_checkpoint,flush_checkpoint,resumed_model
from src.utils.restart38_io import unit
from src.utils.restart38_paging import paging_safe,pressure_diagnostics,resource_sample,PagingCounters,POLICY,MiB
from src.stats.restart38_parallel import choose_workers,cached_selection
configure()


def row(alpha=1.5e-4):
    return dict(A_relative_change=5e-5,alpha_relative_change=alpha,B_relative_change=5e-5,
        Q_relative_change=5e-5,observed_log_likelihood_relative_change=5e-7)


class DriveTests(unittest.TestCase):
    def test_arbitrary_lags_and_multichannel_drive(self):
        rng=np.random.default_rng(3882000)
        u=rng.normal(size=(25,2))
        for nb in (1,3,21,30):
            B=rng.normal(size=(nb,4,2))
            expected=np.zeros((25,4))
            for t in range(25):
                for lag in range(min(nb,t+1)):
                    expected[t]+=B[lag]@u[t-lag]
            features=lagged_input_features(u,nb)
            np.testing.assert_allclose(compute_exogenous_drive(B,features),expected,rtol=1e-13,atol=1e-13)
            self.assertEqual(features.shape,(25,2*nb))
        self.assertEqual(lagged_input_features(u[:,0],21).shape,(25,21))

    def test_basis_features_match_direct_convolution_and_free_coefficients(self):
        rng=np.random.default_rng(3882001)
        u=rng.normal(size=(25,2)); basis=rng.normal(size=(21,3)); theta=rng.normal(size=(4,6))
        expected=np.zeros((25,3,2))
        for t in range(25):
            for lag in range(min(21,t+1)):
                expected[t]+=basis[lag,:,None]*u[t-lag]
        features=basis_filtered_features(u,basis)
        np.testing.assert_allclose(features,expected.reshape(25,6),rtol=1e-13,atol=1e-13)
        B=np.einsum('mrc,lr->lmc',theta.reshape(4,3,2),basis)
        np.testing.assert_allclose(compute_exogenous_drive(theta,features),
            compute_exogenous_drive(B,lagged_input_features(u,21)),rtol=1e-13,atol=1e-13)

    def test_q20_does_not_increase_companion_dimension(self):
        u=np.ones((25,1)); A=np.zeros((5,20,20)); A[0]=.3*np.eye(20)
        g=compute_exogenous_drive(np.zeros((21,20,1)),lagged_input_features(u,21))
        result=drive_smoother(np.zeros((25,3)),g,A,np.ones((3,20)),.5*np.eye(20),.6*np.eye(3),full=True)
        self.assertEqual(result['filter']['P_pred'].shape,(25,100,100))
        self.assertEqual((lagged_input_features(np.ones((1000,1)),21).nbytes-
            lagged_input_features(np.ones((1000,1)),3).nbytes),144000)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.data=tiny_data()
        old,rule,_,selected=frozen_inputs()
        self.config={**old,'maximum_iterations':3,'kernel_matrix':selected['core_kernel']}
        self.rule=json.loads(rule.read_text())
        self.monitor=OptimizationMonitor(self.root/'disabled',enabled=False)

    def model(self,solver='BLOCK_FILTER_STRUCTURED_RTS',cell='BEST_QEST',method='IND-DENSE',support=None):
        return make_model(self.data,method,cell,self.config,solver,self.monitor,support)

    def test_full_posterior_and_all_moments_match_historical(self):
        for cell in ('BKNOWN_QKNOWN','BEST_QKNOWN','BKNOWN_QEST'):
            parent=self.model('DENSE_HISTORICAL',cell)
            parent.fit_latent(self.data['y'],self.data['u'],step_limit=3)
            ref,stats,_=raw_step(parent,self.data,'DENSE_HISTORICAL',True)
            for solver in SOLVERS:
                new,actual,_=raw_step(parent,self.data,solver,True) if solver!='DENSE_HISTORICAL' else (ref,stats,None)
                for section,keys in (('filter',('x_pred','P_pred','x_filt','P_filt')),('smoother',('x_smooth','P_smooth','P_lag_one'))):
                    for key in keys:
                        np.testing.assert_allclose(new[section][key],ref[section][key],rtol=1e-9,atol=1e-10)
                for key in ('S_zz','S_zx','S_xx'):
                    np.testing.assert_allclose(actual[key],stats[key],rtol=1e-9,atol=1e-10)
                for key in stats['raw_moments']:
                    np.testing.assert_allclose(actual['raw_moments'][key],stats['raw_moments'][key],rtol=1e-9,atol=1e-10)
                self.assertLessEqual(abs(new['log_likelihood']-ref['log_likelihood']),1e-8)

    def test_historical_driver_is_bitwise_unchanged(self):
        for cell in ('BKNOWN_QKNOWN','BEST_QEST'):
            old=historical_model(self.data,'IND-DENSE',cell,self.config,self.monitor)
            old.fit_latent(self.data['y'],self.data['u'])
            new=self.model('DENSE_HISTORICAL',cell).fit_latent(self.data['y'],self.data['u'],step_limit=3)
            for key in ('A_mean_matrices_','alpha_mean_','B_matrices','Q','smoothed_state_mean_','filtered_state_mean_'):
                np.testing.assert_array_equal(getattr(old,key),getattr(new,key))

    def test_both_refits_keep_cold_BQ_and_shared_screen(self):
        dense=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=3)
        stats=dense._compute_posterior_sufficient_statistics(dense.smooth(self.data['y'],self.data['u'],dense.A_mean_matrices_),self.data['u'])
        support=make_support(dense.alpha_mean_,np.asarray(dense.A_mean_matrices_),
            frozen_screen_scores(dense.alpha_mean_,stats['S_zz'],stats['S_zx']),self.rule,SCREEN_SHA)
        for method in ('IND-HARD-REFIT','G2_TDC_025'):
            a=self.model('DENSE_HISTORICAL',method=method,support=support)
            b=self.model(method=method,support=support)
            np.testing.assert_array_equal(b.B_matrices,np.zeros_like(self.data['B']))
            np.testing.assert_array_equal(b.Q,.5*np.eye(10))
            self.assertEqual(a.initialization_hashes_,b.initialization_hashes_)
            a.fit_latent(self.data['y'],self.data['u'],step_limit=1)
            b.fit_latent(self.data['y'],self.data['u'],step_limit=1)
            errors=parameter_errors(b,a,'fixture',method,1)
            self.assertTrue(all(errors[k]<=1e-9 for k in ('D_A','D_B','D_Q','D_alpha','objective_relative_error','radius_absolute_error')))

    def test_twenty_iterations_and_checkpoint_resume(self):
        full=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=20)
        dense=self.model('DENSE_HISTORICAL').fit_latent(self.data['y'],self.data['u'],step_limit=20)
        errors=parameter_errors(full,dense,'fixture','structured',20)
        self.assertTrue(all(errors[k]<=1e-8 for k in ('D_A','D_B','D_Q','D_alpha')))
        partial=self.model().fit_latent(self.data['y'],self.data['u'],step_limit=7)
        save_checkpoint(partial,self.root/'local',self.root/'durable','fixture','fit')
        flush_checkpoint(self.root/'local',self.root/'durable','fixture','fit')
        resumed=resumed_model(self.root/'local',self.root/'durable','fixture','fit')
        self.assertFalse(any(k.startswith('_restart38_cache') for k in resumed.__dict__))
        resumed.attach_monitor(self.monitor,'resume')
        resumed.fit_latent(self.data['y'],self.data['u'],step_limit=13)
        for key in ('A_mean_matrices_','alpha_mean_','B_matrices','Q','smoothed_state_mean_'):
            np.testing.assert_array_equal(getattr(full,key),getattr(resumed,key))
        with self.assertRaises(ValueError):
            resumed_model(self.root/'local',self.root/'durable','changed-fixture','fit')

    def test_jitter_subtraction_is_required_for_historical_joseph_covariance(self):
        # A deliberately visible existing innovation jitter makes omission detectable.
        from src.ssm.kalman_varx_p import _safe_logdet_spd
        def larger_jitter(S):
            return _safe_logdet_spd(S,jitter=1e-4)
        A=np.zeros((2,2,2)); A[0]=.2*np.eye(2)
        inputs=(np.ones((5,2)),np.zeros((5,2)),A,np.eye(2),.5*np.eye(2),.6*np.eye(2))
        with patch('src.ssm.restart38_kalman._safe_logdet_spd',side_effect=larger_jitter):
            ref=drive_smoother(*inputs,solver='DENSE_HISTORICAL',full=True)
            out=drive_smoother(*inputs,solver='BLOCK_FILTER_STRUCTURED_RTS',full=True)
        np.testing.assert_allclose(out['filter']['P_filt'],ref['filter']['P_filt'],rtol=1e-13,atol=1e-13)


class ContinuationTests(unittest.TestCase):
    def history(self):
        return [row(x) for x in np.linspace(1.8e-4,1.5e-4,1200)]

    def test_strict_thresholds_and_required_likelihood(self):
        self.assertTrue(strict_converged(row(9e-5),True,True))
        for key,limit in (('A_relative_change',1e-4),('alpha_relative_change',1e-4),
            ('B_relative_change',1e-4),('Q_relative_change',1e-4),('observed_log_likelihood_relative_change',1e-6)):
            value=row(9e-5); value[key]=limit
            self.assertFalse(strict_converged(value,True,True))

    def test_extension_band_progress_excursions_and_primary_gates(self):
        history=self.history()
        self.assertTrue(extension_gate(history,True,True)['extension_granted'])
        for alpha in (1e-4,2.00001e-4,float('nan')):
            altered=copy.deepcopy(history); altered[-1]['alpha_relative_change']=alpha
            self.assertFalse(extension_gate(altered,True,True)['extension_granted'])
        for key in ('A_relative_change','B_relative_change','Q_relative_change','observed_log_likelihood_relative_change'):
            altered=copy.deepcopy(history); altered[-1][key]=.01
            self.assertFalse(extension_gate(altered,True,True)['extension_granted'])
        flat=[row() for _ in range(1200)]
        # Require an actual decreasing trend, not a fitted roundoff slope on constants.
        self.assertFalse(extension_gate(flat,True,True)['extension_granted'])
        excursion=copy.deepcopy(history); excursion[-2]['alpha_relative_change']=3e-4
        self.assertFalse(extension_gate(excursion,True,True)['extension_granted'])

    def test_absolute_iteration_cap_and_denied_extension(self):
        fake=Mock(); fake.history_=[row(3e-4)]*1200
        fake.estimate_B_=fake.estimate_Q_=True; fake.restart38_extension_granted_=False
        fake.restart38_extension_log_=[]
        from src.ssm.restart38_model import RestartMixin
        with self.assertRaisesRegex(ConvergenceFailure,'extension denied'):
            RestartMixin.fit_latent(fake,None,None)
        fake.history_=[row()]*1600; fake.restart38_extension_granted_=True
        with self.assertRaisesRegex(ConvergenceFailure,'iteration 1600'):
            RestartMixin.fit_latent(fake,None,None)


class ExecutionTests(unittest.TestCase):
    def test_resource_sample_merges_overlapping_memory_fields(self):
        sampler=Mock(); paging=Mock()
        sampler.sample.return_value=dict(system_available_memory_bytes=100,RSS_bytes=42)
        paging.sample.return_value=dict(system_available_memory_bytes=200,paging_counter_available=True)
        sample=resource_sample(sampler,paging,elapsed_seconds=5.,workers=1)
        self.assertEqual(sample['system_available_memory_bytes'],200)
        self.assertEqual(sample['RSS_bytes'],42)
        self.assertEqual(sample['elapsed_seconds'],5.)

    def test_native_resource_readers_merge_without_duplicate_keywords(self):
        from src.utils.pipeline_resource_monitor import ProcessTreeSampler
        paging=PagingCounters()
        try:
            sample=resource_sample(ProcessTreeSampler(),paging,elapsed_seconds=0.)
        finally:
            paging.close()
        self.assertGreater(sample['system_total_memory_bytes'],0)
        self.assertGreaterEqual(sample['system_available_memory_bytes'],0)
        self.assertGreater(sample['RSS_bytes'],0)
        self.assertEqual(sample['paging_policy_version'],POLICY['version'])

    def test_preflight_repair_preserves_verified_gates_and_refuses_scientific_changes(self):
        from src.utils import restart38_preflight_repair as repair
        from src.utils.edge_uq_experiment_support import configuration_digest
        from src.utils.gp_nonvar_io import atomic_json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('artifacts','checkpoints'):
                (root/name).mkdir()
            old=dict(numerical_setting=5,implementation_hashes={'src/stats/restart38_parallel.py':'before'})
            new={**old,'implementation_hashes':{'src/stats/restart38_parallel.py':'after'},'resource_safety':dict(POLICY)}
            atomic_json(old,root/'experiment_config.json')
            old_digest=configuration_digest(old)
            unit(root,old_digest,'solver_validation',lambda:dict(allowed=list(SOLVERS)))
            unit(root,old_digest,'parallelism_benchmark',lambda:dict(status='38A_R_COMPUTE_LIMITED'))
            with patch.object(repair,'configuration',return_value={**new,'numerical_setting':6}):
                with self.assertRaisesRegex(ValueError,'numerical'):
                    repair.migrate(root)
            with patch.object(repair,'configuration',return_value=new),patch.object(repair,'verify_parents',return_value=True):
                ledger=repair.migrate(root)
            self.assertTrue(ledger['numerical_sources_unchanged'])
            self.assertEqual(unit(root,configuration_digest(new),'solver_validation')['allowed'],list(SOLVERS))
            self.assertIsNone(unit(root,configuration_digest(new),'parallelism_benchmark'))
            self.assertEqual(json.loads((root/'experiment_config.json').read_text()),new)
            archive=root/'setup_revisions'/old_digest[:16]
            self.assertTrue((archive/'artifacts/parallelism_benchmark.pkl').exists())

    def test_failed_resource_benchmark_is_retried(self):
        with patch('src.stats.restart38_parallel.artifact',side_effect=[None,dict(status='38A_R_COMPUTE_LIMITED')]):
            self.assertIsNone(cached_selection(Path('.'),'fixture'))
        saved=dict(status='SERIAL_FALLBACK',workers=1,paging_policy_version=POLICY['version'])
        with patch('src.stats.restart38_parallel.artifact',return_value=saved):
            self.assertIs(cached_selection(Path('.'),'fixture'),saved)

    def test_worker_stop_restores_last_complete_iteration_and_resumes(self):
        import time
        from src.stats import restart38_worker as implementation
        from src.ssm.restart38_model import RestartMixin
        from src.utils.gp_nonvar_io import atomic_json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'durable'; cache=Path(directory)/'local'
            (root/'logs').mkdir(parents=True); (cache/'logs').mkdir(parents=True)
            old,_,_,selected=frozen_inputs()
            cfg={**old,'kernel_matrix':selected['core_kernel']}
            data=tiny_data()
            unit(root,'fixture','data',lambda:{'data':data})
            job=dict(root=str(root),cache=str(cache),config=cfg,digest='fixture',name='stop_resume',
                started=time.perf_counter(),elapsed_before=0.,lifetime_elapsed_before=0.,remaining_wall_seconds=3600.,
                spec=dict(kind='fit',method='IND-DENSE',data_name='data',solver=SOLVERS[2],input_hashes={},
                    meta=dict(cell='BEST_QEST',method='IND-DENSE')))
            request=cache/'request.json'; atomic_json(job,request)
            original=RestartMixin.smooth
            def stop_at(iteration):
                def smooth(model,*args):
                    if model.monitor_iteration_==iteration:
                        atomic_json(dict(reason='fixture graceful stop'),cache/'logs/stop_resume_control.json')
                    return original(model,*args)
                return smooth
            for stop,completed in ((3,2),(5,4)):
                (cache/'logs/stop_resume_control.json').unlink(missing_ok=True)
                with patch.object(implementation,'configuration',return_value=cfg),patch.object(implementation,'verify_threads',return_value=[]),\
                    patch.object(RestartMixin,'smooth',new=stop_at(stop)):
                    with self.assertRaises(implementation.ControlledStop):
                        implementation.worker(request)
                state=resumed_model(cache,root,'fixture','stop_resume')
                self.assertEqual(state.n_iter_,completed)
                self.assertEqual(len(state.history_),completed)
                reference=make_model(data,'IND-DENSE','BEST_QEST',cfg,SOLVERS[2],OptimizationMonitor(cache/'disabled',enabled=False))
                reference.fit_latent(data['y'],data['u'],step_limit=completed)
                for field in ('A_mean_matrices_','alpha_mean_','B_matrices','Q','smoothed_state_mean_'):
                    np.testing.assert_array_equal(getattr(state,field),getattr(reference,field))
            self.assertIsNone(unit(root,'fixture','stop_resume'))

    def test_parent_fit_reuse_publishes_cost_before_science_without_new_fit(self):
        from src.stats.restart38_execution import Executor
        from src.stats.restart38_support import parent_configuration,parent_unit
        from src.utils.edge_uq_experiment_support import configuration_digest
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'logs').mkdir()
            executor=Executor.__new__(Executor)
            executor.root=root; executor.digest='fixture'
            executor.config={'parent_38A_digest':configuration_digest(parent_configuration())}
            spec=dict(kind='fit',method='IND-DENSE',meta=dict(cell='BEST_QKNOWN',network=370106,replicate=0,
                run_scope='primary',method='IND-DENSE',operation='fit'))
            value,cost=executor.reuse('primary_C10_370106_0_IND-DENSE_fit',spec)
            reference=parent_unit('primary_C10_370106_0_IND-DENSE_fit')
            np.testing.assert_array_equal(value['A'],reference['A'])
            self.assertEqual(cost['wall_seconds'],0.)
            self.assertEqual(cost['resource_status'],'REUSED')
            with patch('src.stats.restart38_execution.subprocess.Popen',side_effect=AssertionError('must reuse')):
                again,record=executor.run('primary_C10_370106_0_IND-DENSE_fit',spec)
            self.assertEqual(record,cost)
            np.testing.assert_array_equal(again['B'],reference['B'])

    def test_atomic_payload_publication_and_integrity(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path); value=dict(A=np.eye(2))
            with patch('src.utils.restart38_io._commit',side_effect=OSError('interrupted publication')):
                with self.assertRaises(OSError):
                    unit(root,'fixture','state',lambda:value)
            self.assertFalse((root/'artifacts/state.pkl').exists())
            np.testing.assert_array_equal(unit(root,'fixture','state',lambda:value)['A'],value['A'])
            calculate=Mock(side_effect=AssertionError('completed work must not run twice'))
            unit(root,'fixture','state',calculate)
            calculate.assert_not_called()
            (root/'artifacts/state.sha256.json').write_text('{"SHA256":"bad"}')
            with self.assertRaises(ValueError):
                unit(root,'fixture','state')

    def test_paging_streak_and_worker_selection(self):
        samples=[dict(elapsed_seconds=i*5,paging_counter_available=True,pages_input_per_second=0.,
            pages_output_per_second=0.,system_total_memory_bytes=8*1024*MiB,
            system_available_memory_bytes=2*1024*MiB) for i in range(6)]
        self.assertTrue(paging_safe(samples)[0])
        for sample in samples[-3:]:
            sample['pages_input_per_second']=2048.
        self.assertTrue(paging_safe(samples)[0])  # File-backed hard faults with ample RAM.
        for sample in samples[-3:]:
            sample['system_available_memory_bytes']=400*MiB
        self.assertEqual(paging_safe(samples)[1],'SUSTAINED_MEMORY_PRESSURE_WITH_HARD_PAGING')
        samples[-1]['system_available_memory_bytes']=2*1024*MiB
        self.assertTrue(paging_safe(samples)[0])  # Pressure must persist through all three samples.
        samples[-1]['paging_counter_available']=False
        self.assertFalse(paging_safe(samples)[0])
        base=dict(workers=1,completed=True,RAM_safe=True,paging_safe=True,parallel_efficiency=1.,throughput_speedup=1.)
        two={**base,'workers':2,'parallel_efficiency':.70,'throughput_speedup':1.4}
        four={**base,'workers':4,'parallel_efficiency':.60,'throughput_speedup':2.4}
        self.assertEqual(choose_workers([base,two,four])['workers'],2)
        two['paging_safe']=False
        self.assertEqual(choose_workers([base,two,four])['workers'],1)
        base.update(completed=False,RAM_safe=False)
        self.assertEqual(choose_workers([base,two,four])['status'],'38A_R_COMPUTE_LIMITED')

    def test_critical_memory_stops_even_without_paging_telemetry(self):
        samples=[dict(elapsed_seconds=10+i*5,paging_counter_available=False,pages_input_per_second=None,
            pages_output_per_second=None,system_total_memory_bytes=8*1024*MiB,
            system_available_memory_bytes=128*MiB) for i in range(3)]
        self.assertEqual(paging_safe(samples)[1],'SUSTAINED_CRITICAL_LOW_MEMORY')
        samples[-1]['system_available_memory_bytes']=None
        self.assertEqual(paging_safe(samples)[1],'INVALID_OR_MISSING_MEMORY_TELEMETRY')

    def test_low_memory_without_heavy_paging_is_not_an_automatic_failure(self):
        samples=[dict(elapsed_seconds=10+i*5,paging_counter_available=True,pages_input_per_second=100.,
            pages_output_per_second=0.,system_total_memory_bytes=8*1024*MiB,
            system_available_memory_bytes=400*MiB) for i in range(3)]
        self.assertTrue(paging_safe(samples)[0])
        samples[-1]['elapsed_seconds']=40.
        self.assertFalse(paging_safe(samples)[0])  # Stale samples do not establish safe parallelism.

    def test_existing_false_positive_trace_passes_corrected_policy(self):
        # Latest failed serial run had 0.85--1.13 GiB free; these hard faults
        # alone must not imply memory exhaustion by a 0.45 GiB experiment.
        samples=[dict(elapsed_seconds=10+i*5,paging_counter_available=True,pages_input_per_second=rate,
            pages_output_per_second=output,system_total_memory_bytes=8470540288,
            system_available_memory_bytes=available) for i,(rate,output,available) in enumerate(
                [(44.6918,0.,1002610688),(99.9662,42.1426,1113026560),(195.1939,0.,1152966656)])]
        self.assertTrue(paging_safe(samples)[0])
        diagnostics=pressure_diagnostics(samples[0])
        self.assertFalse(diagnostics['low_available_memory'])
        self.assertGreater(diagnostics['hard_paging_bytes_per_second'],0.)

    def test_serial_fallback_requires_memory_safety_but_not_windows_paging_telemetry(self):
        base=dict(workers=1,completed=True,RAM_safe=True,paging_safe=False,parallel_efficiency=1.,throughput_speedup=1.)
        unsafe={**base,'paging_reason':'SUSTAINED_CRITICAL_LOW_MEMORY'}
        self.assertEqual(choose_workers([unsafe])['status'],'38A_R_COMPUTE_LIMITED')
        unknown={**base,'paging_reason':'INSUFFICIENT_OR_MISSING_PAGING_TELEMETRY'}
        self.assertEqual(choose_workers([unknown])['workers'],1)
        self.assertEqual(choose_workers([unknown])['status'],'SERIAL_FALLBACK')


if __name__=='__main__':
    unittest.main()
