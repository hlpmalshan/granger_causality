"""Scientific equivalence, frozen inputs, safe resume and gate behavior for 37H."""
from src.utils.scale84_environment import configure
configure()
import copy
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import unittest
import tempfile
from src.stats.scale84_support import configuration, frozen_inputs, SCREEN_SHA, KERNEL_SHA, unit
from src.stats.scale84_smoke import tiny_data, run_smoke
from src.ssm.scale84_model import make_model
from src.utils.pipeline_resource_monitor import PipelineResourceMonitor
from src.utils.gp_nonvar_model_checkpoint import save_model, load_model

class Scale84Tests(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_frozen_design_and_lineage(self):
        config = configuration()
        _, _, _, selected = frozen_inputs()
        assert config['screen_SHA256'] == SCREEN_SHA
        assert selected['kernel_SHA256'] == KERNEL_SHA
        assert (config['M_x'], config['M_y'], config['p'], config['T']) == (84, 155, 5, 1000)
        assert config['maximum_iterations'] == 1200 and config['workers'] == 1
        assert config['geometry']['coherence_thresholds'] == [0.85, 0.9]
        assert config['geometry']['relaxed_final_coherence_allowed']
        assert config['limits']['RAM_bytes'] == min(32 * 2 ** 30, int(0.85 * config['limits']['physical_RAM_bytes']))

    def test_stage0_bitwise_all_three_estimators_and_rng(self):
        tmp_path = self.tmp_path
        config = configuration()
        _, screen, _, _ = frozen_inputs()
        with PipelineResourceMonitor(tmp_path / 'monitor', sample=False) as monitor:
            result = run_smoke(tmp_path, config, monitor, json.loads(screen.read_text()))
        assert result['passed'] and result['models_checked'] == 3
        assert result['historical_37G_numerically_identical']
        assert (tmp_path / 'monitor/stage_resource_summary.csv').exists()
        assert 'STAGE0_EXPECTED_EXCEPTION' in (tmp_path / 'monitor/pipeline_stage_events.jsonl').read_text()

    def test_smoother_matrices_equal_historical(self):
        tmp_path = self.tmp_path
        config = configuration()
        from src.ssm.gp_moment_meg import timed_smoother
        data = tiny_data()
        monitor = PipelineResourceMonitor(tmp_path / 'disabled', enabled=False)
        model = make_model(data, 'IND-DENSE', config, monitor)
        result = model.smooth(data['y'], data['u'], data['A'])
        old = timed_smoother(data['y'], data['u'], model.F, model.G, model.Q_aug, model.R, model.C_aug, model.nb)
        for name in ('filter', 'smoother'):
            for key, value in old[name].items():
                np.testing.assert_array_equal(result[name][key], value)
        assert old['log_likelihood'] == result['log_likelihood']

    def test_complete_iteration_resume_is_identical_and_monitor_unpickled(self):
        tmp_path = self.tmp_path
        config = configuration()
        cfg = copy.deepcopy(config)
        data = tiny_data()
        null = PipelineResourceMonitor(tmp_path / 'off', enabled=False)
        cfg['maximum_iterations'] = 4
        full = make_model(data, 'IND-DENSE', cfg, null).fit_latent(data['y'], data['u'])
        cfg['maximum_iterations'] = 2
        partial = make_model(data, 'IND-DENSE', cfg, null).fit_latent(data['y'], data['u'])
        path = tmp_path / 'model.pkl'
        save_model(partial, path, 'test-digest')
        resumed = load_model(path, 'test-digest')
        assert not hasattr(resumed, '_pipeline_monitor')
        resumed.attach_monitor(null, 'IND_DENSE')
        resumed.max_iter = 4
        resumed.fit_latent(data['y'], data['u'])
        np.testing.assert_array_equal(resumed.A_mean_matrices_, full.A_mean_matrices_)
        np.testing.assert_array_equal(resumed.alpha_mean_, full.alpha_mean_)
        assert resumed.n_iter_ == full.n_iter_
        with self.assertRaisesRegex(ValueError, 'configuration'):
            load_model(path, 'wrong')

    def test_unit_reuses_committed_value_and_rejects_corruption(self):
        tmp_path = self.tmp_path
        (tmp_path / 'artifacts').mkdir()
        value = unit(tmp_path, 'cfg', 'sample', lambda: {'seed': 123})
        assert unit(tmp_path, 'cfg', 'sample', lambda: self.fail('recomputed completed unit')) == value
        with (tmp_path / 'artifacts/sample.pkl').open('ab') as handle:
            handle.write(b'bad')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            unit(tmp_path, 'cfg', 'sample')

    def test_geometry_global_gain_and_approved_relaxation(self):
        tmp_path = self.tmp_path
        config = configuration()
        for limit, observed, qualified in [(0.85, 0.87, False), (0.9, 0.87, True), (0.9, 0.91, False)]:
            from src.stats.scale84_data import geometry
            rng = np.random.default_rng(711)
            raw = rng.normal(size=(155, 336))
            xyz = rng.normal(size=(336, 3))
            reference = rng.normal(size=(40, 20))
            path = tmp_path / 'reference.npy'
            np.save(path, reference)

            def summary(C, R):
                return ({'rank': 84, 'condition_number': 5.0, 'entropy_effective_rank': 50.0, 'stable_rank': 20.0, 'max_abs_coherence': observed}, np.ones(84), np.eye(84))
            with patch('src.stats.scale84_data.sensor_geometry', return_value=(np.zeros((155, 3)), np.zeros((155, 3)))), patch('src.stats.scale84_data.source_geometry', return_value=(xyz, xyz, np.ones(336), np.zeros(336))), patch('src.stats.scale84_data.forward_kernel', return_value=raw), patch('src.stats.scale84_data.select_sources', return_value=(np.arange(84), limit, [{'coherence_limit': limit, 'n_selected': 84}])) as select, patch('src.stats.scale84_data.geometry_summary', side_effect=summary), patch('src.stats.scale84_data.GEOMETRY', path):
                result = geometry(config)
            assert result['qualified'] == qualified
            assert result['summary']['coherence_relaxed'] == (limit > 0.85)
            np.testing.assert_allclose(result['C'] / raw[:, :84], result['summary']['global_gamma'])
            np.testing.assert_allclose(result['summary']['scaled_new_median_whitened_gain'], result['summary']['historical_median_whitened_gain'])
            assert select.call_args.kwargs['thresholds'] == (0.85, 0.9)

    def test_geometry_selection_failure_does_not_regenerate(self):
        config = configuration()
        from src.stats.scale84_data import geometry
        rng = np.random.default_rng(12)
        with patch('src.stats.scale84_data.sensor_geometry', return_value=(None, None)) as sensors, patch('src.stats.scale84_data.source_geometry', return_value=(np.zeros((336, 3)), None, None, None)) as sources, patch('src.stats.scale84_data.forward_kernel', return_value=rng.normal(size=(155, 336))), patch('src.stats.scale84_data.select_sources', side_effect=ValueError('cannot select')):
            result = geometry(config)
        assert not result['qualified'] and result['C'] is None
        assert sensors.call_count == sources.call_count == 1

    def test_benchmark_matches_untouched_37g(self):
        tmp_path = self.tmp_path
        from src.stats.scale84_benchmark import load_benchmark, BENCHMARK
        actual = load_benchmark(tmp_path)
        assert len(actual) == 23
        for k in actual:
            np.testing.assert_allclose(actual[k], BENCHMARK[k], atol=1e-08, rtol=0)

    def test_metrics_match_previous_37g(self):
        tmp_path = self.tmp_path
        config = configuration()
        from src.stats.scale84_metrics import evaluate
        from src.stats.hybrid_gp_metrics import evaluate as old_evaluate
        data = tiny_data()
        m = len(data['Q'])
        null = PipelineResourceMonitor(tmp_path / 'off', enabled=False)
        cfg = {**config, 'maximum_iterations': 2}
        model = make_model(data, 'IND-DENSE', cfg, null).fit_latent(data['y'], data['u'])
        fit = {'A': np.asarray(model.A_mean_matrices_), 'alpha_mean': model.alpha_mean_, 'state_mean': model.smoothed_state_mean_, 'retained': np.ones((m, m), bool), 'converged': model.converged_, 'n_iter': model.n_iter_, 'last_iteration': model.history_[-1], 'final_radius': 0.7, 'model': model}
        meta = {'network': 1, 'replicate': 0, 'method': 'IND-DENSE'}
        old = old_evaluate(data, fit, meta, n_frequencies=128)
        new = evaluate(data, fit, meta, None, config, null)
        for key in ('latent', 'A_recovery', 'ranking_A', 'spectral', 'gc_ranking'):
            for column, value in new[key].items():
                if isinstance(value, (int, float, np.number)):
                    np.testing.assert_allclose(value, old[key][column], equal_nan=True)
        np.testing.assert_array_equal(new['integrated_GC_scores'], old['integrated_GC_scores'])

    def test_network_bootstrap_keeps_three_replicates(self):
        config = configuration()
        from src.stats.scale84_metrics import cluster_bootstrap
        fields = ('active_RMSE', 'zero_RMSE', 'active_lag_shape_error', 'active_spectral_gc_NRMSE', 'A_norm_AUPRC', 'GC_AUPRC', 'global_correlation')
        evaluations = [{'row': {'network': n, 'replicate': r, 'method': m, **{k: float(i + r) for k in fields}}} for m in config['methods'] for i, n in enumerate(config['networks']) for r in range(3)]
        rows = cluster_bootstrap(evaluations, config)
        assert len(rows) == 21 and all((r['mean'] == 2.0 for r in rows))
        assert all((r['resamples'] == 5000 and r['seed'] == 3819000 for r in rows))
        assert rows == cluster_bootstrap(evaluations, config)
        with self.assertRaisesRegex(ValueError, 'all three'):
            cluster_bootstrap(evaluations[:-1], config)

    def test_cached_failed_resource_unit_cannot_bypass_cap(self):
        tmp_path = self.tmp_path
        config = configuration()
        from src.stats.scale84_jobs import run_job, WorkUnitFailure
        from src.stats.scale84_support import atomic_json
        (tmp_path / 'artifacts').mkdir()
        (tmp_path / 'logs').mkdir()
        unit(tmp_path, 'cfg', 'test', lambda: {'value': 1})
        atomic_json({'configuration_digest': 'cfg', 'resource_status': 'FAILED', 'status': 'SCALE_84X155_COMPUTE_LIMITED', 'reason': 'RSS'}, tmp_path / 'logs/test_resources.json')
        with patch('src.stats.scale84_jobs.verify_job'), self.assertRaisesRegex(WorkUnitFailure, 'RSS'):
            run_job(tmp_path, 'cfg', 'test', {'config': config}, None, None)

    def test_pilot_continuation_has_no_accuracy_gate(self):
        import inspect
        from src.stats.scale84_workflow import Study
        source = inspect.getsource(Study.run)
        pilot = source[source.index('self.dataset(380100,0)'):source.index('with self.monitor.stage("FINAL_AGGREGATION")')]
        assert 'describe_scale' not in pilot and 'support_gate' not in pilot
        assert 'self.dataset(n,rep)' in pilot

    def test_worker_process_commit_and_resume_without_duplicate_work(self):
        from src.stats.scale84_jobs import run_job
        from src.stats.scale84_support import file_hash
        root=self.tmp_path
        for name in ('artifacts','logs','checkpoints','resources'):
            (root/name).mkdir()
        unit(root,'worker-smoke','data',lambda:{'data':tiny_data()})
        class Progress:
            def set(self,*args):
                pass
        cfg=configuration()
        specification={'kind':'true_smoother','config':cfg,'meta':{'network':1,'replicate':0,'dataset_id':'smoke','method':'TRUE_PARAMETER'},
            'data_name':'data','input_hashes':{str(root/'artifacts/data.pkl'):file_hash(root/'artifacts/data.pkl')}}
        with PipelineResourceMonitor(root/'resources/coordinator',status_path=root/'monitor_live.json',follow_status=True) as monitor:
            result,cost=run_job(root,'worker-smoke','test_worker',specification,Progress(),monitor)
            assert np.isfinite(result['global_correlation'])
            assert cost['peak_RAM_bytes']>0 and cost['CPU_seconds']>0
            directories=list((root/'resources').iterdir())
            again,_=run_job(root,'worker-smoke','test_worker',specification,Progress(),monitor)
            assert again==result and list((root/'resources').iterdir())==directories

    def test_early_stop_report_and_required_outputs(self):
        from src.stats.scale84_workflow import Study
        from src.stats.scale84_reporting import finish,SCIENCE_TABLES,RESOURCE_TABLES,FIGURES
        from src.stats.scale84_benchmark import load_benchmark
        root=self.tmp_path
        for name in ('artifacts','logs','checkpoints','resources','plots'):
            (root/name).mkdir()
        cfg=configuration()
        with PipelineResourceMonitor(root/'resources/coordinator',sample=False) as monitor:
            with monitor.stage('GEOMETRY_BUILD'):
                pass
        study=Study(root,cfg,'test',monitor,None,load_benchmark(root))
        study.status='SCALE_84X155_GEOMETRY_NOT_QUALIFIED'
        study.reason='Fixture failed the static gate; no production geometry was generated'
        study.geometry={'C':None,'summary':{'rank':70},'qualified':False}
        finish(study)
        assert all((root/(name+'.csv')).exists() for name in SCIENCE_TABLES+RESOURCE_TABLES)
        assert all((root/'plots'/(name+'.png')).exists() for name in FIGURES)
        integrity=json.loads((root/'output_integrity.json').read_text())
        assert integrity['passed'] and not integrity['all_requested_scale_fits_completed']
        assert 'NOT_RUN' in (root/'scale_comparison_37g_vs_37h.csv').read_text()
        assert not (root/'_COMPLETED.json').exists()

    def test_worker_input_hash_guard(self):
        from src.stats.scale84_jobs import verify_job
        from src.stats.scale84_support import file_hash
        path=self.tmp_path/'input.txt'
        path.write_text('original')
        job={'config':configuration(),'input_hashes':{str(path):file_hash(path)}}
        verify_job(job)
        path.write_text('changed')
        with self.assertRaisesRegex(ValueError,'committed input'):
            verify_job(job)
