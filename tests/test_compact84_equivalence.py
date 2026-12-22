"""Meaningful 37K regression checks for changed storage, cache and safety paths."""
from src.utils.compact84_environment import configure
configure()
import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from src.ssm.compact84_model import make_model
from src.ssm.scale84_model import make_model as original_model
from src.ssm.scale84_smoother import monitored_smoother
from src.ssm.compact84_smoother import compact_smoother
from src.stats.scale84_smoke import tiny_data
from src.stats.compact84_support import configuration, unit
from src.stats.compact84_jobs import checkpoint_due, run_job, ProductionFailure
from src.utils.compact84_monitor import ProductionMonitor, fresh_tree_rss
from src.utils.gp_nonvar_model_checkpoint import save_model, load_model
configure()


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = configuration()
        self.data = tiny_data()
        self.monitor = ProductionMonitor(self.root/'disabled', enabled=False)

    def raw_results(self, fallback=False):
        model = original_model(self.data, 'IND-DENSE', self.cfg, self.monitor)
        model._refresh_companion(model._initial_A())
        args = (self.data['y'], self.data['u'], model.F, model.G, model.Q_aug,
                model.R, model.C_aug, model.nb)
        if fallback:
            with patch('src.ssm.scale84_smoother.cho_factor', side_effect=np.linalg.LinAlgError), \
                 patch('src.ssm.compact84_smoother.cho_factor', side_effect=np.linalg.LinAlgError):
                old = monitored_smoother(*args, self.monitor, 'original')
                new = compact_smoother(*args, model.n_states, self.monitor, 'compact')
        else:
            old = monitored_smoother(*args, self.monitor, 'original')
            new = compact_smoother(*args, model.n_states, self.monitor, 'compact')
        return model, old, new

    def check_raw(self, fallback=False):
        model, old, new = self.raw_results(fallback)
        m = model.n_states
        for key in ('x_smooth','P_smooth'):
            np.testing.assert_array_equal(old['smoother'][key], new['smoother'][key])
        np.testing.assert_array_equal(old['smoother']['P_lag_one'][:,:m], new['smoother']['P_lag_one'])
        np.testing.assert_array_equal(old['filter']['x_filt'], new['filter']['x_filt'])
        self.assertEqual(old['log_likelihood'], new['log_likelihood'])
        self.assertEqual(old['SPD_Cholesky_fallback_count'], new['SPD_Cholesky_fallback_count'])
        a = model._compute_posterior_sufficient_statistics(old, self.data['u'])
        b = model._compute_posterior_sufficient_statistics(new, self.data['u'])
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_in_place_RTS_all_required_moments_are_bitwise_equal(self):
        self.check_raw()

    def test_original_pseudoinverse_fallback_is_preserved(self):
        self.check_raw(True)

    def test_short_time_series_moments(self):
        for T in (1, 2):
            d = copy.deepcopy(self.data)
            d['y'],d['u'] = d['y'][:T],d['u'][:T]
            a = original_model(d,'IND-DENSE',self.cfg,self.monitor)
            b = make_model(d,'IND-DENSE',self.cfg,self.monitor)
            ra,rb = a.smooth(d['y'],d['u'],a._initial_A()),b.smooth(d['y'],d['u'],b._initial_A())
            sa,sb = a._compute_posterior_sufficient_statistics(ra,d['u']),b._compute_posterior_sufficient_statistics(rb,d['u'])
            for key in sa:
                np.testing.assert_array_equal(sa[key],sb[key])

    def test_cache_is_compact_and_invalidates_for_mutated_inputs(self):
        for key in ('y','u','C','Q','R','B','A'):
            data = copy.deepcopy(self.data)
            model = make_model(data,'IND-DENSE',self.cfg,self.monitor)
            A = model._initial_A()
            first = model.smooth(data['y'],data['u'],A)
            self.assertIs(first,model.smooth(data['y'],data['u'],A))
            self.assertNotIn('P_smooth',first['smoother'])
            self.assertNotIn('P_lag_one',first['smoother'])
            if key == 'A':
                A[0][0,0] += .001
            elif key == 'B':
                model.B_matrices[0][0,0] += .001
            else:
                value = data[key] if key in ('y','u') else getattr(model,key)
                value.flat[0] += .001
            self.assertIsNot(first,model.smooth(data['y'],data['u'],A))
            self.assertEqual(model.actual_smoother_calls_,2)
            state = model.__getstate__()
            self.assertFalse(any(k.startswith('_compact_cache_') for k in state))
            self.assertFalse(any(k.startswith('_pipeline_') for k in state))

    def test_final_moments_reused_without_extra_screen_smoother(self):
        model = make_model(self.data,'IND-DENSE',{**self.cfg,'maximum_iterations':3},self.monitor)
        model.fit_latent(self.data['y'],self.data['u'])
        calls = model.actual_smoother_calls_
        result = model.smooth(self.data['y'],self.data['u'],model.A_mean_matrices_)
        self.assertEqual(calls,4)
        self.assertEqual(model.actual_smoother_calls_,calls)
        self.assertIn('sufficient_statistics',result)

    def test_safe_checkpoint_resume_is_bitwise_equal(self):
        cfg = {**self.cfg,'maximum_iterations':8}
        full = make_model(self.data,'IND-DENSE',cfg,self.monitor).fit_latent(self.data['y'],self.data['u'])
        model = make_model(self.data,'IND-DENSE',{**cfg,'maximum_iterations':3},self.monitor)
        model.fit_latent(self.data['y'],self.data['u'])
        path = self.root/'model.pkl'
        save_model(model,path,'numerical-fixture')
        resumed = load_model(path,'numerical-fixture')
        self.assertFalse(any(k.startswith('_compact_cache_') for k in resumed.__dict__))
        resumed.max_iter = 8
        resumed.attach_monitor(self.monitor,'IND_DENSE')
        resumed.fit_latent(self.data['y'],self.data['u'])
        for key in ('A_mean_matrices_','alpha_mean_','smoothed_state_mean_'):
            np.testing.assert_array_equal(getattr(full,key),getattr(resumed,key))
        self.assertEqual(full.n_iter_,resumed.n_iter_)
        with self.assertRaises(ValueError):
            load_model(path,'wrong-configuration')

    def test_first_ten_iterations_are_safe_restart_boundaries(self):
        for n in range(11):
            self.assertTrue(checkpoint_due(SimpleNamespace(n_iter_=n,converged_=False,max_iter=1200)))
        self.assertFalse(checkpoint_due(SimpleNamespace(n_iter_=11,converged_=False,max_iter=1200)))

    def run_truth_worker(self, rss=None):
        for folder in ('logs','checkpoints','resources','artifacts'):
            (self.root/folder).mkdir(exist_ok=True)
        unit(self.root,'test-digest','data',lambda:{'data':self.data})
        monitor = ProductionMonitor(self.root/'coordinator',sample=False)
        monitor.latest = {'sample_monotonic':time.perf_counter()-1000,'RSS_bytes':0}
        progress = SimpleNamespace(set=lambda *args:None)
        job = dict(config=self.cfg,kind='truth_gc',data_name='data',input_hashes={},
                   meta=dict(method='TRUTH_GC',dataset_id='test',network=1,replicate=0))
        try:
            if rss is None:
                return run_job(self.root,'test-digest','truth',job,monitor,progress)
            with patch('src.stats.compact84_jobs.fresh_tree_rss',return_value=rss):
                return run_job(self.root,'test-digest','truth',job,monitor,progress)
        finally:
            monitor.finalize()

    def test_stale_telemetry_does_not_stop_fresh_safety_checks(self):
        result,cost = self.run_truth_worker()
        self.assertEqual(result.shape,(128,10,10))
        self.assertIsNone(cost['failure_kind'])
        self.assertTrue((self.root/'logs/telemetry_gaps.jsonl').exists())

    def test_hard_RSS_cap_still_stops_the_worker(self):
        with self.assertRaises(ProductionFailure) as problem:
            self.run_truth_worker(self.cfg['limits']['RAM_bytes']+1)
        self.assertEqual(problem.exception.kind,'compute')
        self.assertIn('hard process-tree RSS',str(problem.exception))

    def test_production_fit_worker_converges_and_reuses_committed_work(self):
        for folder in ('logs','checkpoints','resources','artifacts'):
            (self.root/folder).mkdir(exist_ok=True)
        unit(self.root,'test-digest','data',lambda:{'data':self.data})
        monitor = ProductionMonitor(self.root/'coordinator',sample=False)
        progress = SimpleNamespace(set=lambda *args:None)
        job = dict(config=self.cfg,kind='fit',method='IND-DENSE',data_name='data',input_hashes={},
                   meta=dict(method='IND-DENSE',dataset_id='test',network=1,replicate=0))
        try:
            result,cost = run_job(self.root,'test-digest','fit',job,monitor,progress)
            self.assertTrue(result['converged'])
            self.assertEqual(result['actual_smoother_calls'],result['n_iter']+1)
            self.assertIn('screen_values',result)
            self.assertIn('final_sufficient_statistics',result)
            self.assertIn('sufficient_statistics_seconds',result['component_seconds'])
            with patch('src.stats.compact84_jobs.subprocess.Popen',side_effect=AssertionError('duplicated work')):
                again,again_cost = run_job(self.root,'test-digest','fit',job,monitor,progress)
            np.testing.assert_array_equal(result['A'],again['A'])
            self.assertEqual(cost,again_cost)
        finally:
            monitor.finalize()

    def test_converged_restricted_comparisons_keep_frozen_support(self):
        from src.stats.compact84_equivalence import fit_snapshot,compare
        dense,_ = fit_snapshot(self.data,self.cfg,'IND-DENSE',self.monitor,'original')
        for method in ('IND-HARD-REFIT','G2_TDC_025'):
            a,_ = fit_snapshot(self.data,self.cfg,method,self.monitor,'original',dense['support'])
            b,_ = fit_snapshot(self.data,self.cfg,method,self.monitor,'compact',dense['support'])
            self.assertTrue(a['converged'] and b['converged'])
            compare(a,b,method,[],self.cfg)

    def test_equivalence_worker_checkpoint_and_long_path_handling(self):
        from src.stats.compact84_equivalence import worker
        from src.utils.edge_uq_experiment_support import configuration_digest
        from src.utils.gp_nonvar_io import checkpoint_load
        digest=configuration_digest(self.cfg)
        output=self.root/'compact.pkl'
        job=dict(config=self.cfg,digest=digest,implementation='compact',directory=str(self.root),output=str(output))
        path=self.root/'job.json'
        path.write_text(json.dumps(job))
        with patch('src.stats.compact84_equivalence.historical_data',return_value={'data':self.data}):
            worker(path)
        result=checkpoint_load(output,digest)
        self.assertEqual(result['iterations'],2)
        model=load_model(self.root/'compact_state.pkl',digest)
        self.assertEqual(model.n_iter_,2)
        self.assertNotIn('smooth',model.__dict__)
        self.assertEqual(len(model.equivalence_update_hashes_),2)
        with patch('src.stats.compact84_equivalence.historical_data',return_value={'data':self.data}):
            worker(path)
        resumed=checkpoint_load(output,digest)
        np.testing.assert_array_equal(result['A'],resumed['A'])
        self.assertEqual(result['updates'],resumed['updates'])


if __name__ == '__main__':
    unittest.main()
