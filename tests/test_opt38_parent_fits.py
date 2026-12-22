"""Use the real 38A array-only schema and retain completed pilot work verbatim."""
from src.utils.opt38_environment import configure
configure()
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from src.stats.opt38_support import parent_fit,parent_unit,_current_configuration,configuration,DIRECTORIES
from src.stats.opt38_jobs import new_model,run_job
from src.utils.opt38_environment import RESULTS_ROOT,CACHE_ROOT
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.opt38_io import artifact
from src.stats.gp_moment_meg_support import file_hash
from src.utils.opt38_resume_repair import (ORIGINAL_DIGEST,source_changes,compatible_configuration,verify_loader_only_patch)
from src.utils.edge_uq_experiment_support import configuration_digest


FIT_NAMES=tuple(f'primary_{code}_370106_0_{method}_fit' for code,methods in (
    ('C10',('IND-DENSE','IND-HARD-REFIT','G2_TDC_025')),('C01',('IND-DENSE','IND-HARD-REFIT')))
    for method in methods)


class ParentFitTests(unittest.TestCase):
    def test_real_array_only_artifacts_match_all_verified_model_checkpoints(self):
        for name in FIT_NAMES:
            point=parent_unit(name)
            self.assertNotIn('model',point)
            loaded=parent_fit(name)
            self.assertEqual(loaded['model'].n_iter_,point['n_iter'])
            for field,attribute in (('A','A_mean_matrices_'),('B','B_matrices'),('Q','Q'),('alpha_mean','alpha_mean_'),
                ('state_mean','smoothed_state_mean_'),('filtered_state_mean','filtered_state_mean_')):
                np.testing.assert_array_equal(loaded[field],getattr(loaded['model'],attribute))

    def test_actual_dense_artifact_initializes_warm_HARD_for_B_and_Q(self):
        data=parent_unit('data_370106_0')['data']
        with tempfile.TemporaryDirectory() as directory:
            monitor=OptimizationMonitor(Path(directory)/'disabled',enabled=False)
            for code,cell in (('C10','BEST_QKNOWN'),('C01','BKNOWN_QEST')):
                prefix=f'primary_{code}_370106_0'
                source=parent_unit(prefix+'_IND-DENSE_fit')
                support=parent_unit(prefix+'_support')['support']
                spec=dict(method='IND-HARD-REFIT',cell=cell,support_name=prefix+'_support',warm_parent=prefix+'_IND-DENSE_fit')
                model=new_model(spec,data,monitor)
                model.initialize_regression()
                model.A_mean_matrices_=model._unpack_A(model._beta_means_)
                np.testing.assert_array_equal(model.B_matrices,source['B'] if code=='C10' else data['B'])
                np.testing.assert_array_equal(model.Q,source['Q'] if code=='C01' else data['Q'])
                np.testing.assert_array_equal(model.A_mean_matrices_,source['A']*support['retained'][None,:,:])
                selected=support['retained']&~np.eye(20,dtype=bool)
                np.testing.assert_array_equal(model.alpha_mean_[selected],source['alpha_mean'][selected])
                self.assertFalse(np.any(np.asarray(model.A_mean_matrices_)[:,~support['retained']]))

    def test_corrupt_or_missing_model_checkpoint_is_rejected(self):
        name=FIT_NAMES[0]
        loaded=parent_fit(name)
        model=copy.deepcopy(loaded['model'])
        model.Q[0,0]+=1e-3
        with patch('src.stats.opt38_support.load_model',return_value=model):
            with self.assertRaisesRegex(ValueError,'disagrees with committed Q'):
                parent_fit(name)
        with patch('src.stats.opt38_support.load_model',return_value=None):
            with self.assertRaisesRegex(ValueError,'requires its saved model checkpoint'):
                parent_fit(name)

    def test_embedded_model_schema_remains_supported(self):
        name=FIT_NAMES[0]
        loaded=parent_fit(name)
        with patch('src.stats.opt38_support.parent_unit',return_value=loaded), \
            patch('src.stats.opt38_support.load_model',side_effect=AssertionError('unnecessary checkpoint read')):
            self.assertIs(parent_fit(name)['model'],loaded['model'])

    def test_warm_worker_completes_real_data_iteration_and_reuses_the_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root,cache=Path(directory)/'results',Path(directory)/'local'
            for folder in DIRECTORIES:
                (root/folder).mkdir(parents=True,exist_ok=True)
                (cache/folder).mkdir(parents=True,exist_ok=True)
            cfg=configuration()
            digest=configuration_digest(cfg)
            spec=dict(data_name='data_370106_0',method='IND-HARD-REFIT',cell='BEST_QKNOWN',
                support_name='primary_C10_370106_0_support',warm_parent='primary_C10_370106_0_IND-DENSE_fit',
                optimizer='optimized',inner=1,tau_alpha=1e-4,budget=1,checkpoint_interval=10)
            progress=SimpleNamespace(set=lambda *args:None)
            result=run_job(root,cache,digest,cfg,'warm_schema_probe',spec,progress)
            self.assertEqual(result['model'].n_iter_,1)
            self.assertEqual(result['cost']['outer_iterations'],1)
            self.assertTrue(np.all(np.isfinite(result['model'].B_matrices)))
            with patch('src.stats.opt38_jobs.subprocess.Popen',side_effect=AssertionError('duplicate warm step')):
                repeated=run_job(root,cache,digest,cfg,'warm_schema_probe',spec,progress)
            np.testing.assert_array_equal(result['model'].B_matrices,repeated['model'].B_matrices)

    def test_completed_five_jobs_are_reused_without_worker_or_file_rewrites(self):
        original=json.loads((RESULTS_ROOT/'experiment_config.json').read_text())
        status=json.loads((RESULTS_ROOT/'terminal_status.json').read_text())
        names=status['completed_jobs']
        self.assertGreaterEqual(len(names),5)
        progress=SimpleNamespace(set=lambda *args:None)
        for name in names[:5]:
            path=RESULTS_ROOT/'artifacts'/(name+'.pkl')
            before=file_hash(path)
            saved=artifact(RESULTS_ROOT,ORIGINAL_DIGEST,name)
            with patch('src.stats.opt38_jobs.subprocess.Popen',side_effect=AssertionError('duplicate completed work')):
                loaded=run_job(RESULTS_ROOT,CACHE_ROOT/ORIGINAL_DIGEST[:16],ORIGINAL_DIGEST,original,name,saved['spec'],progress)
            self.assertEqual(loaded['model'].n_iter_,saved['model'].n_iter_)
            self.assertEqual(file_hash(path),before)


class ResumeGuardTests(unittest.TestCase):
    def test_loader_patch_is_reversible_and_only_the_reviewed_sources_changed(self):
        original=json.loads((RESULTS_ROOT/'experiment_config.json').read_text())
        self.assertTrue(verify_loader_only_patch(original))
        changes=source_changes(original,_current_configuration())
        self.assertIn('src/stats/opt38_jobs.py',changes)

    def test_repair_retains_original_identity_but_rejects_new_settings_or_math(self):
        original_path=RESULTS_ROOT/'experiment_config.json'
        original=json.loads(original_path.read_text())
        current=_current_configuration()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            target=root/'experiment_config.json'
            target.write_bytes(original_path.read_bytes())
            record=dict(schema=1,completed=True,configuration_digest=ORIGINAL_DIGEST,frozen_config_SHA256=file_hash(target),
                source_changes=source_changes(original,current),current_implementation_hashes=current['implementation_hashes'])
            (root/'operational_resume.json').write_text(json.dumps(record))
            self.assertEqual(compatible_configuration(current,root),original)
            settings=copy.deepcopy(current)
            settings['candidate_outer_budget']+=1
            with self.assertRaisesRegex(ValueError,'cannot change'):
                compatible_configuration(settings,root)
            math=copy.deepcopy(current)
            math['implementation_hashes']['src/ssm/opt38_optimizer.py']='changed estimator'
            with self.assertRaisesRegex(ValueError,'unreviewed'):
                compatible_configuration(math,root)
            source=copy.deepcopy(current)
            source['implementation_hashes']['src/stats/opt38_support.py']='changed after repair'
            with self.assertRaisesRegex(ValueError,'manifest mismatch'):
                compatible_configuration(source,root)


if __name__=='__main__':
    unittest.main()
