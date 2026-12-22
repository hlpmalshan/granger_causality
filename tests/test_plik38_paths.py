from src.utils.plik38_environment import configure,native_path,ROOT,CACHE
configure()
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import unit as original_unit,atomic_json,atomic_csv
from src.stats.plik38_resume import unit,legacy,authorize,SNAPSHOT,AUTHORIZATION
from src.stats.plik38_execution import Executor


class PathTests(unittest.TestCase):
    @unittest.skipUnless(os.name=='nt','Windows extended-length IO')
    def test_cost_json_and_csv_with_future_longer_profile_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            folder=native_path(root/('padding_'+'x'*110)/('nested_'+'y'*60)); folder.mkdir(parents=True)
            target=folder/'PROFILE_370101r0_r000_RETAINED_07_08_T1000_PRIMARY_L0_worker_cost.json'
            csvfile=folder/'PROFILE_370101r0_r000_RETAINED_07_08_T1000_PRIMARY_L3_resource_samples.csv'
            self.assertGreater(len(str(target)),260)
            atomic_json(dict(CPU_seconds=1.25,threadpools=[]),target)
            self.assertEqual(json.loads(target.read_text())['CPU_seconds'],1.25)
            atomic_csv([dict(a=1)],csvfile)
            self.assertEqual(int(pd.read_csv(csvfile).a.iloc[0]),1)
            self.assertFalse(list(folder.glob('*.tmp')))
            target.unlink(); csvfile.unlink(); folder.rmdir(); folder.parent.rmdir()

    @unittest.skipUnless(os.name=='nt','Windows idempotent path spelling')
    def test_output_root_and_numba_cache_have_exactly_one_extended_prefix(self):
        configure()  # match the worker's final setup after historical imports
        self.assertTrue(str(ROOT).startswith('\\\\?\\'))
        self.assertEqual(native_path(ROOT),ROOT)
        self.assertEqual(os.environ['NUMBA_CACHE_DIR'],str(CACHE/'numba'))

    def test_committed_result_and_clock_reused_when_final_metadata_was_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root=native_path(directory); (root/'logs').mkdir(); (root/'_cache/logs').mkdir(parents=True)
            original_unit(root,'old','PROFILE_done',lambda:dict(completed=True,points=[.25,.5]))
            artifact=root/'artifacts/PROFILE_done.pkl'; sha=file_hash(artifact)
            clock=root/'logs/PROFILE_done_clock.json'
            atomic_json(dict(configuration_digest='old',wall_seconds=8.6,CPU_seconds=0.),clock)
            snapshot=dict(legacy_digest='old',artifacts={'PROFILE_done':dict(SHA256=sha)},clocks={clock.name:file_hash(clock)})
            atomic_json(snapshot,root/SNAPSHOT)
            atomic_json(dict(new_digest='new',snapshot_SHA256=file_hash(root/SNAPSHOT)),root/AUTHORIZATION); legacy.cache_clear()
            executor=Executor.__new__(Executor); executor.root=root; executor.cache=root/'_cache'; executor.digest='new'
            with patch.object(executor,'_process',side_effect=AssertionError('Completed estimate recomputed')):
                value,cost=executor.run('PROFILE_done',dict(meta=dict(scope='TEST')))
            self.assertEqual(value['points'],[.25,.5]); self.assertEqual(file_hash(artifact),sha)
            self.assertEqual(cost['resource_status'],'COMMITTED_RESULT_RECOVERED')
            self.assertTrue(cost['CPU_accounting_incomplete']); self.assertIsNone(cost['CPU_seconds'])
            self.assertEqual(cost['wall_seconds'],8.6)
            with self.assertRaises(ValueError):
                unit(root,'wrong','PROFILE_done')

    def test_path_authorization_rejects_numerical_and_scientific_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=native_path(directory); archive=root/'archive'; archive.mkdir()
            old=dict(limit=100,tolerance=1e-7,implementation_hashes={'src/utils/plik38_environment.py':'old','src/ssm/plik38_profile.py':'science'})
            atomic_json(old,archive/'experiment_config.json')
            snapshot=dict(archive=str(archive),legacy_digest='old',old_config_SHA256=file_hash(archive/'experiment_config.json'),
                artifacts={},frozen_inputs={},completed_work_units=0)
            atomic_json(snapshot,root/SNAPSHOT)
            cfg=dict(old,implementation_hashes=dict(old['implementation_hashes'],**{'src/utils/plik38_environment.py':'new'}))
            with self.assertRaisesRegex(ValueError,'every scientific'):
                authorize(root,dict(cfg,tolerance=1e-6),'new')
            bad=dict(cfg,implementation_hashes=dict(cfg['implementation_hashes'],**{'src/ssm/plik38_profile.py':'changed'}))
            with self.assertRaisesRegex(ValueError,'non-IO source'):
                authorize(root,bad,'new')
            result=authorize(root,cfg,'new')
            self.assertFalse(result['scientific_algorithms_changed'])


if __name__=='__main__':
    unittest.main()
