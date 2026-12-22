"""Operational 38A fixes must preserve strict provenance and numerical results."""
from src.utils.bq38_environment import configure
configure()
import copy
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src.utils.bq38_relocation import (FROZEN_DIGEST,LEGACY_ROOT,DESTINATION_ROOT,
    compatible_configuration,source_changes,sha,config_digest,inventory)
from src.stats.oracle_boundary_support import exclusive_run
from src.stats.bq38_support import _current_configuration
from src.utils.bq38_monitor import NuisanceMonitor
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model
from src.ssm.bq38_model import make_model
from src.stats.scale84_smoke import tiny_data


def sharing_error():
    error=PermissionError('simulated Windows sharing lock')
    error.winerror=5
    return error


class RelocationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def manifest(self):
        original_path=next(root/'experiment_config.json' for root in (LEGACY_ROOT,DESTINATION_ROOT)
            if (root/'experiment_config.json').exists())
        original=json.loads(original_path.read_text())
        current=_current_configuration()
        target=self.root/'experiment_config.json'
        target.write_bytes(original_path.read_bytes())
        record=dict(schema=1,completed=True,configuration_digest=FROZEN_DIGEST,
            frozen_config_SHA256=sha(target),current_implementation_hashes=current['implementation_hashes'],
            source_changes=source_changes(original,current))
        (self.root/'operational_resume.json').write_text(json.dumps(record))
        return original,current

    def test_original_identity_retained_with_exact_operational_source_manifest(self):
        original,current=self.manifest()
        self.assertEqual(config_digest(original),FROZEN_DIGEST)
        self.assertEqual(compatible_configuration(current,self.root),original)
        elsewhere=self.root/'new_run'
        self.assertIs(compatible_configuration(current,elsewhere),current)

    def test_inventory_includes_reserved_run_lock_without_reopening_it(self):
        lock=self.root/'_RUNNING.lock'
        lock.write_bytes(b'0')
        row=dict(path=lock.name,size=1,SHA256=sha(lock))
        (self.root/'artifact.pkl').write_bytes(b'unchanged science')
        with exclusive_run(lock):
            rows=inventory(self.root,{lock.name:row})
        self.assertIn(row,rows)
        self.assertEqual(len(rows),2)

    def test_numerical_and_unreviewed_source_changes_still_rejected(self):
        original,current=self.manifest()
        changed=copy.deepcopy(current)
        changed['Q_floor']=2e-8
        with self.assertRaisesRegex(ValueError,'numerical'):
            compatible_configuration(changed,self.root)
        changed=copy.deepcopy(current)
        changed['implementation_hashes']['src/ssm/bq38_model.py']='unreviewed'
        with self.assertRaisesRegex(ValueError,'unreviewed'):
            compatible_configuration(changed,self.root)
        changed=copy.deepcopy(current)
        changed['implementation_hashes']['src/utils/bq38_monitor.py']='changed after approval'
        with self.assertRaisesRegex(ValueError,'manifest mismatch'):
            compatible_configuration(changed,self.root)

    def test_live_status_lock_does_not_change_fit_or_bypass_checkpoints(self):
        config={**_current_configuration(),'maximum_iterations':3}
        data=tiny_data()
        disabled=NuisanceMonitor(self.root/'disabled',enabled=False)
        reference=make_model(data,'IND-DENSE','BEST_QEST',config,disabled).fit_latent(data['y'],data['u'])
        status=self.root/'monitor_live.json'
        monitor=NuisanceMonitor(self.root/'worker',sample=False,status_path=status)
        checkpoint=self.root/'fit.pkl'
        actual=make_model(data,'IND-DENSE','BEST_QEST',config,monitor)
        real_replace=os.replace
        def replace(source,destination):
            if Path(destination)==status:
                raise sharing_error()
            return real_replace(source,destination)
        with patch('src.utils.bq38_monitor.os.replace',side_effect=replace),patch('sys.stdout',new_callable=io.StringIO) as log:
            actual.fit_latent(data['y'],data['u'],lambda model:save_model(model,checkpoint,FROZEN_DIGEST))
            monitor.finalize()
        self.assertGreater(monitor.live_status_write_failures,0)
        self.assertIn('scientific checkpoint writes remain mandatory',log.getvalue())
        for key in ('A_mean_matrices_','alpha_mean_','B_matrices','Q','smoothed_state_mean_','filtered_state_mean_','A_row_covariances_'):
            np.testing.assert_array_equal(getattr(actual,key),getattr(reference,key))
        restored=load_model(checkpoint,FROZEN_DIGEST)
        self.assertEqual(restored.n_iter_,3)
        relocated=self.root/'moved'
        relocated.mkdir()
        for path in self.root.glob('fit*'):
            shutil.copy2(path,relocated/path.name)
        after=load_model(relocated/'fit.pkl',FROZEN_DIGEST)
        np.testing.assert_array_equal(after.A_mean_matrices_,actual.A_mean_matrices_)
        pointer=json.loads((relocated/'fit.pkl.model.json').read_text())
        state=relocated/pointer['state_file']
        state.write_bytes(state.read_bytes()+b'corruption')
        with self.assertRaisesRegex(ValueError,'integrity'):
            load_model(relocated/'fit.pkl',FROZEN_DIGEST)

    def test_other_file_errors_propagate_and_live_publishing_recovers(self):
        status=self.root/'monitor_live.json'
        monitor=NuisanceMonitor(self.root/'worker',sample=False,status_path=status)
        try:
            with patch('src.utils.bq38_monitor.os.replace',side_effect=sharing_error()),patch('sys.stdout',new_callable=io.StringIO):
                self.assertFalse(monitor._write_live_status({'iteration':1}))
            with patch('sys.stdout',new_callable=io.StringIO):
                self.assertTrue(monitor._write_live_status({'iteration':2}))
            self.assertEqual(json.loads(status.read_text())['iteration'],2)
            self.assertEqual(monitor.live_status_deferred,0)
            with patch('src.utils.bq38_monitor.os.replace',side_effect=OSError('disk failure')):
                with self.assertRaisesRegex(OSError,'disk failure'):
                    monitor._write_live_status({'iteration':3})
            with patch('src.utils.bq38_monitor.os.replace',side_effect=PermissionError('not a Windows sharing error')):
                with self.assertRaises(PermissionError):
                    monitor._write_live_status({'iteration':3})
        finally:
            with patch('sys.stdout',new_callable=io.StringIO):
                monitor.finalize()


if __name__=='__main__':
    unittest.main()
