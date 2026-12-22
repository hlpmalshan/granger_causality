from src.utils.spgp38_environment import configure
configure()
import copy
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import psutil
from src.stats.spgp38_workflow import technically_valid,Study
from src.stats.spgp38_resume import compatible
from src.stats.spgp38_lgc_status import mark_skipped
from src.utils.qshrink38_io import unit,atomic_json


class NoLGCTests(unittest.TestCase):
    def test_technical_gate_ignores_missing_or_nonconverged_lgc(self):
        row=dict(native_covariance_finite=True,GC_spectra_finite=True,final_radius=.8,Q_min=.4,failure_labels='')
        self.assertTrue(technically_valid([row],1))
        self.assertTrue(technically_valid([dict(row,LGC_all_solver_converged=False)],1))
        self.assertFalse(technically_valid([dict(row,native_covariance_finite=False)],1))

    def test_true_state_lgc_jobs_are_not_scheduled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'artifacts').mkdir()
            progress=SimpleNamespace(done=0)
            executor=SimpleNamespace(run=lambda *args: self.fail('LGC job scheduled'))
            study=Study(root,dict(lgc_enabled=False),'fixed',executor,progress)
            study.true_lgc('DEV'); study.true_lgc('CONF')
            self.assertEqual(progress.done,0)

    def test_missing_lgc_is_na_and_previous_values_are_retained(self):
        value=dict(row={},edge_gc=[dict(target=0,source=1)])
        mark_skipped(value)
        self.assertTrue(np.isnan(value['row']['LGC_AUPRC']))
        self.assertTrue(np.isnan(value['edge_gc'][0]['LGC']))
        self.assertEqual(value['row']['LGC_status'],'SKIPPED_BY_USER')
        old=dict(row=dict(LGC_AUPRC=.42,LGC_all_solver_converged=False),edge_gc=[dict(LGC=.12)])
        mark_skipped(old,previous=True)
        self.assertEqual(old['row']['LGC_AUPRC'],.42)
        self.assertEqual(old['edge_gc'][0]['LGC'],.12)
        self.assertFalse(old['row']['LGC_used_in_gates'])

    def test_disabled_worker_never_calls_lasso(self):
        from src.stats.spgp38_worker import worker
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); cache=root/'_cache'
            for folder in ('artifacts','logs','checkpoints','_cache/logs','_cache/resources'):
                (root/folder).mkdir(parents=True,exist_ok=True)
            data=dict(A=np.zeros((5,2,2)),Q=np.eye(2),x=np.ones((10,2)),u=np.ones((10,1)),input_prehistory=np.zeros((20,1)))
            unit(root,'fixed','DATA_tiny',lambda:dict(data=data))
            unit(root,'fixed','S_tiny',lambda:dict(support=dict(retained=np.ones((2,2),bool))))
            atomic_json({},root/'frozen_screen_rule.json')
            spec=dict(kind='REUSE_DENSE',case_key='tiny',data_name='DATA_tiny',meta=dict(method='DENSE_GP_TRF_Q010'))
            job=dict(root=str(root),cache=str(cache),digest='fixed',config=dict(lgc_enabled=False,implementation_hashes={}),
                spec=spec,name='D_tiny',elapsed_before=0.,remaining_wall_seconds=60.,
                coordinator_pid=os.getpid(),coordinator_create_time=psutil.Process().create_time())
            atomic_json(job,root/'request.json')
            core=dict(A=data['A'],Q=data['Q'],smoothed_mean=data['x'],row=dict(n_iter=10),completed=True)
            with patch('src.stats.spgp38_worker.verify_threads',return_value=[]),patch('src.stats.spgp38_worker.read_parent',return_value=core),patch(
                'src.stats.spgp38_worker.spectral_energy',return_value=({},[dict(target=0,source=1)],np.zeros((2,2)))),patch(
                'src.stats.spgp38_worker.lgc',side_effect=AssertionError('LGC was called')):
                worker(root/'request.json')
            value=unit(root,'fixed','D_tiny')
            self.assertEqual(value['row']['LGC_status'],'SKIPPED_BY_USER')
            self.assertFalse(value['row']['LGC_used_in_gates'])

    def test_compatibility_rejects_estimator_or_non_lgc_gate_change(self):
        from src.stats.spgp38_support import PREVIOUS_ROOT,config_at
        old=config_at(PREVIOUS_ROOT); new=copy.deepcopy(old)
        new.update(lgc_enabled=False,lgc_used_in_gates=False)
        new['criteria'].pop('LGC_AUPRC_loss_max')
        compatible(old,new)
        bad=copy.deepcopy(new); bad['maximum_iterations']=1800
        with self.assertRaises(ValueError):
            compatible(old,bad)
        bad=copy.deepcopy(new); bad['criteria']['final_B_max']=1.25
        with self.assertRaises(ValueError):
            compatible(old,bad)

    def test_reused_progress_is_not_counted_twice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'artifacts').mkdir()
            unit(root,'fixed','B_tiny',lambda:dict(completed=True))
            progress=SimpleNamespace(done=0)
            executor=SimpleNamespace(workers=1,run=lambda *args:(dict(completed=True),{}))
            study=Study(root,dict(lgc_enabled=False),'fixed',executor,progress)
            self.assertEqual(progress.done,1)
            study.batch([('B_tiny',{}),('D_tiny',{})])
            self.assertEqual(progress.done,2)


if __name__=='__main__':
    unittest.main()
