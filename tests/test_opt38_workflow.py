"""Exercise every pilot stage and report with explicit synthetic fit outcomes."""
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
from src.stats.opt38_support import configuration,parent_configuration,DIRECTORIES,ALPHA_THRESHOLDS
from src.stats.opt38_workflow import Pilot
from src.stats.opt38_jobs import threshold_key
from src.stats.opt38_reporting import finish,FIGURES
from src.utils.opt38_io import artifact
from src.utils.opt38_monitor import OptimizationMonitor
from src.ssm.bq38_model import make_model
from src.stats.scale84_smoke import tiny_data
from src.stats.scale84_support import frozen_inputs
from src.stats.gp_ard_diagnostics import production_spectra
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash


class WorkflowTests(unittest.TestCase):
    def exercise(self,drift=False):
        with tempfile.TemporaryDirectory() as directory:
            root,cache=Path(directory)/'results',Path(directory)/'local'
            for folder in DIRECTORIES:
                (root/folder).mkdir(parents=True,exist_ok=True)
                (cache/folder).mkdir(parents=True,exist_ok=True)
            config=configuration()
            digest=configuration_digest(config)
            data=tiny_data()
            monitor=OptimizationMonitor(cache/'disabled',enabled=False)
            proto=make_model(data,'IND-DENSE','BEST_QEST',{**parent_configuration(),'maximum_iterations':3},monitor)
            proto.fit_latent(data['y'],data['u'])
            row={**proto.history_[-1],'A_relative_change':1e-5,'alpha_relative_change':5e-5,
                'B_relative_change':1e-5,'Q_relative_change':1e-5,'observed_log_likelihood_relative_change':1e-8}
            def point(n=1210,origin=0,calls=10):
                model=copy.deepcopy(proto)
                model.history_=[dict(row,iteration=i+1) for i in range(n)]
                model.n_iter_,model.converged_=n,True
                trace=dict(row,iteration=n,outer_iteration=n-origin,inner_iteration=1,A_change=1e-5,alpha_change=5e-5,
                    B_change=1e-5,Q_change=1e-5,likelihood_change=1e-8,objective=row['ELBO'],spectral_radius=.9,
                    kalman_calls=calls,rts_calls=calls,cumulative_wall_seconds=calls*.1,iteration_wall_seconds=.1)
                model._opt38_state=dict(origin_iteration=origin,trace=[trace],inner_trace=[],alpha_diagnostics=[],
                    offending_groups=[],snapshots=[])
                cost=dict(outer_iterations=n-origin,kalman_calls=calls,rts_calls=calls,total_inner_CM_cycles=n-origin,
                    numerical_fit_wall_seconds=calls*.1,numerical_CPU_seconds=calls*.08,actual_process_wall_seconds=calls*.1+1,
                    checkpoint_seconds=.02,telemetry_seconds=.01,number_checkpoint_writes=10,number_monitor_writes=1,
                    number_file_lock_retries=0,converged=True,peak_RAM_bytes=100000000)
                return dict(model=model,cost=cost)
            progress=SimpleNamespace(set=lambda *args:None,total=13)
            pilot=Pilot(root,cache,config,digest,progress)
            def identify():
                pilot.hard=dict(data_name='data',support_name='support',meta=dict(method='G2_TDC_025',cell='BKNOWN_QEST',network=370106))
                pilot.data=data
                pilot.truth=production_spectra(data['A'],data['Q'],np.linspace(0,np.pi,128))
                _,rule,_,_=frozen_inputs()
                pilot.rule=json.loads(rule.read_text())
            def execute(root,cache,digest,config,name,spec,progress):
                if name=='COMMON_START_RECONSTRUCT_200':
                    result=point(200,0,200)
                elif name=='REFERENCE_CONTINUATION':
                    result=point(1210,1200,10)
                elif name=='REPLAY_200_TO_1200':
                    result=point(1200,200,1000)
                    for tau in ALPHA_THRESHOLDS:
                        for rule in ('alpha','composite'):
                            snapshot=f'{name}_{rule}_{threshold_key(tau)}'
                            meta=dict(snapshot=snapshot,rule=rule,alpha_tolerance=tau,iteration=500)
                            result['model']._opt38_state['snapshots'].append(meta)
                            artifact(root,digest,snapshot,lambda:dict(model=point(500,200,300)['model'],snapshot=meta))
                else:
                    result=point(300,0,100)
                if drift and name=='OPT38A_C_ESTIMATED_Q_DENSE':
                    result['model'].A_mean_matrices_=np.asarray(result['model'].A_mean_matrices_)*1.02
                    result['model']._beta_means_=result['model']._pack_A()
                result['spec']=spec
                artifact(root,digest,name,lambda:result)
                return result
            with patch.object(pilot,'identify',side_effect=identify),patch('src.stats.opt38_workflow.run_job',side_effect=execute), \
                patch('src.stats.opt38_workflow.parent_fit',side_effect=lambda name:point()), \
                patch('src.stats.opt38_workflow.hard_model',side_effect=lambda case:point(1200)['model']):
                pilot.run(6)
            self.assertEqual(pilot.flags['selected_alpha_tolerance'],2e-4)
            self.assertFalse(pilot.selected['squarem'])
            self.assertNotIn('SQUAREM',pilot.jobs)
            self.assertEqual(pilot.tables['squarem_comparison'][0]['status'],'SQUAREM_NOT_NEEDED')
            self.assertEqual(len(pilot.tables['optimization_validation']),3)
            expected='38A_NO_SAFE_CONVERGENCE_ACCELERATION_FOUND' if drift else '38A_RELAXED_ALPHA_STOPPING_VALIDATED'
            self.assertEqual(pilot.status,expected)
            if not drift:
                (root/'terminal_status.json').write_text('{"old_status": true}')
                with patch('src.stats.opt38_reporting.noninterference',return_value=True):
                    finish(pilot)
                (root/'terminal_status.json').write_text('{"new_status": true}')
                for name in FIGURES:
                    self.assertGreater((root/'plots'/(name+'.png')).stat().st_size,1000)
                proposal=json.loads((root/'recommended_38A_restart_config.json').read_text())
                self.assertTrue(proposal['validated'])
                self.assertFalse(proposal['production_resume_authorized'])
                self.assertTrue(json.loads((root/'output_integrity.json').read_text())['passed'])
                for row in json.loads((root/'output_integrity.json').read_text())['files']:
                    self.assertEqual(file_hash(row['path']),row['SHA256'])

    def test_complete_workflow_keeps_simple_validated_stopping_and_renders_outputs(self):
        self.exercise(False)

    def test_a_failed_third_case_blocks_the_final_validated_status(self):
        self.exercise(True)


if __name__=='__main__':
    unittest.main()
