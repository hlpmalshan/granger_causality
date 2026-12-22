"""38A cell pairing, estimated-Q spectra, bootstrap, decisions and durable workers."""
from src.utils.bq38_environment import configure
configure()
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.stats.bq38_support import configuration,unit,CELLS,METHODS,NETWORKS,STAGES,atomic_json
from src.stats.bq38_analysis import PRIMARY,factorial_rows,clustered_intervals,decide
from src.stats.bq38_metrics import spectral_result,evaluate,production_spectra
from src.stats.bq38_jobs import run_job,ProductionFailure,read_progress
from src.stats.bq38_workflow import Study,RegressionFailure
from src.stats.bq38_reporting import finish,FIGURES,TABLES,RESOURCE_TABLES
from src.ssm.bq38_model import make_model
from src.stats.scale84_smoke import tiny_data
from src.utils.bq38_monitor import NuisanceMonitor
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.edge_uq_experiment_support import configuration_digest
configure()


def paired_fixture():
    rows=[]
    for n_index,n in enumerate(NETWORKS):
        for rep in range(3):
            for cell_index,cell in enumerate(CELLS):
                for method_index,method in enumerate(METHODS):
                    base=2. if method!='G2_TDC_025' else .8
                    row=dict(cell=cell,network=n,replicate=rep,method=method,run_scope='primary',
                        source='synthetic_test_fixture',converged=True,unstable_raw_final_fit=False,n_iter=10,final_radius=.7,
                        normalized_state_MSE=.1,B_relative_error=.2,B_response_NMSE=.1,Q_diag_relative_error=.1,
                        Q_diag_RMSE=.05,CV_Q=.05,rho_off=.15,Q_floor_repeated_suspicious=False)
                    for _,(key,direction) in PRIMARY.items():
                        row[key]=.95 if direction=='higher' else base
                    row['zero_RMSE']=1.
                    row['screen_recall']=1.
                    rows.append(row)
    return pd.DataFrame(rows)


def support_fixture():
    return pd.DataFrame([dict(cell=cell,network=n,replicate=rep,active_retained=19,active_total=19,selected_offdiag=240,
        recall=1.,precision=19/240,mean_support_size=12.,median_support_size=12.,maximum_support_size=12,
        target_support_sizes=[12]*20) for cell in CELLS for n in NETWORKS for rep in range(3)])


class AnalysisTests(unittest.TestCase):
    def test_factorial_effects_are_computed_for_each_paired_dataset(self):
        frame=paired_fixture()
        changes=dict(zip(CELLS,(0.,.1,.05,.35)))
        frame['active_RMSE']+=frame.cell.map(changes)
        contrasts=pd.DataFrame(factorial_rows(frame))
        self.assertEqual(len(contrasts),3*9*9)
        active=contrasts[contrasts.metric=='active_A_RMSE']
        np.testing.assert_allclose(active.B_main_effect,.2,rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(active.Q_main_effect,.15,rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(active.BQ_interaction,.2,rtol=1e-13,atol=1e-13)
        with self.assertRaises(ValueError):
            factorial_rows(frame.iloc[1:])

    def test_cluster_bootstrap_keeps_network_replicates_together(self):
        config=configuration()
        frame=paired_fixture()
        contrasts=pd.DataFrame(factorial_rows(frame))
        contrasts['B_main_effect']=contrasts.network.map({NETWORKS[0]:1.,NETWORKS[1]:2.,NETWORKS[2]:4.})
        first=clustered_intervals(frame,contrasts,config)
        changed=contrasts.copy()
        changed['B_main_effect']+=(changed.replicate-1)*20
        second=clustered_intervals(frame,changed,config)
        self.assertEqual(len(first),117)
        for a,b in zip(first,second):
            self.assertEqual(a['resampling_unit'],b['resampling_unit'])
            self.assertEqual(a['resamples'],5000)
            np.testing.assert_allclose([a[k] for k in ('estimate','CI_low','CI_high')],
                [b[k] for k in ('estimate','CI_low','CI_high')],rtol=1e-13,atol=1e-13)

    def test_predeclared_status_precedence_and_effect_attribution(self):
        frame=paired_fixture()
        support=support_fixture()
        def status(value,screen=support):
            return decide(value,screen,pd.DataFrame(factorial_rows(value)))[0]
        self.assertEqual(status(frame),'GP_A_ROBUST_TO_ESTIMATED_BQ')
        lost=frame.copy()
        lost.loc[(lost.cell=='BEST_QEST')&(lost.method=='G2_TDC_025'),'active_RMSE']=3.
        lost.loc[(lost.cell=='BEST_QEST')&(lost.method=='G2_TDC_025'),'active_lag_shape_error']=3.
        lost.loc[(lost.cell=='BEST_QEST')&(lost.method=='G2_TDC_025'),'active_spectral_gc_NRMSE']=3.
        self.assertEqual(status(lost),'GP_INCREMENTAL_VALUE_LOST_WITH_ESTIMATED_NUISANCE')
        bad=support.copy()
        bad.loc[bad.cell=='BEST_QEST','active_retained']=0
        self.assertEqual(status(lost,bad),'ESTIMATED_NUISANCE_DISRUPTS_A_SCREENING')
        for selected,expected in ((['BEST_QKNOWN','BEST_QEST'],'GP_A_DEGRADATION_PRIMARILY_FROM_B_ESTIMATION'),
                                  (['BKNOWN_QEST','BEST_QEST'],'GP_A_DEGRADATION_PRIMARILY_FROM_Q_ESTIMATION')):
            value=frame.copy()
            value.loc[value.cell.isin(selected)&(value.method=='G2_TDC_025'),'active_RMSE']=1.1
            self.assertEqual(status(value),expected)
        interaction=frame.copy()
        interaction.loc[interaction.cell.isin(CELLS[1:3])&(interaction.method=='G2_TDC_025'),'active_RMSE']=.85
        interaction.loc[(interaction.cell=='BEST_QEST')&(interaction.method=='G2_TDC_025'),'active_RMSE']=1.1
        self.assertEqual(status(interaction),'GP_A_DEGRADATION_FROM_BQ_INTERACTION')
        duplicate=pd.concat([frame.iloc[1:],frame.iloc[[1]]],ignore_index=True)
        with self.assertRaises(ValueError):
            status(duplicate)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.config=configuration()
        self.data=tiny_data()
        self.monitor=NuisanceMonitor(self.root/'disabled',enabled=False)
        self.progress=SimpleNamespace(set=lambda *args:None)

    def test_spectral_result_uses_estimated_Q_and_evaluation_does_not_mutate_truth(self):
        A=np.asarray(self.data['A'])*.8
        Q=np.diag(np.linspace(.1,1.1,10))
        omega=np.linspace(0,np.pi,128)
        truth=production_spectra(self.data['A'],self.data['Q'],omega)
        _,_,scores=spectral_result(A,Q,self.data,truth,omega,np.ones((10,10),bool),{})
        expected=np.trapezoid(production_spectra(A,Q,omega),omega,axis=0)
        np.testing.assert_allclose(scores,expected,rtol=1e-13,atol=1e-13)
        wrong=np.trapezoid(production_spectra(A,self.data['Q'],omega),omega,axis=0)
        self.assertGreater(np.max(np.abs(scores-wrong)),1e-6)

    def test_transient_progress_read_lock_preserves_last_display(self):
        previous={'iteration':12}
        with patch.object(Path,'read_text',side_effect=PermissionError('Windows sharing lock')):
            self.assertIs(read_progress(self.root/'progress.json',previous),previous)

    def test_pilot_continuation_ignores_accuracy_and_numerical_failure_stops_it(self):
        study=Study(self.root,self.config,'test',self.monitor,self.progress)
        calls=[]
        def case(cell,n,rep,**kwargs):
            calls.append((cell,n,rep))
        with patch.object(study,'preflight'),patch.object(study,'regression'),patch.object(study,'dataset',side_effect=case), \
             patch.object(study,'save'),patch.object(study,'initialization_checks'):
            self.assertEqual(study.run('pilot'),'38A_PILOT_PASSED_READY_FOR_FULL_ABLATION')
        self.assertTrue(study.pilot['continue_to_full_ablation'])
        self.assertFalse(study.pilot['decision_uses_accuracy_metrics'])
        self.assertEqual(study.pilot['new_primary_fits_completed'],27)
        failed=Study(self.root,self.config,'test',self.monitor,self.progress)
        with patch.object(failed,'preflight'),patch.object(failed,'regression'),patch.object(failed,'save'), \
             patch.object(failed,'dataset',side_effect=ProductionFailure('numerical','fixture')):
            with self.assertRaises(ProductionFailure):
                failed.run('pilot')
        self.assertFalse(failed.pilot['continue_to_full_ablation'])
        regression=Study(self.root,self.config,'test',self.monitor,self.progress)
        with patch.object(regression,'preflight'),patch.object(regression,'regression',side_effect=ProductionFailure('numerical','fixture')):
            with self.assertRaises(RegressionFailure):
                regression.run('regression')

    def test_worker_stops_at_atomic_checkpoint_and_resumes_without_duplicate_work(self):
        for folder in ('artifacts','checkpoints','logs','resources'):
            (self.root/folder).mkdir(exist_ok=True)
        digest=configuration_digest(self.config)
        unit(self.root,digest,'data',lambda:{'data':self.data})
        meta=dict(cell='BKNOWN_QKNOWN',network=1,replicate=0,dataset_id='test',method='IND-DENSE',run_scope='primary')
        job=dict(kind='fit',config=self.config,meta=meta,method='IND-DENSE',data_name='data',input_hashes={})
        monitor=NuisanceMonitor(self.root/'coordinator',sample=False)
        try:
            from src.stats import bq38_jobs
            original=bq38_jobs.subprocess.Popen
            def launch_then_request(*args,**kwargs):
                process=original(*args,**kwargs)
                atomic_json({'reason':'unit test graceful stop'},self.root/'checkpoints/GRACEFUL_STOP.json')
                return process
            with patch('src.stats.bq38_jobs.subprocess.Popen',side_effect=launch_then_request):
                with self.assertRaises(ProductionFailure) as error:
                    run_job(self.root,digest,'fit',job,monitor,self.progress)
            self.assertEqual(error.exception.kind,'interrupted')
            saved=load_model(self.root/'checkpoints/fit.pkl',digest)
            self.assertEqual(saved.n_iter_,0)
            (self.root/'checkpoints/GRACEFUL_STOP.json').unlink()
            value,cost=run_job(self.root,digest,'fit',job,monitor,self.progress)
            self.assertTrue(value['converged'])
            self.assertEqual(value['raw_moments']['N_eff'],len(self.data['u'])-1)
            with patch('src.stats.bq38_jobs.subprocess.Popen',side_effect=AssertionError('duplicated work')):
                again,again_cost=run_job(self.root,digest,'fit',job,monitor,self.progress)
            np.testing.assert_array_equal(value['A'],again['A'])
            self.assertEqual(cost,again_cost)
        finally:
            monitor.finalize()

    def test_all_required_outputs_and_full_cluster_summary_render(self):
        for folder in STAGES+('plots','resources','logs'):
            (self.root/folder).mkdir(exist_ok=True)
        frame=paired_fixture()
        evaluations=[]
        for row in frame.to_dict('records'):
            meta={k:row[k] for k in ('cell','method','network','replicate')}
            evaluation=dict(row=row,q_hat=np.full(20,.5),attribution=[],residual={**meta,'rho_off':.15,'max_abs_offdiag_correlation':.1})
            for key in ('latent','A_recovery','A_ranking','B_recovery','B_response','Q_recovery','spectral','GC_ranking'):
                evaluation[key]=dict(row)
            if row['cell'].endswith('QEST'):
                evaluation['attribution']=[{**meta,'spectral_variant':variant,'active_spectral_gc_NRMSE':.8} for variant in
                    ('production_Ahat_Qhat','A_error_only_Ahat_Qtrue','Q_error_only_Atrue_Qhat')]
            evaluations.append(evaluation)
        fits=[{**r,'wall_seconds':10.,'CPU_seconds':9.,'peak_RAM_bytes':100000000,'B_update_seconds':.1,'Q_update_seconds':.05,
            'fit_numerical_wall_seconds':9.,'fit_numerical_CPU_seconds':8.} for r in frame.to_dict('records')]
        flags=decide(frame,support_fixture(),pd.DataFrame(factorial_rows(frame)))[1]
        def save():
            atomic_json({'status':'fixture'},self.root/'progress_status.json')
        study=SimpleNamespace(root=self.root,config=self.config,evaluations=evaluations,fit_rows=fits,
            support_rows=support_fixture().to_dict('records'),support_stability=[dict(cell=c,support_Jaccard=.8) for c in CELLS],
            initialization=[],status='GP_A_ROBUST_TO_ESTIMATED_BQ',reason=None,flags=flags,completed=set(range(90)),save=save)
        for name in ('experiment_config.json','historical_input_hashes.json','input_integrity.json','frozen_screen_rule.json','frozen_kernel.json'):
            atomic_json({'fixture':True},self.root/name)
        for name in ('data_manifest.csv','source_manifest.csv'):
            (self.root/name).write_text('fixture\nTrue\n')
        finish(study,{})
        for name in TABLES+RESOURCE_TABLES:
            self.assertTrue((self.root/(name+'.csv')).stat().st_size)
        for name in FIGURES:
            self.assertGreater((self.root/'plots'/(name+'.png')).stat().st_size,1000)
        self.assertTrue(json.loads((self.root/'output_integrity.json').read_text())['passed'])
        bootstrap=pd.read_csv(self.root/STAGES[3]/'descriptive_cluster_bootstrap.csv')
        self.assertEqual(len(bootstrap),117)
        self.assertTrue((bootstrap.resamples==5000).all())
        self.assertTrue((self.root/'execution_report.md').read_text(encoding='utf8').endswith('inferred from latent MEG data.\n'))


if __name__=='__main__':
    unittest.main()
