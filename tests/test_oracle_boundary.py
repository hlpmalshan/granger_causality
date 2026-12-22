"""Oracle arithmetic, selection objectives, qualification and replay checks."""
from src.utils.oracle_boundary_environment import configure
configure()
import copy
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src.stats.oracle_boundary_support import configuration,unit,atomic_json,file_hash,PHASES
from src.utils.pipeline_resource_monitor import PipelineResourceMonitor
from src.ssm.oracle_boundary_smoother import oracle_smoother
from src.stats.oracle_boundary_metrics import recovery,passes,robust_gate,coarse_gate,gramians,gramian_metrics
from src.stats.oracle_boundary_geometry import rrqr_columns,logdet_columns,normalize,pareto_shortlist,describe,master_pool


def tiny_data():
    from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
    rng=np.random.default_rng(765)
    m=4
    A=np.zeros((5,m,m))
    A[0]=.3*np.eye(m)
    A[1]=-.05*np.eye(m)
    A[0,1,0]=.1
    B=rng.normal(0,.04,(3,m,1))
    C=rng.normal(size=(8,m))
    Q,R=.5*np.eye(m),.6*np.eye(8)
    data=generate_ssm_varx_p_data(A,B,rng.normal(size=(32,1)),Q,R,C=C,burn_in=8,random_seed=766)
    return {'A':A,'B':B,'C':C,'Q':Q,'R':R,'x':data['x'],'y':data['y'],'u':data['u']}


class OracleBoundaryTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.null=PipelineResourceMonitor(self.root/'disabled',enabled=False)

    def test_exact_streamed_rts_matches_all_historical_saved_blocks(self):
        from src.ssm.scale84_smoother import monitored_smoother
        from src.ssm.ssm_varx_p_simulator import (build_var_companion_matrix,build_varx_companion_input_matrix,
            build_companion_process_covariance,build_companion_observation_matrix)
        data=tiny_data()
        actual=oracle_smoother(data,self.null)
        m,p=len(data['Q']),len(data['A'])
        old=monitored_smoother(data['y'],data['u'],build_var_companion_matrix(data['A']),
            build_varx_companion_input_matrix(data['B'],m,p),build_companion_process_covariance(data['Q'],p),
            data['R'],build_companion_observation_matrix(data['C'],p),3,self.null,'REFERENCE')
        for key,value in (('filtered_mean',old['filter']['x_filt'][:,:m]),('smoothed_mean',old['smoother']['x_smooth'][:,:m]),
            ('filtered_covariance',old['filter']['P_filt'][:,:m,:m]),('smoothed_covariance',old['smoother']['P_smooth'][:,:m,:m])):
            np.testing.assert_array_equal(actual[key],value)
        self.assertEqual(actual['log_likelihood'],old['log_likelihood'])
        self.assertEqual(actual['SPD_Cholesky_fallback_count'],old['SPD_Cholesky_fallback_count'])

    def test_monitoring_preserves_oracle_and_global_rng(self):
        data=tiny_data()
        before=np.random.get_state()
        py=random.getstate()
        off=oracle_smoother(data,self.null)
        with PipelineResourceMonitor(self.root/'monitor',sample=False) as monitor:
            on=oracle_smoother(data,monitor)
        for key in ('filtered_mean','smoothed_mean','filtered_covariance','smoothed_covariance'):
            np.testing.assert_array_equal(on[key],off[key])
        after=np.random.get_state()
        self.assertTrue(np.array_equal(before[1],after[1]) and before[2:]==after[2:])
        self.assertEqual(random.getstate(),py)

    def test_guard_flushes_oracle_failure(self):
        def stop():
            raise RuntimeError('hard limit fixture')
        with self.assertRaisesRegex(RuntimeError,'hard limit'):
            with PipelineResourceMonitor(self.root/'monitor',sample=False) as monitor:
                oracle_smoother(tiny_data(),monitor,stop)
        self.assertTrue((self.root/'monitor/stage_resource_summary.csv').exists())

    def test_nmse_uses_per_source_temporal_center(self):
        truth=np.array([[100.,1.],[102.,3.],[104.,5.]])
        estimate=truth+1
        row,_,_=recovery(estimate,truth)
        self.assertEqual(row['state_MSE'],1.)
        self.assertEqual(row['normalized_state_MSE'],6/16)

    def test_robust_gate_requires_network_robustness(self):
        rows=[{'network':n,'replicate':r,'global_correlation':.99,'median_source_correlation':.99,'q10_source_correlation':.99} for n in (1,2,3) for r in (0,1,2)]
        self.assertTrue(robust_gate(rows)['qualified'])
        for row in rows:
            if row['network']==1 and row['replicate']>0:
                row['q10_source_correlation']=.49
        self.assertFalse(robust_gate(rows)['qualified'])
        self.assertTrue(passes(robust_gate(rows)['pooled_mean']))

    def test_coarse_requires_every_network(self):
        rows=[{'network':n,'global_correlation':.9,'median_source_correlation':.85,'q10_source_correlation':.6} for n in (1,2,3)]
        self.assertTrue(coarse_gate(rows))
        rows[2]['global_correlation']=.849
        self.assertFalse(coarse_gate(rows))

    def test_duplicate_or_missing_replicates_rejected(self):
        rows=[{'network':n,'replicate':r,'global_correlation':.9,'median_source_correlation':.85,'q10_source_correlation':.6} for n in (1,2,3) for r in (0,1,2)]
        with self.assertRaises(ValueError):
            robust_gate(rows[:-1])
        rows[-1]=rows[-2]
        with self.assertRaises(ValueError):
            robust_gate(rows)

    def test_gramian_matches_explicit_matrix_powers(self):
        data=tiny_data()
        config=configuration()
        from src.ssm.ssm_varx_p_simulator import build_var_companion_matrix,build_companion_observation_matrix
        F=build_var_companion_matrix(data['A'])
        H=build_companion_observation_matrix(data['C'],5)/np.sqrt(.6)
        actual=gramians(data['A'],data['C'],data['R'],config,self.null)
        for row in actual:
            W=sum(np.linalg.matrix_power(F,t).T@H.T@H@np.linalg.matrix_power(F,t) for t in range(row['horizon']))
            expected=gramian_metrics(W,config)
            self.assertEqual(row['rank'],expected['rank'])
            np.testing.assert_allclose(row['trace'],expected['trace'],rtol=1e-13)
            np.testing.assert_allclose(row['entropy_effective_rank'],expected['entropy_effective_rank'],rtol=1e-12)
        self.assertEqual(actual[0]['entropy_gain'],1.)
        self.assertEqual(actual[0]['rank'],4)

    def test_gramian_eigen_cutoff_and_logdet_ridge(self):
        cfg=configuration()
        W=np.diag([10.,1.,1e-12,0.])
        row=gramian_metrics(W,cfg)
        self.assertEqual(row['rank'],2)
        self.assertEqual(row['smallest_positive_eigenvalue'],1.)
        self.assertEqual(row['epsilon'],1e-10*np.trace(W)/4)
        self.assertAlmostEqual(row['regularized_logdet'],np.linalg.slogdet(W+row['epsilon']*np.eye(4))[1])

    def test_rrqr_is_deterministic_and_ties_use_index(self):
        cw=np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
        np.testing.assert_array_equal(rrqr_columns(cw,2),[0,2])

    def test_logdet_matches_exhaustive_greedy_objective(self):
        W=np.random.default_rng(555).normal(size=(6,11))
        actual,ridge=logdet_columns(W,4)
        chosen=[]
        for k in range(4):
            scores=[]
            for j in range(W.shape[1]):
                if j in chosen:
                    continue
                S=chosen+[j]
                score=np.linalg.slogdet(W[:,S].T@W[:,S]+ridge*np.eye(len(S)))[1]
                scores.append((score,j))
            maximum=max(s for s,j in scores)
            chosen.append(min(j for s,j in scores if s==maximum))
        np.testing.assert_array_equal(actual,chosen)
        self.assertAlmostEqual(ridge,1e-8*np.sum(W*W)/W.shape[1],delta=1e-20)

    def test_logdet_ties_use_index(self):
        chosen,_=logdet_columns(np.eye(4),3)
        np.testing.assert_array_equal(chosen,[0,1,2])

    def test_normalization_preserves_relative_column_gain(self):
        C=np.random.default_rng(17).normal(size=(9,4))*np.array([1.,2.,3.,4.])
        result,audit=normalize(C,1.262740501157872,.6*np.eye(9))
        np.testing.assert_allclose(result/C,audit['gamma'])
        self.assertAlmostEqual(np.median(np.linalg.norm(result/np.sqrt(.6),axis=0)),1.262740501157872)

    def test_pareto_and_shortlist_are_geometry_only(self):
        gs=[]
        for i,(condition,entropy) in enumerate(((10,20),(12,25),(15,10),(9,19),(8,18),(7,17))):
            gs.append({'geometry_id':str(i),'summary':{'condition_number':condition,'entropy_effective_rank':entropy,
                'stable_rank':5,'max_abs_coherence':.7,'candidate_pool':336,'selector':'CURRENT_SELECTOR'}})
        front=pareto_shortlist(gs,4)
        self.assertNotIn('2',[g['geometry_id'] for g in front])
        self.assertEqual([g['geometry_id'] for g in front],['5','4','3','0'])

    def test_static_scaled_thresholds(self):
        cfg=configuration()
        C=np.random.default_rng(73).normal(size=(155,20))
        geo=describe(C,{'geometry_id':'test','selector':'CURRENT_SELECTOR','candidate_pool':336},cfg,self.null)
        self.assertTrue(geo['summary']['static_qualified'])
        self.assertEqual(geo['summary']['weak_subspace_dimension'],4)
        self.assertAlmostEqual(geo['weak_loading'].sum(),4.)

    def test_master_pool_preserves_original_prefix(self):
        from src.ssm.synthetic_meg_geometry import sensor_geometry,source_geometry,forward_kernel
        sensors,normals=sensor_geometry(155,71)
        xyz,q,radii,phase=source_geometry(336,72,73,74)
        original={'sensors':sensors,'normals':normals,'source_positions':xyz,'source_orientations':q,'radii':radii,
            'orientation_phase':phase,'candidate_forward':forward_kernel(sensors,normals,xyz,q)}
        cfg=configuration()
        master=master_pool(original,cfg,self.null)
        self.assertEqual(master['forward'].shape,(155,2688))
        np.testing.assert_array_equal(master['forward'][:,:336],original['candidate_forward'])
        np.testing.assert_array_equal(master['positions'][:336],xyz)
        for count in (336,672,1344):
            np.testing.assert_array_equal(master['forward'][:,:count],master['forward'][:,:2688][:,:count])

    def test_frozen_seeds_settings_and_status_policy(self):
        cfg=configuration()
        self.assertEqual(cfg['grid'],[20,28,36,44,52,60,68,76,84])
        self.assertEqual((cfg['p'],cfg['T'],cfg['M_y']),(5,1000,155))
        self.assertEqual(cfg['exact_networks'],[380100,380101,380102])
        self.assertEqual(cfg['gaussian_seed'],3984155)
        self.assertEqual(cfg['monitor']['sampling_interval'],1.)
        self.assertEqual(cfg['shortlist_limit'],4)

    def test_atomic_units_do_not_recompute_or_allow_tampering(self):
        (self.root/'artifacts').mkdir()
        unit(self.root,'test','value',lambda:{'seed':1})
        self.assertEqual(unit(self.root,'test','value',lambda:self.fail('duplicated unit')),{'seed':1})
        with (self.root/'artifacts/value.pkl').open('ab') as handle:
            handle.write(b'bad')
        with self.assertRaises(ValueError):
            unit(self.root,'test','value')

    def test_worker_input_configuration_and_hash_guards(self):
        from src.stats.oracle_boundary_jobs import check_job
        path=self.root/'input.txt'
        path.write_text('unchanged')
        job={'config':configuration(),'input_hashes':{str(path):file_hash(path)}}
        check_job(job)
        job['config']['T']=999
        with self.assertRaisesRegex(ValueError,'configuration'):
            check_job(job)
        job['config']=configuration()
        path.write_text('changed')
        with self.assertRaisesRegex(ValueError,'input changed'):
            check_job(job)

    def test_subprocess_geometry_commit_reuses_completed_work(self):
        from src.stats.oracle_boundary_jobs import run_job
        for folder in ('artifacts','checkpoints','logs','resources'):
            (self.root/folder).mkdir()
        rng=np.random.default_rng(83)
        pool={'forward':rng.normal(size=(155,336)),'positions':rng.normal(size=(336,3))}
        unit(self.root,'test','pool',lambda:pool)
        job={'kind':'geometry','config':configuration(),'meta':{'method':'GEOMETRY_ONLY','dataset_id':'fixture','M_x':20},
            'input_hashes':{str(self.root/'artifacts/pool.pkl'):file_hash(self.root/'artifacts/pool.pkl')},
            'pool_name':'pool','M_x':20,'pool_size':336,'selector':'RRQR_SELECTOR'}
        class Quiet:
            def set(self,*args):
                pass
        with PipelineResourceMonitor(self.root/'resources/coordinator',status_path=self.root/'monitor_live.json',follow_status=True) as monitor:
            result,cost=run_job(self.root,'test','geometry_fixture',job,monitor,Quiet())
            self.assertEqual(result['C'].shape,(155,20))
            self.assertGreater(cost['CPU_seconds'],0)
            directories=list((self.root/'resources').iterdir())
            again,_=run_job(self.root,'test','geometry_fixture',job,monitor,Quiet())
            np.testing.assert_array_equal(again['C'],result['C'])
            self.assertEqual(directories,list((self.root/'resources').iterdir()))

    def test_failed_cached_unit_cannot_bypass_compute_cap(self):
        from src.stats.oracle_boundary_jobs import run_job,ComputeLimit
        for folder in ('artifacts','logs'):
            (self.root/folder).mkdir()
        unit(self.root,'test','value',lambda:42)
        atomic_json({'configuration_digest':'test','compute_limited':True,'reason':'hard wall time'},self.root/'logs/value_resources.json')
        with patch('src.stats.oracle_boundary_jobs.check_job'),self.assertRaises(ComputeLimit):
            run_job(self.root,'test','value',{},None,None)

    def test_no_production_fit_or_spectral_call_in_experiment(self):
        import ast
        files=[p for base in ('src','experiments') for p in Path(base).rglob('*.py') if p.name.startswith(('oracle_boundary_','experiment_37i_'))]
        for path in files:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.Call):
                    name=node.func.attr if isinstance(node.func,ast.Attribute) else node.func.id if isinstance(node.func,ast.Name) else ''
                    self.assertNotIn(name,('fit_latent','fit_oracle','regression_step','spectral_metrics','production_spectra'))

    def test_progress_stays_on_one_line(self):
        from src.utils.oracle_boundary_progress import OracleProgress
        (self.root/'logs').mkdir()
        stream=io.StringIO()
        with OracleProgress(self.root,stream) as progress:
            progress.set('first',1)
            progress.set('second',2)
        self.assertEqual(stream.getvalue().count('\n'),1)

    def test_integer_bisection_and_nonmonotone_record(self):
        from src.stats.oracle_boundary_workflow import Study
        study=Study(self.root,configuration(),'test',self.null,None)
        study.save=lambda:None
        study.coarse={m:{'M_x':m,'passed':m in (28,44,60)} for m in study.config['grid']}
        for phase in PHASES:
            (self.root/phase).mkdir()
        def rows(m,phase,reps=1):
            return [{'network':n,'replicate':r,'global_correlation':.9 if m<=62 else .84,
                'median_source_correlation':.9,'q10_source_correlation':.8} for n in (1,2,3) for r in range(reps)]
        study.boundary_rows=rows
        study.phase3()
        boundary=study.gates['boundary']
        self.assertEqual(boundary['M_x_star'],62)
        self.assertEqual(boundary['coarse_bracket']['M_fail'],63)
        self.assertTrue(boundary['nonmonotone_coarse_reversals'])
        self.assertEqual(sorted(study.confirmations),[61,62,63])

    def test_all_coarse_passes_confirm_84_without_sub84_refinement(self):
        from src.stats.oracle_boundary_workflow import Study
        study=Study(self.root,configuration(),'test',self.null,None)
        study.save=lambda:None
        (self.root/PHASES[3]).mkdir()
        study.coarse={m:{'M_x':m,'passed':True} for m in study.config['grid']}
        calls=[]
        def rows(m,phase,reps=1):
            calls.append(m)
            return [{'network':n,'replicate':r,'global_correlation':.9,'median_source_correlation':.9,'q10_source_correlation':.8}
                for n in (1,2,3) for r in range(reps)]
        study.boundary_rows=rows
        study.phase3()
        self.assertEqual(calls,[84])
        self.assertEqual(study.gates['boundary']['M_x_star'],84)
        self.assertEqual(study.refinement,[])

    def test_full_report_fixture_and_required_output_integrity(self):
        from src.stats.oracle_boundary_workflow import Study
        from src.stats.oracle_boundary_reporting import finish,FINAL_SENTENCE,FIGURES
        from src.stats.oracle_boundary_metrics import evaluate
        from src.utils.gp_nonvar_io import atomic_csv
        cfg=configuration()
        for directory in PHASES+('artifacts','resources','plots','logs','checkpoints'):
            (self.root/directory).mkdir()
        atomic_json(cfg,self.root/'experiment_config.json')
        atomic_json({},self.root/'historical_input_hashes.json')
        atomic_csv([{'path':p,'SHA256':h} for p,h in cfg['implementation_hashes'].items()],self.root/'source_manifest.csv')
        with PipelineResourceMonitor(self.root/'resources/coordinator',sample=False) as monitor:
            with monitor.stage('RUN'):
                pass
        atomic_json({},self.root/'resource_monitor_config.json')
        study=Study(self.root,cfg,'test',monitor,None)
        rng=np.random.default_rng(867)
        definitions=(('CURRENT_SELECTOR_336_84','CURRENT_SELECTOR',336),('GAUSSIAN_84','GAUSSIAN',84),('RRQR_SELECTOR_336_84','RRQR_SELECTOR',336))
        for geometry_id,selector,pool in definitions:
            name='geometry_'+geometry_id
            g=describe(rng.normal(size=(155,84)),{'geometry_id':geometry_id,'selector':selector,'candidate_pool':pool},cfg,self.null)
            g['summary']['pareto_non_dominated']=True
            unit(self.root,'test',name,lambda:g)
            study.geometries[name]=g
            if selector=='CURRENT_SELECTOR':
                study.current[84]=name
            if selector=='RRQR_SELECTOR':
                study.audit_geometries.append(name)
                study.selected=name
            uses=[]
            for network in (380100,380101,380102):
                for rep in range(3):
                    meta={'geometry_id':geometry_id,'selector':selector,'candidate_pool':pool,'M_x':84,'network':network,'replicate':rep,'method':'TRUE_PARAMETER_ORACLE'}
                    truth=rng.normal(size=(8,84))
                    result={'filtered_mean':truth+rng.normal(0,.3,truth.shape),'smoothed_mean':truth+rng.normal(0,.2,truth.shape),
                        'filtered_covariance':np.broadcast_to(.1*np.eye(84),(8,84,84)),
                        'smoothed_covariance':np.broadcast_to(.04*np.eye(84),(8,84,84))}
                    e=evaluate({'x':truth},result,g,meta,self.null)
                    ident=f'{geometry_id}_{network}_{rep}'
                    study.evaluations[ident]=e
                    study.costs[ident]={**meta,'work_unit_kind':'oracle','wall_seconds':.4,'filter_seconds':.1,'RTS_seconds':.2,'peak_RAM_bytes':50000000}
                    uses.append(ident)
            if selector=='CURRENT_SELECTOR':
                study.uses[PHASES[1]]=uses
                study.uses[PHASES[2]]=[key for key in uses if key.endswith('_0')]
                study.uses[PHASES[3]]=uses
            elif selector=='GAUSSIAN':
                study.uses[PHASES[4]]=uses
            else:
                study.uses[PHASES[5]]=uses
        for n in (380100,380101,380102):
            study.gramians[str(n)]=[{'M_x':84,'geometry_id':'CURRENT_SELECTOR_336_84','network':n,'horizon':h,
                'entropy_effective_rank':20+h,'condition_number_positive_spectrum':100/h} for h in (1,5,10,25,50)]
        study.phase=6
        study.status='EXACT_84_DYNAMICALLY_QUALIFIED'
        study.gates={'exact84':{'qualified':True},'boundary':{'M_x_star':84,'M_x_static_star':84,'delta_M':0},'Gaussian':{'qualified':True}}
        study.confirmations={84:{'qualified':True}}
        finish(study)
        self.assertTrue((self.root/'execution_report.md').read_text(encoding='utf8').strip().endswith(FINAL_SENTENCE))
        integrity=json.loads((self.root/'output_integrity.json').read_text())
        self.assertTrue(integrity['passed'])
        self.assertEqual(len(list((self.root/'plots').glob('*.png'))),len(FIGURES))
        self.assertFalse((self.root/'_COMPLETED.json').exists())

    def test_user_approved_primary_status_priority(self):
        from src.stats.oracle_boundary_workflow import Study
        for exact,alternative,gaussian,expected in ((True,True,False,'EXACT_84_DYNAMICALLY_QUALIFIED'),
            (False,True,False,'CURRENT_SELECTOR_LIMITS_84_BUT_GEOMETRY_CAN_SUPPORT_IT'),
            (False,False,False,'DIMENSION_SAMPLE_REGIME_LIMITS_84_EVEN_WITH_RANDOM_MIXING'),
            (False,False,True,'SYNTHETIC_MEG_FORWARD_MODEL_LIMITS_84_AT_MATCHED_SNR')):
            study=Study(self.root,configuration(),'test',self.null,None)
            study.gates={'exact84':{'qualified':exact},'selected_geometry':{'qualified':alternative},'Gaussian':{'qualified':gaussian}}
            for method in ('phase0','phase1','phase2','phase3','phase4','phase5'):
                setattr(study,method,lambda:None)
            study.phase_done=lambda index:None
            self.assertEqual(study.run(),expected)

    def test_cached_observation_hash_is_verified(self):
        from src.stats.oracle_boundary_jobs import run_job
        for folder in ('artifacts','logs'):
            (self.root/folder).mkdir()
        unit(self.root,'test','oracle_fixture_observations',lambda:{'y':[1]})
        observed=self.root/'artifacts/oracle_fixture_observations.pkl'
        unit(self.root,'test','oracle_fixture',lambda:{'observation_data_SHA256':file_hash(observed)})
        atomic_json({'configuration_digest':'test','compute_limited':False},self.root/'logs/oracle_fixture_resources.json')
        with observed.open('ab') as handle:
            handle.write(b'bad')
        with patch('src.stats.oracle_boundary_jobs.check_job'),self.assertRaisesRegex(ValueError,'observation-data'):
            run_job(self.root,'test','oracle_fixture',{'kind':'oracle'},None,None)

    def test_live_status_retries_windows_sharing_lock(self):
        from src.utils.oracle_boundary_monitor import OracleResourceMonitor
        import os
        real_replace=os.replace
        calls=[]
        def replace(source,destination):
            calls.append(1)
            if len(calls)<3:
                error=PermissionError('fixture Windows sharing lock')
                error.winerror=5
                raise error
            return real_replace(source,destination)
        live=self.root/'live.json'
        monitor=OracleResourceMonitor(self.root/'monitor',sample=False,status_path=live)
        with patch('src.utils.gp_nonvar_io.os.replace',side_effect=replace):
            monitor._publish()
        self.assertEqual(len(calls),3)
        self.assertTrue(json.loads(live.read_text())['active'])
        monitor.finalize()
        self.assertFalse(json.loads(live.read_text())['active'])

    def test_new_monitor_preserves_oracle_numerics(self):
        from src.utils.oracle_boundary_monitor import OracleResourceMonitor
        data=tiny_data()
        reference=oracle_smoother(data,self.null)
        with OracleResourceMonitor(self.root/'monitor',sample=False,status_path=self.root/'live.json') as monitor:
            actual=oracle_smoother(data,monitor)
        for key in ('filtered_mean','filtered_covariance','smoothed_mean','smoothed_covariance'):
            np.testing.assert_array_equal(reference[key],actual[key])

    def test_metadata_rekey_preserves_scientific_payload_and_provenance(self):
        from src.utils.oracle_boundary_resume_repair import migrate_bytes
        import pickle
        old,new='c'*64,'d'*64
        before_hash,after_hash='a'*64,'b'*64
        value={'array':np.arange(30,dtype=float).reshape(5,6),'observation_data_SHA256':before_hash}
        raw=pickle.dumps({'configuration_digest':old,'value':value},protocol=5)
        migrated,patches,_=migrate_bytes(raw,old,new,{before_hash:after_hash})
        decoded=pickle.loads(migrated)
        self.assertEqual(decoded['configuration_digest'],new)
        self.assertEqual(decoded['value']['observation_data_SHA256'],after_hash)
        np.testing.assert_array_equal(decoded['value']['array'],value['array'])
        reconstructed=migrated
        for patch in reversed(patches):
            at=patch['offset']
            reconstructed=reconstructed[:at]+patch['before'].encode()+reconstructed[at+64:]
        self.assertEqual(reconstructed,raw)


if __name__=='__main__':
    unittest.main()
