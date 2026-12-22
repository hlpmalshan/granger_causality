"""36EB operator-only, reproducibility and no-expensive-computation safeguards."""
import copy
import json
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src.stats import debiasing_operator_geometry as dg
from src.stats import debiasing_operator_workflow as workflow
from src.stats.center_geometry import DB,VB,bitwise_equal
from src.utils.debiasing_operator_guard import prohibit_expensive_computations
from src.utils.edge_uq_experiment_support import checkpoint_load,configuration_digest
from tests.test_center_geometry import fixture


def operator_fixture():
    inputs=fixture();p,m=inputs['point'].shape[:2];d=p*m
    rng=np.random.default_rng(360620)
    information=np.broadcast_to(np.diag(np.linspace(.1,3.,d)),(m,d,d)).copy()
    scores=rng.normal(0,.002,(m,40,d))
    scores[:,0]=0.
    old={'information':information,'scores':scores}
    center=inputs['point'].copy();rows={}
    for i in range(m):
        delta=np.linalg.solve(information[i],scores[i].sum(0))
        center[:,i,:]=(inputs['point'][:,i,:].ravel()+delta).reshape(p,m)
        rows[i]={'target':i,'raw_information':{1e-4:information[i]+np.eye(d)},'validation':{'valid':True}}
    inputs['center']=center
    return inputs,old,rows


class DebiasingOperatorTests(unittest.TestCase):
    def test_old_formula_reconstructs_saved_center_and_positive_sum_scaling(self):
        inp,old,_=operator_fixture()
        center,reproduction=dg.reconstruct_old(inp,old)
        np.testing.assert_allclose(center,inp['center'],rtol=1e-10,atol=1e-12)
        self.assertTrue(all(r['passed'] for r in reproduction))
        wrong=copy.deepcopy(old);wrong['scores']=-wrong['scores']
        with self.assertRaisesRegex(ArithmeticError,'DEBIASING_MAP_NOT_REPRODUCIBLE'):dg.reconstruct_old(inp,wrong)
        wrong=copy.deepcopy(old);wrong['scores']/=40
        with self.assertRaises(ArithmeticError):dg.reconstruct_old(inp,wrong)

    def test_stable_SPD_indefinite_and_general_solves(self):
        for h in (np.diag([1.,2.,3.]),np.diag([-1.,2.,3.]),np.array([[2.,.2,0.],[0.,3.,.1],[0.,0.,1.]])):
            g=np.array([1.,-.5,.3]);delta,diag=dg.solve_system(h,g)
            self.assertEqual(diag['status'],'success')
            self.assertLess(diag['relative_residual'],1e-10)
            np.testing.assert_allclose(h@delta,g,rtol=1e-10,atol=1e-12)

    def test_singular_nonfinite_systems_are_unusable_without_repair(self):
        for h in (np.diag([0.,1.,2.]),np.full((3,3),np.nan)):
            value,diagnostic=dg.solve_system(h,np.ones(3))
            self.assertTrue(np.isnan(value).all());self.assertNotEqual(diagnostic['status'],'success')

    def test_spectral_reconstruction_energy_and_operator_norms(self):
        h=np.diag([.001,1.,2.,-3.]);g=np.array([1.,.2,.3,-.4])
        delta,_=dg.solve_system(h,g);summary,directions,_=dg.spectral_diagnostic(h,g,delta)
        self.assertAlmostEqual(sum(r['correction_energy_fraction'] for r in directions),1.)
        self.assertAlmostEqual(summary['operator_inverse_norm_2'],1000.)
        self.assertGreater(summary['correction_energy_smallest_1_fraction'],.99)
        self.assertLess(summary['spectral_reconstruction_relative_error'],1e-10)

    def test_operator_substitution_preserves_score_ordering_scope_and_covariance(self):
        inp,old,rows=operator_fixture();before={k:v.copy() for k,v in inp.items() if isinstance(v,np.ndarray)}
        score_bytes=old['scores'].tobytes()
        result=dg.row_analysis(inp,old,rows)
        p,m=inp['point'].shape[:2]
        for i in range(m):
            expected=inp['point'][:,i,:].ravel()+np.linalg.solve(rows[i]['raw_information'][1e-4],old['scores'][i].sum(0))
            np.testing.assert_allclose(result['center'][:,i,:].ravel(),expected,rtol=1e-12,atol=1e-12)
        for key,value in before.items():self.assertTrue(bitwise_equal(inp[key],value))
        self.assertEqual(score_bytes,old['scores'].tobytes())
        self.assertTrue(all(r['same_driving_vector_bitwise'] for r in result['comparison']))

    def test_no_damping_clipping_floor_or_truncation(self):
        h=np.diag([1e-8,1.,2.]);g=np.ones(3)
        delta,diagnostic=dg.solve_system(h,g)
        self.assertEqual(diagnostic['status'],'success');self.assertAlmostEqual(delta[0],1e8,delta=1e-7)
        self.assertEqual(h[0,0],1e-8)

    def test_three_centers_share_SE_width_and_edge_mapping(self):
        inp,old,rows=operator_fixture();candidate=dg.row_analysis(inp,old,rows)['center']
        result=dg.evaluate_three(inp,candidate)
        self.assertEqual({r['covariance_estimator'] for r in result['metrics']},{VB,dg.OLD,dg.NEW})
        for r in result['coefficients']:
            self.assertEqual(r['width_VB'],r['width_OLD']);self.assertEqual(r['width_VB'],r['width_HFD'])
            self.assertEqual(r['beta_HFD_db'],candidate[r['lag']-1,r['target'],r['source']])
        self.assertTrue(all(r['same_saved_covariance'] and r['covariance_difference_Frobenius']==0 for r in result['edges']))

    def test_exact_EA_endpoint_reuse_rejects_changed_historical_metrics(self):
        from src.stats.center_geometry import evaluate_center,center_comparison
        inp,_,_=operator_fixture()
        db,vb=[evaluate_center(inp,v) for v in (DB,VB)]
        ea_saved=center_comparison(inp,db,vb)
        self.assertTrue(dg.evaluate_three(inp,inp['center'],ea_saved)['36EA_reproduced'])
        ea_saved['metrics'][0]['zero_FPR']+=.2
        with self.assertRaisesRegex(ValueError,'36EA reuse'):dg.evaluate_three(inp,inp['center'],ea_saved)

    def test_actual_360102_row13_reproduces_saved_36EA_correction(self):
        root=Path('results/experiment_36ea_center_geometry')
        if not (root/'_COMPLETED.json').exists():self.skipTest('Saved development artifacts not present')
        ea_config=json.loads((root/'experiment_config.json').read_text())
        inp=checkpoint_load(root/'artifacts/inputs_360102.pkl',configuration_digest(ea_config))
        parent=Path('results/experiment_36d_observed_information_repair/precision_continuation')
        config=json.loads((parent/'experiment_config.json').read_text())
        old=checkpoint_load(parent/'checkpoints/PRIMARY/network_360102/old_information.pkl',configuration_digest(config))
        with prohibit_expensive_computations():
            reconstructed,checks=dg.reconstruct_old(inp,old)
        original=inp['center'][:,13,:]-inp['point'][:,13,:]
        recovered=reconstructed[:,13,:]-inp['point'][:,13,:]
        np.testing.assert_allclose(recovered,original,rtol=1e-10,atol=1e-12)
        self.assertGreater(np.linalg.norm(original),100.)
        self.assertTrue(checks[13]['passed'])

    def test_guards_block_all_expensive_aliases_before_execution(self):
        from src.stats.edge_uq_validation import smooth_at
        from src.stats.edge_orthogonal_uq import joint_ffbs_cached,local_louis_information,all_edge_sandwich
        from src.stats.observed_information_fd import row_information
        for fn,args in ((smooth_at,(None,)),(joint_ffbs_cached,(None,None,1,1)),(local_louis_information,(None,None)),
                        (all_edge_sandwich,(None,None,None,1,1,1,'A')),(row_information,(None,0,1e-4))):
            with self.assertRaisesRegex(RuntimeError,'36EB forbids'):
                with prohibit_expensive_computations():fn(*args)

    def test_guard_allows_only_saved_algebra_and_audits_zeros(self):
        inp,old,rows=operator_fixture()
        with prohibit_expensive_computations() as audit:
            candidate=dg.row_analysis(inp,old,rows)['center'];dg.evaluate_three(inp,candidate)
        self.assertEqual(audit['blocked_calls'],[])
        for key,value in audit.items():
            if key != 'blocked_calls':self.assertEqual(value,0)

    def test_guard_blocks_fit_and_parameter_updates_before_body(self):
        namespace={}
        exec(compile("def fit(self,y,u):\n    raise AssertionError('body entered')\ndef _update_q_A(self,x):\n    raise AssertionError('body entered')\n",'G:/research/src/ssm/saved_estimator.py','exec'),namespace)
        for name,args in (('fit',(None,None,None)),('_update_q_A',(None,None))):
            with self.assertRaisesRegex(RuntimeError,'36EB forbids'):
                with prohibit_expensive_computations():namespace[name](*args)

    def test_promising_status_and_full_eligibility_are_separate(self):
        metrics=[]
        for n in workflow.DEVELOPMENT:
            for label,fpr,tpr in ((dg.OLD,.3,.5),(dg.NEW,.09,.5),(VB,.001,.2)):
                metrics.append({'true_network_id':n,'split':'development','covariance_estimator':label,
                    'zero_FPR':fpr,'TPR':tpr,'active_marginal_coverage':.8 if label==dg.OLD else .95,
                    'active_group_coverage':.3 if label==dg.OLD else .9,'active_zSD':2. if label==dg.OLD else 1.,
                    'active_D2':30. if label==dg.OLD else 5.,'finite_covariance_fraction':1.})
        edges=[{'OLD_correction_norm':10.,'HFD_correction_norm':1.,'OLD_correction_D2':100.,'HFD_correction_D2':1.,
                'true_link':active,'E_VB':.2,'E_HFD':.1} for active in (True,False)]
        rows=[{'operator':'HFD','status':'success'}]
        decision=dg.decide(metrics,edges,rows)
        self.assertEqual(decision['candidate_status'],'HFD_DB_PROMISING')
        self.assertFalse(decision['full_eligibility'])  # FPR .09 exceeds .08.
        self.assertEqual(decision['mechanism'],'OLD_OPERATOR_AMPLIFICATION_SUPPORTED')
        self.assertEqual(decision['recommendation'],'PROCEED_WITH_HFD_CONSISTENT_DEBIASING_VALIDATION')

    def test_approved_tail_rule_and_frozen_materiality(self):
        from src.stats.center_geometry import RATE_CHANGE,RELATIVE_CHANGE
        self.assertEqual(RATE_CHANGE,.1);self.assertEqual(RELATIVE_CHANGE,.25)
        inp,old,rows=operator_fixture();result=dg.row_analysis(inp,old,rows);result.update(dg.evaluate_three(inp,result['center']))
        # All real candidate criteria stay in an explicit frozen decision record.
        for metric in result['metrics']:
            metric['true_network_id']=360100;metric['split']='development'
        decision=dg.decide(result['metrics'],result['edges'],result['rows'])
        self.assertEqual(set(decision['tail_reduction_checks']),{'correction_norm_q99','correction_norm_maximum','correction_D2_q99','correction_D2_maximum'})

    def test_provenance_checks_do_not_overwrite_historical_inputs(self):
        from src.stats.center_geometry_workflow import fingerprints,verify_sources
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old=root/'36D.pkl';old.write_bytes(b'preserve exact source')
            config={'protected_inputs':fingerprints([old])};out=root/'36eb';out.mkdir()
            self.assertTrue(verify_sources(config,out)['all_protected_inputs_unchanged'])
            self.assertEqual(old.read_bytes(),b'preserve exact source')

    def test_confirmation_is_gated_by_frozen_development_decision(self):
        # This test observes execution order, rather than source-code spelling.
        events=[]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config={'results_directory':str(root),'protected_inputs':{},'sources':[]}
            inp,old,rows=operator_fixture()
            saved={'inputs':inp,'old':old,'rows':rows,'ea_saved':None,'reproduction':[]}
            result=dg.row_analysis(inp,old,rows);result.update(dg.evaluate_three(inp,result['center']))
            def load(n,c):
                events.append(n)
                if n not in workflow.DEVELOPMENT:raise AssertionError('Confirmation must remain unopened')
                return saved
            decision={'candidate_status':'HFD_DB_NOT_PROMISING','mechanism':'MECHANISM_AMBIGUOUS','recommendation':'PROCEED_TO_36EC_ESTIMATOR_ALIGNED_GEOMETRY'}
            def finish(out,*args):(out/'execution_report.md').write_text('RUNTIME_PLACEHOLDER\nPROCEED_TO_36EC_ESTIMATOR_ALIGNED_GEOMETRY\n')
            with patch.object(workflow,'configuration',return_value=config),patch.object(workflow,'verification_tests',return_value={'passed':True}), \
                 patch.object(workflow,'load_network',side_effect=load),patch.object(workflow,'analyze',return_value=result), \
                 patch.object(workflow,'manifest',return_value=[]),patch.object(workflow,'decide',return_value=decision), \
                 patch('src.stats.debiasing_operator_reporting.finish',side_effect=finish):
                workflow.run()
            self.assertEqual(events,list(workflow.DEVELOPMENT));self.assertNotIn(360107,events)
            self.assertTrue((root/'development_decision.json').exists())


if __name__ == '__main__':unittest.main()
