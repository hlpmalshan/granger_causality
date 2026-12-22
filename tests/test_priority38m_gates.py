import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.stats.priority38m_evidence import select_panel, evidence, triage_class, triage
from src.stats.priority38m_decision import decide, endpoint_class, best, collect
from src.stats.priority38m_fits import endpoint_jobs, fit_name
from src.stats.priority38m_workflow import screen, refine, t_sensitivity, scheduler_state
from src.utils.plik38_environment import native_path
from src.utils.qshrink38_io import atomic_json


def panels():
    missed=[]; retained=[]
    for i in range(12):
        row=dict(network_seed=370100+i%3,replicate=i//3,rho_u=float(i%2),target=i%5,source=8,
                 edge_kind='MISSED',matched_missed_source=8,control_source=9,
                 control_available=True,fixed_38L_loglik_delta=float(i-12))
        missed.append(row)
        retained.append(dict(row,edge_kind='RETAINED',source=9))
    return dict(missed=missed,retained=retained)


def summaries(labels):
    return [dict(edge_kind='MISSED',endpoint_classification='L3_ENDPOINT_'+v) for v in labels]


class GateTests(unittest.TestCase):
    def test_selection_is_deterministic_l0_only_and_controls_frozen(self):
        p=panels(); one=select_panel(p)
        changed=copy.deepcopy(p)
        changed['missed'].reverse(); changed['retained'].reverse()
        for r in changed['missed']:
            r['fake_new_likelihood']=99999
        two=select_panel(changed)
        self.assertEqual([(r['network_seed'],r['replicate'],r['priority_label'],r['source']) for r in one],
                         [(r['network_seed'],r['replicate'],r['priority_label'],r['source']) for r in two])
        self.assertEqual(len(one),6)
        for missed,retained in zip(one[::2],one[1::2]):
            self.assertEqual(retained['source'],missed['control_source'])
            self.assertEqual(retained['matched_missed_source'],missed['source'])
        self.assertEqual([r['priority_label'] for r in one[::2]],['MILD','MEDIAN','SEVERE'])

    def test_screen_has_only_endpoints_two_starts_and_no_l1_l2(self):
        jobs=endpoint_jobs(select_panel(panels()))
        self.assertEqual(len(jobs),24)
        self.assertEqual({s['alpha'] for _,s in jobs},{0.,1.})
        self.assertEqual({s['label'] for _,s in jobs},{'S0_IND','S2_TRUTH'})
        self.assertTrue(all(s['kind']=='PRIORITY_FIT' and '_L3_' in n for n,s in jobs))

    def test_p0_boundary_inclusive_and_fails_closed_without_existing_profiles(self):
        p=panels(); p['missed']=p['missed'][:2]; p['retained']=[]
        def value(root,digest,name):
            support=name.split('_')[1].startswith('370100')
            return dict(summary=dict(reliable=True,alpha_hat_refined=.75 if support else .5,truth_loss=2.,
                                     profile_classification='COMPLETE_INTERMEDIATE',profile_curvature=1.,W2=.5,likelihood_alignment=0.))
        with tempfile.TemporaryDirectory() as tmp:
            root=native_path(tmp)
            with patch('src.stats.priority38m_evidence.freeze_panels',return_value=p),patch('src.stats.priority38m_evidence.unit',side_effect=value):
                gate=evidence(root,'test')
                self.assertEqual(gate['COMPLETE_DATA_TRUTH_SUPPORT_FRACTION'],.5)
                self.assertTrue(gate['PRIORITY_L3_SCREEN_OPENED'])
            with patch('src.stats.priority38m_evidence.freeze_panels',return_value=p),patch('src.stats.priority38m_evidence.unit',return_value=None):
                with self.assertRaisesRegex(ValueError,'no automatic recomputation'):
                    evidence(root,'test')

    def test_closed_p0_never_launches_batch(self):
        gate=dict(PRIORITY_L3_SCREEN_OPENED=False)
        with (patch('src.stats.priority38m_workflow.batch',side_effect=AssertionError('L3 launched')),
             patch('src.stats.priority38m_workflow.scheduler_state'),
             patch('src.stats.priority38m_workflow.collect',return_value=([],[],[]))):
            result=screen(None,None,None,None,None,[],gate)
        self.assertEqual(result['PRIORITY_DIAGNOSIS'],'FINITE_SAMPLE_COMPLETE_DATA_LIMITATION')

    def test_thresholds_are_strict_and_missing_is_not_ambiguous(self):
        self.assertEqual(endpoint_class(2),'L3_ENDPOINT_AMBIGUOUS')
        self.assertEqual(endpoint_class(-2),'L3_ENDPOINT_AMBIGUOUS')
        self.assertEqual(endpoint_class(2.000001),'L3_ENDPOINT_TRUTH_FAVORED')
        self.assertEqual(endpoint_class(-2.000001),'L3_ENDPOINT_ATTENUATION_FAVORED')
        self.assertEqual(endpoint_class(None),'L3_ENDPOINT_UNRELIABLE')
        self.assertEqual(endpoint_class(float('nan')),'L3_ENDPOINT_UNRELIABLE')
        rows=[dict(alpha=0.,converged=False,observed_loglik=1000,start_label='bad'),
              dict(alpha=0.,converged=True,observed_loglik=1,start_label='good')]
        self.assertEqual(best(rows,0.)['start_label'],'good')

    def test_majority_gates_and_unreliable_stop(self):
        gate=dict(PRIORITY_L3_SCREEN_OPENED=True)
        a=decide(gate,summaries(['TRUTH_FAVORED','TRUTH_FAVORED','UNRELIABLE']))
        self.assertEqual(a['PRIORITY_DIAGNOSIS'],'OPTIMIZATION_OR_FIXED_POINT_LIMITATION')
        self.assertFalse(a['T_SENSITIVITY_REQUIRED']); self.assertFalse(a['FULL_ALPHA_GRID_REQUIRED'])
        b=decide(gate,summaries(['ATTENUATION_FAVORED']*2+['AMBIGUOUS']))
        self.assertTrue(b['T_SENSITIVITY_REQUIRED']); self.assertFalse(b['L1_L2_REQUIRED'])
        c=decide(gate,summaries(['AMBIGUOUS']*2+['TRUTH_FAVORED']))
        self.assertTrue(c['FULL_ALPHA_GRID_REQUIRED']); self.assertEqual(c['NEXT_MODE'],'priority-refine')
        d=decide(gate,summaries(['UNRELIABLE']*3))
        self.assertEqual(d['PRIORITY_DIAGNOSIS'],'PROFILE_OPTIMIZATION_UNRELIABLE')
        self.assertFalse(d['FULL_ALPHA_GRID_REQUIRED'])

    def test_refinement_and_t_cannot_open_without_gate(self):
        with patch('src.stats.priority38m_workflow.collect',return_value=([],[],summaries(['TRUTH_FAVORED']*3))),patch('src.stats.priority38m_workflow.batch',side_effect=AssertionError('launched')):
            with self.assertRaisesRegex(ValueError,'Gate C'):
                refine(None,None,None,None,None,[],dict(PRIORITY_L3_SCREEN_OPENED=True))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'completed priority decision'):
                t_sensitivity(tmp,None,None,None,None)

    def test_deferred_original_work_is_not_marked_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=native_path(tmp); (root/'artifacts').mkdir()
            atomic_json([dict(name='old',phase='L1_ROW_PROFILE')],root/'work_manifest.json')
            before=(root/'work_manifest.json').read_bytes()
            s=scheduler_state(root,'priority-screen',[('new',{})])
            self.assertEqual(s['original_work'][0]['status'],'DEFERRED_BY_PRIORITY_GATE')
            self.assertFalse(s['original_pending_work_marked_complete'])
            self.assertEqual((root/'work_manifest.json').read_bytes(),before)

    def test_refinement_reuses_endpoints_and_checks_basin_at_new_maximum(self):
        panel=select_panel(panels()); cache={}; launched=[]
        for name,spec in endpoint_jobs(panel):
            cache[name]=dict(row=dict(alpha=spec['alpha'],converged=True,observed_loglik=0.,T=1000,start_label=spec['label']))
        def read(root,digest,name):
            return cache.get(name)
        def execute(root,cfg,digest,executor,progress,jobs,mode):
            for name,spec in jobs:
                self.assertNotIn(spec['alpha'],(0.,1.))
                if spec['label']=='P1_NEAREST_ENDPOINT':
                    warm=cache[spec['warm_name']]['row']
                    self.assertTrue(warm['converged'])
                    self.assertIn(warm['alpha'],(0.,1.))
                launched.append((name,spec))
                ll=1.-(spec['alpha']-.5)**2
                cache[name]=dict(row=dict(alpha=spec['alpha'],converged=True,observed_loglik=ll,T=1000,start_label=spec['label']))
        with tempfile.TemporaryDirectory() as tmp:
            with (patch('src.stats.priority38m_workflow.collect',return_value=([],[],summaries(['AMBIGUOUS']*3))),
                  patch('src.stats.priority38m_workflow.unit',side_effect=read),
                  patch('src.stats.priority38m_workflow.batch',side_effect=execute)):
                result=refine(native_path(tmp),{},'same',None,None,panel,dict(PRIORITY_L3_SCREEN_OPENED=True))
        self.assertTrue(result['refinement_completed'])
        self.assertEqual(len([s for _,s in launched if s['label']=='P1_NEAREST_ENDPOINT']),24)
        self.assertEqual({s['alpha'] for _,s in launched if s['label'] in ('S0_IND','S2_TRUTH')},{.5})
        self.assertTrue(result['T_SENSITIVITY_REQUIRED'])

    def test_basin_difference_requires_both_starts_converged(self):
        item=select_panel(panels())[0]
        def read(root,digest,name):
            if name.startswith('PROFILE_'):
                return dict(summary=dict(likelihood_alignment=-3.))
            alpha=1. if '_a1000_' in name else 0.
            truth=name.endswith('S2_TRUTH')
            row=dict(alpha=alpha,start_label='S2_TRUTH' if truth else 'S0_IND',
                     converged=not truth,observed_loglik=100. if truth else alpha*3,
                     profile_status='L3_MAXITER_REACHED' if truth else 'CONVERGED_LOCAL_PROFILE',
                     n_iterations=100,spectral_radius=.8,tested_edge_constraint_error=0.)
            return dict(row=row)
        with patch('src.stats.priority38m_decision.unit',side_effect=read):
            _,diagnostics,edges=collect(None,None,[item])
        self.assertTrue(all(r['START_BASIN_DEPENDENCE'] is None for r in diagnostics))
        self.assertEqual(edges[0]['Delta_loglik_L3'],3.)
        self.assertEqual(edges[0]['alpha0_winning_start'],'S0_IND')

    def test_triage_reports_missing_retained_without_fitting(self):
        history=[dict(iteration=i,observed_loglik=-100+i*.1,previous_observed_loglik=-100+(i-1)*.1,
                      relative_likelihood_change=1e-3,nuisance_relative_change=1e-3,gamma=1.,spectral_radius=.8) for i in range(1,101)]
        row=dict(panels()['missed'][0],alpha=0.,profile_status='L1_MAXITER_REACHED',n_iterations=100,converged=False,spectral_radius=.8)
        value=dict(row=row,result=dict(history=history,observed_loglik=-90))
        with tempfile.TemporaryDirectory() as tmp:
            summary=triage(native_path(tmp),[('saved',value)],[])
        self.assertEqual(summary['representatives'][0]['classification'],'STILL_PROGRESSING_AT_100')
        self.assertEqual(summary['representatives'][1]['status'],'UNAVAILABLE_NO_SAVED_CAPPED_FIT')
        self.assertIn('No global cap change',summary['recommended_action'])
        drift=[dict(h,relative_likelihood_change=1e-9) for h in history[-30:]]
        self.assertEqual(triage_class(drift),'LIKELIHOOD_FLAT_PARAMETER_DRIFT')
        self.assertEqual(triage_class([dict(h,gamma=.25) for h in drift]),'OSCILLATORY_OR_DAMPING_LIMITED')


if __name__=='__main__':
    unittest.main()
