import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from src.stats.end38_reporting import decide,save
from src.stats.end38_jobs import export_stationary,fit
from src.stats.end38_support import unit,endpoint
from src.stats.end38_workflow import run
from src.ssm.align38_model import initial_distribution
from src.ssm.prof38_model import likelihood
from src.ssm.plik38_likelihood import features
from test_geom38_map import example


class PipelineTests(unittest.TestCase):
    def test_comparison_gated_on_both_stationary_and_frozen_two_unit_boundary(self):
        rows=[dict(alpha=a,stationary=True,status='REFERENCE_STATIONARY',final_loglik=-100.) for a in (0.,1.)]
        for delta,label in ((2.,'ENDPOINTS_EQUIVALENT'),(-2.,'ENDPOINTS_EQUIVALENT'),(2.0001,'TRUTH_FAVORED'),(-2.0001,'ATTENUATION_FAVORED')):
            rows[1]['final_loglik']=-100+delta
            d=decide(rows,'COMPLETED');self.assertEqual(d['decision'],label)
            self.assertEqual(d['NEXT_EXPERIMENT'],'RESUME_38R_ALIGNED_PROFILE_INFORMATION_GEOMETRY')
        rows[1].update(stationary=False,status='BUDGET_EXHAUSTED_NOT_STATIONARY')
        d=decide(rows,'ACCELERATED_ALPHA1_STATIONARITY_FAILURE')
        self.assertIsNone(d['Delta_loglik']);self.assertEqual(d['decision'],'UNASSESSED')
        self.assertEqual(d['PRIMARY_DIAGNOSIS'],'ACCELERATED_ALPHA1_STATIONARITY_FAILURE')
        self.assertEqual(decide(rows,'CHECKPOINT_VALIDATION_FAILURE')['PRIMARY_DIAGNOSIS'],'CHECKPOINT_VALIDATION_FAILURE')
        self.assertEqual(decide(rows,'NUMERICAL_FAILURE')['PRIMARY_DIAGNOSIS'],'NUMERICAL_FAILURE')

    def test_stationary_export_is_exact_and_absent_without_five_valid_sweeps(self):
        data,param,layout=example();initial=initial_distribution(param,features(data))
        evidence=dict(is_verification_sweep=True,passed=True,accelerated_proposal=False,fixed_point_residual=1e-6,
            A_change=1e-6,B_change=1e-6,Q_change=1e-6,relative_loglik_change=1e-10,
            tested_edge_constraint_error=0.,spectral_radius=.7,Q_min=.1)
        state=SimpleNamespace(stationary=False,history_=[evidence.copy() for _ in range(5)],verification_streak=5,ll=-100.,used=6)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(export_stationary(tmp,'test',0.,param,initial,state,{}))
            self.assertFalse((Path(tmp)/'checkpoints/alpha0_stationary.npz').exists())
            state.stationary=True
            path=export_stationary(tmp,'test',0.,param,initial,state,{'source':'controlled fixture'})
            with np.load(path,allow_pickle=False) as value:
                for k in param:np.testing.assert_array_equal(value[k],param[k])
                self.assertEqual(value['verification_values'].shape,(5,8))
            export_stationary(tmp,'test',0.,param,initial,state,{'source':'controlled fixture'})
            state.history_[0]['is_verification_sweep']=False
            with self.assertRaises(ValueError):export_stationary(tmp,'test',1.,param,initial,state,{})
            self.assertFalse((Path(tmp)/'checkpoints/alpha1_stationary.npz').exists())

    def test_real_aligned_map_accelerated_alpha0_and_exact_resume(self):
        data,param,layout=example();initial=initial_distribution(param,features(data));ll=likelihood(data,param,initial)
        item=dict(endpoint(0.),target=0,source=1,T=len(data['y']))
        cfg=dict(alpha0_budget=3,alpha1_budget=650)
        with tempfile.TemporaryDirectory() as tmp,patch('src.stats.end38_jobs.endpoint',return_value=item):
            for label in ('full','resume'):
                root=Path(tmp)/label
                unit(root,'test','DATA',lambda:dict(data=data,anchor=param))
                unit(root,'test','FIXED_INITIAL',lambda:initial)
                unit(root,'test','SEED_ALPHA0',lambda:dict(item=item,param=param,observed_loglik=ll,
                    provenance=dict(source_experiment='CONTROLLED',source_iteration_or_counter=0)))
            expected=fit(Path(tmp)/'full','test',cfg,item)
            def pause(message):
                if message.startswith('38S '):raise RuntimeError('pause after state commit')
            with self.assertRaisesRegex(RuntimeError,'pause'):fit(Path(tmp)/'resume','test',cfg,item,progress=pause)
            resumed=fit(Path(tmp)/'resume','test',cfg,item)
            for k in param:np.testing.assert_array_equal(expected['param'][k],resumed['param'][k])
            self.assertEqual(expected['state'].history_,resumed['state'].history_)
            self.assertGreater(resumed['summary']['Anderson_proposals'],0)
            self.assertEqual(resumed['summary']['charged_evaluations'],3)
            self.assertEqual(resumed['summary']['charged_evaluations'],resumed['summary']['ordinary_evaluations']+resumed['summary']['Anderson_charged_evaluations'])
            self.assertIsNone(resumed['stationary_checkpoint'])

    def test_only_two_endpoints_and_no_work_after_failed_cap(self):
        class Progress:
            done=0
            def phase(self,*args):pass
        class Executor:
            def __init__(self,status):self.status=status;self.calls=[]
            def run(self,name,spec):
                self.calls.append(spec['item']);return dict(summary=dict(status=self.status)),{}
        with tempfile.TemporaryDirectory() as tmp:
            failed=Executor('BUDGET_EXHAUSTED_NOT_STATIONARY')
            self.assertEqual(run(tmp,{},'test',failed,Progress()),'ACCELERATED_ALPHA0_STATIONARITY_FAILURE')
            self.assertEqual(len(failed.calls),1)
            okay=Executor('REFERENCE_STATIONARY');self.assertEqual(run(tmp,{},'test',okay,Progress()),'COMPLETED')
            self.assertEqual([i['alpha'] for i in okay.calls],[0.,1.])
            self.assertTrue(all(i['start_label']=='S2_TRUTH' for i in okay.calls))

    def test_preflight_report_leaves_endpoint_decision_unassessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'logs').mkdir()
            result=save(root,{},'test','READY_TO_RUN')
            self.assertEqual(result['decision'],'UNASSESSED');self.assertIsNone(result['Delta_loglik'])
            self.assertIn('18. ',(root/'scientific_report.md').read_text())
            self.assertFalse((root/'checkpoints/alpha0_stationary.npz').exists())
            self.assertTrue((root/'stationary_endpoint_summary.csv').exists())


if __name__=='__main__':unittest.main()
