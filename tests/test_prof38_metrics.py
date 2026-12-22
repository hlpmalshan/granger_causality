import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.stats.prof38_metrics import curve,decision,decomposition,compensators,nested_consistency
from src.ssm.plik38_likelihood import B
from src.stats.prof38_support import profiles,unit,endpoint,center,name,predecessor,STEPS
from src.stats.prof38_reporting import save
from src.stats.prof38_workflow import run
from src.stats.prof38_jobs import starting_state

CFG=dict(curvature_steps=list(STEPS),curvature_spread=.10,nesting_tolerance=.01)


def curves_for(values):
    return [dict(level=i,name=f'N{i}',estimate=v,CURVATURE_RELIABLE=v>0,consistently_nonpositive=v<=0) for i,v in enumerate(values)]


class MetricTests(unittest.TestCase):
    def test_direct_profile_quadratic_sign_spread_and_stationarity(self):
        points=[dict(r,stationary=True,observed_loglik=-100-.5*4*(r['alpha']-1)**2) for r in profiles()]
        result=curve(points,-100,3,CFG)
        self.assertTrue(result['CURVATURE_RELIABLE']);self.assertAlmostEqual(result['estimate'],4.,places=7)
        points[-1]['stationary']=False
        self.assertFalse(curve(points,-100,3,CFG)['CURVATURE_RELIABLE'])
        points=[dict(r,stationary=True,observed_loglik=-100+.5*4*(r['alpha']-1)**2) for r in profiles()]
        result=curve(points,-100,3,CFG)
        self.assertFalse(result['CURVATURE_RELIABLE']);self.assertTrue(result['consistently_nonpositive'])
        points[-1]['observed_loglik']+=.1
        self.assertFalse(curve(points,-100,3,CFG)['CURVATURE_RELIABLE'])

    def test_nested_consistency_and_decision_precedence(self):
        points=[dict(r,stationary=True,observed_loglik=-100+r['level']) for r in profiles()+[center(j) for j in range(4)]]
        consistency=nested_consistency(points)
        self.assertEqual(len(consistency),21);self.assertTrue(all(r['passed'] for r in consistency))
        points[0]['observed_loglik']+=10
        self.assertTrue(any(r['passed'] is False for r in nested_consistency(points)))
        complete=dict(level=-1,name='COMPLETE_DATA',estimate=42,CURVATURE_RELIABLE=True)
        ends=[dict(start_label='S2_TRUTH',alpha=a,stationary=True,observed_loglik=-100+a*.2446453) for a in (0.,1.)]
        def classify(ratio,multiple=False,basin=True,nested=True):
            basins=[dict(validated=basin,distinct_stationary_basins=multiple,absolute_gap=3 if multiple else 0) for _ in range(2)]
            checks=[dict(available=True,passed=nested)]*21
            return decision(ends,basins,curves_for([42,30,20,42*ratio]),complete,checks,True,'COMPLETED')['primary_diagnosis']
        self.assertEqual(classify(.099),'WEAK_OBSERVED_EDGE_IDENTIFICATION')
        self.assertEqual(classify(.1),'MODERATE_INFORMATION_LOSS')
        self.assertEqual(classify(.3),'MIXED_GLOBAL_LOCAL_GEOMETRY')
        self.assertEqual(classify(.01,multiple=True,nested=False),'MULTIPLE_STATIONARY_BASINS')
        self.assertEqual(classify(.01,basin=False),'BASIN_CHECK_INCONCLUSIVE')
        self.assertEqual(classify(.01,nested=False),'PROFILE_OPTIMIZATION_INCONSISTENT')
        self.assertEqual(classify(-.01),'NONCONCAVE_LOCAL_PROFILE')
        losses,dominant=decomposition(curves_for([10,5,4,2]),complete)
        self.assertEqual(dominant,'observation');self.assertEqual(losses[0]['fraction_of_complete'],32/42)
        losses,_=decomposition(curves_for([10,5,4,2]),complete,False)
        self.assertTrue(all(r['curvature_loss'] is None for r in losses))

    def test_workflow_basin_stop_and_branch_continuation_no_primary_refits(self):
        class Progress:
            done=0
            def phase(self,*args):pass
        class Executor:
            def __init__(self,root,fail=False):self.root=root;self.items=[];self.fail=fail
            def run(self,key,spec):
                item=spec['item'];self.items.append(item)
                self_test.assertFalse(item['kind']=='ENDPOINT' and item['start_label']=='S2_TRUTH')
                if item['kind']=='PROFILE' and item['level']>0:
                    prior=unit(self.root,'test',name(predecessor(item)))
                    self_test.assertTrue(prior['summary']['stationary'])
                    template,source=starting_state(self.root,'test',item)
                    self_test.assertEqual(source,name(predecessor(item)))
                    self_test.assertEqual(template['sentinel'],prior['param']['sentinel'])
                row=dict(item,stationary=not self.fail,observed_loglik=-100.,charged_evaluations=0)
                value=dict(completed=True,item=item,state=None,param={'sentinel':key},summary=row)
                unit(self.root,'test',key,lambda:value)
                return value,{}
        self_test=self
        for fail in (True,False):
            with tempfile.TemporaryDirectory() as tmp:
                for alpha in (0.,1.):
                    item=endpoint(alpha)
                    unit(tmp,'test',name(item),lambda item=item:dict(completed=True,item=item,state=None,param={'sentinel':name(item)},summary=dict(item,stationary=True,observed_loglik=-100.)))
                executor=Executor(tmp,fail)
                status=run(tmp,CFG,'test',executor,Progress())
                self.assertEqual(status,'BASIN_CHECK_INCONCLUSIVE' if fail else 'COMPLETED')
                self.assertEqual(len(executor.items),1 if fail else 28)
                if not fail:
                    for level in (1,2,3):
                        actual=[r['alpha'] for r in executor.items if r['kind']=='PROFILE' and r['level']==level]
                        self.assertEqual(actual,[1.02,1.04,1.08,.98,.96,.92])
                    self.assertTrue(all(r['h'] in STEPS for r in executor.items if r['kind']=='PROFILE'))

    def test_compensator_rankings_and_physical_B_source_axis(self):
        minus=dict(A=np.zeros((5,20,20)),Theta=np.zeros((20,1,4)),Q=np.eye(20))
        plus=copy.deepcopy(minus);plus['A'][:,15,0]=100.;plus['A'][:,15,1]=.1
        plus['Theta'][15,0,0]=.2;plus['Q'][15,15]=1.1
        rows,movement=compensators(minus,plus)
        self.assertEqual(rows[0]['edge'],'1->15');self.assertFalse(any(r['edge']=='0->15' for r in rows))
        self.assertEqual(sum(r['top_ten'] for r in rows),10)
        self.assertAlmostEqual(movement['target_B_norm'],np.linalg.norm(B(plus)[:,15,:]))
        self.assertEqual(sum(v>0 for v in movement['row_B_norms']),1)
        self.assertAlmostEqual(movement['row_Q_changes'][15],.1)

    def test_incomplete_report_outputs_and_plots_do_not_fabricate_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'logs').mkdir()
            result=save(root,CFG,'test','READY_TO_RUN')
            self.assertFalse(result['complete']);self.assertIsNone(result['PROFILE_INFORMATION_RETENTION'])
            self.assertEqual(len(list((root/'plots').glob('*.png'))),10)
            report=(root/'scientific_report.md').read_text(encoding='utf8')
            self.assertIn('19. ',report)
            for file in ('profile_curvature_by_h','profile_curvature_summary','profile_stationarity','profile_nested_consistency','basin_trace','basin_summary'):
                self.assertTrue((root/(file+'.csv')).exists())


if __name__=='__main__':unittest.main()
