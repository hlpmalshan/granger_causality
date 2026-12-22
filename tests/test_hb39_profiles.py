import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from test_prof38_model import ModelTests as HistoricalModelTests
from test_geom38_map import example
from src.ssm.align38_model import initial_distribution
from src.ssm.plik38_likelihood import features
from src.ssm.prof38_model import nuisance_mask
from src.stats.hb39_jobs import fit,context
from src.stats.hb39_support import unit,job,name,GRID
from src.stats.hb39_metrics import curvature,analyze
from src.stats.hb39_workflow import run


class InheritedCorrectorTests(HistoricalModelTests):
    """Exercise the unchanged actual EM/Anderson and five-sweep implementation."""


del HistoricalModelTests


class ProfileTests(unittest.TestCase):
    def test_restricted_resume_and_frozen_H1_complement(self):
        data,param,layout=example();initial=initial_distribution(param,features(data))
        item=dict(job(2,1.02,'UPPER','H1'),target=0,source=1,T=len(data['y']))
        cfg={'profile_budgets':{'1':8,'2':8}}
        with tempfile.TemporaryDirectory() as tmp:
            roots=[Path(tmp)/s for s in ('full','resume')]
            for root in roots:
                unit(root,'test','DATA',lambda:dict(data=data,anchor=param))
                unit(root,'test','FIXED_INITIAL',lambda:initial)
                unit(root,'test','H1',lambda:dict(param=param,summary=dict(stationary=True,level=3,alpha=1.)))
            expected=fit(roots[0],'test',cfg,item)
            def pause(message):
                if message.startswith('39B '):raise RuntimeError('controlled checkpoint pause')
            with self.assertRaisesRegex(RuntimeError,'controlled checkpoint'):fit(roots[1],'test',cfg,item,progress=pause)
            actual=fit(roots[1],'test',cfg,item)
            self.assertEqual(expected['state'].history_,actual['state'].history_)
            for k in param:np.testing.assert_array_equal(actual['param'][k],expected['param'][k])
            mask=nuisance_mask(layout,2)
            np.testing.assert_array_equal(layout.pack(actual['param'])[~mask],layout.pack(param)[~mask])
            drift=copy.deepcopy(param);drift['A'][:,1,:]+=.1
            drift['Theta'][1]+=.1;drift['Q'][1,1]+=.1
            unit(roots[0],'test','NEIGHBOR',lambda:dict(param=drift,summary=dict(stationary=True,level=2,branch='UPPER')))
            ctx,x=context(roots[0],'test',dict(item,seed_key='NEIGHBOR'))
            np.testing.assert_array_equal(layout.pack(ctx.at(x))[~mask],layout.pack(param)[~mask])
            with self.assertRaises(ValueError):fit(roots[1],'changed','test',item)
            with self.assertRaisesRegex(ValueError,'N3'):fit(roots[0],'test',cfg,dict(item,level=3))

    def test_masks_are_exact_physical_coordinate_sets(self):
        from src.ssm.geom38_map import Layout
        p=dict(A=np.zeros((5,20,20)),Theta=np.zeros((20,1,4)),Q=np.eye(20));layout=Layout(p,15,0)
        masks=[nuisance_mask(layout,j) for j in range(4)]
        self.assertEqual([m.sum() for m in masks],[0,95,100,2095])
        delta=layout.tangent(masks[1].astype(float))
        self.assertTrue(np.all(delta['A'][:,15,1:]==1));self.assertTrue(np.all(delta['A'][:,15,0]==0))
        self.assertTrue(np.all(np.delete(delta['A'],15,axis=1)==0));self.assertFalse(np.any(delta['Theta']));self.assertFalse(np.any(delta['Q']))
        delta=layout.tangent((masks[2]&~masks[1]).astype(float))
        self.assertFalse(np.any(delta['A']));self.assertTrue(np.all(delta['Theta'][15]==1));self.assertEqual(delta['Q'][15,15],1)
        self.assertEqual(np.count_nonzero(delta['Theta']),4);self.assertEqual(np.count_nonzero(delta['Q']),1)

    def test_workflow_branch_isolation_failed_point_not_warm_start_and_resume(self):
        class Progress:
            done=0
            def phase(self,*args):self.done=0
        class Executor:
            def __init__(self,root):self.root=root;self.calls=[]
            def run(self,key,spec):
                def calculate():
                    item=spec['item'];self.calls.append(item)
                    self_ok=not(item['level']==1 and item['alpha']==.98)
                    return dict(summary=dict(item,stationary=self_ok,observed_loglik=-1.))
                return unit(self.root,'test',key,calculate),{}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);unit(root,'test','H1',lambda:dict(summary=dict(stationary=True,alpha=1.,level=3)))
            unit(root,'test','CENTER_DIAGNOSTICS',lambda:dict(passed=True,diagnostics={'1':{},'2':{}}))
            executor=Executor(root);run(root,{},'test',executor,Progress())
            self.assertEqual(len(executor.calls),19);self.assertFalse(any(r['level']==3 for r in executor.calls))
            for item in executor.calls:
                if item['level'] in (1,2) and item['alpha'] in (.98,1.02):self.assertEqual(item['seed_key'],'H1')
                if item['level']==1 and item['alpha']==.96:self.assertEqual(item['seed_key'],'H1')
            run(root,{},'test',executor,Progress());self.assertEqual(len(executor.calls),19)


class MetricTests(unittest.TestCase):
    cfg=dict(curvature_spread=.25,nesting_tolerance=.01,collapse_ratio=.1)
    def inputs(self,information=(30.,20.,10.,2.)):
        points=[dict(level=j,alpha=a,stationary=True,valid=True,observed_loglik=-100-.5*information[j]*(a-1)**2)
            for j in range(4) for a in GRID]
        complete=[dict(level=-1,h=h,curvature=42.,valid=True) for h in (.02,.04,.08)]
        return points,complete

    def test_signed_quadratics_and_retention(self):
        for info in (-42.,0.,42.):
            for h in (.02,.04,.08):self.assertAlmostEqual(curvature(-10-.5*info*h*h,-10,-10-.5*info*h*h,h),info,places=8)
        points,complete=self.inputs();result=analyze(points,complete,self.cfg,True,'COMPLETED')
        self.assertEqual(result['decision']['primary_diagnosis'],'WEAK_OBSERVED_EDGE_IDENTIFICATION')
        self.assertAlmostEqual(result['decision']['retention_ratio'],2/42)
        points,complete=self.inputs((30.,20.,10.,-2.));result=analyze(points,complete,self.cfg,True,'COMPLETED')
        self.assertEqual(result['decision']['primary_diagnosis'],'LOCAL_PROFILE_NONCONCAVITY')
        self.assertEqual(result['decision']['FIRST_GEOMETRY_BREAKDOWN_STAGE'],'N2_TO_N3')
        self.assertIsNone(result['decision']['retention_ratio'])
        points,complete=self.inputs((30.,20.,10.,0.));result=analyze(points,complete,self.cfg,True,'COMPLETED')
        self.assertEqual(result['decision']['N3_geometry'],'FLAT');self.assertIsNone(result['decision']['retention_ratio'])

    def test_nesting_failure_suppresses_affected_curvature_and_incomplete_points(self):
        points,complete=self.inputs()
        next(r for r in points if r['level']==2 and r['alpha']==.98)['observed_loglik']-=1
        result=analyze(points,complete,self.cfg,True,'COMPLETED')
        self.assertEqual(result['decision']['primary_diagnosis'],'PROFILE_OPTIMIZATION_INCONSISTENT')
        self.assertTrue(all(not r['valid'] for r in result['curvatures'] if r['level']>=0 and r['h']==.02))
        self.assertIsNone(result['decision']['retention_ratio'])
        points,complete=self.inputs();points[0]['stationary']=False
        self.assertEqual(analyze(points,complete,self.cfg,True,'COMPLETED')['decision']['primary_diagnosis'],'PROFILE_STATIONARITY_FAILURE')
        self.assertEqual(analyze(points,complete,self.cfg,False)['decision']['primary_diagnosis'],'UNASSESSED')

    def test_sign_instability_and_relative_spread(self):
        from src.stats.hb39_metrics import summarize
        for values,expected in [([1.,-1.,1.],'CURVATURE_SIGN_UNSTABLE'),([1.,2.,3.],'CURVATURE_SPREAD_UNSTABLE'),([-2.,-2.1,-2.],'RELIABLE')]:
            rows=[dict(h=h,curvature=v,valid=True) for h,v in zip((.02,.04,.08),values)]
            self.assertEqual(summarize(rows,3,self.cfg)['status'],expected)

    def test_partial_reporting_is_unassessed_and_writes_required_artifacts(self):
        from src.stats.hb39_reporting import save
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'logs').mkdir()
            result=save(root,self.cfg,'test','READY_TO_RUN')
            self.assertEqual(result['decision']['primary_diagnosis'],'UNASSESSED')
            self.assertEqual(len(list((root/'plots').glob('*.png'))),3)
            for filename in ('profile_points.csv','profile_stationarity.csv','nested_likelihood_check.csv','curvature_by_h.csv',
                'curvature_summary.csv','complete_vs_observed_curvature.csv','geometry_breakdown.csv','information_retention.csv',
                'decision_summary.csv','decision_details.json','runtime_summary.csv','scientific_report.md'):
                self.assertTrue((root/filename).exists(),filename)
            self.assertIn('9. ',(root/'scientific_report.md').read_text(encoding='utf8'))


if __name__=='__main__':unittest.main()
