import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.stats.bas38_metrics import distances,paired,closure,decision
from src.stats.bas38_support import GRID,unit,reference_key,point_key
from src.stats.bas38_reporting import save
from src.ssm.geom38_map import Layout
from src.ssm.plik38_likelihood import B

CFG=dict(basin_gap=2.,merge_gap=.5,merge_distance=1e-3,closure_gap=.1,closure_distance=1e-3)


def fitted(ll=-100.):
    return dict(param=dict(A=np.zeros((5,20,20)),Theta=np.zeros((20,1,4)),Q=np.eye(20)),state=None,
        summary=dict(stationary=True,observed_loglik=ll,charged_evaluations=0))


class MetricTests(unittest.TestCase):
    def test_distances_duplicate_closure_and_signed_ordering(self):
        high=fitted();low=copy.deepcopy(high)
        self.assertTrue(closure(high,low,'HIGH_ENDPOINT',CFG)['passed'])
        low['param']['A'][:,2,3]=.1;low['param']['Theta'][15,0,0]=.2;low['param']['Q'][15,15]=1.1
        d=distances(high['param'],low['param']);layout=Layout(high['param'],15,0)
        self.assertAlmostEqual(d['D_theta'],np.linalg.norm(layout.pack(low['param'])-layout.pack(high['param']))/(1+np.linalg.norm(layout.pack(high['param']))))
        self.assertAlmostEqual(d['D_B'],np.linalg.norm(B(low['param'])-B(high['param']))/(1+np.linalg.norm(B(high['param']))))
        self.assertFalse(closure(high,low,'HIGH_ENDPOINT',CFG)['passed'])
        self.assertTrue(paired(high,low,.5,CFG)['LIKELIHOOD_EQUIVALENT_BUT_PARAMETER_DISTINCT'])
        low['summary']['observed_loglik']=-103
        self.assertEqual(paired(high,low,.5,CFG)['ordering'],'HIGH_BRANCH_BETTER')
        low['summary']['observed_loglik']=-97
        self.assertEqual(paired(high,low,.5,CFG)['ordering'],'LOW_BRANCH_BETTER')
        low['summary']['stationary']=False
        self.assertIsNone(paired(high,low,.5,CFG)['signed_gap'])

    def test_primary_diagnosis_gates_and_no_disappearance_from_failed_fit(self):
        high=fitted();low=fitted(-109.);low['param']['A'][:,2,3]=.2
        rows=[paired(high,low,a,CFG) for a in GRID]
        closed=[dict(test=k,available=True,passed=True) for k in ('HIGH_ENDPOINT','LOW_ENDPOINT')]
        direct=dict(stationary=True)
        def decide(rs=rows,cs=closed,ds=direct):return decision(rs,cs,ds,'COMPLETED')['primary_diagnosis']
        self.assertEqual(decide(),'TWO_PERSISTENT_STATIONARY_BASIN_FAMILIES')
        mismatch=[dict(closed[0],passed=False),closed[1]]
        self.assertEqual(decide(cs=mismatch),'ADDITIONAL_STATIONARY_BASINS')
        self.assertEqual(decide(ds=dict(stationary=False)),'BASIN_MAPPING_INCONCLUSIVE')
        merged=[rows[0]]+[paired(high,high,a,CFG) for a in GRID[1:]]
        self.assertEqual(decide(rs=merged),'BASINS_MERGE_ALONG_EDGE_PATH')
        equivalent=copy.deepcopy(low);equivalent['summary']['observed_loglik']=-100.
        mixed=[rows[0],paired(high,equivalent,.25,CFG)]+rows[2:]
        self.assertEqual(decide(rs=mixed),'LIKELIHOOD_EQUIVALENT_PARAMETER_DISTINCT_BRANCHES')
        incomplete=rows[:-1]+[paired(high,None,1.,CFG)]
        self.assertEqual(decide(rs=incomplete),'BASIN_MAPPING_INCONCLUSIVE')

    def test_incomplete_outputs_have_no_curvature_or_fabricated_basin_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'logs').mkdir()
            for branch,alpha,ll in [('HIGH',0.,-100.),('HIGH',1.,-99.8),('LOW',0.,-109.)]:
                value=fitted(ll);value['summary'].update(branch=branch,alpha=alpha)
                unit(root,'test',reference_key(branch,alpha),lambda:value)
                if alpha==0:unit(root,'test',point_key(branch,alpha),lambda:value)
            result=save(root,CFG,'test','READY_TO_RUN')
            self.assertEqual(result['primary_diagnosis'],'UNASSESSED');self.assertFalse(result['complete'])
            self.assertEqual(len(list((root/'plots').glob('*.png'))),8)
            self.assertIn('20. ',(root/'scientific_report.md').read_text())
            self.assertFalse(any('curvature' in p.name for p in root.iterdir()))
            for name in ('branch_likelihoods','branch_stationarity','basin_gap_by_alpha','branch_closure_tests','adaptive_midpoint_log'):
                self.assertTrue((root/(name+'.csv')).exists())


if __name__=='__main__':unittest.main()
