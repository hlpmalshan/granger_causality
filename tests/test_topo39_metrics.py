import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.stats.topo39_metrics import cluster,topology
from src.stats.topo39_reporting import save
from src.stats.topo39_support import unit

CFG=dict(same_solution_loglik=.1,same_solution_distance=1e-3,material_basin_gap=2.,minimum_global_step=.03125,
    local_targets={'LOCAL_TRUTH_LOWER':[.98,.96,.92],'LOCAL_TRUTH_UPPER':[1.02,1.04,1.08]})


def value(branch,alpha,phase='GLOBAL',theta=0.,q=1.,ll=-100.):
    param=dict(A=np.zeros((5,20,20)),Theta=np.zeros((20,1,4)),Q=q*np.eye(20));param['Theta'][0,0,0]=theta
    return dict(param=param,state=None,item=dict(branch=branch,alpha=alpha,phase=phase),
        summary=dict(branch=branch,alpha=alpha,phase=phase,stationary=True,observed_loglik=ll,verification_streak=5,charged_evaluations=0))


def local_solutions():
    solutions={'REF_H1':value('IMPORTED_HIGH',1.,'REFERENCE'),'REF_L1':value('LOW_38T',1.,'REFERENCE',q=2.,ll=-109.)}
    for branch,targets in CFG['local_targets'].items():
        for phase,alphas in [('OUT',[1.]+targets),('RETURN',list(reversed(targets[:-1]))+[1.])]:
            for alpha in alphas:solutions[f'{branch}_{phase}_{alpha}']=value(branch,alpha,phase)
    return solutions


class MetricsTests(unittest.TestCase):
    def test_deterministic_complete_linkage_not_transitive_union(self):
        solutions={k:value('TEST',.5,theta=t) for k,t in [('A',0.),('B',.004),('C',.008)]}
        a=cluster(solutions,CFG);b=cluster(dict(reversed(list(solutions.items()))),CFG)
        self.assertEqual(len(a[3]),2);self.assertEqual(a[4],b[4])
        self.assertEqual(a[4]['A'],a[4]['B']);self.assertNotEqual(a[4]['A'],a[4]['C'])

    def test_endpoint_connection_overlap_and_local_closure_gate(self):
        solutions=local_solutions()
        for alpha in (0.,.25,.5):solutions[f'F{alpha}']=value('HIGH_FORWARD',alpha)
        for alpha in (1.,.75,.5):solutions[f'B{alpha}']=value('HIGH_BACKWARD',alpha)
        result=topology(solutions,CFG,{},'COMPLETED')['decision']
        self.assertTrue(result['HIGH_BRANCH_CONNECTED']);self.assertTrue(result['SAFE_FOR_HIGH_BASIN_PROFILE'])
        self.assertEqual(result['primary_diagnosis'],'HIGH_BRANCH_CONTINUOUS_WITH_ADDITIONAL_BASINS')
        solutions['B0.5']['param']['Theta'][0,0,0]=.1
        result=topology(solutions,CFG,{},'COMPLETED')['decision']
        self.assertFalse(result['HIGH_BRANCH_CONNECTED']);self.assertTrue(result['HIGH_BRANCH_HYSTERESIS'])
        solutions['LOCAL_TRUTH_LOWER_RETURN_0.96']['param']['Theta'][0,0,0]=.1
        result=topology(solutions,CFG,{},'COMPLETED')['decision']
        self.assertFalse(result['SAFE_FOR_HIGH_BASIN_PROFILE'])
        self.assertEqual(result['NEXT_EXPERIMENT'],'EXPERIMENT_39B_LOCAL_MULTIBASIN_PROFILE_DIAGNOSTIC')

    def test_opposing_minimum_step_gap_and_direct_family_persistence(self):
        solutions={'F0':value('HIGH_FORWARD',0.),'F':value('HIGH_FORWARD',.25),
            'B1':value('HIGH_BACKWARD',1.),'B':value('HIGH_BACKWARD',.3125)}
        branches={b:dict(complete=False,minimum_step_attempted=.03125,failed_interval=dict(last_stationary_alpha=a,blocked_target=.28125,
            failure_status='BUDGET_EXHAUSTED_NOT_STATIONARY')) for b,a in [('HIGH_FORWARD',.25),('HIGH_BACKWARD',.3125)]}
        d=topology(solutions,CFG,branches,'COMPLETED')['decision']
        self.assertTrue(d['HIGH_BRANCH_GAP_OR_FOLD_SUSPECTED']);self.assertEqual(d['narrowest_unresolved_interval'],[.25,.3125])
        for a in (1.,.75):
            solutions[f'D{a}']=value('DIRECT_S0_BRANCH',a,q=3.,ll=-111.)
            solutions[f'L{a}']=value('LOW_38T',a,q=2.,ll=-109.)
        d=topology(solutions,CFG,{},'COMPLETED')['decision']
        self.assertTrue(d['DIRECT_S0_BRANCH_PERSISTENT']);self.assertEqual(d['primary_diagnosis'],'ADDITIONAL_STATIONARY_BRANCHES_CONFIRMED')

    def test_incomplete_outputs_are_unassessed_and_have_required_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'logs').mkdir();unit(root,'test','REF_H1',lambda:value('IMPORTED_HIGH',1.,'REFERENCE'))
            result=save(root,CFG,'test','READY_TO_RUN')
            self.assertFalse(result['SAFE_FOR_HIGH_BASIN_PROFILE']);self.assertEqual(result['primary_diagnosis'],'UNASSESSED')
            self.assertEqual(len(list((root/'plots').glob('*.png'))),9)
            self.assertIn('22. ',(root/'scientific_report.md').read_text())
            self.assertFalse(any('curvature' in p.name for p in root.iterdir()))


if __name__=='__main__':unittest.main()
