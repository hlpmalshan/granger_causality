from src.utils.dntk38_environment import configure
configure()
import copy
import unittest
import numpy as np
from src.varx.dntk38_group import group_kkt,group_fista,trend
from src.varx.dntk38_solvers import solve,GLASSO,LASSO,SolverFailure
from src.stats.dntk38_support import OPTIONS


class GroupStopTests(unittest.TestCase):
    def test_exact_active_and_inactive_group_violations(self):
        G=np.eye(4); theta=np.array([1.,0.,0.,0.]); groups=[np.array([0,1]),np.array([2,3])]
        self.assertAlmostEqual(group_kkt(G,np.array([1.2,0.,.1,0.]),theta,groups,.2)[0],0.,places=14)
        total,active,inactive,_=group_kkt(G,np.array([1.1,0.,.5,0.]),theta,groups,.2)
        self.assertAlmostEqual(active,.1); self.assertAlmostEqual(inactive,.3); self.assertAlmostEqual(total,.3)
        theta[2]=1e-9
        _,_,_,epsilon=group_kkt(G,np.array([1.2,0.,.1,0.]),theta,groups,.2)
        self.assertEqual(epsilon,1e-5)

    def test_coefficient_change_alone_is_insufficient_and_cap_failure_has_diagnostics(self):
        G=np.array([[1.,.9,.1,0.],[.9,1.,0.,.1],[.1,0.,1.,.8],[0.,.1,.8,1.]])
        h=np.array([1.,.3,.5,.1]); groups=[np.arange(2),np.arange(2,4)]
        options=dict(OPTIONS,proximal_max_iterations=1,proximal_step_tolerance=10.)
        with self.assertRaises(SolverFailure) as caught:
            solve(G,h,groups,GLASSO,.1,options)
        self.assertEqual(caught.exception.category,'GROUP_LASSO_KKT_NONCONVERGENCE')
        self.assertGreater(caught.exception.diagnostics['KKT_residual'],1e-7)
        self.assertIn('convergence_trace',caught.exception.diagnostics)
        options['proximal_max_iterations']=100000
        value=solve(G,h,groups,GLASSO,.1,options)
        self.assertLessEqual(value['row']['KKT_residual'],1e-7)
        self.assertGreater(value['row']['coefficient_change_only_stops_rejected'],0)
        self.assertEqual(value['row']['KKT_tolerance'],1e-7)

    def test_first_and_final_convergence_diagnostics_and_Lasso_preserved(self):
        G=np.array([[1.,.8],[.8,1.]]); h=np.array([.5,.2])
        for method in (GLASSO,LASSO):
            value=solve(G,h,[np.array([0,1])],method,.1,OPTIONS,np.zeros(2)); r=value['row']
            self.assertGreater(r['iteration_at_first_change_convergence'],0)
            self.assertEqual(r['final_iteration'],r['iterations'])
            self.assertEqual(r['final_KKT'],r['KKT_residual'])
            self.assertLessEqual(r['final_KKT'],1e-7)
            self.assertLess(r['coefficient_change'],1e-10)
            self.assertTrue(r['convergence_trace'])

    def test_stall_is_flagged_without_early_stop_rule(self):
        stalled=np.array([[i,1e-12,2e-7] for i in range(1,227,25)])
        decreasing=np.array([[1,1e-12,4e-7],[26,1e-12,3e-7],[51,1e-12,2e-7]])
        oscillating=np.array([[1,1e-12,4e-7],[26,1e-12,2e-7],[51,1e-12,3e-7]])
        self.assertEqual(trend(stalled),'KKT_STALLED')
        self.assertEqual(trend(decreasing),'STEADILY_DECREASING')
        self.assertEqual(trend(oscillating),'OSCILLATING')


if __name__=='__main__':
    unittest.main()
