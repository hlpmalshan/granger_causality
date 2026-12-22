import unittest
import numpy as np
from src.stats.ridge38_metrics import movement,from_history,tail_summary,classify
from src.ssm.plik38_likelihood import B
from src.stats.ridge38_decision import compare_pair,endpoint_comparison


def defaults():
    return dict(max_total_iterations=300,oscillation_sign_reversals=4,near_stability_radius=.9945,
                near_stability_count=5,numerical_stall_movement=1e-12,control_seed=38138,
                curvature_steps=[1e-3,3e-3,1e-2],curvature_max_halvings=20,
                descriptive_ridge_ratio_max=.1,parameter_nonuniqueness_threshold=.05)


def history(n=100,increment=.001,parameter=1e-3):
    return [dict(iteration=i,observed_loglik=-100+i*increment,
                 previous_observed_loglik=-100+(i-1)*increment,relative_likelihood_change=abs(increment)/(1+abs(-100+(i-1)*increment)),
                 nuisance_relative_change=parameter,gamma=1.,spectral_radius=.8,
                 unconstrained_Mstep_spectral_radius=.8,tested_edge_constraint_error=0.,target_Q=1.,Q_floor_activated=False)
            for i in range(1,n+1)]


class MetricsTests(unittest.TestCase):
    def test_stageA_exact_likelihood_and_missing_blocks_never_invented(self):
        h=history();r=from_history(h)
        self.assertTrue(all(a['observed_loglik']==b['observed_loglik'] for a,b in zip(r,h)))
        self.assertTrue(all(np.isnan(a['total_change_norm']) for a in r))
        d=classify(r,defaults())
        self.assertEqual(d['classification'],'STILL_PROGRESSING_AT_100')
        self.assertTrue(d['stageB_eligible'])
        self.assertIsNone(d['PERSISTENT_PARAMETER_DRIFT'])
        flat=classify(from_history(history(increment=0.)),defaults())
        self.assertTrue(flat['LIKELIHOOD_PLATEAU_20'])
        self.assertEqual(flat['classification'],'UNCLASSIFIED')
        self.assertFalse(flat['stageB_eligible'])

    def test_rolling_twenty_uses_iteration_m_minus_20(self):
        r=from_history(history(increment=.1))
        self.assertAlmostEqual(r[19]['R_loglik_20'],2/101)
        self.assertAlmostEqual(r[-1]['R_loglik_20'],2/(1+92))
        self.assertAlmostEqual(tail_summary(r,20)['tail_total_loglik_gain'],2)

    def test_physical_B_norm_and_fixed_edge_movement(self):
        old=dict(A=np.ones((2,3,3))*.1,Theta=np.ones((3,1,4))*.2,Q=np.eye(3))
        new={k:v.copy() for k,v in old.items()};new['A'][:,0,2]+=5.;new['A'][:,1,2]+=.02
        new['Theta'][0,0,0]+=.1;new['Q'][1,1]+=.2
        r=movement(old,new,0,2)
        delta=new['A']-old['A'];delta[:,0,2]=0.
        self.assertAlmostEqual(r['A_change_norm'],np.linalg.norm(delta)/(1+np.linalg.norm(old['A'])))
        self.assertAlmostEqual(r['B_change_norm'],np.linalg.norm(B(new)-B(old))/(1+np.linalg.norm(B(old))))
        self.assertEqual(r['tested_target_A_change'],0.)
        self.assertEqual(r['other_rows_B_change'],0.)
        self.assertAlmostEqual(r['total_change_norm']**2,sum(r[k+'_change_norm']**2 for k in ('A','B','Q')))

    def test_plateau_and_drift_require_all_stated_conditions(self):
        r=from_history(history(increment=1e-9))
        for row in r:
            row.update(A_change_norm=1e-4,B_change_norm=1e-5,Q_change_norm=1e-6,total_change_norm=1.01e-4,blockwise_metrics_available=True)
        d=classify(r,defaults())
        self.assertEqual(d['classification'],'LIKELIHOOD_FLAT_PARAMETER_DRIFT')
        self.assertEqual(d['dominant_drift'],'A_DOMINANT_DRIFT')
        for row in r[-6:]:row['damping_used']=True;row['damping_factor']=.5
        d=classify(r,defaults())
        self.assertEqual(d['classification'],'OSCILLATORY_OR_DAMPING_LIMITED')
        self.assertIn('DAMPING_MORE_THAN_25_PERCENT',d['oscillation_reasons'])

    def test_endpoint_plateau_reliability_and_inconsistent_basin_precedence(self):
        from types import SimpleNamespace
        p=dict(A=np.zeros((1,2,2)),Theta=np.zeros((2,1,4)),Q=np.eye(2))
        def value(ll,strict=False,plateau=True,label='S0_IND'):
            return dict(summary=dict(original_convergence_met=strict,plateau_confirmed=plateau,observed_loglik=ll),
                        state=SimpleNamespace(param=p),item=dict(start_label=label))
        self.assertEqual(compare_pair(value(0),None,defaults())['endpoint_reliability'],'PROFILE_VALUE_PROVISIONAL')
        a=compare_pair(value(0),value(2,label='S2_TRUTH'),defaults())
        self.assertEqual(a['endpoint_reliability'],'PROFILE_VALUE_RELIABLE')
        b=compare_pair(value(0,strict=True),value(2.01,strict=True),defaults())
        self.assertEqual(b['basin_classification'],'DISTINCT_LIKELIHOOD_BASINS')
        self.assertEqual(b['endpoint_reliability'],'PROFILE_VALUE_UNRELIABLE')
        self.assertEqual(endpoint_comparison(a,b)['endpoint_decision'],'ENDPOINT_COMPARISON_UNRESOLVED')
        self.assertEqual(endpoint_comparison(dict(a,profile_loglik=0),dict(a,profile_loglik=2))['endpoint_decision'],'ENDPOINTS_LIKELIHOOD_EQUIVALENT')


if __name__=='__main__':unittest.main()
