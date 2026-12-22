from src.utils.plik38_environment import configure
configure()
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.linalg import cho_solve,cho_factor
from test_dntk38_pipeline import controlled
from src.ssm.plik38_likelihood import innovations,expectation,features
from src.ssm.plik38_profile import constrained_row,residual_energy,propose,packed,optimize,complete_profile
from src.ssm.trfb38_joint_mstep import observed_moments
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.trfb38_basis import trf_drive
from src.stats.plik38_profiles import l0_replay
from src.stats.plik38_support import ReplayFailure


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.hist,cls.ret,cls.oldcfg,cls.meta,cls.post=controlled()
        cls.param=dict(A=cls.data['A']*.8,Theta=cls.data['Theta_true']*.8,Q=cls.data['Q']*1.1)
        cls.stats=expectation(cls.data,cls.param)

    def test_forward_likelihood_matches_historical_smoother(self):
        self.assertLess(abs(innovations(self.data,self.param)-self.stats['observed_loglik']),1e-9)

    def test_retained_replay_distinguishes_saved_endpoint_from_new_truth_endpoint(self):
        item=dict(network_seed=370100,replicate=0,rho_u=0.,target=0,source=1,edge_kind='RETAINED')
        table=pd.DataFrame([dict(item,level=1.,observed_loglik=innovations(self.data,self.param))])
        with patch('src.stats.plik38_profiles.context',return_value=(self.data,dict(param=self.param))),patch('src.stats.plik38_profiles.pd.read_csv',return_value=table):
            result=l0_replay(Path('.'),'unused',item,dict(replay_absolute_tolerance=1e-7),None)
        self.assertTrue(result['checks'][0]['saved_38L_endpoint_available'])
        self.assertFalse(result['checks'][1]['saved_38L_endpoint_available'])
        table['observed_loglik']+=1
        with patch('src.stats.plik38_profiles.context',return_value=(self.data,dict(param=self.param))),patch('src.stats.plik38_profiles.pd.read_csv',return_value=table):
            with self.assertRaises(ReplayFailure):
                l0_replay(Path('.'),'unused',item,dict(replay_absolute_tolerance=1e-7),None)

    def test_constrained_solution_minimizes_expected_quadratic_and_release_is_OLS(self):
        G,H=self.stats['G'],self.stats['H']; fixed=np.array([1,4]); values=np.array([.12,-.07])
        row=constrained_row(G,H[:,0],fixed,values); free=np.setdiff1d(np.arange(len(G)),fixed)
        np.testing.assert_allclose((G@row-H[:,0])[free],0,atol=1e-10)
        objective=lambda x:.5*x@G@x-H[:,0]@x
        for sign in (-1,1):
            other=row.copy(); other[free]+=sign*.01
            self.assertGreater(objective(other),objective(row))
        released=constrained_row(G,H[:,0],np.array([],int),np.array([]))
        np.testing.assert_allclose(released,cho_solve(cho_factor(G,lower=True),H[:,0]),rtol=1e-10,atol=1e-11)

    def test_Q_update_is_full_posterior_residual_and_only_free_target_moves(self):
        fixed=self.param['A'][:,0,1]
        result=propose(self.stats,self.param,0,1,fixed,2)
        phi=features(self.data); raw=drive_smoother(self.data['y'],trf_drive(self.param['Theta'],phi),self.param['A'],self.data['C'],self.param['Q'],self.data['R'])
        means=raw['smoother']['x_smooth']; P=raw['smoother']['P_smooth']; cross=raw['smoother']['P_lag_one']; m=len(result['Q'])
        beta=np.hstack(result['A'])[0]; theta=result['Theta'][0].ravel(); direct=[]
        for t in range(1,len(means)):
            residual=means[t,0]-beta@means[t-1]-theta@phi[t]
            direct.append(residual**2+P[t,0,0]+beta@P[t-1]@beta-2*beta@cross[t,0])
        self.assertAlmostEqual(result['Q'][0,0],max(1e-8,float(np.mean(direct))),places=10)
        np.testing.assert_array_equal(result['Q'][1:],self.param['Q'][1:])
        np.testing.assert_array_equal(result['A'][:,1:],self.param['A'][:,1:])
        np.testing.assert_array_equal(result['Theta'][1:],self.param['Theta'][1:])
        np.testing.assert_array_equal(result['A'][:,0,1],fixed)

    def test_real_constrained_iterations_are_monotone_and_preserve_edge(self):
        cfg=dict(profile_max_iterations=3); fixed=self.data['A'][:,0,1]
        with tempfile.TemporaryDirectory() as temp:
            result=optimize(self.data,self.param,0,1,fixed,2,cfg,Path(temp)/'model.pkl','same',dict(test=True))
            self.assertGreater(len(result['history']),0)
            for row in result['history']:
                self.assertGreaterEqual(row['observed_loglik'],row['previous_observed_loglik']-1e-8*max(1,abs(row['previous_observed_loglik'])))
                self.assertLess(row['spectral_radius'],.995)
                self.assertLess(row['tested_edge_constraint_error'],1e-12)

    def test_damping_largest_stable_step_and_finished_checkpoint_reuse(self):
        param=dict(A=np.zeros((1,2,2)),Theta=np.zeros((2,1,4)),Q=np.eye(2)); param['A'][0,0,1]=.1
        proposal={k:v.copy() for k,v in param.items()}; proposal['A'][0,0,0]=2
        data=dict(y=np.zeros((10,2)),u=np.zeros((10,1)),input_prehistory=np.zeros((20,1)))
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/'model.pkl'
            with patch('src.ssm.plik38_profile.expectation',return_value=dict(observed_loglik=0)),patch('src.ssm.plik38_profile.propose',return_value=proposal),patch('src.ssm.plik38_profile.innovations',side_effect=lambda d,p,*a:p['A'][0,0,0]):
                result=optimize(data,param,0,1,np.array([.1]),1,dict(profile_max_iterations=1),file,'fixed',dict(test=1))
            self.assertEqual(result['history'][0]['gamma'],.25)
            with patch('src.ssm.plik38_profile.expectation',side_effect=AssertionError('Completed iteration recomputed')),patch('src.ssm.plik38_profile.innovations',side_effect=AssertionError('Completed likelihood recomputed')):
                again=optimize(data,param,0,1,np.array([.1]),1,dict(profile_max_iterations=1),file,'fixed',dict(test=1))
            np.testing.assert_array_equal(result['param']['A'],again['param']['A'])

    def test_complete_profile_matches_independent_constrained_least_squares(self):
        data=self.data; p=len(data['A']); m=len(data['Q']); moments=observed_moments(data['x'],features(data),p)
        design=np.hstack((moments['X_rows'],features(data)[p:])); columns=np.arange(p)*m+1; free=np.setdiff1d(np.arange(design.shape[1]),columns)
        values=[]; direct=[]
        for alpha in (0,.25,.5,.75,1,1.25):
            fixed=self.param['A'][:,0,1]+alpha*(data['A'][:,0,1]-self.param['A'][:,0,1])
            result=complete_profile(data,0,1,fixed)
            coefficients=np.linalg.lstsq(design[:,free],moments['x_rows'][:,0]-design[:,columns]@fixed,rcond=None)[0]
            residual=moments['x_rows'][:,0]-design[:,free]@coefficients-design[:,columns]@fixed
            variance=float(residual@residual/len(residual))
            self.assertAlmostEqual(result['param']['Q'][0,0],variance,places=10)
            self.assertEqual(result['complete_data_N_eff'],len(data['x'])-p)
            values.append(result['observed_loglik']); direct.append(-.5*len(residual)*(np.log(2*np.pi*variance)+1))
        self.assertEqual(np.argmax(values),np.argmax(direct))


if __name__=='__main__':
    unittest.main()
