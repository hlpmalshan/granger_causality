from src.utils.pblk38_environment import configure
configure()
import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from test_dntk38_pipeline import controlled
from src.ssm.dntk38_moments import smooth
from src.stats.pblk38_support import ReplayFailure,unit
from src.stats.pblk38_diagnostics import ols,state_diagnostics,replay_errors,readout,posterior_summary
from src.stats.pblk38_interventions import intervention,panel,summarize_curve,response_decision
from src.stats.pblk38_worker import parameters
from src.stats.pblk38_reporting import save_results
from src.varx.dntk38_profile import profile,unpack
from src.varx.dntk38_path import path
from src.varx.dntk38_solvers import OLS


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.h,cls.ret,cls.cfg,cls.label,cls.post=controlled()
        cls.raw=smooth(cls.d['y'],cls.d['u'],cls.d['input_prehistory'],cls.d['A'],cls.d['Theta_true'],cls.d['B'],cls.d['Q'],cls.d['C'],cls.d['R'],cls.cfg)

    def test_OLS_full_joint_solve_replays_target_profiled_solve(self):
        G,H=self.raw['arrays']['G'],self.raw['arrays']['H']; p,m=self.cfg['p'],self.cfg['M_x']
        fit=ols(G,H,p,m)
        for i in range(m):
            problem=profile(G,H[:,i],i,p,m); selected=path(problem['Gs'],problem['hs'],problem['groups'],OLS,2,self.cfg['solver_options'])
            packed=unpack(problem,selected['selected']['theta'])
            np.testing.assert_allclose(packed[:p*m],np.hstack(fit['A'])[i],rtol=1e-10,atol=1e-11)

    def test_replay_checks_covariance_and_rejects_real_change(self):
        arrays=self.raw['arrays']; previous=ols(arrays['G'],arrays['H'],self.cfg['p'],self.cfg['M_x'])
        cfg=dict(self.cfg,replay_tolerance=1e-9)
        self.assertTrue(replay_errors(arrays,arrays,previous,cfg)['passed'])
        wrong={**arrays,'state_covariance':arrays['state_covariance']+1e-3}
        with self.assertRaises(ReplayFailure):
            replay_errors(wrong,arrays,previous,cfg)

    def test_state_calibration_and_all_eight_exact_block_choices(self):
        state,sources=state_diagnostics(self.raw['arrays'],self.d)
        self.assertEqual(len(sources),self.cfg['M_x']); self.assertTrue(0<=state['state_coverage_95']<=1)
        ind={k:np.array(v)*1.1 for k,v in dict(A=self.d['A'],B=self.d['B'],Theta=self.d['Theta_true'],Q=self.d['Q']).items()}
        from src.stats.pblk38_support import REGIMES
        for regime in REGIMES:
            p=parameters(self.d,ind,regime)
            for name,index in [('A',0),('B',1),('Q',2)]:
                np.testing.assert_array_equal(p[name],self.d[name] if regime[index]=='T' else ind[name])

    def test_intervention_changes_one_lag_group_without_feedback(self):
        ind=dict(A=self.d['A']*.25); item=dict(target=0,source=1,kind='MISSED')
        original=ind['A'].copy(); new=intervention(self.d,ind,item,1.)
        np.testing.assert_array_equal(new[:,0,1],self.d['A'][:,0,1]); np.testing.assert_array_equal(ind['A'],original)
        keep=np.ones(new.shape,bool); keep[:,0,1]=False
        np.testing.assert_array_equal(new[keep],original[keep])

    def test_nonmonotone_response_and_zero_denominator_are_reported(self):
        rows=[]
        for c,x,y in zip([0,.25,.5,.75,1],[.2,.1,.1,.5,1],[.1,.15,.2,.4,.8]):
            rows.append(dict(kind='MISSED',network_seed=1,replicate=0,rho_u=0.,target=0,source=1,matched_missed_source=1,
                level=c,R_in=x,R_out=y,pressure_rank=10-5*c,pressure_group_norm=1+c,observed_loglik=-100+c))
        curve=summarize_curve(rows)
        self.assertFalse(curve['input_norm_monotonic']); self.assertFalse(curve['local_slopes'][1]['input_norm_denominator_valid'])
        self.assertFalse(response_decision([curve],False)['EDGE_SPECIFIC_A_FEEDBACK_SUPPORTED'])

    def test_full_controlled_readout_and_resume_reuse_completed_sparse_targets(self):
        label=dict(self.label,regime='ITT',phase='PHASE_A')
        post=posterior_summary(self.raw,self.d,self.ret,self.h,self.cfg,label)
        cfg=dict(self.cfg,include_null_controls=False)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'logs').mkdir()
            prior=ols(post['G'],post['H'],cfg['p'],cfg['M_x'])
            saved=dict(prior,actual_support=self.ret)
            with patch('src.stats.pblk38_diagnostics.secondary_fit',return_value=(saved,[],True)):
                base=readout(root,'fixed','case','TTT',post,post,self.d,self.ret,self.h,cfg,dict(label,regime='TTT'))
            unit(root,'fixed','POST_case_TTT',lambda:dict(post,meta=dict(label,regime='TTT'),parameters={},input_spectral_radius=.5))
            unit(root,'fixed','READ_case_TTT',lambda:base)
            value=readout(root,'fixed','case','ITT',post,post,self.d,self.ret,self.h,cfg,label)
            self.assertEqual(sorted(value['decomposed']),['D0','D1','D2','D3'])
            with patch('src.varx.dntk38_path.solve',side_effect=AssertionError('Completed solve repeated')):
                again=readout(root,'fixed','case','ITT',post,post,self.d,self.ret,self.h,cfg,label)
            np.testing.assert_array_equal(value['secondary']['fit']['A'],again['secondary']['fit']['A'])
            decision=save_results(root,cfg,'fixed','READY_TO_RUN',plots=True)
            self.assertFalse(decision['complete']); self.assertFalse(decision['PHASE_B_OPENED'])
            self.assertEqual(len(list((root/'plots').glob('*.png'))),11)
            self.assertEqual((root/'scientific_report.md').read_text(encoding='utf8').count('## '),40)
            self.assertFalse(decision['SCALE_READY'])


if __name__=='__main__':
    unittest.main()
