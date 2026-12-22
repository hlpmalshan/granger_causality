from src.utils.pblk38_environment import configure
configure()
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.stats.pblk38_support import REGIMES,cases,key,meta,unit
from src.stats.pblk38_reporting import save_results
from src.stats.pblk38_interventions import panel,response_decision


class ReportingTests(unittest.TestCase):
    def test_all144_synthetic_units_gate_phaseB_but_do_not_falsely_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'logs').mkdir()
            for c in cases():
                for regime in REGIMES:
                    label=meta(c,regime)
                    loss=sum(v for flag,v in zip(regime,(.7,.2,.1)) if flag=='I')
                    state=dict(state_NRMSE=.1+.1*loss,posterior_variance_trace_mean=1+loss)
                    def entry(d):
                        row=dict(label,A_norm_AUPRC=.9-.5*d,GC_AONLY_AUPRC=.95-.5*d,A_active_RMSE=.01+.05*d,
                            active_total=10,fixedK_TP=10-7*d,**state)
                        missed=[dict(network_seed=c[0],lag_vector_RMSE=.01+d,coefficient_rank=2+10*d,
                            selected_fixedK=d<.5,norm_ratio=1-.8*d,escape2=d<.5)]
                        return dict(row=row,missed=missed)
                    primary=entry(loss)
                    post=dict(completed=True,meta=label,state=state,state_sources=[],pressure=[],parameters={},
                        moment_summary=dict(N_eff=999),info=dict(observed_log_likelihood=-100-loss),input_spectral_radius=.8)
                    read=dict(completed=True,meta=label,primary=primary,secondary=primary,secondary_reused_38K=False,
                        decomposed=dict(D0=entry(0),D1=entry(.9*loss),D2=entry(.1*loss),D3=entry(loss)),
                        distance=dict(label,G_relF=.1*loss,H_relF=.2*loss),profile_distances=[],runtime=0)
                    unit(root,'synthetic','POST_'+key(*c)+'_'+regime,lambda:post)
                    unit(root,'synthetic','READ_'+key(*c)+'_'+regime,lambda:read)
            decision=save_results(root,dict(include_null_controls=False,T=1000),'synthetic','COMPLETED',plots=True)
            self.assertTrue(decision['phaseA_complete']); self.assertTrue(decision['PHASE_B_OPENED'])
            self.assertFalse(decision['complete']); self.assertFalse(decision['phaseB_complete'])
            self.assertEqual(decision['primary_diagnosis'],'A_POSTERIOR_FEEDBACK_DOMINANT')
            self.assertEqual(len(list((root/'plots').glob('*.png'))),17)
            self.assertEqual((root/'scientific_report.md').read_text(encoding='utf8').count('## '),40)
            self.assertFalse(decision['SCALE_READY'])

    def test_retained_control_ties_use_source_and_no_cross_target_fallback(self):
        A=np.zeros((5,4,4)); A[:,0,1]=1; A[:,0,2]=1; A[:,0,3]=1
        data=dict(A=A,mask=np.linalg.norm(A,axis=0)>0)
        retained=np.eye(4,dtype=bool); retained[0,2:]=True
        historical=dict(edges=[dict(target=0,source=1,true_active=True,selected_38f=False)])
        rows=panel(data,dict(A=A*.2),retained,historical,{})
        self.assertEqual(rows[0]['control_source'],2)
        retained[0,2:]=False
        rows=panel(data,dict(A=A*.2),retained,historical,{})
        self.assertFalse(rows[0]['control_available']); self.assertEqual(len(rows),1)

    def test_phaseB_strong_and_reinforcement_criteria_are_separate(self):
        curve=dict(kind='MISSED',complete=True,R_out0=.2,R_out1=.7,output_gain=.5,
            pressure_rank_improvement=5,pressure_norm_gain=1,R_in1=1,response_slope=.6,
            loglik_delta=-1,likelihood_flat_allowance=1e-6)
        result=response_decision([curve],True)
        self.assertTrue(result['EDGE_SPECIFIC_A_FEEDBACK_SUPPORTED'])
        self.assertTrue(result['LOW_EDGE_STATE_SELF_REINFORCING'])
        self.assertFalse(result['bistability_proven'])
        result=response_decision([dict(curve,response_slope=.2)],True)
        self.assertTrue(result['EDGE_SPECIFIC_A_FEEDBACK_SUPPORTED'])
        self.assertFalse(result['LOW_EDGE_STATE_SELF_REINFORCING'])


if __name__=='__main__':
    unittest.main()
