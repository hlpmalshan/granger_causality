"""Exercise full-case evidence joins and figures without running a latent fit."""
from src.utils.hfdg38_environment import configure
configure()
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.stats.hfdg38_reporting import save_results
from src.stats.hfdg38_fusion import ranks,fuse,support_comparison
from src.utils.qshrink38_io import unit


class ReportingTests(unittest.TestCase):
    def test_complete_score_case_with_partial_study_is_reported_without_completion(self):
        m=20; k='370100r0_r000'; digest='fixture'
        truth=np.zeros((m,m),bool); truth[0,1]=True
        A=np.zeros((5,m,m)); A[:,0,1]=.1
        alpha=np.ones((m,m)); raw=np.tile(np.arange(m,dtype=float),(m,1))
        score=dict(scores=dict(ALPHA=raw,MOMENT=raw),ranks=dict(ALPHA=ranks(raw)[0],MOMENT=ranks(raw)[0]))
        retained=np.eye(m,dtype=bool); retained[:,12:]=True
        old=dict(retained=retained)
        energy=np.full((m,m),.02); energy[truth]=.1
        row=dict(converged=True,A_active_RMSE=.1,A_zero_RMSE=.1,B_RMSE=.2,Q_RMSE=.1,state_MSE=.3,
            GC_NRMSE=.4,GC_AUPRC=.5,FP_GC_ENERGY_Q95=.02,FP_GC_ENERGY_MEAN=.02,FP_GC_MASS_FRACTION=.3)
        fit=dict(row=row,completed=True,coverage=[],group_coverage=[],A=A,alpha=alpha,gc_energy=energy,
            edge_gc=[dict(target=i,source=j,true_integrated_spectral_GC=float(energy[i,j])) for i in range(m) for j in range(m) if i!=j])
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'artifacts').mkdir(); (root/'logs').mkdir()
            for name,value in [('DATA_'+k,dict(data=dict(A=A,Q=np.eye(m),mask=truth))),
                ('S_'+k,dict(support=old,scores=score)),('B_'+k,fit),('T_'+k+'_e025',fit),('F_'+k,fit)]:
                unit(root,digest,name,lambda value=value:value)
            fusion=fuse(alpha,A,old,score,raw)
            fusion['comparison']=support_comparison(retained,fusion['support']['retained'],truth,energy)
            unit(root,digest,'S3_'+k,lambda:fusion)
            names=[]
            for i in range(m):
                for j in range(m):
                    if i==j:
                        continue
                    name=f'E_{k}_{i:02d}_{j:02d}'; names.append(name)
                    value=dict(row=dict(target=i,source=j,HFD_SUPPORT_SCORE=float(raw[i,j]),HFD_valid=True,
                        HFD_condition_number=1.,HFD_effective_rank=5),V=np.eye(5),delta=np.zeros(5))
                    unit(root,digest,name,lambda value=value:value)
            unit(root,digest,'H_'+k,lambda:dict(completed=True,edge_names=names,audits=[]))
            diagnosis=save_results(root,dict(diagnoses=[]),digest,'RUNNING',plots=True)
            self.assertEqual(diagnosis,'INCONCLUSIVE')
            self.assertEqual(len(pd.read_csv(root/'edge_hfd_scores.csv')),380)
            self.assertEqual(len(pd.read_csv(root/'support_transition_summary.csv')),1)
            self.assertEqual(len(list((root/'plots').glob('*.png'))),16)
            self.assertIn('HFD_sandwich_active_zSD',pd.read_csv(root/'hfd_sandwich_summary.csv'))
            # Isolated secondary results augment diagnostics without affecting
            # the scientific decision or replacing missing values with zero.
            unit(root,digest,'L_'+k+'_T',lambda:dict(row=dict(LGC_AUPRC=.6)))
            self.assertEqual(save_results(root,dict(diagnoses=[]),digest,'RUNNING'),'INCONCLUSIVE')
            runs=pd.read_csv(root/'per_run_metrics.csv')
            self.assertEqual(runs.LGC_AUPRC.notna().sum(),1)


if __name__=='__main__':
    unittest.main()
