from src.utils.hfdg38_environment import configure
configure()
import tempfile
from pathlib import Path
import unittest
import pandas as pd
from src.stats.hfdg38_support import BASE,TWO,THREE
from src.stats.hfdg38_reporting import final_decision,save_results
from src.stats.hfdg38_workflow import support_gate
from src.utils.qshrink38_io import unit,atomic_json


class GateTests(unittest.TestCase):
    def test_incremental_gate_uses_counts_and_rejects_net_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'artifacts').mkdir()
            for net in (370100,370101,370102):
                rows=[dict(support_method='TWO_SCORE_38F_SUPPORT',active_retained=18,active_total=20,selected_offdiag=100,cardinality_unchanged=True),
                      dict(support_method='THREE_SCORE_FUSED_SUPPORT',active_retained=19,active_total=20,selected_offdiag=100,cardinality_unchanged=True)]
                comparison=dict(rows=rows,transition_summary=dict(n_rescued_active=2,n_demoted_active=1,n_missed_active_38f=2))
                unit(root,'fixed',f'S3_{net}r0_r000',lambda comparison=comparison:dict(comparison=comparison))
            gate=support_gate(root,'fixed',[(n,0,0.) for n in (370100,370101,370102)],True)
            self.assertTrue(gate['passed']); self.assertAlmostEqual(gate['pooled_recall_38g'],.95)

    def test_final_gate_preserves_tolerances_without_lgc(self):
        rows=[]
        for scope,nets in (('DEV',(370100,370101,370102)),('CONF',(370106,370107,370108))):
            for rho in (0.,.95):
                for n in nets:
                    for r in range(3):
                        for method in (BASE,TWO,THREE):
                            rows.append(dict(scope=scope,rho_u=rho,network_seed=n,replicate=r,method=method,
                                converged=True,native_covariance_finite=True,GC_spectra_finite=True,final_radius=.8,Q_min=.4,failure_labels='',
                                A_active_RMSE=1.,A_zero_RMSE=1.,B_RMSE=1.,state_MSE=1.,GC_AUPRC=.6,GC_NRMSE=1.,
                                FP_GC_ENERGY_Q95=.8 if method==THREE else 1.,FP_GC_ENERGY_MEAN=1.))
        f=pd.DataFrame(rows); c=f.groupby(['scope','rho_u','network_seed','method'],as_index=False).mean(numeric_only=True)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            network=[dict(network_seed=n,support_method=m,recall=v) for n in (370106,370107,370108)
                for m,v in (('TWO_SCORE_38F_SUPPORT',.94),('THREE_SCORE_FUSED_SUPPORT',.96))]
            atomic_json(dict(passed=True,network_recall_rows=network,pooled_recall_38f=.94,pooled_recall_38g=.96),root/'confirmation_support_gate.json')
            diagnosis,_,_=final_decision(root,dict(diagnoses=[]),'fixed',f,c,'COMPLETED',None)
            self.assertEqual(diagnosis,'THREE_SCORE_HFD_SUPPORT_VALIDATED')
            self.assertEqual(final_decision(root,dict(diagnoses=[]),'fixed',f.iloc[:-1],c,'RUNNING',None)[0],'INCONCLUSIVE')


if __name__=='__main__':
    unittest.main()
