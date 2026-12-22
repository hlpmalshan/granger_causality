from src.utils.spgp38_environment import configure
configure()
import unittest
import pandas as pd
from src.stats.spgp38_reporting import final_gates
from src.stats.spgp38_support import M0,M1,M2,DEV,CONF


class GateTests(unittest.TestCase):
    def test_partial_reporting_accepts_boolean_diagnostics(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from src.utils.qshrink38_io import unit,atomic_json
        from src.stats.spgp38_reporting import save_results
        from src.stats.spgp38_support import key,candidate_name
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for folder in ('artifacts','logs'):
                (root/folder).mkdir()
            atomic_json(dict(selected=True,eta=.5),root/'selected_kernel.json')
            k=key(370100,0,0.)
            unit(root,'fixed','DATA_'+k,lambda:dict(data=dict(mask=np.array([[False,True],[False,False]]))))
            unit(root,'fixed','S_'+k,lambda:dict(support=dict(retained=np.ones((2,2),bool))))
            for prefix,method in (('B_',M0),('D_',M1),('T_',M2)):
                meta=dict(scope='DEV',network_seed=370100,replicate=0,rho_u=0.,method=method,eta=.5 if method==M2 else None)
                row=dict(meta,converged=True,native_covariance_finite=True,A_active_RMSE=1.)
                name=candidate_name(370100,0,0.,.5) if method==M2 else prefix+k
                unit(root,'fixed',name,lambda row=row,meta=meta:dict(row=row,meta=meta,completed=True))
            self.assertEqual(save_results(root,{},'fixed','RUNNING'),'INCONCLUSIVE')
            paired=pd.read_csv(root/'paired_method_contrasts.csv')
            self.assertTrue((paired.delta_native_covariance_finite==0).all())

    def fixture(self):
        rows=[]; support=[]; stages=[]
        for scope,nets in (('DEV',DEV),('CONF',CONF)):
            for rho in (0.,.95):
                for n in nets:
                    for rep in range(3):
                        support.append(dict(scope=scope,rho_u=rho,network_seed=n,active_retained=19,active_total=19))
                        for method in (M0,M1,M2):
                            rows.append(dict(scope=scope,rho_u=rho,network_seed=n,replicate=rep,method=method,
                                native_covariance_finite=True,GC_spectra_finite=True,LGC_all_solver_converged=True,
                                final_radius=.8,Q_min=.4,failure_labels='',converged=True,
                                A_active_RMSE=.8 if method==M2 else 1.,A_zero_RMSE=1.,B_RMSE=1.,state_MSE=1.,
                                GC_NRMSE=.8 if method==M2 else 1.,GC_AUPRC=.6,LGC_AUPRC=.6,
                                FP_GC_MASS_FRACTION=.5 if method==M1 else .3,
                                FP_GC_ENERGY_MEAN=1.,FP_GC_ENERGY_Q95=1.,A_coverage_95_active=.8,z_error_SD_active=1.5))
        frame=pd.DataFrame(rows)
        clusters=frame.groupby(['scope','network_seed','rho_u','method'],as_index=False).mean(numeric_only=True)
        return frame,clusters,pd.DataFrame(support),pd.DataFrame(stages)

    def test_complete_evidence_and_all_network_directions(self):
        frame,clusters,support,stage=self.fixture()
        self.assertEqual(final_gates(frame,clusters,support,stage,True)[0],'SPARSE_TEMPERED_GP_SUPPORTED')
        self.assertEqual(final_gates(frame,clusters,support,stage,False)[0],'INCONCLUSIVE')
        clusters.loc[(clusters.method==M2)&(clusters.network_seed==370107),'A_active_RMSE']=1.1
        self.assertNotEqual(final_gates(frame,clusters,support,stage,True)[0],'SPARSE_TEMPERED_GP_SUPPORTED')

    def test_support_and_null_leakage_are_not_hidden(self):
        frame,clusters,support,stage=self.fixture(); support['active_retained']=10
        self.assertEqual(final_gates(frame,clusters,support,stage,True)[0],'SUPPORT_TRANSFER_FAILURE')
        support['active_retained']=19; frame.loc[frame.method==M2,'FP_GC_ENERGY_Q95']=2.
        self.assertEqual(final_gates(frame,clusters,support,stage,True)[0],'TEMPERING_FAILS_TO_CONTROL_NULL_LEAKAGE')

    def test_lgc_values_cannot_block_final_advancement(self):
        frame,clusters,support,stage=self.fixture()
        frame['LGC_all_solver_converged']=False
        frame.loc[frame.method==M2,'LGC_AUPRC']=float('nan')
        result,conditions,_=final_gates(frame,clusters,support,stage,True)
        self.assertEqual(result,'SPARSE_TEMPERED_GP_SUPPORTED')
        self.assertTrue(all(not r['LGC_used_in_gates'] for r in conditions))
        self.assertTrue(all('LGC_AUPRC' not in r for r in conditions))


if __name__=='__main__':
    unittest.main()
