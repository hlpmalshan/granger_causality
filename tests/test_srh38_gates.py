from src.utils.srh38_environment import configure
configure()
import copy
import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.stats.srh38_gates import choose,rescue_gate,network_rescue,paired_safety
from src.stats.srh38_decision import decide
from src.stats.srh38_support import KAPPAS,method,metadata,key
from src.stats.srh38_workflow import Study
from src.utils.qshrink38_io import unit,atomic_json


def edge(n=370106,r=0,rho=0.,error=.8):
    row=dict(network_seed=n,replicate=r,rho_u=rho,missed_active_38f=True,rescue_null=False,
        soft_lag_vector_error=error,hard_zero_lag_vector_error=1.,true_group_norm=1.,estimated_group_norm=1-error,
        lag_vector_error_reduction=1-error,true_integrated_GC=1.,GC_AONLY_estimate=.8,GC_ENDTOEND_estimate=.8,
        GC_AONLY_curve_NRMSE=.2,GC_ENDTOEND_curve_NRMSE=.2,HARD_GC_AONLY_curve_NRMSE=1.,
        was_38f_FP95=False,selected_38f=False,OLD_FP95_GC_38F=1.,OLD_FP95_GC_CHANGE=-.1)
    for lag in range(5):
        row.update({f'true_A_lag_{lag+1}':1. if lag==0 else 0.,f'estimate_A_lag_{lag+1}':1-error if lag==0 else 0.})
    return row


def row(n=370106,r=0,rho=0.):
    return dict(network_seed=n,replicate=r,rho_u=rho,converged=True,native_covariance_finite=True,GC_spectra_finite=True,
        final_radius=.8,spectral_radius_before_projection=.8,Q_min=.4,failure_labels='',
        A_zero_RMSE=1.,A_active_RMSE=1.,B_RMSE=1.,Q_RMSE=1.,state_MSE=1.,H_u_NRMSE=1.,GC_NRMSE=1.,GC_AUPRC=.6,
        FP_GC_ENERGY_MEAN=1.,FP_GC_ENERGY_Q95=1.,FP_GC_MASS_FRACTION=.2,A_relative_change_from_38F=.1)


class GateTests(unittest.TestCase):
    def test_near_best_rule_is_prospective_and_prefers_larger_kappa(self):
        rows=[]
        for kappa,error in ((.25,1.),(4.,1.02),(8.,1.019)):
            rows.append(dict(kappa=kappa,method=method(kappa),eligible=True,MISSED_ACTIVE_LAG_VECTOR_RMSE=error,
                MISSED_ACTIVE_IMPROVED_20PCT_FRACTION=.5,mean_FP_GC_ENERGY_Q95=1.,RESCUE_NULL_GC_AONLY_Q95=1.,
                mean_GC_AUPRC=.6,mean_A_zero_RMSE=1.,mean_B_RMSE=1.))
        self.assertEqual(choose(rows)['kappa'],8.)
        self.assertEqual(choose([dict(r,eligible=False) for r in rows])['selected'],False)

    def test_empty_network_is_unassessed_not_a_rescue_failure(self):
        a=edge(n=370100); b=edge(n=370101); b['missed_active_38f']=False
        gate=network_rescue([a,b]); self.assertTrue(gate['passed'])
        self.assertEqual(sum(v['assessed'] for v in gate['rows']),1)
        self.assertTrue(rescue_gate([a],'TRIAGE')['passed'])
        self.assertFalse(rescue_gate([dict(a,missed_active_38f=False)],'TRIAGE')['passed'])
        self.assertFalse(rescue_gate([edge(error=.9)],'TRIAGE')['passed'])

    def test_confirmation_zero_A_gate_is_stricter_and_lgc_is_ignored(self):
        h=row(); s=dict(h,A_zero_RMSE=1.06,LGC_AUPRC=-100.)
        self.assertTrue(paired_safety([s],[h],'DEV')['passed'])
        self.assertFalse(paired_safety([s],[h],'CONF')['passed'])
        with self.assertRaises(ValueError):
            paired_safety([dict(s,replicate=2)],[h],'DEV')

    def test_strong_validation_needs_both_rhos_and_Q_safety(self):
        values=[]; hard=[]
        for n in (370106,370107,370108):
            for rho in (0.,.95):
                for r in range(3):
                    h=row(n,r,rho); hard.append(h)
                    values.append(dict(row=dict(h,FP_GC_ENERGY_Q95=.9),completed=True,populations=dict(edges=[edge(n,r,rho)])))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            self.assertEqual(decide(root,values,hard,'COMPLETED')['overall_diagnosis'],'SOFT_RESCUE_VALIDATED')
            bad=copy.deepcopy(values)
            for v in bad:
                if v['row']['rho_u']==.95:
                    v['row']['Q_RMSE']=1.2
            self.assertNotEqual(decide(root,bad,hard,'COMPLETED')['overall_diagnosis'],'SOFT_RESCUE_VALIDATED')
            self.assertEqual(decide(root,values[:-1],hard,'RUNNING')['overall_diagnosis'],'INCONCLUSIVE')
            atomic_json(dict(sensitive=True),root/'initialization_sensitivity.json')
            self.assertEqual(decide(root,values,hard,'COMPLETED')['overall_diagnosis'],'SOFT_RESCUE_LOCAL_OPTIMUM_SENSITIVE')

    def test_failed_triage_never_prepares_confirmation_or_selects_a_strength(self):
        class Progress:
            def phase(self,*a):
                pass
        class FakeStudy(Study):
            def prepare(self,case_list):
                self.prepared.extend(case_list)
                for n,r,rho in case_list:
                    unit(self.root,self.digest,'T_'+key(n,r,rho)+'_e025',lambda n=n,r=r,rho=rho:dict(row=row(n,r,rho)))
            def batch(self,jobs,label):
                self.job_count+=len(jobs)
                for name,spec in jobs:
                    meta=spec['meta']; value=dict(row=dict(row(meta['network_seed'],meta['replicate'],meta['rho_u']),converged=False),
                        completed=True,populations=dict(edges=[edge(meta['network_seed'],meta['replicate'],meta['rho_u'])]))
                    unit(self.root,self.digest,name,lambda value=value:value)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'artifacts').mkdir()
            study=FakeStudy(root,{},'fixed',None,Progress()); study.prepared=[]; study.job_count=0
            self.assertEqual(study.run(),'SOFT_RESCUE_NO_SAFE_OPERATING_POINT')
            self.assertEqual(study.job_count,36)
            self.assertTrue(all(n in (370100,370101,370102) for n,_,_ in study.prepared))
            self.assertFalse((root/'confirmation_opened.json').exists())


if __name__=='__main__':
    unittest.main()
