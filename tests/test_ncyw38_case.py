from src.utils.ncyw38_environment import configure
configure()
import copy
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.stats.ncyw38_qualification import controlled_case
from src.stats.ncyw38_case import calculate
from src.stats.ncyw38_metrics import rankings
from src.stats.ncyw38_support import NC,NAIVE,HOYW,ORACLE,IND,HARD
from src.stats.ncyw38_reporting import save_results
from src.utils.qshrink38_io import unit


def fixture():
    d=controlled_case(T=500,seed=380910)
    d=dict(d,y=d['y_clean']+np.sqrt(.5)*d['noise'],R=.5*np.eye(8),Theta_true=d['Theta'])
    d['mask']=np.any(d['A']!=0,axis=0)&~np.eye(4,dtype=bool)
    core=np.eye(4,dtype=bool); core[:,2]=True
    ind=dict(A=d['A']*.8,B=d['B'],Theta=d['Theta'],Q=d['Q'],row=dict(runtime_seconds=100.))
    hard=copy.deepcopy(ind); hard['A'][:,~core]=0.
    cfg=dict(T=500,M_x=4,M_y=8,p=2,K_B=4,first_valid_t=4,last_valid_t=499,N_eff=496,n_frequencies=16,
        HOYW_SVD_relative_cutoff=1e-10,gram_condition_limit=1e8,
        projection_validation=dict(WC_identity_absolute=1e-8,V_equivalence_relative=1e-8),
        confirmation_limits=dict(missed_rank_gain_over_IND=2.,escape2_rescue=.30,strong_escape2_rescue=.50,min_network_recall_loss=.03))
    meta=dict(scope='DEV',network_seed=370100,replicate=0,rho_u=0.,method='INDEPENDENT_METHOD_COMPARISON')
    return d,ind,hard,dict(retained=core),cfg,meta


class CaseTests(unittest.TestCase):
    def test_fixed_K_and_escape_are_truth_free_with_source_ties(self):
        A=np.ones((5,20,20)); core=np.eye(20,dtype=bool); core[:,:8]=True
        result=rankings(A,core,True); off=~np.eye(20,dtype=bool)
        np.testing.assert_array_equal((result['selected']&off).sum(axis=1),(core&off).sum(axis=1))
        self.assertEqual(result['rank'][2,0],1)
        self.assertFalse(np.any(result['escape2']&core))
        self.assertTrue((result['escape2'].sum(axis=1)<=2).all())

    def test_case_has_all_four_fits_and_no_unknown_parameters_in_independent_coefficients(self):
        d,i,h,s,c,m=fixture(); a=calculate(d,i,h,s,c,m,'CONTROL')
        other_mask=~d['mask']&~np.eye(4,dtype=bool); other_A=np.zeros_like(d['A']); other_A[:,other_mask]=.05
        b=calculate(dict(d,A=other_A,B=d['B']*3,Q=d['Q']*4,mask=other_mask),i,h,s,c,m,'CONTROL')
        self.assertEqual(len(a['edges']),12); self.assertTrue(a['numerically_valid'])
        for method in (NC,NAIVE,HOYW):
            np.testing.assert_array_equal(a['fits'][method]['A'],b['fits'][method]['A'])
        self.assertEqual(a['fits'][NC]['row']['N_eff'],496)
        self.assertEqual(a['fits'][HARD]['row']['N_eff'],999)
        self.assertFalse(np.any(a['rankings'][NC]['escape2']&s['retained']))

    def test_partial_reporting_writes_all_required_figures_without_promotion(self):
        d,i,h,s,c,m=fixture(); value=calculate(d,i,h,s,c,m,'CONTROL')
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'artifacts').mkdir(); (root/'logs').mkdir()
            unit(root,'fixed','CASE_370100r0_r000',lambda:value)
            decision=save_results(root,c,'fixed','RUNNING',plots=True)
            self.assertEqual(decision['primary_diagnosis'],'INCONCLUSIVE')
            self.assertFalse(decision['edge_identification_success'])
            self.assertEqual(len(list((root/'plots').glob('*.png'))),21)
            self.assertEqual(len(pd.read_csv(root/'edge_score_table.csv')),12)
            self.assertEqual(len(pd.read_csv(root/'per_run_metrics.csv')),6)
            self.assertTrue((root/'scientific_report.md').read_text().count('## ')>=30)


if __name__=='__main__':
    unittest.main()
