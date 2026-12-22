from src.utils.psdj38_environment import configure
configure()
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
import pandas as pd
from test_ncyw38_case import fixture
from src.stats.ncyw38_case import calculate as historical_calculate
from src.stats.psdj38_case import calculate,decomposition
from src.stats.psdj38_support import *
from src.stats.psdj38_reporting import save_results
from src.stats.psdj38_execution import Executor
from src.stats.psdj38_gates import development,confirmation
from src.utils.qshrink38_io import unit


def controlled_case():
    d,i,h,s,c,m=fixture(); old=historical_calculate(d,i,h,s,c,m,'CONTROL')
    c.update(condition_limit=1e4,CV_guard=25,development_condition_sensitivity=[1e3,1e4,1e5],
        technical_condition_roundoff_rtol=1e-8,coefficient_explosion_RMSE_limit=1.,selection_tie_relative=.02)
    return d,s['retained'],c,m,old


class PipelineTests(unittest.TestCase):
    def test_independent_coefficients_unchanged_by_truth_and_no_historical_refits(self):
        d,retained,c,m,old=controlled_case()
        first=calculate(d,old,retained,c,m,METHODS,validation=True)
        altered=dict(d,A=d['A']*.5,B=d['B']*3,Theta_true=d['Theta_true']*3,Q=d['Q']*2)
        second=calculate(altered,old,retained,c,m,METHODS,validation=True)
        for method in METHODS:
            np.testing.assert_array_equal(first['fits'][method]['A'],second['fits'][method]['A'])
            self.assertEqual(first['fits'][method]['row']['N_eff'],496)
        for method in REFERENCES:
            source=NC if method==RAW else method
            np.testing.assert_array_equal(first['fits'][method]['A'],old['fits'][source]['A'])
        self.assertTrue(first['validation']['passed'])
        diag=decomposition(d,first,retained,ISO,c,m)
        self.assertEqual(len(diag['rows']),4)
        self.assertTrue(all(r['synthetic_diagnostic_only'] for r in diag['rows']))
        self.assertAlmostEqual(diag['rows'][0]['A_active_RMSE'],old['fits'][ORACLE]['row']['A_active_RMSE'],places=11)
        self.assertAlmostEqual(diag['rows'][3]['A_active_RMSE'],first['fits'][ISO]['row']['A_active_RMSE'],places=11)

    def test_all_required_reports_figures_and_partial_status(self):
        d,retained,c,m,old=controlled_case(); value=calculate(d,old,retained,c,m,METHODS,validation=True)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'artifacts').mkdir(); (root/'logs').mkdir()
            k=key(m['network_seed'],m['replicate'],m['rho_u'])
            for name,v in (('DATA_'+k,dict(data=d)),('HIST_'+k,old),('CASE_'+k,value)):
                unit(root,'fixed',name,lambda v=v:v)
            decision=save_results(root,c,'fixed','RUNNING',plots=True)
            self.assertEqual(decision['primary_diagnosis'],'INCONCLUSIVE')
            self.assertEqual(len(list((root/'plots').glob('*.png'))),21)
            self.assertEqual(len(pd.read_csv(root/'edge_score_table.csv')),12)
            self.assertEqual(len(pd.read_csv(root/'per_run_metrics.csv')),11)
            self.assertEqual((root/'scientific_report.md').read_text(encoding='utf8').count('## '),41)
            counts=json.loads((root/'progress_status.json').read_text()); self.assertFalse(counts['complete'])
            self.assertFalse((root/'_COMPLETED.json').exists())

    def test_completed_work_reused_and_digest_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'artifacts').mkdir(); (root/'logs').mkdir()
            value=dict(completed=True,A=np.arange(3)); unit(root,'fixed','CASE_CONTROL',lambda:value)
            atomic_json(dict(wall_seconds=1.),root/'logs'/'CASE_CONTROL_cost.json')
            ex=object.__new__(Executor); ex.root=root; ex.digest='fixed'; ex._process=Mock(side_effect=AssertionError('Must not run'))
            result,cost=ex.run('CASE_CONTROL',{})
            np.testing.assert_array_equal(result['A'],value['A']); self.assertEqual(cost['wall_seconds'],1.)
            ex._process.assert_not_called()
            with self.assertRaises(ValueError):
                unit(root,'different','CASE_CONTROL')

    def test_full_data_failure_does_not_reuse_another_method(self):
        d,retained,c,m,old=controlled_case()
        from src.varx.psdj38_covariance import failed,prepare
        projection=old['projection']; shared=prepare(projection['z'],old['phi'],projection['V'],c['p'],c['first_valid_t'])
        failed_value=failed(shared,ISO,'BCV_FULL_GEOMETRY_FAILURE',dict(rho=0.,losses=[],summary=[]),0.)
        with patch('src.stats.psdj38_case.fit',return_value=failed_value):
            result=calculate(d,old,retained,c,m,[ISO],validation=True)
        self.assertFalse(result['fits'][ISO]['row']['coefficients_finite'])
        self.assertTrue(np.isnan(result['fits'][ISO]['A']).all())
        self.assertFalse(next(r for r in result['support'] if r['method']==ISO)['support_valid'])


if __name__=='__main__':
    unittest.main()
