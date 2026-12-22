from src.utils.dntk38_environment import configure
configure()
import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from test_ncyw38_case import fixture
from src.stats.ncyw38_case import calculate as historical_calculate
from src.stats.dntk38_case import posterior_summary,fit_regime
from src.ssm.dntk38_moments import smooth
from src.stats.dntk38_support import *
from src.stats.dntk38_reporting import save_results
from src.utils.dntk38_io import unit,path_cache
from src.varx.dntk38_path import path


def controlled():
    d,ind,hard,s,cfg,meta=fixture(); historical=historical_calculate(d,ind,hard,s,cfg,meta,'CONTROL')
    cfg.update(historical_N_eff=len(d['y'])-1,solver='BLOCK_FILTER_STRUCTURED_RTS',replay_tolerance=1e-8,
        solver_options=OPTIONS,primary_pressure_reference='PRESSURE_AT_ZERO',
        support_threshold=dict(relative_sensitivity=[1e-6,1e-5,1e-4]),moment_boundary_rule='historical controlled t=1..T-1')
    meta=dict(meta,posterior_regime=TRUE_POST)
    post=smooth(d['y'],d['u'],d['input_prehistory'],d['A'],d['Theta_true'],d['B'],d['Q'],d['C'],d['R'],cfg)
    summary=posterior_summary(post,d,ind,hard,cfg,meta)
    for r in summary['pressure']:
        r['historically_missed_38F']=bool(r['true_active'] and not s['retained'][r['target'],r['source']])
    return d,historical,s['retained'],cfg,meta,summary


class PipelineTests(unittest.TestCase):
    def test_anchor_convergence_comes_from_original_historical_fit(self):
        from src.stats.dntk38_worker import anchors
        from src.ssm.dntk38_moments import ReplayFailure
        params=dict(A=np.zeros((2,4,4)),Theta=np.zeros((4,1,4)),B=np.zeros((21,4,1)),Q=np.eye(4))
        original=dict(params,row=dict(converged=True),smoothed_mean=np.zeros((100,4)))
        anchor,mean=anchors({}, {IND:original},IND_POST)
        np.testing.assert_array_equal(anchor['Q'],original['Q']); self.assertIs(mean,original['smoothed_mean'])
        with self.assertRaises(ReplayFailure):
            anchors({}, {IND:dict(original,row=dict(converged=False))},IND_POST)

    def test_full_controlled_pipeline_and_reports_keep_partial_status(self):
        d,h,ret,cfg,meta,post=controlled(); keyname=key(meta['network_seed'],meta['replicate'],meta['rho_u'])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'artifacts').mkdir(); (root/'logs').mkdir()
            before=post['G'].copy(); Q=d['Q'].copy()
            value=fit_regime(root,'fixed',keyname,post,d,h,ret,TRUE_POST,Q,cfg,meta)
            np.testing.assert_array_equal(post['G'],before); np.testing.assert_array_equal(Q,d['Q'])
            self.assertEqual(len(value['fits']),8); self.assertEqual(len(value['selection']),20)
            self.assertEqual(len(value['edges']),96)
            for m in METHODS:
                np.testing.assert_array_equal(value['fits'][m]['Q'],Q)
                self.assertFalse(value['fits'][m]['row']['Q_updated'])
            for name,v in (('POST_'+keyname+'_T',post),('FIT_'+keyname+'_T',value),('DATA_'+keyname,dict(data=d)),('HIST_'+keyname,h)):
                unit(root,'fixed',name,lambda v=v:v)
            decision=save_results(root,cfg,'fixed','RUNNING',plots=True)
            self.assertEqual(decision['primary_diagnosis'],'INCONCLUSIVE')
            self.assertFalse(decision['FULL_DANTZIG_EM_RECOMMENDED']); self.assertFalse(decision['SCALE_READY'])
            self.assertEqual(len(list((root/'plots').glob('*.png'))),12)
            self.assertEqual((root/'scientific_report.md').read_text(encoding='utf8').count('## '),29)
            self.assertEqual(len(pd.read_csv(root/'matchedK_selection.csv')),20)
            self.assertFalse(json.loads((root/'progress_status.json').read_text())['complete'])

    def test_path_checkpoint_resume_does_not_duplicate_convex_solves(self):
        rng=np.random.default_rng(381106); G=np.eye(12); h=rng.normal(size=12); groups=[np.arange(k,12,3) for k in range(3)]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); identity=dict(G='fixed',method=GDANTZIG)
            cache=path_cache(root,'fixed','controlled',identity)
            first=path(G,h,groups,GDANTZIG,2,OPTIONS,cache)
            cached=path_cache(root,'fixed','controlled',identity)
            with patch('src.varx.dntk38_path.solve',side_effect=AssertionError('Completed solve repeated')):
                second=path(G,h,groups,GDANTZIG,2,OPTIONS,cached)
            np.testing.assert_array_equal(first['selected']['theta'],second['selected']['theta'])
            self.assertEqual(first['selected']['fraction'],second['selected']['fraction'])
            with self.assertRaises(ValueError):
                path_cache(root,'fixed','controlled',dict(identity,G='different'))
            with self.assertRaises(ValueError):
                path_cache(root,'different','controlled',identity)


if __name__=='__main__':
    unittest.main()
