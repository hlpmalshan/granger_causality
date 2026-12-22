from src.utils.dntk38_environment import configure
configure()
import copy
import unittest
from unittest.mock import patch
from src.stats.dntk38_decision import *
from src.stats.dntk38_workflow import Study


def metrics(**updates):
    row=dict(fixedK_pooled_recall=.95,active_total=100,fixedK_TP=95,MISSED_ACTIVE_TOPK_FRACTION=.2,
        MISSED_ACTIVE_RANK_MEDIAN=10.,A_norm_AUPRC=.6,AONLY_FP_GC_ENERGY_Q95=.01,
        ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=.2,A_zero_RMSE=.1,GC_AONLY_AUPRC=.6,all_raw_VARs_stable=True)
    row.update(updates); return row


class DecisionTests(unittest.TestCase):
    def test_capability_and_value_boundaries_are_inclusive(self):
        self.assertTrue(capable(metrics(MISSED_ACTIVE_TOPK_FRACTION=.90,MISSED_ACTIVE_RANK_MEDIAN=4,A_norm_AUPRC=.8))['passed'])
        self.assertFalse(capable(metrics(MISSED_ACTIVE_TOPK_FRACTION=.89,MISSED_ACTIVE_RANK_MEDIAN=4,A_norm_AUPRC=.8))['passed'])
        candidate=metrics(fixedK_TP=93,fixedK_pooled_recall=.93,MISSED_ACTIVE_TOPK_FRACTION=.4,A_norm_AUPRC=.55,AONLY_FP_GC_ENERGY_Q95=.02)
        self.assertTrue(value(candidate,metrics())['passed'])
        self.assertFalse(value(dict(candidate,fixedK_TP=92),metrics())['passed'])
        self.assertFalse(value(dict(candidate,AONLY_FP_GC_ENERGY_Q95=.02001),metrics())['passed'])

    def test_same_posterior_geometry_cutoffs(self):
        self.assertTrue(geometry(metrics(MISSED_ACTIVE_TOPK_FRACTION=.35),metrics()))
        self.assertTrue(geometry(metrics(MISSED_ACTIVE_RANK_MEDIAN=7),metrics()))
        self.assertFalse(geometry(metrics(MISSED_ACTIVE_TOPK_FRACTION=.34,MISSED_ACTIVE_RANK_MEDIAN=8),metrics()))

    def test_pressure_loss_is_paired_and_not_difference_of_medians(self):
        posts=[]
        for reg,rank in ((TRUE_POST,[1,10,19]),(IND_POST,[19,2,19]),(F_POST,[19,2,19])):
            rows=[dict(network_seed=370100,replicate=0,rho_u=0.,target=0,source=j+1,reference_vector='PRESSURE_AT_ZERO',
                historically_missed_38F=True,posterior_regime=reg,pressure_rank=r) for j,r in enumerate(rank)]
            posts.append(dict(pressure=rows))
        result=pressure_gap(posts)
        self.assertEqual(result['TRUE_to_IND_median_rank_loss'],0.)
        self.assertEqual(result[IND_POST+'_median_pressure_rank']-result[TRUE_POST+'_median_pressure_rank'],9.)

    def test_replay_failure_prevents_every_production_Mstep(self):
        class Progress:
            def phase(self,*args):
                pass
        study=Study(None,None,None,None,Progress()); study.prepare=lambda:None
        labels=[]
        def batch(jobs,label):
            labels.append(label); raise RuntimeError('simulated posterior replay failure')
        study.batch=batch
        with self.assertRaises(RuntimeError):
            study.run()
        self.assertEqual(labels,['POSTERIOR REPLAY'])

    def test_cross_method_evidence_cannot_manufacture_supported_rescue(self):
        summaries={r:{m:metrics() for m in (*METHODS,*REFERENCES)} for r in REGIMES}
        summaries[TRUE_POST][DANTZIG]=metrics(A_norm_AUPRC=.85,MISSED_ACTIVE_TOPK_FRACTION=.95,MISSED_ACTIVE_RANK_MEDIAN=2)
        summaries[IND_POST][GDANTZIG]=metrics(MISSED_ACTIVE_TOPK_FRACTION=.4,MISSED_ACTIVE_RANK_MEDIAN=6,A_zero_RMSE=.2)
        values=[dict(meta=dict(posterior_regime=r)) for r in REGIMES for _ in range(18)]
        posts=[dict(pressure=[]) for _ in range(54)]
        def fake(part):
            return summaries[part[0]['meta']['posterior_regime']]
        with patch('src.stats.dntk38_decision.aggregate',side_effect=fake):
            result=decide(values,posts,'COMPLETED')
            self.assertTrue(result['flags']['TRUE_POST_DANTZIG_CAPABLE'])
            self.assertTrue(result['flags']['IND_POST_DANTZIG_VALUE'])
            self.assertNotEqual(result['primary_diagnosis'],'DANTZIG_MSTEP_RESCUE_SUPPORTED')
            incomplete=decide(values,posts,'RUNNING')
            self.assertFalse(incomplete['FULL_DANTZIG_EM_RECOMMENDED'])
            self.assertFalse(incomplete['LYU_INFERENCE_EXTENSION_WORTH_DERIVING'])


if __name__=='__main__':
    unittest.main()
