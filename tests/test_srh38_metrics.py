from src.utils.srh38_environment import configure
configure()
import unittest
import numpy as np
import test_srh38_model as model_fixture
from src.ssm.spgp38_model import staged_model
from src.stats.spgp38_metrics import evaluate as old_evaluate
from src.stats.srh38_metrics import evaluate,populations,spectrum_bundle,summarize_edges


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.case=model_fixture.ModelTests(); self.case.setUp(); self.addCleanup(self.case.doCleanups)
        c=self.case
        self.rule=dict(rule_id='UNION_ALPHA_MOMENT_ASYM_08_08',score_family='UNION',scores=['ALPHA','MOMENT'],budgets=[8,8],
            union_type='ASYM',support_size_bound=16,fill_union=False,tie_rule='ascending source index')
        hard=staged_model(c.anchor,c.support,.25,c.cfg,c.monitor).fit_latent(c.data['y'],c.data['u'],step_limit=3)
        self.hard=old_evaluate(hard,c.data,c.cfg,self.rule)
        self.soft=c.model().fit_latent(c.data['y'],c.data['u'],step_limit=3)

    def test_primary_scores_and_native_covariance_are_preserved_without_fake_alpha(self):
        c=self.case; value=evaluate(self.soft,c.data,c.cfg,self.rule,c.normalization,self.hard)
        old=old_evaluate(self.soft,c.data,c.cfg,self.rule,screen=c.support['retained'])
        for name in ('A_active_RMSE','A_zero_RMSE','GC_NRMSE','GC_AUPRC','GC_AONLY_NRMSE','B_RMSE','state_MSE'):
            self.assertEqual(value['row'][name],old['row_38f'][name])
        self.assertTrue(np.isnan(value['alpha'][self.soft.rescue_mask_]).all())
        self.assertTrue(np.isnan(value['row']['A_alpha_AUPRC']))
        self.assertTrue(np.isfinite(value['row']['A_core_alpha_AUPRC']))
        self.assertTrue(value['row']['native_covariance_finite'])
        edges=value['populations']['edges']; self.assertEqual(len(edges),9)
        self.assertEqual(sum(e['missed_active_38f'] for e in edges),1)
        self.assertEqual(sum(e['prior_tier']=='SELF' for e in edges),3)
        self.assertEqual(value['row']['n_missed_active'],1)

    def test_exactly_recovered_missed_edge_and_frozen_FP95(self):
        c=self.case; value=evaluate(self.soft,c.data,c.cfg,self.rule,c.normalization,self.hard)
        altered=dict(value,A=value['A'].copy()); altered['A'][:,1,0]=c.data['A'][:,1,0]
        bundle=spectrum_bundle(c.data,altered,c.cfg); altered['gc_energy']=bundle['energy']['ENDTOEND']
        pop=populations(c.data,altered,self.hard,c.support['retained'],c.normalization,c.cfg,1.,bundle)
        self.assertAlmostEqual(pop['row']['MISSED_ACTIVE_RMSE_REDUCTION'],1.)
        self.assertEqual(pop['row']['MISSED_ACTIVE_IMPROVED_FRACTION'],1.)
        np.testing.assert_array_equal(pop['FP95'],value['populations']['FP95'])
        edge=next(e for e in pop['edges'] if e['target']==1 and e['source']==0)
        self.assertAlmostEqual(edge['soft_lag_vector_error'],0.)
        self.assertAlmostEqual(edge['rescue_standardized_norm'],edge['estimated_group_norm']/np.sqrt(5/edge['rescue_fixed_precision']))

    def test_empty_populations_remain_NA_and_pooling_weights_edge_instances(self):
        c=self.case; value=evaluate(self.soft,c.data,c.cfg,self.rule,c.normalization,self.hard)
        edge=next(e for e in value['populations']['edges'] if e['missed_active_38f'])
        a=dict(edge,soft_lag_vector_error=1.); b=dict(edge,soft_lag_vector_error=3.)
        pooled=summarize_edges([a,b,b])
        self.assertAlmostEqual(pooled['MISSED_ACTIVE_LAG_VECTOR_RMSE'],np.sqrt(19/3))
        empty=summarize_edges([dict(edge,missed_active_38f=False,rescue_null=False)])
        self.assertEqual(empty['n_missed_active'],0)
        self.assertTrue(np.isnan(empty['MISSED_ACTIVE_RMSE_REDUCTION']))


if __name__=='__main__':
    unittest.main()
