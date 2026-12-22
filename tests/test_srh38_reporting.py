from src.utils.srh38_environment import configure
configure()
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import test_srh38_model as model_fixture
from src.ssm.spgp38_model import staged_model
from src.stats.spgp38_metrics import evaluate as old_evaluate
from src.stats.srh38_metrics import evaluate
from src.stats.srh38_support import metadata,fit_name,method
from src.stats.srh38_reporting import save_results,annotate
from src.utils.qshrink38_io import unit


class ReportingTests(unittest.TestCase):
    def test_partial_pipeline_writes_required_evidence_and_all_figures(self):
        c=model_fixture.ModelTests(); c.setUp(); self.addCleanup(c.doCleanups)
        rule=dict(rule_id='UNION_ALPHA_MOMENT_ASYM_08_08',score_family='UNION',scores=['ALPHA','MOMENT'],budgets=[8,8],
            union_type='ASYM',support_size_bound=16,fill_union=False,tie_rule='ascending source index')
        model=c.model().fit_latent(c.data['y'],c.data['u'],step_limit=3)
        h=staged_model(c.anchor,c.support,.25,c.cfg,c.monitor).fit_latent(c.data['y'],c.data['u'],step_limit=3)
        hard=old_evaluate(h,c.data,c.cfg,rule); hard.update(row=hard['row_38f'],completed=True)
        value=evaluate(model,c.data,c.cfg,rule,c.normalization,hard); meta=metadata(370102,0,0.,method(1.),1.)
        value.update(meta=meta,completed=True,history=model.history_,stage_endpoints=model.stage_endpoints_)
        value['row'].update(meta); value['populations']=annotate(value['populations'],meta)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'artifacts').mkdir(); (root/'logs').mkdir(); k='370102r0_r000'
            for name,v in [('DATA_'+k,dict(data=c.data)),('S_'+k,dict(support=c.support)),
                ('B_'+k,hard),('T_'+k+'_e025',hard),('R_'+k,dict(c.normalization,N_eff=54)),
                (fit_name(370102,0,0.,1.),value)]:
                unit(root,'fixed',name,lambda v=v:v)
            result=save_results(root,c.cfg,'fixed','RUNNING',plots=True)
            self.assertEqual(result['overall_diagnosis'],'INCONCLUSIVE')
            self.assertEqual(len(list((root/'plots').glob('*.png'))),19)
            missed=pd.read_csv(root/'missed_active_recovery.csv')
            self.assertEqual(set(missed.prior_tier),{'RESCUE_FIXED_INDEPENDENT'})
            self.assertEqual(len(missed),3)
            self.assertEqual(len(pd.read_csv(root/'edge_prior_tier_metrics.csv')),27)
            self.assertTrue((root/'scientific_report.md').read_text().count('## ')>=26)
            self.assertFalse(result['scale_ready'])


if __name__=='__main__':
    unittest.main()
