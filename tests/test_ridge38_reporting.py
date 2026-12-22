from src.utils.ridge38_environment import configure,native
configure()
import copy
import tempfile
from pathlib import Path
import unittest
import numpy as np
from test_ridge38_metrics import history,defaults
from test_ridge38_continuation import seed_for
from src.stats.ridge38_support import panel,name,unit
from src.stats.ridge38_metrics import from_history,classify
from src.stats.ridge38_reporting import save
from src.utils.qshrink38_io import atomic_csv


class ReportingTests(unittest.TestCase):
    def test_stageA_report_keeps_missing_block_metrics_and_all_eleven_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=native(tmp);(root/'logs').mkdir();classes=[]
            param=dict(A=np.zeros((5,20,20)),Theta=np.zeros((20,1,4)),Q=np.eye(20))
            for item in panel():
                seed=seed_for(param);seed.history_=history();seed.observed_loglik=seed.history_[-1]['observed_loglik']
                rows=from_history(seed.history_);c=classify(rows,defaults())
                unit(root,'test','SEED_'+name(item),lambda seed=seed:dict(state=seed))
                unit(root,'test','AUDIT_'+name(item),lambda rows=rows,c=c:dict(history=rows,classification=c))
                classes.append(dict(item,**c))
            atomic_csv(classes,root/'stageA_classification.csv')
            r=save(root,defaults(),'test','STAGE_A_COMPLETE',plots=True)
            self.assertFalse(r['complete'])
            self.assertEqual(r['primary_diagnosis'],'INCONCLUSIVE')
            self.assertEqual(len(list((root/'plots').glob('*.png'))),11)
            text=(root/'scientific_report.md').read_text(encoding='utf8')
            self.assertIn('30. ',text)
            self.assertIn('Stage-A physical block movement is unavailable, not zero',text)


if __name__=='__main__':unittest.main()
