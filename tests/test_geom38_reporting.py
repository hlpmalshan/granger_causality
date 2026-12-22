import json
import re
import tempfile
import unittest
from pathlib import Path
from src.stats.geom38_reporting import save,decide,TABLES
from src.utils.geom38_cache import Memo
from src.utils.qshrink38_io import unit
import numpy as np


class ReportingTests(unittest.TestCase):
    def test_empty_science_is_unassessed_and_all_outputs_export(self):
        cfg=dict(identity_applicability='EM_MISSING_INFORMATION_IDENTITY_NOT_EXACTLY_APPLICABLE',
                 identity_reason='initial-state mismatch',strong_complete_curvature_min=1.)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'artifacts').mkdir();(root/'logs').mkdir()
            unit(root,'test','COMPLETE_LOCAL',lambda:[dict(alpha=a,curvature=42.) for a in (0.,1.)])
            result=save(root,cfg,'test','READY_TO_RUN')
            self.assertEqual(result['primary_mechanism'],'INCONCLUSIVE');self.assertIsNone(result['delta_L3'])
            self.assertFalse(result['profile_information_reliable']);self.assertFalse(result['T_SENSITIVITY_GATE_OPEN'])
            self.assertEqual(len(list((root/'plots').glob('*.png'))),10)
            text=(root/'scientific_report.md').read_text(encoding='utf8')
            self.assertEqual(len(re.findall(r'^\d+\. ',text,re.M)),32)
            for table in TABLES:self.assertTrue((root/(table+'.csv')).exists())

    def test_content_addressed_resume_and_config_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            memo=Memo(tmp,'one','context');v=np.arange(5.)
            np.testing.assert_array_equal(memo.get('MAP',[v],lambda:v*2),v*2)
            def forbidden():raise AssertionError('completed map repeated')
            np.testing.assert_array_equal(memo.get('MAP',[v],forbidden),v*2)
            with self.assertRaises(ValueError):Memo(tmp,'changed','context').get('MAP',[v],forbidden)


if __name__=='__main__':unittest.main()
