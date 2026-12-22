import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.stats.align38_reporting import classification,comparison,decide
from src.utils.geom38_cache import Memo


def rows(hist=0.,nojit=0.,ind=0.,truth=0.):
    values={('FULL','HISTORICAL_JITTER'):hist,('FULL','NO_JITTER'):nojit,('REF_IND','NO_JITTER'):ind,('REF_TRUE','NO_JITTER'):truth}
    return [dict(scope='38P_FINAL',alpha=a,initial_reference=ref,jitter=j,available=True,observed_loglik=-100+a*v)
            for (ref,j),v in values.items() for a in (0.,1.)]


class ReportingTests(unittest.TestCase):
    def test_prescribed_two_unit_threshold_and_precedence(self):
        audit=dict(initial_term_in_Mstep=False,initial_depends_on_Theta_B=True,initial_depends_on_Q=True,initial_depends_on_A=False,objectives_already_aligned=False)
        self.assertEqual(classification(2),'ENDPOINTS_EQUIVALENT');self.assertEqual(classification(-2),'ENDPOINTS_EQUIVALENT')
        self.assertEqual(classification(2.0001),'TRUTH_FAVORED')
        c=comparison(rows(hist=0,nojit=0,ind=3,truth=-3),'38P_FINAL')
        self.assertEqual(decide(audit,True,False,c,True)['primary_diagnosis'],'FIXED_INITIAL_REFERENCE_SENSITIVE')
        c=comparison(rows(hist=4,nojit=0,ind=0,truth=0),'38P_FINAL')
        self.assertEqual(decide(audit,True,False,c,True)['primary_diagnosis'],'JITTER_DECISION_MATERIAL')
        c=comparison(rows(hist=0,nojit=0,ind=3,truth=4),'38P_FINAL')
        self.assertEqual(decide(audit,True,False,c,True)['primary_diagnosis'],'OBJECTIVE_MISMATCH_DECISION_MATERIAL')
        c=comparison(rows(hist=0,nojit=0,ind=1,truth=-1),'38P_FINAL')
        self.assertEqual(decide(audit,True,False,c,True)['primary_diagnosis'],'OBJECTIVE_MISMATCH_PRESENT_BUT_EDGE_DECISION_IMMATERIAL')
        self.assertEqual(decide(audit,False,True,c,True)['primary_diagnosis'],'ALIGNMENT_AUDIT_NUMERICALLY_INVALID')
        c=comparison([],'38P_FINAL');self.assertIsNone(c['OBJECTIVE_MISMATCH_DECISION_MATERIAL'])
        self.assertEqual(decide(audit,True,False,c,True)['primary_diagnosis'],'INCONCLUSIVE')

    def test_completed_diagnostic_products_reused_and_configuration_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            memo=Memo(tmp,'digest','score');v=np.arange(4.)
            memo.get('LOBS',[v],lambda:42.)
            def fail():raise AssertionError('Repeated a completed likelihood')
            self.assertEqual(memo.get('LOBS',[v],fail),42.)
            with self.assertRaises(ValueError):Memo(tmp,'other','score').get('LOBS',[v],fail)


if __name__=='__main__':unittest.main()
