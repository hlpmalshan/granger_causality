from src.utils.psdj38_environment import configure
configure()
import copy
import unittest
from src.stats.psdj38_gates import *
from src.stats.psdj38_workflow import candidate_manifest,freeze_json
from pathlib import Path
import tempfile
from unittest.mock import patch


class GateTests(unittest.TestCase):
    def test_exact_count_recall_boundary(self):
        b=dict(support_valid=True,active_retained=90,active_total=100)
        self.assertTrue(recall_preserved(dict(support_valid=True,active_retained=88,active_total=100),b))
        self.assertFalse(recall_preserved(dict(support_valid=True,active_retained=87,active_total=100),b))

    def test_profile_membership_uses_only_frozen_rank_not_truth(self):
        value=dict(meta=dict(scope='DEV'),rankings={ISO:dict(escape2=np.array([[False,True],[False,False]]))},
            edges=[dict(target=0,source=1,true_active=True,BCV_ISO_group_norm=.2)])
        a=candidate_manifest([value],ISO)
        value['edges'][0]['true_active']=False
        b=candidate_manifest([value],ISO)
        for rows in (a,b):
            for row in rows:
                row.pop('true_active')
        self.assertEqual(a,b)

    def test_diagnostic_cutoffs_and_incomplete_are_not_success(self):
        oracle=dict(A_active_RMSE=.1,A_zero_RMSE=.1,A_norm_AUPRC=.8)
        defs={'TRUE_GRAM_TRUE_CROSS':oracle,'TRUE_GRAM_OBS_CROSS':oracle,
            'SHRUNK_GRAM_TRUE_CROSS':dict(A_active_RMSE=.3,A_zero_RMSE=.2,A_norm_AUPRC=.6),
            'SHRUNK_GRAM_OBS_CROSS':dict(A_active_RMSE=.4,A_zero_RMSE=.3,A_norm_AUPRC=.5)}
        d=[dict(rows=[dict(v,method=m) for m,v in defs.items()]) for _ in range(18)]
        self.assertEqual(bottleneck(d)['label'],'CORRECTED_GRAM_ESTIMATION_IS_PRIMARY_BOTTLENECK')
        decision=decide(None,None,d,[],'READY_TO_RUN')
        self.assertEqual(decision['primary_diagnosis'],'INCONCLUSIVE'); self.assertFalse(decision['SCALE_READY'])

    def test_frozen_decision_preserves_NA_and_rejects_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frozen.json'; value=dict(rho=np.nan,selected=ISO)
            freeze_json(value,path); freeze_json(value,path)
            with self.assertRaises(ValueError):
                freeze_json(dict(value,selected=DIAG),path)

    def test_confirmation_escape_improvement_and_point_gate_are_separate(self):
        base=dict(support_valid=True,active_retained=90,active_total=100,A_norm_AUPRC=.4,
            MISSED_ACTIVE_RANK_MEDIAN=10.,MISSED_ACTIVE_IN_TOP_K_FRACTION=.2,ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=.3,
            MISSED_ACTIVE_LAG_VECTOR_RMSE=.2,pooled_recall=.9,A_active_RMSE=.2,A_zero_RMSE=.1,GC_AONLY_AUPRC=.5)
        selected=dict(base,A_norm_AUPRC=.43,MISSED_ACTIVE_RANK_MEDIAN=9.,ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=.4,
            A_active_RMSE=.4,GC_AONLY_AUPRC=.3)
        rows=[dict(fits={ISO:dict(row=dict(is_stable_raw=True))}) for _ in range(18)]
        summary={NAIVE:base,RAW:base,ISO:selected}
        with patch('src.stats.psdj38_gates.aggregate',return_value=summary),patch('src.stats.psdj38_gates.technical',return_value=dict(passed=True)):
            result=confirmation(rows,ISO,{})
            self.assertTrue(result['passed']); self.assertFalse(result['plausible_point_estimator'])
            selected['ESCAPE2_MISSED_ACTIVE_RESCUE_RATE']=.399
            self.assertFalse(confirmation(rows,ISO,{})['passed'])

    def test_development_selection_gates_and_BCV_simplicity_tie(self):
        from src.stats.psdj38_support import METHODS
        base=dict(support_valid=True,active_retained=90,active_total=100,A_norm_AUPRC=.4,pooled_recall=.9,
            MISSED_ACTIVE_RANK_MEDIAN=10.,MISSED_ACTIVE_IN_TOP_K_FRACTION=.2,ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=.3,
            MISSED_ACTIVE_LAG_VECTOR_RMSE=.2,A_active_RMSE=.2,A_zero_RMSE=.1,GC_AONLY_AUPRC=.5,GC_AONLY_NRMSE=.8)
        summary={NAIVE:base}
        for method in METHODS:
            summary[method]=dict(base,A_norm_AUPRC=.41)
        summary[ISO]=dict(base,A_norm_AUPRC=.45,MISSED_ACTIVE_RANK_MEDIAN=9.)
        summary[DIAG]=dict(base,A_norm_AUPRC=.455,MISSED_ACTIVE_RANK_MEDIAN=9.)
        rows=[dict(fits={m:dict(row=dict(is_stable_raw=True)) for m in METHODS}) for _ in range(18)]
        with patch('src.stats.psdj38_gates.aggregate',return_value=summary),patch('src.stats.psdj38_gates.technical',return_value=dict(passed=True)):
            result=development(rows,dict(selection_tie_relative=.02))
            self.assertEqual(result['selected_method'],ISO); self.assertTrue(result['ISO_DIAG_relative_tie'])
            summary[DIAG]['A_norm_AUPRC']=.5
            self.assertEqual(development(rows,dict(selection_tie_relative=.02))['selected_method'],DIAG)

    def test_closed_gate_cannot_open_confirmation_or_profiles(self):
        from src.stats.psdj38_workflow import Study
        class DummyProgress:
            pass
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); study=Study(root,{},'fixed',None,DummyProgress())
            study.cases_batch=lambda scope,methods: [dict(implementation_valid=True) for _ in range(18)] if scope=='DEV' else self.fail('Confirmation must remain closed')
            batches=[]; study.batch=lambda jobs,label,total=None:batches.append(label)
            gate=dict(complete=True,selected_method=None,diagnostic_reference=ISO,SHRUNK_NC_EDGE_SIGNAL_PRESENT=False)
            with patch('src.stats.psdj38_workflow.development',return_value=gate):
                status=study.run()
            self.assertEqual(status,'DEVELOPMENT_GATE_CLOSED'); self.assertEqual(batches,['DEV DECOMPOSITION'])
            import json
            self.assertFalse(json.loads((root/'confirmation_opened.json').read_text())['opened'])


if __name__=='__main__':
    unittest.main()
