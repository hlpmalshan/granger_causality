"""36EA invariants using small saved-style arrays, never estimator fits."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from src.stats import center_geometry as cg
from src.stats.edge_uq_reporting import evaluate_method,paired_network_bootstrap
from src.utils.center_geometry_guard import prohibit_expensive_computations,forbidden_call
from src.utils.edge_uq_experiment_support import checkpoint_save,checkpoint_load


def fixture():
    rng = np.random.default_rng(360510)
    p,m = 5,3
    truth = np.zeros((p,m,m));truth[:,1,0] = [.2,.07,.06,.05,.04];truth[:,2,1] = -.1
    mask = np.zeros((m,m),bool);mask[1,0] = mask[2,1] = True
    covariance = np.broadcast_to(np.eye(p)*.0025,(m,m,p,p)).copy()
    point = truth+rng.normal(0,.025,truth.shape)
    center = point+rng.normal(0,.04,truth.shape)
    return {"point":point,"center":center,"truth":truth,"mask":mask,"covariance":covariance,
            "alpha":np.ones((m,m))*100.,"meta":{"true_network_id":360100,"split":"development"}}


def saved_fixture(inputs):
    p,m = inputs["truth"].shape[:2]
    evaluation = evaluate_method({"A":inputs["truth"],"mask":inputs["mask"]},inputs["point"],
                                 inputs["covariance"],inputs["center"],"M2-HFD-db",inputs["meta"])
    summary = {"truth":inputs["truth"],"point":inputs["point"],"alpha":inputs["alpha"],
               "convergence":{"converged":True,"n_iter":100}}
    rows = [{"target":i,"edge_results":{j:{"covariance":inputs["covariance"][i,j]} for j in range(m)}} for i in range(m)]
    return {"point":inputs["point"],"center":inputs["center"],"baseline_summary":summary,"meta":inputs["meta"],
            "rows":rows,"evaluations":{"M2-HFD-db":evaluation}},summary,{"methods":{"M2-A-db":{"center":inputs["center"]}}},{i:r for i,r in enumerate(rows)}


def development_metrics(effects=(.2,.2,.2),tpr_change=0.,zsd=1.,d2=5.):
    rows = []
    geometry = []
    for n,effect in zip((360100,360101,360102),effects):
        common = {"split":"development","true_network_id":n,"active_marginal_coverage":.95,
                  "active_group_coverage":.95,"finite_covariance_fraction":1.,"TPR":.8,
                  "active_zSD":1.,"active_D2":5.}
        rows += [{**common,"covariance_estimator":cg.DB,"zero_FPR":.3},
                 {**common,"covariance_estimator":cg.VB,"zero_FPR":.3-effect,"TPR":.8+tpr_change,
                  "active_zSD":zsd,"active_D2":d2}]
        geometry.append({"split":"development","true_network_id":n,"true_link":False,
                         "transition_VB_to_DB":"TN->FP" if effect > 0 else "FP->TN"})
    return rows,geometry


class CenterGeometryTests(unittest.TestCase):
    def test_reproduces_exact_saved_HFD_db_statistics(self):
        inputs = fixture();pack,*_ = saved_fixture(inputs)
        result = cg.compare_saved(cg.evaluate_center(inputs,cg.DB),pack["evaluations"]["M2-HFD-db"])
        self.assertTrue(result["passed"],result)
        self.assertEqual(result["maximum_absolute_error"],0.)

    def test_reproduction_stops_on_real_statistic_discrepancy(self):
        inputs = fixture();pack,*_ = saved_fixture(inputs)
        db = cg.evaluate_center(inputs,cg.DB);db["group_details"][0]["Wald_statistic"] += 1.
        self.assertFalse(cg.compare_saved(db,pack["evaluations"]["M2-HFD-db"])["passed"])

    def test_exact_index_mapping_point_center_truth_mask_covariance(self):
        inputs = fixture();pack,summary,uq,checks = saved_fixture(inputs)
        restored = cg.extract_inputs(pack,summary,uq,checks)
        for key in ("point","center","truth","mask","covariance","alpha"):
            self.assertTrue(cg.bitwise_equal(inputs[key],restored[key]),key)
            self.assertFalse(restored[key].flags.writeable)

    def test_covariance_checkpoint_difference_is_rejected(self):
        inputs = fixture();pack,summary,uq,checks = saved_fixture(inputs)
        checks = copy.deepcopy(checks);checks[0]["edge_results"][1]["covariance"][0,0] += .01
        with self.assertRaises(ValueError):cg.extract_inputs(pack,summary,uq,checks)

    def test_shared_covariance_SE_and_widths_are_exact_and_serialize(self):
        inputs = fixture();before = inputs["covariance"].tobytes()
        db,vb = [cg.evaluate_center(inputs,v) for v in cg.VARIANTS]
        result = cg.center_comparison(inputs,db,vb)
        self.assertEqual(before,inputs["covariance"].tobytes())
        for row in result["coefficients"]:
            self.assertEqual(row["SE_DBCENTER"],row["SE_VBCENTER"])
            self.assertEqual(row["interval_width_DBCENTER"],row["interval_width_VBCENTER"])
            self.assertAlmostEqual(row["ci95_lower_DBCENTER"]-row["ci95_lower_VBCENTER"],row["center_shift"],places=14)
        for row in result["edges"]:self.assertEqual(row["covariance_difference_Frobenius"],0.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"inputs.pkl";checkpoint_save(inputs,path,"fixed")
            self.assertTrue(cg.bitwise_equal(checkpoint_load(path,"fixed")["covariance"],inputs["covariance"]))

    def test_invalid_covariance_uses_historical_denominators_and_no_repair(self):
        inputs = fixture();inputs["covariance"][0,1] = np.nan
        db,vb = [cg.evaluate_center(inputs,v) for v in cg.VARIANTS]
        self.assertTrue(cg.compare_saved(db,db)["passed"])
        invalid = next(r for r in db["group_details"] if (r["target"],r["source"]) == (0,1))
        self.assertFalse(invalid["covariance_usable"]);self.assertFalse(invalid["detected_alpha_0p05"])
        self.assertEqual(len(db["group_details"]),6)
        result = cg.center_comparison(inputs,db,vb)
        self.assertEqual(len(result["edges"]),6)
        self.assertLess(result["metrics"][0]["finite_covariance_fraction"],1.)

    def test_wald_decomposition_matches_direct_difference(self):
        inputs = fixture();db,vb = [cg.evaluate_center(inputs,v) for v in cg.VARIANTS]
        for row in cg.center_comparison(inputs,db,vb)["geometry"]:
            self.assertAlmostEqual(row["Wald_change_DB_minus_VB"],row["Wald_cross_term"]+row["Wald_shift_term"],places=12)

    def test_null_transitions_exclude_true_edges_and_keep_zero_classes(self):
        inputs = fixture();db,vb = [cg.evaluate_center(inputs,v) for v in cg.VARIANTS]
        rows = cg.transition_summary(cg.center_comparison(inputs,db,vb)["geometry"])
        per_network = [r for r in rows if r["true_network_id"] == "360100"]
        self.assertEqual(len(per_network),4);self.assertEqual(sum(r["count"] for r in per_network),4)
        self.assertAlmostEqual(sum(r["fraction_of_null_edges"] for r in per_network),1.)

    def test_requires_positive_FPR_reduction_in_all_three_networks(self):
        rows,geometry = development_metrics((.2,.2,.2))
        self.assertEqual(cg.development_decision(rows,geometry)["mechanism_conclusion"],"CENTER_MISMATCH_MATERIALLY_SUPPORTED")
        for effects in ((.4,0,0),(.3,.2,-.01),(.3,.2,0)):
            rows,geometry = development_metrics(effects)
            self.assertEqual(cg.development_decision(rows,geometry)["mechanism_conclusion"],"CENTER_MISMATCH_AMBIGUOUS")

    def test_fixed_materiality_and_TPR_guardrail(self):
        self.assertEqual(cg.RATE_CHANGE,.1);self.assertEqual(cg.RELATIVE_CHANGE,.25)
        rows,geometry = development_metrics(tpr_change=-.11)
        decision = cg.development_decision(rows,geometry)
        self.assertEqual(decision["mechanism_conclusion"],"CENTER_MISMATCH_MATERIALLY_SUPPORTED")
        self.assertEqual(decision["candidate_conclusion"],"VB_CENTER_NOT_PROMISING")
        self.assertEqual(cg.next_step(decision,{"status":"NOT_RUN_DEVELOPMENT_GATE_FAILED"}),"PROCEED_TO_ESTIMATOR_SCORE_GEOMETRY")

    def test_raw_metric_relative_change_not_relative_target_distance(self):
        rows,geometry = development_metrics(zsd=1.1,d2=5.5)
        # Infinite relative change in distance from perfect calibration would
        # reject these, but the user selected raw relative changes (10%).
        decision = cg.development_decision(rows,geometry)
        self.assertFalse(any(decision["active_calibration_deterioration"].values()))
        rows,geometry = development_metrics(zsd=1.3)
        self.assertTrue(cg.development_decision(rows,geometry)["active_calibration_deterioration"]["active_zSD"])

    def test_below_materiality_without_systematic_pattern_not_supported(self):
        rows,geometry = development_metrics((0,0,0))
        decision = cg.development_decision(rows,geometry)
        self.assertEqual(decision["mechanism_conclusion"],"CENTER_MISMATCH_NOT_MATERIALLY_SUPPORTED")
        self.assertEqual(cg.next_step(decision,{}),"PROCEED_TO_36EB_LOCAL_NUISANCE_SCOPE")

    def test_no_duplicate_network_edge_rows(self):
        from src.stats.center_geometry_workflow import check_unique
        inputs = fixture();db,vb = [cg.evaluate_center(inputs,v) for v in cg.VARIANTS]
        result = cg.center_comparison(inputs,db,vb);check_unique([result])
        with self.assertRaises(AssertionError):check_unique([result,result])

    def test_runtime_guard_blocks_fitting_filtering_FFBS_Louis_HFD_and_aliases(self):
        from src.stats.edge_uq_validation import smooth_at
        from src.stats.observed_information_fd import row_information
        from src.stats.edge_orthogonal_uq import joint_ffbs_cached,local_louis_information
        for function,args in ((smooth_at,(None,)),(row_information,(None,0,.0001)),
                              (joint_ffbs_cached,(None,None,1,1)),(local_louis_information,(None,None))):
            with self.assertRaisesRegex(RuntimeError,"36EA forbids"):
                with prohibit_expensive_computations():function(*args)
        # Detect generic fit and parameter update methods without constructing
        # any model or importing a specific estimator constructor signature.
        self.assertTrue(forbidden_call("G:/repo/src/ssm/model.py","fit"))
        self.assertTrue(forbidden_call("G:/repo/src/ssm/model.py","_update_B"))
        self.assertTrue(forbidden_call("G:/repo/src/ssm/kalman_varx_p.py","kalman_filter_varx_p_companion"))

    def test_runtime_guard_allows_only_saved_array_evaluation(self):
        inputs = fixture()
        with prohibit_expensive_computations() as audit:
            db,vb = [cg.evaluate_center(inputs,v) for v in cg.VARIANTS]
            cg.center_comparison(inputs,db,vb)
        self.assertEqual(audit["blocked_calls"],[])

    def test_sources_read_only_and_confirmation_gate_before_access(self):
        from src.stats import center_geometry_workflow as workflow
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);source = root/'historical.pkl';source.write_bytes(b'unchanged')
            hashes = workflow.fingerprints([source])
            own = root/'36ea';own.mkdir()
            result = workflow.verify_sources({"protected_inputs":hashes},own)
            self.assertTrue(result['all_protected_inputs_unchanged'])
            self.assertEqual(source.read_bytes(),b'unchanged')
            source.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):workflow.verify_sources({"protected_inputs":hashes},own)

    def exercise_confirmation_gate(self,promising):
        from src.stats import center_geometry_workflow as workflow
        events = []
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory);out = base/'36ea'
            historical = base/'old_result.pkl';historical.write_bytes(b'keep exact historical bytes')
            before = historical.read_bytes()
            config = {'results_directory':str(out),'sources':[{'true_network_id':n} for n in workflow.DEVELOPMENT+workflow.CONFIRMATION],
                      'protected_inputs':workflow.fingerprints([historical])}
            candidate = 'VB_CENTER_PROMISING' if promising else 'VB_CENTER_NOT_PROMISING'
            decision = {'candidate_conclusion':candidate,'mechanism_conclusion':'CENTER_MISMATCH_MATERIALLY_SUPPORTED'}
            def load(source,*args):
                n = source['true_network_id'];events.append(('load',n))
                if n in workflow.CONFIRMATION:
                    self.assertEqual(json.loads((out/'development_decision.json').read_text())['candidate_conclusion'],'VB_CENTER_PROMISING')
                inp = fixture();inp['meta']={'true_network_id':n,'split':'development' if n in workflow.DEVELOPMENT else 'confirmation'}
                return {'inputs':inp,'db':cg.evaluate_center(inp,cg.DB),'reproduction':{'passed':True}}
            def report(root,*args):
                (root/'execution_report.md').write_text('RUNTIME_PLACEHOLDER\nMANUAL_REVIEW_REQUIRED\n')
            with patch.object(workflow,'configuration',return_value=config), \
                 patch.object(workflow,'verify_tests',return_value={'passed':True,'tests_run':1}), \
                 patch.object(workflow,'load_reproduction',side_effect=load), \
                 patch.object(workflow,'source_manifest',return_value=[]), \
                 patch.object(workflow,'development_decision',return_value=decision), \
                 patch.object(workflow,'confirmation_decision',return_value={'status':'CENTER_MISMATCH_NOT_CONFIRMED'}), \
                 patch.object(workflow,'next_step',return_value='MANUAL_REVIEW_REQUIRED'), \
                 patch('src.stats.center_geometry_reporting.finish',side_effect=report):
                workflow.run()
            expected = workflow.DEVELOPMENT+workflow.CONFIRMATION if promising else workflow.DEVELOPMENT
            self.assertEqual([n for kind,n in events],list(expected))
            self.assertEqual(historical.read_bytes(),before)
            self.assertNotIn(360107,[n for kind,n in events])

    def test_failed_development_never_loads_confirmation(self):
        self.exercise_confirmation_gate(False)

    def test_passed_development_is_frozen_before_loading_confirmation(self):
        self.exercise_confirmation_gate(True)

    def test_confirmation_pairing_excludes_360107_and_bootstrap_is_network_level(self):
        rows,_ = development_metrics()
        confirmed = []
        for r in rows[:4]:
            row = dict(r);row['split']='confirmation';row['true_network_id']={360100:360106,360101:360108}[r['true_network_id']]
            confirmed.append(row)
        self.assertEqual(cg.confirmation_decision(confirmed)['status'],'CENTER_MISMATCH_CONFIRMED')
        confirmed[0]['true_network_id']=360107
        with self.assertRaises(ValueError):cg.confirmation_decision(confirmed)
        bootstrap=paired_network_bootstrap([.1,.2],[.3,.4],'FPR',5000,360099)
        self.assertEqual(bootstrap['n_networks'],2);self.assertEqual(bootstrap['n_resamples'],5000)


if __name__ == '__main__':unittest.main()
