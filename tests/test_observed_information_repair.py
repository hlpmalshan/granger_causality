"""36D numerical and frozen-history safeguards; no production fits are run."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from src.stats.edge_uq_validation import small_score_case, smooth_at
from src.stats.edge_orthogonal_uq import fisher_row_moments, hac_meat
from src.stats.observed_information_fd import (EPSILONS, row_information, certify_information,
    direction_audit, profile_information, profile_sandwich, cached, likelihood_at)
from src.stats.observed_information_workflow import bq_model
from src.utils.edge_uq_experiment_support import (load_pickle, initialize_directory,
    checkpoint_save, checkpoint_load)


class ObservedInformationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = small_score_case(p=5,T=55)
        cls.posterior = smooth_at(cls.data)
        cls.moments = fisher_row_moments(cls.posterior,cls.data["u"],cls.data["A"],cls.data["B"],cls.data["Q"])
        cls.estimates = {eps:row_information(cls.data,1,eps) for eps in EPSILONS}
        cls.fixture_path = Path("results/experiment_36a_scalable_edge_uq/verified_smoke/artifacts/network_360100.pkl")

    def test_score_Jacobian_independent_likelihood_curvature(self):
        group = np.arange(5)*3
        curvature,gradient = direction_audit(self.data,1,group,self.estimates,self.moments["scores"][1,:,:15].sum(axis=0))
        self.assertTrue(all(r["stable_curvature"] for r in curvature))
        self.assertTrue(all(r["stable_gradient"] for r in gradient))
        self.assertEqual({r["direction"] for r in curvature},
            {"lag_1","lag_2","lag_3","lag_4","lag_5","narrow","wide","random_0","random_1","random_2"})

    def test_information_symmetry_and_adjacent_epsilon_certification(self):
        diagnostic = certify_information(self.estimates)
        self.assertTrue(diagnostic["valid"],diagnostic)
        self.assertLess(diagnostic["asymmetry_relative"],1e-5)

    def test_structural_asymmetry_is_rejected(self):
        estimates = copy.deepcopy(self.estimates)
        for value in estimates.values():
            value["raw"][0,1] += 100.
        self.assertFalse(certify_information(estimates)["valid"])

    def test_filter_likelihood_equals_canonical_smoother_likelihood(self):
        self.assertAlmostEqual(likelihood_at(self.data,self.data["A"]),self.posterior["log_likelihood"],places=10)

    def test_profile_schur_matches_block_solve_identity(self):
        rng = np.random.default_rng(364)
        a = rng.normal(size=(15,15)); h = a @ a.T+np.eye(15)
        group = np.arange(5)*3
        profile,_,_ = profile_information(h,group)
        inverse_block = np.linalg.solve(h,np.eye(15))[np.ix_(group,group)]
        np.testing.assert_allclose(np.linalg.solve(profile,np.eye(5)),inverse_block,rtol=1e-12,atol=1e-12)

    def test_profile_scores_and_HAC_sandwich_congruence(self):
        rng = np.random.default_rng(365)
        a = rng.normal(size=(15,15)); h = a @ a.T+np.eye(15)
        scores = rng.normal(size=(90,15)); group = np.arange(5)*3
        edge = profile_sandwich(scores,h,group)
        influence = np.linalg.solve(h,np.eye(15))[group]
        expected_scores = scores @ (edge["profile"] @ influence).T
        np.testing.assert_allclose(edge["effective_scores"],expected_scores,rtol=1e-12,atol=1e-12)
        expected = influence @ hac_meat(scores,10) @ influence.T
        np.testing.assert_allclose(edge["covariance"],expected,rtol=1e-12,atol=1e-12)
        self.assertEqual(edge["meat"].shape,(5,5))
        np.testing.assert_array_equal(edge["meat"],edge["meat"].T)
        self.assertGreaterEqual(np.linalg.eigvalsh(edge["covariance"])[0],-1e-12)

    def test_singular_nuisance_fails_without_ridge(self):
        h = np.eye(15); h[-1,-1] = 0.
        with self.assertRaises(np.linalg.LinAlgError):
            profile_information(h,np.arange(5))

    def test_positive_covariance_eigenvalues_are_not_floored(self):
        rng = np.random.default_rng(366)
        scores = rng.normal(size=(50,5))*np.array([1e-9,1.,1.,1.,1.])
        # Embed target in a six-dimensional local block, with one nuisance.
        edge = profile_sandwich(np.column_stack([scores,np.zeros(50)]),np.eye(6),np.arange(5),0)
        self.assertGreater(edge["covariance"][0,0],0.)
        self.assertLess(edge["covariance"][0,0],1e-14)
        self.assertEqual(edge["roundoff_clipped"],0)

    def test_exact_historical_M2A_saved_fixture(self):
        from src.stats.meg_leadfield_qualification import local_uq
        saved = load_pickle(self.fixture_path)["value"]
        config = json.loads((self.fixture_path.parents[1]/"experiment_config.json").read_text())
        old_A = np.asarray(saved["model"].A_mean_matrices_).copy()
        result = local_uq(saved["model"],saved["data"],config,360100,saved["meta"])
        for method in ("M0-VB","M1-Louis","M2-A","M2-A-db"):
            for field in ("covariance","center"):
                np.testing.assert_allclose(result["methods"][method][field],saved["methods"][method][field],rtol=2e-10,atol=1e-10)
        np.testing.assert_array_equal(old_A,saved["model"].A_mean_matrices_)

    def bq_fixture(self, branch):
        fixture = load_pickle(self.fixture_path)["value"]
        config = json.loads((self.fixture_path.parents[1]/"experiment_config.json").read_text())
        from src.stats.observed_information_workflow import BRANCHES
        model = bq_model({"base_estimator_configuration":config,"BQ_branches":BRANCHES},fixture["data"],360100,branch)
        return fixture,model

    def test_exact_historical_B_ridge_reuse(self):
        from src.ssm.vb_ard_varx_ssm_b_controls import HybridVBARDVARXSSMKnownCWithBControls as Historical
        fixture,model = self.bq_fixture("BQ-BRIDGE")
        self.assertIs(type(model)._update_B,Historical._update_B)
        self.assertEqual(model.effective_B_ridge,1.)
        model._beta_means_ = fixture["model"]._pack_A()
        reference = copy.deepcopy(fixture["model"])
        reference.B_update_mode = "ridge"; reference.B_ridge_lambda = 1.
        Historical._update_B(reference,fixture["model"].smooth_result_,fixture["data"]["u"])
        model._update_B(fixture["model"].smooth_result_,fixture["data"]["u"])
        np.testing.assert_array_equal(model.B_matrices,reference.B_matrices)

    def test_secondary_base_constructor_matches_canonical_cold_fit(self):
        from experiments.experiment_36a_scalable_edge_uq import fit_model
        from src.stats.observed_information_workflow import BRANCHES
        fixture = load_pickle(self.fixture_path)["value"]
        config = json.loads((self.fixture_path.parents[1]/"experiment_config.json").read_text())
        expected = fit_model(config,fixture["data"],360600,max_iter=2)
        actual = bq_model({"base_estimator_configuration":config,"BQ_branches":BRANCHES},
            fixture["data"],360100,"BQ-BASE",max_iter=2).fit(fixture["data"]["y"],fixture["data"]["u"])
        for name in ("A_mean_matrices_","B_matrices","Q","objective_history_"):
            np.testing.assert_array_equal(getattr(actual,name),getattr(expected,name))

    def test_exact_historical_Q_shrinkage_target_damping_and_A_uncertainty(self):
        from src.ssm.vb_ard_varx_ssm_bq_controls import HybridVBARDVARXSSMKnownCWithBQControls as Historical
        fixture,model = self.bq_fixture("BQ-QSTRONG")
        reference = copy.deepcopy(fixture["model"])
        reference.Q_shrinkage_rho = .5
        self.assertIs(type(model)._stabilize_Q_candidate,Historical._stabilize_Q_candidate)
        self.assertIs(type(model)._Q_candidate,Historical._Q_candidate)
        self.assertTrue(model.include_A_posterior_uncertainty_in_Q)
        self.assertEqual(model.Q_update_damping,.5)
        for name in ("_beta_means_","A_row_covariances_","B_matrices","Q"):
            setattr(model,name,copy.deepcopy(getattr(reference,name)))
        expected = reference._update_Q(reference.smooth_result_,fixture["data"]["u"])
        actual = model._update_Q(reference.smooth_result_,fixture["data"]["u"])
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a,b)

    def test_no_mutation_C_R_truth_or_point_arrays(self):
        before = {k:v.copy() for k,v in self.data.items()}
        row_information(self.data,1,1e-4)
        for key in before:
            np.testing.assert_array_equal(before[key],self.data[key])

    def test_resume_does_not_repeat_completed_directions_and_rejects_config_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root,digest = initialize_directory({"results_directory":folder,"epsilon":1e-4,"C_hash":"frozen"})
            with patch("src.stats.observed_information_fd.row_column",wraps=__import__(
                    "src.stats.observed_information_fd",fromlist=["row_column"]).row_column) as calculate:
                first = row_information(self.data,1,1e-4,root/"checkpoints/row",digest)
                second = row_information(self.data,1,1e-4,root/"checkpoints/row",digest)
                self.assertEqual(calculate.call_count,15)
                np.testing.assert_array_equal(first["raw"],second["raw"])
            with self.assertRaises(ValueError):
                initialize_directory({"results_directory":folder,"epsilon":3e-5,"C_hash":"frozen"})
            with self.assertRaises(ValueError):
                checkpoint_load(root/"checkpoints/row/eps_0.0001_column_0.pkl","wrong_digest")

    def test_stop_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); checkpoint_save({"complete":True},root/"saved.pkl","test")
            (root/"STOP").touch()
            with self.assertRaises(InterruptedError):
                cached(root/"saved.pkl","test",lambda:None,root)
            self.assertTrue(checkpoint_load(root/"saved.pkl","test")["complete"])

    def test_complete_local_row_and_profile_likelihood_audit(self):
        from types import SimpleNamespace
        from src.stats.observed_information_workflow import calculate_row
        model = SimpleNamespace(na=5,n_states=3,A_mean_matrices_=self.data["A"],B_matrices=self.data["B"],Q=self.data["Q"])
        bundle = {"data":{**self.data,"mask":np.any(self.data["A"] != 0,axis=0)},
            "model":model,"meta":{"true_network_id":360400,"split":"development","branch":"PRIMARY"}}
        old = {"scores":self.moments["scores"],"information":self.moments["complete_information"]}
        with tempfile.TemporaryDirectory() as folder:
            row = calculate_row(bundle,old,1,Path(folder),"test","PRIMARY",[0])
            self.assertTrue(row["validation"]["valid"],row["validation"])
            self.assertTrue(any(r.get("profile_tangent") for r in row["curvature"]))
            self.assertEqual(len(row["edge_results"]),3)
            self.assertTrue(all(r["status"] == "success" for r in row["profiles"]))
            self.assertTrue((Path(folder)/"checkpoints/PRIMARY/network_360400/row_1/row_result.pkl").exists())

    def test_reporting_and_all_plots_from_saved_CSVs(self):
        from src.stats.observed_information_workflow import evaluate_bundle, BRANCHES
        from src.stats.meg_leadfield_qualification import summarize_bundle
        from src.stats.observed_information_reporting import finish
        fixture = load_pickle(self.fixture_path)["value"]
        fixture["meta"] = {**fixture["meta"],"split":"development","branch":"PRIMARY"}
        m = fixture["model"].n_states
        rows = [{"target":i,"edge_results":{j:{"covariance":fixture["methods"]["M2-A"]["covariance"][i,j]}
                 for j in range(m)}} for i in range(m)]
        pack = evaluate_bundle(fixture,rows)
        np.testing.assert_array_equal(pack["center"],fixture["methods"]["M2-A-db"]["center"])
        np.testing.assert_array_equal(pack["point"],fixture["model"].A_mean_matrices_)
        pack.update(meta=fixture["meta"],rows=[],base_runtime=[],old_runtime={"operation":"old_Louis_50","wall_seconds":0.},
                    baseline_summary=summarize_bundle(fixture,"PRIMARY"))
        config = {"sources":[{"usable":True,"true_network_id":360100}],"BQ_branches":BRANCHES,
                  "development_network_ids":[360100],"secondary_panel_network_ids":[360100],"network_bootstrap_resamples":5000}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            finish(root,config,[pack],[],[],status="primary_completed")
            self.assertEqual(len(list((root/"plots").glob("*.png"))),15)
            for name in ("score_gradient_validation","observed_information_validation","marginal_uq_comparison",
                "group_calibration_summary","edge_detection_summary","covariance_eigendirection_summary",
                "BQ_ablation_summary","B_recovery_summary","Q_recovery_summary","parameter_recovery_summary",
                "runtime_summary","decision_summary"):
                self.assertTrue((root/(name+".csv")).is_file(),name)
            import pandas as pd
            decision = pd.read_csv(root/"decision_summary.csv").iloc[0]
            self.assertFalse(decision.HFD_method_qualified)
            self.assertTrue(np.isnan(decision.B_regularization_helpful))

    def test_failed_development_numerical_gate_prevents_full_network_and_BQ_work(self):
        from src.stats.observed_information_workflow import run
        with tempfile.TemporaryDirectory() as folder:
            config = {"results_directory":folder,"sources":[{"true_network_id":360100,"usable":True}]}
            with patch("src.stats.observed_information_workflow.verify_implementation",return_value={"passed":True,"tests_run":1}), \
                 patch("src.stats.observed_information_workflow.primary_network",return_value=[{"validation":{"valid":False}}]) as primary, \
                 patch("src.stats.observed_information_workflow.secondary_network") as secondary, \
                 patch("src.stats.observed_information_reporting.finish"):
                run(config)
                self.assertEqual(primary.call_count,1)
                self.assertTrue(primary.call_args.kwargs["audit_only"])
                secondary.assert_not_called()
                self.assertFalse((Path(folder)/"_COMPLETED.json").exists())
                self.assertTrue((Path(folder)/"_STOPPED.json").exists())

    def test_BQ_candidate_rejects_improved_parameters_with_damaged_HFD_calibration(self):
        from src.stats.observed_information_workflow import BRANCHES
        from src.stats.observed_information_reporting import decisions
        config = {"sources":[{"usable":True,"true_network_id":n} for n in range(5)],
            "BQ_branches":BRANCHES,"development_network_ids":[360100,360101,360102],
            "secondary_panel_network_ids":[360100,360101]}
        secondary = []
        for branch in BRANCHES:
            for n in config["development_network_ids"]:
                metric = {"covariance_estimator":"M2-HFD-db","active_D2":8.,"zero_FPR":.05,"TPR":.6,
                    "active_marginal_coverage":.92,"active_group_coverage":.8,"active_zSD":1.1}
                record = {"branch":branch,"converged":True,"B_relative_error":.5 if branch in ("BQ-BRIDGE","BQ-BOTH") else 1.,
                    "Q_relative_error":.5 if branch in ("BQ-QSTRONG","BQ-BOTH") else 1.,
                    "active_RMSE":.1,"A_offdiag_relative_frobenius_error":.5,"smoothed_state_correlation":.95,
                    "AUPRC":.7,"smoothed_state_MSE":.1,"relative_spectral_score_error":.2,"spectral_AUPRC":.7}
                secondary.append({"recovery":record,"panel":{"metrics":[metric]} if n != 360102 else None})
        result = decisions(config,[],secondary,[],"secondary_in_progress",[])
        self.assertTrue(result["B_regularization_helpful"])
        self.assertEqual(result["recommended_BQ_configuration_next_experiment"],"BQ-BOTH")
        for s in secondary:
            if s["recovery"]["branch"] == "BQ-BRIDGE" and s["panel"]:
                s["panel"]["metrics"][0]["active_group_coverage"] = .3
        result = decisions(config,[],secondary,[],"secondary_in_progress",[])
        self.assertFalse(result["B_regularization_helpful"])
        self.assertIsNone(result["HFD_method_qualified"])

    def test_live_progress_updates_same_terminal_line(self):
        from src.utils.experiment_live_progress import Progress
        class Terminal(io.StringIO):
            def isatty(self):
                return True
        stream = Terminal()
        with Progress("36D test",3,stream=stream,heartbeat=False) as progress:
            progress.update(); progress.update(); progress.update()
        text = stream.getvalue()
        self.assertEqual(text.count("\n"),1)
        self.assertIn("elapsed",text)
        self.assertIn("ETA",text)


if __name__ == "__main__":
    unittest.main()
