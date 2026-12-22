"""Meaningful numerical/scientific checks, runnable with stdlib unittest."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.stats.edge_orthogonal_uq import (
    all_edge_sandwich, complete_row_scores, fisher_row_moments, hac_meat,
    joint_ffbs_cached, orthogonal_edge, simulate_bootstrap_batch)
from src.stats.edge_uq_validation import (direct_regression_validation, small_score_case,
                                         smooth_at, validate_fisher_scores)
from src.stats.edge_uq_reporting import paired_network_bootstrap
from src.utils.edge_uq_experiment_support import (
    atomic_json, checkpoint_load, checkpoint_save, configuration_digest,
    initialize_directory, remove_restart_checkpoints)
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data


class EdgeOrthogonalUQTests(unittest.TestCase):
    def test_fisher_scores_match_observed_likelihood_A_B_logQ(self):
        rows, passed = validate_fisher_scores()
        self.assertTrue(passed)
        self.assertEqual({r["parameter_block"] for r in rows}, {"A", "B", "logQ"})
        self.assertTrue(all(r["stable_epsilon_region"] for r in rows))
        self.assertLess(max(r["relative_gradient_error"] for r in rows), 1e-4)

    def test_known_state_one_step_is_OLS_and_HC0_is_robust_covariance(self):
        rows, passed = direct_regression_validation()
        self.assertTrue(passed)
        self.assertLess(rows[0]["robust_covariance_relative_error"], 1e-10)

    def test_amortized_row_solve_matches_explicit_schur_each_scope(self):
        rng = np.random.default_rng(27)
        m, p, d_B = 3, 2, 2
        z = rng.normal(size=(9, 9)); information = z.T @ z+2*np.eye(9)
        scores = rng.normal(size=(180, 9)); beta = rng.normal(size=6)
        for scope, n in (("A", 6), ("AB", 8), ("ABQ", 9)):
            result, diagnostics, _, _ = all_edge_sandwich(
                np.broadcast_to(scores, (m, *scores.shape)),
                np.broadcast_to(information, (m, 9, 9)),
                np.broadcast_to(beta, (m, 6)), p, m, d_B, scope, (0, 10))
            for j in range(m):
                columns = np.arange(p)*m+j
                expected = orthogonal_edge(scores[:, :n], information[:n, :n], columns, beta[columns], 10)
                actual = result[0, j, 10]
                np.testing.assert_allclose(actual["covariance"], expected["covariance"], rtol=1e-11, atol=1e-12)
                np.testing.assert_allclose(actual["debiased_center"], expected["debiased_center"], rtol=1e-11, atol=1e-12)
                np.testing.assert_allclose(actual["effective_information"], expected["effective_information"], rtol=1e-11, atol=1e-12)
            self.assertTrue(all(r["bread_floored_eigenvalues"] == 0 for r in diagnostics))

    def test_bartlett_meat_matches_literal_formula_and_is_PSD(self):
        s = np.random.default_rng(99).normal(size=(200, 5))
        for L in (0, 5, 10, 20):
            expected = sum(np.outer(row, row) for row in s)
            for h in range(1, L+1):
                gamma = sum(np.outer(s[t], s[t-h]) for t in range(h, len(s)))
                expected += (1-h/(L+1))*(gamma+gamma.T)
            np.testing.assert_allclose(hac_meat(s, L), expected, rtol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(hac_meat(s, L))[0], 0)

    def test_joint_FFBS_complete_score_means_match_exact_fisher_scores(self):
        data = small_score_case(p=2, T=35)
        sm = smooth_at(data)
        from src.ssm.ssm_varx_p_simulator import build_var_companion_matrix
        draws, _ = joint_ffbs_cached(sm, build_var_companion_matrix(data["A"]), 6000, 100)
        complete = complete_row_scores(draws, data["u"], data["A"], data["B"], data["Q"])
        analytic = fisher_row_moments(sm, data["u"], data["A"], data["B"], data["Q"])["scores"].sum(axis=1)
        errors = (complete.mean(axis=1)-analytic)/(complete.std(axis=1, ddof=1)/np.sqrt(len(draws)))
        self.assertLess(np.max(abs(errors)), 4.5)
        empirical = draws[:, 12, :].mean(axis=0)
        np.testing.assert_allclose(empirical, sm["smoother"]["x_smooth"][12], atol=.045)

    def test_bootstrap_batch_matches_canonical_simulation_and_seed_order(self):
        data = small_score_case(T=30)
        args = [data[k] for k in ("A", "B", "Q", "C", "R", "u")]
        result = simulate_bootstrap_batch(*args, [4, 7])
        swapped = simulate_bootstrap_batch(*args, [7, 4])
        for k, seed in enumerate((4, 7)):
            ref = generate_ssm_varx_p_data(data["A"], data["B"], data["u"], data["Q"], data["R"],
                                          C=data["C"], random_seed=seed)
            np.testing.assert_allclose(result["x"][k], ref["x"], atol=1e-14)
            np.testing.assert_allclose(result["y"][k], ref["y"], atol=1e-14)
        np.testing.assert_array_equal(result["y"], swapped["y"][::-1])

    def test_checkpoint_numeric_mismatch_and_worker_change(self):
        test_root = Path("results/experiment_36a_scalable_edge_uq")
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as name:
            self.assertEqual(Path(name).resolve().parent, test_root.resolve())
            cfg = {"p": 5, "workers": 2, "B_boot": 64, "results_directory": name}
            _, digest = initialize_directory(cfg)
            path = Path(name)/"checkpoints"/"test.pkl"
            checkpoint_save({"seed": 360100}, path, digest)
            self.assertEqual(checkpoint_load(path, digest), {"seed": 360100})
            initialize_directory({**cfg, "workers": 4})
            with self.assertRaises(ValueError):
                initialize_directory({**cfg, "B_boot": 63})
            with self.assertRaises(ValueError):
                checkpoint_load(path, "incompatible")

    def test_completed_checkpoint_cleanup_handles_Windows_readonly_directories(self):
        import stat
        test_root = Path("results/experiment_36a_scalable_edge_uq")
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as name:
            self.assertEqual(Path(name).resolve().parent, test_root.resolve())
            output = Path(name); directory = output/"checkpoints"/"network"
            directory.mkdir(parents=True)
            checkpoint_save({"seed": 360100}, directory/"base.pkl", "test")
            with self.assertRaises(ValueError):
                remove_restart_checkpoints(output)
            atomic_json({"status": "all_outputs_saved"}, output/"_COMPLETED.json")
            if os.name == "nt":
                os.chmod(directory, stat.S_IREAD)
            remove_restart_checkpoints(output)
            self.assertFalse((output/"checkpoints").exists())

    def test_production_directory_can_be_initialized_after_child_smoke_runs(self):
        test_root = Path("results/experiment_36a_scalable_edge_uq")
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as name:
            self.assertEqual(Path(name).resolve().parent, test_root.resolve())
            child = Path(name)/"smoke_test"
            child.mkdir()
            atomic_json({"smoke_test": True}, child/"experiment_config.json")
            initialize_directory({"results_directory": name, "p": 5, "smoke_test": False})

    def test_singular_bread_is_reported_without_artificial_regularization(self):
        scores = np.ones((2, 40, 7)); h = np.zeros((2, 7, 7))
        result, diagnostics, _, _ = all_edge_sandwich(scores, h, np.zeros((2, 4)), 2, 2, 2, "ABQ", (10,))
        self.assertTrue(all(r["row_solve_status"].startswith("failed") for r in diagnostics))
        self.assertTrue(all(r["bread_floored_eigenvalues"] == 0 for r in diagnostics))
        self.assertTrue(all(np.isnan(v["covariance"]).all() for v in result.values()))

    def test_nonsingular_negative_curvature_is_not_silently_floored(self):
        rng = np.random.default_rng(8)
        scores = rng.normal(size=(2, 50, 7))
        h = np.broadcast_to(np.diag([-1., 2., 3., 4., 5., 6., 7.]), (2, 7, 7))
        result, diagnostics, _, _ = all_edge_sandwich(scores, h, np.zeros((2, 4)), 2, 2, 2, "ABQ", (10,))
        self.assertTrue(all(r["row_solve_status"].startswith("success") for r in diagnostics))
        self.assertTrue(all(r["bread_floored_eigenvalues"] == 0 for r in diagnostics))
        reference = orthogonal_edge(scores[0], h[0], [0, 2], np.zeros(2), 10)
        np.testing.assert_allclose(result[0, 0, 10]["covariance"], reference["covariance"], rtol=1e-12)

    def test_development_gate_checks_singular_failures_not_eigenvalue_sign(self):
        import pandas as pd
        from src.stats.edge_uq_reporting import choose_development_scope
        calibration, groups, detection, bread = [], [], [], []
        for scope in ("A", "AB", "ABQ"):
            for network in range(6):
                base = {"split": "development", "true_network_id": network}
                bread.append({**base, "scope": scope, "row_minimum_eigenvalue": -1.,
                    "row_numerical_rank": 7, "row_dimension": 7,
                    "row_solve_status": "success_raw_information"})
                for suffix in ("", "-db"):
                    meta = {**base, "covariance_estimator": "M2-"+scope+suffix}
                    calibration.append({**meta, "coefficient_type": "offdiag_nonzero",
                        "coverage_95": .9, "SD_z": 1., "finite_covariance_fraction": 1.})
                    for kind in ("true_edge_group", "false_edge_group"):
                        groups.append({**meta, "edge_group_type": kind, "group_coverage_95": .95,
                            "mean_mahalanobis_D2": 5., "PSD_covariance_fraction": 1.})
                    detection.append({**meta, "fpr": .05, "finite_covariance_fraction": 1.})
        selected, records, passed = choose_development_scope(pd.DataFrame(calibration), pd.DataFrame(groups),
            pd.DataFrame(detection), {"primary_HAC_bandwidth": 10, "network_bootstrap_resamples": 5000}, pd.DataFrame(bread))
        self.assertEqual(selected, "A")
        self.assertTrue(passed)
        self.assertTrue(all(r["raw_indefinite_bread_fraction"] == 1 for r in records))

    def test_unconverged_base_checkpoint_is_preserved_and_UQ_is_not_run(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import experiments.experiment_36a_scalable_edge_uq as experiment
        test_root = Path("results/experiment_36a_scalable_edge_uq")
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as name:
            self.assertEqual(Path(name).resolve().parent, test_root.resolve())
            cfg = experiment.configuration(argparse.Namespace(smoke=True, validate_only=False,
                lag_extension="repeat_lag2_range", output_label="test"))
            cfg["results_directory"] = name
            _, digest = initialize_directory(cfg)
            with patch.object(experiment, "fit_model", return_value=SimpleNamespace(
                    converged_=False, n_iter_=cfg["VB_MAX_ITER"])), \
                 patch.object(experiment, "fisher_row_moments") as score:
                with self.assertRaisesRegex(RuntimeError, "no UQ run at an unconverged model"):
                    experiment.network_work(cfg, digest, 360100, "development", ["A"])
                score.assert_not_called()
            self.assertTrue((Path(name)/"checkpoints"/"network_360100"/"base.pkl").exists())

    def test_complete_information_is_fixed_posterior_score_derivative(self):
        data = small_score_case(T=40)
        sm = smooth_at(data)
        moments = fisher_row_moments(sm, data["u"], data["A"], data["B"], data["Q"])
        target, p, m, eps = 1, 5, 3, 1e-5
        for block, lag, source, column in (("A", 4, 0, 12), ("B", 0, 1, p*m+1), ("Q", 0, 0, p*m+6)):
            score = []
            for sign in (1, -1):
                a, b, q = [data[k].copy() for k in ("A", "B", "Q")]
                if block == "A":
                    a[lag, target, source] += sign*eps
                elif block == "B":
                    b[lag, target, source] += sign*eps
                else:
                    q[target, target] *= np.exp(sign*eps)
                score.append(fisher_row_moments(sm, data["u"], a, b, q)["scores"][target].sum(axis=0))
            derivative = -(score[0]-score[1])/(2*eps)
            np.testing.assert_allclose(derivative, moments["complete_information"][target, :, column], rtol=1e-8, atol=1e-8)

    def test_network_bootstrap_uses_paired_network_differences(self):
        a = np.arange(6.)+.2; b = np.arange(6.)
        row = paired_network_bootstrap(a, b, "coverage")
        self.assertEqual(row["n_networks"], 6)
        np.testing.assert_allclose([row["paired_mean_difference"], row["mean_CI95_lower"], row["mean_CI95_upper"]], .2)

    def test_p5_support_matches_historical_first_two_lags(self):
        from experiments.experiment_36a_scalable_edge_uq import generalized_network
        # Literal canonical draws, independent of historical modules' globals.
        m, seed = 20, 360100
        rng = np.random.default_rng(seed); original = np.zeros((2, m, m))
        original[0] += np.diag(rng.uniform(.25, .45, m))
        original[1] += np.diag(rng.uniform(-.12, -.04, m))
        pairs = [(s, t) for s in range(m) for t in range(m) if s != t]
        for index in rng.choice(len(pairs), round(.05*m*(m-1)), replace=False):
            s, t = pairs[index]; sign = rng.choice((-1., 1.))
            original[0, t, s] = sign*rng.uniform(.08, .16)
            original[1, t, s] = sign*rng.uniform(.03, .09)
        for rule in ("repeat_lag2_range", "geometric_half"):
            A, mask, diag = generalized_network(m, seed, 5, rule)
            np.testing.assert_array_equal(A[:2], original)
            self.assertEqual(int(mask.sum()), 19)
            for lag in range(5):
                np.testing.assert_array_equal(A[lag] != 0, (original[lag if lag < 2 else 1] != 0)
                                               if lag < 2 else mask)
            if rule == "repeat_lag2_range":
                added = A[2:, mask]
                self.assertTrue(np.all(np.abs(added) >= .03))
                self.assertTrue(np.all(np.abs(added) <= .09))
                np.testing.assert_array_equal(np.sign(added),
                    np.broadcast_to(np.sign(A[1, mask]), added.shape))
            self.assertLess(diag["spectral_radius"], 1.)


if __name__ == "__main__":
    unittest.main()
