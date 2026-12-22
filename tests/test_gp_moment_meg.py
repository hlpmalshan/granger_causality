"""37C historical equivalence, restricted targets, gating, resume and UI checks."""
from src.utils.gp_moment_environment import configure
configure()
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import weakref
from unittest.mock import patch
import numpy as np
from src.ssm.gp_group_ard import lag_kernel
from src.ssm.gp_ard_smoother_cache import CachedGPGroupARDLatent
from src.ssm.gp_ard_kalman import kalman_smooth_cholesky
from src.ssm.gp_moment_meg import MomentMEG, timed_smoother
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.utils.gp_nonvar_model_checkpoint import load_model, save_model
from src.utils.gp_moment_progress import SingleLineProgress
from src.stats.gp_moment_meg_support import configuration, unit, atomic_json, STAGES
from src.stats.gp_moment_meg_data import screen_sources, c1_data
from src.stats.gp_moment_meg_metrics import gate, paired_bootstrap, production_spectra
from src.stats.gp_moment_meg_jobs import run_job
from src.stats.gp_moment_meg_workflow import Study
from src.stats import gp_moment_meg_reporting as reporting


class QuietProgress:
    def set(self, *args):
        pass


def fixture():
    rng = np.random.default_rng(37001)
    A = np.zeros((5, 3, 3))
    A[0] = .3*np.eye(3)
    A[1] = -.05*np.eye(3)
    A[:, 1, 0] = [.10, .06, .04, .03, .02]
    B = rng.normal(0, .05, (3, 3, 1))
    C = rng.normal(size=(6, 3))
    Q, R = .5*np.eye(3), .6*np.eye(6)
    result = generate_ssm_varx_p_data(A, B, rng.normal(size=(28, 1)), Q, R, C=C, burn_in=5, random_seed=37002)
    mask = np.zeros((3, 3), bool)
    mask[1, 0] = True
    return {"A": A, "B": B, "C": C, "Q": Q, "R": R, "mask": mask,
            **{key: result[key] for key in ("x", "y", "u")}}


def model(data, cls=MomentMEG, kernel=None, maximum=3, sources=None):
    kwargs = {"active_sources": sources} if cls is MomentMEG else {}
    return cls(na=5, nb=3, C=data["C"], B_matrices=data["B"], Q=data["Q"], R=data["R"], kernel=kernel,
        max_iter=maximum, tol_A_change=1e-4, tol_alpha_change=1e-4, tol_objective=1e-4,
        a0=.001, b0=.001, diagonal_prior_precision=1e-4, posterior_jitter=1e-8, **kwargs)


def evaluations(count=9, gain=.12):
    rows = []
    for n in range(count):
        for method in ("IND-MOMENT", "GP-MOMENT"):
            gp = method == "GP-MOMENT"
            row = {"network": n, "replicate": 0, "method": method, "split": "development", "converged": True,
                "active_RMSE": 1-gain if gp else 1., "active_lag_shape_error": 1.,
                "active_spectral_gc_NRMSE": 1., "zero_RMSE": 1.1 if gp else 1.,
                "TPR_at_empirical_FPR_le_0p05": .8, "global_correlation": .9,
                "smoothed_state_MSE": 1., "unstable_raw_final_fit": np.bool_(False), "AUPRC": .2 if gp else .8}
            rows.append({"row": row})
    return rows


class EstimatorTests(unittest.TestCase):
    def test_previous_smoother_cache_is_released_before_the_next_allocation(self):
        data = fixture()
        m = model(data)
        first = m.smooth(data["y"], data["u"], m._initial_A())
        previous = weakref.ref(first["smoother"]["P_smooth"])
        del first
        changed = np.asarray(m._initial_A())
        changed[0, 0, 0] += .001
        original = timed_smoother
        def checked(*args):
            self.assertIsNone(previous())
            return original(*args)
        with patch("src.ssm.gp_moment_meg.timed_smoother", side_effect=checked):
            m.smooth(data["y"], data["u"], changed)

    def test_timed_smoother_reproduces_every_historical_moment(self):
        data = fixture()
        m = model(data)
        m._refresh_companion(m._initial_A())
        args = (data["y"], data["u"], m.F, m.G, m.Q_aug, m.R, m.C_aug, m.nb)
        old, new = kalman_smooth_cholesky(*args), timed_smoother(*args)
        for part in ("filter", "smoother"):
            for key in old[part]:
                np.testing.assert_array_equal(old[part][key], new[part][key])
        self.assertEqual(old["log_likelihood"], new["log_likelihood"])
        self.assertGreater(new["timing"]["filter_seconds"], 0)
        self.assertGreater(new["timing"]["RTS_seconds"], 0)

    def test_full_IND_and_GP_iterations_match_37A(self):
        data = fixture()
        for kernel in (None, lag_kernel(5, 4., .6)):
            old, new = model(data, CachedGPGroupARDLatent, kernel), model(data, kernel=kernel)
            old.fit_latent(data["y"], data["u"])
            new.fit_latent(data["y"], data["u"])
            np.testing.assert_array_equal(old._beta_means_, new._beta_means_)
            np.testing.assert_array_equal(old.alpha_mean_, new.alpha_mean_)
            np.testing.assert_array_equal(old.A_row_covariances_, new.A_row_covariances_)
            for name in ("B_matrices", "Q", "C", "R"):
                np.testing.assert_array_equal(getattr(old, name), getattr(new, name))
            self.assertEqual(old.history_[-1]["observed_log_likelihood"], new.history_[-1]["observed_log_likelihood"])

    def test_restricted_all_sources_matches_the_full_target(self):
        data = fixture()
        sources = np.tile(np.arange(3), (3, 1))
        for kernel in (None, lag_kernel(5, 4., .6)):
            a, b = model(data, kernel=kernel), model(data, kernel=kernel, sources=sources)
            a.fit_latent(data["y"], data["u"])
            b.fit_latent(data["y"], data["u"])
            np.testing.assert_allclose(a._beta_means_, b._beta_means_, rtol=1e-11, atol=1e-13)
            np.testing.assert_allclose(a.alpha_mean_, b.alpha_mean_, rtol=1e-11, atol=1e-13)
            self.assertAlmostEqual(a.history_[-1]["ELBO"], b.history_[-1]["ELBO"], places=9)

    def test_excluded_coefficients_and_covariances_stay_zero(self):
        data = fixture()
        sources = np.array([[0, 2], [1, 0], [2, 1]])
        for kernel in (None, lag_kernel(5, 4., .6)):
            m = model(data, kernel=kernel, sources=sources)
            m.fit_latent(data["y"], data["u"])
            self.assertTrue(np.isfinite(m.history_[-1]["alpha_relative_change"]))
            for target in range(3):
                excluded = [s for s in range(3) if s not in sources[target]]
                for source in excluded:
                    columns = m._source_columns(source)
                    np.testing.assert_array_equal(m._beta_means_[target, columns], 0.)
                    np.testing.assert_array_equal(m.A_row_covariances_[target][columns], 0.)
                    self.assertTrue(np.isnan(m.alpha_mean_[target, source]))

    def test_model_resume_keeps_the_same_numerical_iteration_sequence(self):
        data = fixture()
        for sources in (None, np.array([[0, 2], [1, 0], [2, 1]])):
            full = model(data, kernel=lag_kernel(5, 4., .6), maximum=4, sources=sources)
            full.fit_latent(data["y"], data["u"])
            partial = model(data, kernel=lag_kernel(5, 4., .6), maximum=2, sources=sources)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"iteration.pkl"
                partial.fit_latent(data["y"], data["u"], lambda value: save_model(value, path, "fixture"))
                resumed = load_model(path, "fixture")
                resumed.max_iter = 4
                resumed.fit_latent(data["y"], data["u"])
            np.testing.assert_array_equal(full._beta_means_, resumed._beta_means_)
            np.testing.assert_array_equal(full.alpha_mean_, resumed.alpha_mean_)
            self.assertEqual(len(resumed.history_), 4)


class ScreeningAndGateTests(unittest.TestCase):
    def test_C1_reuses_exact_latent_truth_and_changes_only_observation_noise(self):
        with patch("src.stats.gp_moment_meg_data.generate_ssm_varx_p_data", side_effect=AssertionError("Regenerated C1 trajectory")):
            a, audit = c1_data(370100, 3751000)
            b, _ = c1_data(370100, 3751001)
        for key in ("A", "B", "Q", "R", "C", "u", "x"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["y"], b["y"]))
        self.assertFalse(audit["latent_trajectory_regenerated"])

    def test_screen_is_oracle_free_and_shared(self):
        data = fixture()
        first = screen_sources(data, count=1)
        changed = {**data, "A": np.full_like(data["A"], 999.), "x": np.full_like(data["x"], -999.),
                   "mask": np.roll(data["mask"], 1, axis=0)}
        second = screen_sources(changed, count=1)
        np.testing.assert_array_equal(first["scores"], second["scores"])
        np.testing.assert_array_equal(first["sources"], second["sources"])
        self.assertTrue(all(target in row for target, row in enumerate(first["sources"])))

    def test_all_24_offdiag_sources_and_self_are_retained(self):
        rng = np.random.default_rng(37003)
        m = 26
        mask = np.zeros((m, m), bool)
        mask[1, 0] = True
        data = {"C": rng.normal(size=(30, m)), "R": .6*np.eye(30), "y": rng.normal(size=(40, 30)),
                "B": np.zeros((3, m, 1)), "u": np.zeros((40, 1)), "mask": mask}
        value = screen_sources(data)
        self.assertEqual(value["sources"].shape, (26, 25))
        self.assertEqual(value["maximum_row_dimension"], 125)
        self.assertTrue(np.all(value["retained"].sum(axis=1) == 25))

    def test_alpha_AUPRC_loss_alone_does_not_fail_and_rounded_gate_is_frozen(self):
        result = gate(evaluations(gain=.10152), "C1", configuration(), 9)
        self.assertTrue(result["passed"])
        self.assertLess(result["values"]["alpha_AUPRC_difference"], 0)

    def test_eight_valid_pairs_pass_but_seven_fail(self):
        values = evaluations()
        values[-1]["row"]["converged"] = False
        self.assertTrue(gate(values, "C1", configuration(), 9)["passed"])
        values[-3]["row"]["converged"] = False
        self.assertFalse(gate(values, "C1", configuration(), 9)["passed"])

    def test_spectral_nondegradation_applies_even_with_A_benefit(self):
        values = evaluations(gain=.5)
        for value in values:
            if value["row"]["method"] == "GP-MOMENT":
                value["row"]["active_spectral_gc_NRMSE"] = 1.051
        result = gate(values, "C1", configuration(), 9)
        self.assertFalse(result["passed"])
        self.assertIn("active_RMSE_reduction", result["material_benefits"])

    def test_unstable_invalid_final_fits_are_not_hidden_by_pair_filtering(self):
        values = evaluations()
        values[-1]["row"].update(converged=False, unstable_raw_final_fit=True)
        result = gate(values, "C1", configuration(), 9)
        self.assertFalse(result["checks"]["stability"])

    def test_resource_invalid_pair_is_excluded_but_its_instability_is_counted(self):
        values = evaluations()
        values[-1]["row"].update(valid_for_comparison=False, unstable_raw_final_fit=True)
        result = gate(values, "C1", configuration(), 9)
        self.assertEqual(result["valid_pairs"], 8)
        self.assertEqual(result["counts"]["GP-MOMENT"], 9)
        self.assertFalse(result["checks"]["stability"])

    def test_paired_bootstrap_is_deterministic_and_descriptive(self):
        a = paired_bootstrap(evaluations(), 3759000)
        self.assertEqual(a, paired_bootstrap(evaluations(), 3759000))
        self.assertEqual(a[0]["resamples"], 5000)
        self.assertIn("not posterior", a[0]["interpretation"])

    def test_development_failure_does_not_open_confirmation(self):
        config = configuration()
        with tempfile.TemporaryDirectory() as folder:
            study = Study(folder, config, "fixture", QuietProgress())
            seen = []
            def dataset(stage, split, network, replicate):
                seen.append(network)
                return "data", {}, {"stage": stage, "split": split, "network": network, "replicate": replicate}
            def fit(stage, name, meta, spectrum):
                for value in evaluations(count=1, gain=0.):
                    value["row"].update(meta)
                    study.records["C1"]["evaluations"].append(value)
            with patch.object(study, "dataset", side_effect=dataset), patch.object(study, "fit", side_effect=fit), \
                 patch.object(study, "spectrum", return_value="spectrum"), patch.object(study, "save"), \
                 patch("src.stats.gp_moment_meg_workflow.np.load", return_value=np.vstack((np.eye(20), np.zeros((20, 20))))), \
                 patch("src.stats.gp_moment_meg_workflow.mechanism", return_value=[]):
                self.assertEqual(study.run_c1(), "GP_MOMENT_POINT_GAIN_FAILS_REALISTIC_MEG")
            self.assertEqual(set(seen), set(config["C1_development"]))

    def test_C2_uses_median_resource_ratios_and_all_screening_limits(self):
        values = evaluations(count=3)
        runtime, screens = [], []
        for n, ratio in enumerate((1.5, 2., 8.)):
            screens.append({"active_total": 100, "active_retained": 100, "active_recall": 1.})
            for method in ("IND-MOMENT", "GP-MOMENT"):
                runtime.append({"network": n, "method": method, "comparison_wall_seconds": ratio if method == "GP-MOMENT" else 1.,
                    "peak_RAM_bytes": 100*ratio if method == "GP-MOMENT" else 100, "resource_status": "WITHIN_CAPS"})
        result = gate(values, "C2", configuration(), 3, runtime, screens)
        self.assertTrue(result["passed"])
        self.assertEqual(result["values"]["median_runtime_ratio"], 2.)
        screens[2].update(active_retained=89, active_recall=.89)
        result = gate(values, "C2", configuration(), 3, runtime, screens)
        self.assertGreater(result["values"]["screening_recall"], .95)
        self.assertFalse(result["checks"]["screening"])

    def test_paired_reductions_use_ratios_of_means(self):
        values = evaluations()
        for e in values:
            row = e["row"]
            base = 1. if row["network"] == 0 else 9.
            row["active_RMSE"] = base if row["method"] == "IND-MOMENT" else (.1 if base == 1 else 8.1)
        result = gate(values, "C1", configuration(), 9)
        self.assertAlmostEqual(result["values"]["active_RMSE_reduction"], 1-(.1+8*8.1)/(1+8*9))

    def test_first_qualified_geometry_is_selected_in_the_frozen_order(self):
        cfg = configuration()
        cfg["geometry_candidates"] = [1, 2, 3, 4]
        with tempfile.TemporaryDirectory() as folder:
            study = Study(folder, cfg, "fixture", QuietProgress())
            def candidate(seed):
                return {"seed": seed, "summary": {"seed": seed, "passed": seed == 2}, "gates": {"test_gate": seed == 2}}
            with patch("src.stats.gp_moment_meg_workflow.geometry_candidate", side_effect=candidate) as make:
                self.assertEqual(study.choose_geometry()["seed"], 2)
            self.assertEqual([c.args[0] for c in make.call_args_list], [1, 2])


class OperationalTests(unittest.TestCase):
    def test_run_lock_rejects_overlap_and_releases_after_exit(self):
        from experiments.experiment_37c_gp_moment_realistic_meg_scale import exclusive_run
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"run.lock"
            with exclusive_run(path):
                with self.assertRaises(RuntimeError):
                    with exclusive_run(path):
                        self.fail("Overlapping run accepted")
            with exclusive_run(path):
                pass

    def test_one_progress_line_updates_without_repeated_newlines_or_wrapping(self):
        stream = io.StringIO()
        with patch("src.utils.gp_moment_progress.shutil.get_terminal_size", return_value=os.terminal_size((80, 24))):
            with SingleLineProgress(stream=stream, interval=100) as progress:
                for i in range(4):
                    progress.set("iteration "+str(i)+"x"*150, i)
        output = stream.getvalue()
        self.assertEqual(output.count("\n"), 1)
        self.assertGreaterEqual(output.count("\r"), 5)
        self.assertTrue(all(len(line.rstrip("\n")) <= 79 for line in output.split("\r")))

    def test_worker_completes_and_cached_fit_is_not_recomputed(self):
        data = fixture()
        cfg = configuration()
        cfg.update(maximum_iterations=2, n_frequencies=8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("artifacts", "checkpoints", "logs"):
                (root/name).mkdir()
            unit(root, "fixture", "data", lambda: {"data": data})
            unit(root, "fixture", "truth_spectrum", lambda: production_spectra(data["A"], data["Q"], np.linspace(0, np.pi, 8)))
            job = {"kind": "fit", "config": cfg, "data_name": "data", "method": "IND-MOMENT",
                   "meta": {"network": 1, "replicate": 0, "stage": "C1", "split": "development", "method": "IND-MOMENT"},
                   "truth_spectrum_name": "truth_spectrum"}
            fit, resource = run_job(root, "fixture", "fit", job, QuietProgress())
            self.assertEqual(fit["n_iter"], 2)
            self.assertEqual(resource["resource_status"], "WITHIN_CAPS")
            self.assertIn("spectral_GC_seconds", fit["component_seconds"])
            with patch("src.stats.gp_moment_meg_jobs.subprocess.Popen", side_effect=AssertionError("Duplicated completed work")):
                cached, measured = run_job(root, "fixture", "fit", job, QuietProgress())
            np.testing.assert_array_equal(cached["A"], fit["A"])
            self.assertEqual(resource, measured)
            (root/"logs/fit_resources.json").unlink()
            with patch("src.stats.gp_moment_meg_jobs.subprocess.Popen", side_effect=AssertionError("Refitted after lost parent record")):
                recovered, measured = run_job(root, "fixture", "fit", job, QuietProgress())
            self.assertTrue(measured["resource_record_recovered_from_worker"])

    def test_resource_cap_preserves_restart_material_and_is_not_silently_retried(self):
        data = fixture()
        cfg = configuration()
        cfg.update(maximum_iterations=2, n_frequencies=8)
        cfg["limits"]["wall_seconds"] = .001
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("artifacts", "checkpoints", "logs"):
                (root/name).mkdir()
            unit(root, "fixture", "data", lambda: {"data": data})
            unit(root, "fixture", "truth_spectrum", lambda: production_spectra(data["A"], data["Q"], np.linspace(0, np.pi, 8)))
            job = {"kind": "fit", "config": cfg, "data_name": "data", "method": "IND-MOMENT",
                   "meta": {"network": 1, "replicate": 0, "stage": "C1", "split": "development", "method": "IND-MOMENT"},
                   "truth_spectrum_name": "truth_spectrum"}
            _, resources = run_job(root, "fixture", "capped", job, QuietProgress())
            self.assertEqual(resources["resource_status"], "RESOURCE_CAP_REACHED")
            self.assertTrue((root/"checkpoints").exists())
            with patch("src.stats.gp_moment_meg_jobs.subprocess.Popen", side_effect=AssertionError("Cap silently reset")):
                _, second = run_job(root, "fixture", "capped", job, QuietProgress())
            self.assertEqual(second["resource_status"], "RESOURCE_CAP_REACHED")

    def test_artifact_corruption_is_detected_before_unpickling(self):
        with tempfile.TemporaryDirectory() as folder:
            unit(folder, "fixture", "saved", lambda: {"value": 2})
            path = Path(folder)/"artifacts/saved.pkl"
            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "integrity failed"):
                unit(folder, "fixture", "saved", lambda: self.fail("Recomputed a corrupted artifact silently"))

    def prepare_report(self, root):
        config = configuration()
        for stage in STAGES.values():
            atomic_json(config, root/stage/"config.json")
        (root/"checkpoints").mkdir()
        (root/"checkpoints/restart.txt").write_text("safe restart")
        atomic_json(config, root/"experiment_config.json")
        atomic_json({}, root/"historical_input_hashes.json")
        atomic_json({}, root/"historical_reference_metrics.json")
        reporting.write_specification(root, config)
        study = Study(root, config, "fixture", QuietProgress())
        study.gates["C1_development"] = gate(evaluations(gain=0), "C1", config, 9)
        return study

    def test_scientific_stop_has_all_outputs_and_then_cleans_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            study = self.prepare_report(root)
            def verify(path):
                atomic_json({"passed": True}, path/"noninterference_verification.json")
            with patch.object(reporting, "verify_history", side_effect=verify):
                reporting.finalize(study, "GP_MOMENT_POINT_GAIN_FAILS_REALISTIC_MEG")
            self.assertTrue((root/"_COMPLETED.json").exists())
            self.assertFalse((root/"checkpoints").exists())
            self.assertIn("NOT_RUN", (root/STAGES["C2"]/"A_recovery.csv").read_text())
            self.assertEqual((root/"execution_report.md").read_text().count("Experiment 37C shows that"), 1)

    def test_integrity_failure_withholds_marker_and_keeps_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            study = self.prepare_report(root)
            with patch.object(reporting, "verify_history", side_effect=RuntimeError("historical input changed")):
                with self.assertRaises(RuntimeError):
                    reporting.finalize(study, "GP_MOMENT_POINT_GAIN_FAILS_REALISTIC_MEG")
            self.assertFalse((root/"_COMPLETED.json").exists())
            self.assertTrue((root/"checkpoints/restart.txt").exists())

    def test_missing_lineage_stops_without_generating_replacement_truth(self):
        from src.stats.gp_moment_meg_workflow import run
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.prepare_report(root)
            def verify(path):
                atomic_json({"passed": True}, path/"noninterference_verification.json")
            with patch("src.stats.gp_moment_meg_workflow.initialize", side_effect=ValueError("37A_TRUTH_LINEAGE_MISSING: fixture")), \
                 patch.object(reporting, "verify_history", side_effect=verify), \
                 patch("src.stats.gp_moment_meg_workflow.c1_data", side_effect=AssertionError("Regenerated missing truth")):
                self.assertEqual(run(root, QuietProgress()), "37A_TRUTH_LINEAGE_MISSING")
            self.assertEqual(json.loads((root/"_COMPLETED.json").read_text())["primary_status"], "37A_TRUTH_LINEAGE_MISSING")


if __name__ == "__main__":
    unittest.main()
