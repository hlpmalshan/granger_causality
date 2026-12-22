"""Precision-only continuation: frozen numerics, checkpoint reuse, reporting."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import patch
import numpy as np
import pandas as pd

from src.stats.edge_uq_validation import small_score_case,smooth_at
from src.stats.edge_orthogonal_uq import fisher_row_moments
from src.stats.observed_information_fd import row_information,direction_audit,EPSILONS
from src.utils.edge_uq_experiment_support import (initialize_directory,checkpoint_save,checkpoint_load,
    atomic_json,atomic_csv)
from src.utils.observed_information_precision_resume import (LEGACY_CHANGED_SOURCES,
    precision_configuration,validate_precision_configuration,import_compatible_work)
from src.ssm.meg_leadfield_assets import file_hash


class PrecisionContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = small_score_case(p=2,T=55)
        cls.estimates = {eps:row_information(cls.data,1,eps) for eps in EPSILONS}
        cls.score = fisher_row_moments(smooth_at(cls.data),cls.data["u"],cls.data["A"],cls.data["B"],cls.data["Q"])["scores"][1,:,:6].sum(axis=0)

    def test_stable_likelihood_curvature_and_gradient_agree_with_scores(self):
        before = {k:v.copy() for k,v in self.data.items()}
        cc,gg = direction_audit(self.data,1,np.arange(2)*3,self.estimates,self.score,
            likelihood_arithmetic="stable_innovations")
        self.assertTrue(all(r["stable_curvature"] for r in cc))
        self.assertTrue(all(r["stable_gradient"] for r in gg))
        for key,value in before.items():
            np.testing.assert_array_equal(value,self.data[key])

    def test_valid_historical_directions_are_reused_without_filtering(self):
        cc,gg = direction_audit(self.data,1,np.arange(2)*3,self.estimates,self.score)
        self.assertTrue(all(r["stable_curvature"] for r in cc))
        self.assertTrue(all(r["stable_gradient"] for r in gg))
        with patch("src.stats.likelihood_curvature_diagnostic.canonical_filter",side_effect=AssertionError("duplicate work")):
            new_cc,new_gg = direction_audit(self.data,1,np.arange(2)*3,self.estimates,self.score,
                likelihood_arithmetic="stable_innovations",inherited=(cc,gg))
        self.assertTrue(all(r["reused_validated_check"] for r in new_cc+new_gg))

    def make_source(self,root):
        old = {"results_directory":str(root),"p":5,"fit_iteration_cap":1200,
               "source_hashes":LEGACY_CHANGED_SOURCES.copy()}
        root,digest = initialize_directory(old)
        atomic_json({"status":"stopped_development_numerical_validation"},root/"_STOPPED.json")
        folder = root/"checkpoints/PRIMARY/network_360100/row_1"
        checkpoint_save({"column":np.arange(6.)},folder/"eps_0.0001_column_0.pkl",digest)
        checkpoint_save({"column":np.arange(6.)+1},folder/"eps_3e-05_column_0.pkl",digest)
        checkpoint_save({"information":np.eye(6)},folder.parent/"old_information.pkl",digest)
        checkpoint_save({"curvature":[],"gradient":[],"validation":{"valid":False}},folder/"row_result.pkl",digest)
        checkpoint_save({"plus":1.,"minus":2.},folder/"likelihood/old_scalar.pkl",digest)
        new = copy.deepcopy(old)
        new["source_hashes"] = {p:file_hash(p) for p in old["source_hashes"]}
        return old,new,digest

    def test_resume_preserves_original_and_imports_only_compatible_work(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"source"
            old,new,old_digest = self.make_source(source)
            files = list((source/"checkpoints").rglob("*.pkl"))
            before = {p:file_hash(p) for p in files}
            config = precision_configuration(new,source)
            target,digest = initialize_directory(config)
            import_compatible_work(target,digest,config)
            with patch("src.utils.observed_information_precision_resume.checkpoint_save") as save:
                import_compatible_work(target,digest,config)
                save.assert_not_called()
            imported = target/"checkpoints/PRIMARY/network_360100/row_1"
            self.assertTrue((imported/"eps_0.0001_column_0.pkl").exists())
            self.assertTrue((imported/"inherited_validation.pkl").exists())
            self.assertFalse((imported/"row_result.pkl").exists())
            self.assertFalse((imported/"likelihood/old_scalar.pkl").exists())
            self.assertTrue(all(file_hash(p) == value for p,value in before.items()))
            np.testing.assert_array_equal(checkpoint_load(imported/"eps_0.0001_column_0.pkl",digest)["column"],np.arange(6.))
            checkpoint_save({"column":np.zeros(6)},source/"checkpoints/PRIMARY/network_360100/row_1/eps_0.0001_column_0.pkl",old_digest)
            with self.assertRaises(ValueError):
                import_compatible_work(target,digest,config)

    def test_scientific_configuration_or_unknown_old_source_cannot_be_rebound(self):
        with tempfile.TemporaryDirectory() as folder:
            old,new,_ = self.make_source(Path(folder)/"source")
            with self.assertRaises(ValueError):
                validate_precision_configuration(old,{**new,"p":6})
            old["source_hashes"]["src/stats/observed_information_fd.py"] = "unrecognized"
            with self.assertRaises(ValueError):
                validate_precision_configuration(old,new)

    def test_wide_spectral_plot_does_not_fragment_dataframe(self):
        from src.stats.observed_information_reporting import plots
        tables = ("observed_information_eigengeometry","profile_information_comparison",
            "covariance_eigendirection_details","group_details","group_calibration_summary",
            "edge_detection_summary","coefficient_details","louis_ffbs_convergence",
            "B_recovery_summary","Q_recovery_summary","BQ_ablation_summary")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for table in tables:
                atomic_csv([],root/(table+".csv"))
            rows = [{"true_network_id":n,"split":"development","covariance_estimator":method,
                "minimum_eigenvalue":1.,**{f"eigenvalue_{k}":float(101-k) for k in range(1,101)}}
                for n in (360100,360101) for method in ("M2-A-db","M2-HFD-db")]
            atomic_csv(rows,root/"observed_information_eigengeometry.csv")
            with warnings.catch_warnings():
                warnings.simplefilter("error",pd.errors.PerformanceWarning)
                plots(root)
            self.assertTrue((root/"plots/full_information_spectra.png").exists())


if __name__ == "__main__":
    unittest.main()
