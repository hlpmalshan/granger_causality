"""Sequential 37C development/confirmation pipeline for point estimation."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from src.stats.gp_moment_meg_support import (
    STAGES, METHODS, GEOMETRY, unit, initialize, atomic_csv, atomic_json, file_hash)
from src.stats.gp_moment_meg_data import c1_data, c2_data, geometry_candidate
from src.stats.gp_moment_meg_metrics import gate, paired_bootstrap, mechanism, production_spectra
from src.stats.gp_moment_meg_jobs import run_job
from src.ssm.synthetic_meg_geometry import geometry_summary


class Study:
    def __init__(self, root, config, digest, progress):
        self.root, self.config, self.digest, self.progress = Path(root), config, digest, progress
        self.done = 0
        self.records = {stage: {"evaluations": [], "fits": [], "datasets": [], "lineage": [], "screens": [],
            "sets": [], "geometry": [], "runtime": [], "mechanism": [], "bootstrap": [], "truths": []} for stage in STAGES}
        self.gates = {}

    def save(self, stage):
        path, records = self.root/STAGES[stage], self.records[stage]
        evaluations = records["evaluations"]
        mapping = {"truth_lineage": records["lineage"], "geometry_verification": records["geometry"],
            "dataset_manifest": records["datasets"], "truth_network_manifest": records["truths"],
            "fit_summary": records["fits"], "convergence_summary": records["fits"], "stability_summary": records["fits"],
            "latent_recovery": [e["latent"] for e in evaluations], "A_recovery": [e["A_recovery"] for e in evaluations],
            "lag_shape_recovery": [e["A_recovery"] for e in evaluations], "edge_ranking_alpha": [e["ranking_alpha"] for e in evaluations],
            "edge_ranking_A_norm": [e["ranking_A"] for e in evaluations], "spectral_gc_recovery": [e["spectral"] for e in evaluations],
            "spectral_gc_edge_ranking": [e["gc_ranking"] for e in evaluations],
            "observability_stratified": [r for e in evaluations for r in e["observability"]],
            "observability_mechanism": records["mechanism"], "paired_bootstrap_summary": records["bootstrap"],
            "runtime_summary": records["runtime"], "memory_summary": records["runtime"],
            "screening_summary": records["screens"], "screening_active_recall": records["screens"], "active_set_manifest": records["sets"]}
        for name, rows in mapping.items():
            if rows:
                atomic_csv(rows, path/(name+".csv"))

    def dataset(self, stage, split, network, replicate, geometry=None):
        config = self.config
        name = f"{stage}_data_{network}_{replicate}"
        noise_seed = config["C1_noise"][str(network)][replicate] if stage == "C1" else config["C2_noise"][str(network)]
        def generate():
            data, audit = c1_data(network, noise_seed) if stage == "C1" else c2_data(network, geometry, config)
            return {"data": data, "audit": audit}
        result = unit(self.root, self.digest, name, generate)
        records = self.records[stage]
        meta = {"stage": stage, "split": split, "network": network, "replicate": replicate}
        records["datasets"].append({**meta, **result["audit"], "artifact": str(self.root/"artifacts"/(name+".pkl")),
                                    "SHA256": file_hash(self.root/"artifacts"/(name+".pkl"))})
        if stage == "C1":
            records["lineage"].append({**meta, **result["audit"]})
        else:
            records["truths"].append({**meta, **result["audit"]})
        return name, result["data"], meta

    def spectrum(self, stage, network, data):
        name = f"{stage}_truth_spectrum_{network}"
        self.progress.set(f"{stage} truth GC {network}", self.done)
        unit(self.root, self.digest, name, lambda: production_spectra(data["A"], data["Q"], np.linspace(0, np.pi, self.config["n_frequencies"])))
        return name

    def fit(self, stage, data_name, meta, spectrum_name, screen_name=None, screen_resources=None):
        for method in METHODS:
            label = f"{stage} {meta['split']} {meta['network']} r{meta['replicate']+1} {method}"
            self.progress.set(label, self.done)
            name = f"{stage}_{meta['network']}_{meta['replicate']}_{method}"
            fit, resources = run_job(self.root, self.digest, name, {"kind": "fit", "config": self.config,
                "data_name": data_name, "method": method, "meta": {**meta, "method": method}, "label": label,
                "truth_spectrum_name": spectrum_name, "screen_name": screen_name}, self.progress)
            row = {**meta, "method": method, **resources, "converged": False, "n_iter": None}
            if fit is not None:
                last = fit["last_iteration"]
                row.update(converged=fit["converged"], n_iter=fit["n_iter"],
                    A_relative_change=last["A_relative_change"], alpha_relative_change=last["alpha_relative_change"],
                    observed_log_likelihood_relative_change=last["observed_log_likelihood_relative_change"],
                    spectral_radius_before_projection=last["spectral_radius_before_projection"],
                    stability_correction_applied=last["stability_projection"], final_radius=fit["final_radius"],
                    total_stability_corrections=sum(r["stability_projection"] for r in fit["history"]),
                    continued_beyond_600=fit["continued_beyond_600"],
                    fit_numerical_wall_seconds=fit["fit_numerical_wall_seconds"],
                    spectral_GC_and_evaluation_seconds=fit["spectral_GC_and_evaluation_seconds"], **fit["component_seconds"])
                evaluation = fit["evaluation"]
                evaluation["row"]["valid_for_comparison"] = resources["resource_status"] == "WITHIN_CAPS"
                self.records[stage]["evaluations"].append(evaluation)
            screen_wall = screen_resources["wall_seconds"] if screen_resources else 0.
            row["screening_seconds"] = screen_wall
            row["comparison_wall_seconds"] = resources["wall_seconds"]+screen_wall
            row["peak_RAM_bytes"] = max(resources["peak_RAM_bytes"], screen_resources["peak_RAM_bytes"] if screen_resources else 0)
            self.records[stage]["fits"].append(row)
            self.records[stage]["runtime"].append(row)
            self.done += 1
            self.progress.set(label+" saved", self.done)
            self.save(stage)
            if stage == "C2" and resources["resource_status"] != "WITHIN_CAPS":
                self.reject(stage, meta["split"], {"absolute_resources": False}, resources)
                return False
            del fit
        return True

    def reject(self, stage, split, checks, reason):
        value = {"stage": stage, "split": split, "passed": False, "checks": checks, "reason": reason}
        self.gates[stage+"_"+split] = value
        atomic_json(value, self.root/STAGES[stage]/(split+"_gate.json"))

    def assess_split(self, stage, split, expected_pairs):
        records = self.records[stage]
        evaluations = [e for e in records["evaluations"] if e["row"]["split"] == split]
        runtime = [r for r in records["runtime"] if r["split"] == split]
        screening = [r for r in records["screens"] if r["split"] == split]
        result = gate(evaluations, stage, self.config, expected_pairs,
                      runtime=runtime if stage == "C2" else None, screening=screening if stage == "C2" else None)
        result.update(stage=stage, split=split)
        self.gates[stage+"_"+split] = result
        atomic_json(result, self.root/STAGES[stage]/(split+"_gate.json"))
        records["mechanism"].extend({"stage": stage, "split": split, **r} for r in mechanism(evaluations))
        if stage == "C1":
            records["bootstrap"].extend({"stage": stage, "split": split, **r} for r in paired_bootstrap(
                evaluations, self.config["bootstrap_seed"]+(split == "confirmation"), self.config["bootstrap_samples"]))
        self.save(stage)
        atomic_json({"execution_status": "IN_PROGRESS", "last_gate": stage+"_"+split, "gate_passed": result["passed"],
                     "completed_fits": self.done}, self.root/"progress_status.json")
        return result

    def run_c1(self):
        C = np.load(GEOMETRY, allow_pickle=False)
        summary, obs, coherence = geometry_summary(C, .6*np.eye(40))
        self.records["C1"]["geometry"].append({**summary, "source": str(GEOMETRY), "SHA256": file_hash(GEOMETRY),
            **{f"source_observability_{i}": o for i, o in enumerate(obs)},
            "individual_column_normalization": False, "global_gain_changed": False})
        for split in ("development", "confirmation"):
            for network in self.config["C1_"+split]:
                for replicate in range(3):
                    name, data, meta = self.dataset("C1", split, network, replicate)
                    spectrum_name = self.spectrum("C1", network, data)
                    self.fit("C1", name, meta, spectrum_name)
                    del data
            result = self.assess_split("C1", split, 9)
            if not result["passed"]:
                return "GP_MOMENT_POINT_GAIN_FAILS_REALISTIC_MEG" if split == "development" else "GP_MOMENT_MEG_GAIN_NOT_CONFIRMED"
        return None

    def choose_geometry(self):
        rows, selected = [], None
        for seed in self.config["geometry_candidates"]:
            self.progress.set(f"C2 geometry {seed}", self.done)
            def build(seed=seed):
                try:
                    return geometry_candidate(seed)
                except ValueError as error:
                    return {"seed": seed, "summary": {"seed": seed, "passed": False, "reason": str(error)}}
            result = unit(self.root, self.digest, f"C2_geometry_{seed}", build)
            rows.append(result["summary"])
            atomic_csv(rows, self.root/STAGES["C2"]/"geometry_candidates.csv")
            if result["summary"]["passed"]:
                selected = result
                break
        atomic_json({"selected_seed": selected["seed"] if selected else None,
            "selection": "first qualifying frozen candidate; no truth/recovery inputs", "passed": selected is not None,
            "summary": selected["summary"] if selected else None, "gates": selected["gates"] if selected else None,
            "artifact": str(self.root/"artifacts"/f"C2_geometry_{selected['seed']}.pkl") if selected else None,
            "SHA256": file_hash(self.root/"artifacts"/f"C2_geometry_{selected['seed']}.pkl") if selected else None},
            self.root/STAGES["C2"]/"selected_geometry.json")
        atomic_csv([selected["summary"]] if selected else rows, self.root/STAGES["C2"]/"geometry_summary.csv")
        return selected

    def run_c2(self):
        geometry = self.choose_geometry()
        if geometry is None:
            return "LARGE_MEG_GEOMETRY_NOT_QUALIFIED"
        for split in ("development", "confirmation"):
            pending = []
            for network in self.config["C2_"+split]:
                name, data, meta = self.dataset("C2", split, network, 0, geometry)
                screen_name = f"C2_screen_{network}"
                self.progress.set(f"C2 {split} {network} shared screen", self.done)
                result, resources = run_job(self.root, self.digest, screen_name, {"kind": "screen", "config": self.config,
                    "data_name": name, "label": f"C2 {split} {network} screen"}, self.progress)
                if result is None or resources["resource_status"] != "WITHIN_CAPS":
                    self.records["C2"]["screens"].append({**meta, **resources})
                    self.reject("C2", split, {"absolute_resources": False}, resources)
                    self.save("C2")
                    return "GP_MOMENT_MEG_VALID_BUT_NOT_SCALABLE"
                screen = result["screen"]
                self.records["C2"]["screens"].append({**meta, **{k: v for k, v in screen.items() if k not in ("sources", "scores", "retained")}, **resources})
                screen_hash = file_hash(self.root/"artifacts"/(screen_name+".pkl"))
                for target, sources in enumerate(screen["sources"]):
                    self.records["C2"]["sets"].extend({**meta, "target": target, "source": source,
                        "screening_score": screen["scores"][target, source], "self_group": target == source,
                        "shared_by_both_methods": True, "screen_SHA256": screen_hash} for source in sources)
                pending.append((name, data, meta, screen_name, resources))
                self.save("C2")
            screens = [r for r in self.records["C2"]["screens"] if r["split"] == split]
            recall = sum(s["active_retained"] for s in screens)/sum(s["active_total"] for s in screens)
            if recall < .95 or any(s["active_recall"] < .90 for s in screens):
                value = {"stage": "C2", "split": split, "passed": False, "checks": {"screening": False},
                         "aggregate_screening_recall": recall, "per_network": {s["network"]: s["active_recall"] for s in screens}}
                self.gates["C2_"+split] = value
                atomic_json(value, self.root/STAGES["C2"]/(split+"_gate.json"))
                return "GP_MOMENT_ACTIVE_SET_SCREENING_FAILED"
            for name, data, meta, screen_name, resources in pending:
                spectrum_name = self.spectrum("C2", meta["network"], data)
                if not self.fit("C2", name, meta, spectrum_name, screen_name, resources):
                    return "GP_MOMENT_MEG_VALID_BUT_NOT_SCALABLE"
            result = self.assess_split("C2", split, 3)
            if not result["passed"]:
                if any(result["checks"].get(k) is False for k in ("runtime", "memory", "absolute_resources")):
                    return "GP_MOMENT_MEG_VALID_BUT_NOT_SCALABLE"
                return "GP_MOMENT_LARGE_SCALE_GAIN_NOT_SUPPORTED" if split == "development" else "GP_MOMENT_SCALE_GAIN_NOT_CONFIRMED"
        return "GP_MOMENT_MEG_AND_SCALE_VALIDATED_READY_FOR_37D"


def run(root, progress, validate_only=False):
    progress.set("verify history and configuration")
    from src.stats.gp_moment_meg_reporting import write_specification, finalize
    try:
        config, digest = initialize(root)
    except ValueError as error:
        if "37A_TRUTH_LINEAGE_MISSING" not in str(error):
            raise
        # Initialization already committed the numerical configuration and
        # historical inventory. No trajectory is regenerated on this path.
        config = json.loads((Path(root)/"experiment_config.json").read_text())
        from src.utils.edge_uq_experiment_support import configuration_digest
        digest = configuration_digest(config)
        if not (Path(root)/"historical_input_hashes.json").exists():
            atomic_json({}, Path(root)/"historical_input_hashes.json")
        atomic_json({"primary_status": "37A_TRUTH_LINEAGE_MISSING", "reason": str(error),
            "truth_lineage_verified": False}, Path(root)/"truth_lineage_failure.json")
        from src.stats.gp_moment_meg_support import REFERENCES
        atomic_json(REFERENCES, Path(root)/"historical_reference_metrics.json")
        write_specification(root, config)
        if validate_only:
            raise
        study = Study(root, config, digest, progress)
        finalize(study, "37A_TRUTH_LINEAGE_MISSING")
        return "37A_TRUTH_LINEAGE_MISSING"
    write_specification(root, config)
    if validate_only:
        progress.set("preflight passed; no fits launched", 0)
        atomic_json({"execution_status": "PREFLIGHT_PASSED", "study_completed": False}, Path(root)/"progress_status.json")
        return "PREFLIGHT_PASSED"
    study = Study(root, config, digest, progress)
    try:
        primary = study.run_c1()
        if primary is None:
            primary = study.run_c2()
    except ValueError as error:
        if "37A_TRUTH_LINEAGE_MISSING" not in str(error):
            raise
        primary = "37A_TRUTH_LINEAGE_MISSING"
        atomic_json({"reason": str(error)}, Path(root)/"truth_lineage_failure.json")
    progress.set("write final report and verify history", study.done)
    finalize(study, primary)
    progress.set(primary, study.done)
    return primary
