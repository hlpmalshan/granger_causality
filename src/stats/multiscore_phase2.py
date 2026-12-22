"""Frozen-screen refits. Confirmation truth is evaluated only after support freezes."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
from src.stats.hybrid_gp_workflow import Study as HistoricalStudy
from src.stats.hybrid_gp_support import adapt_evaluation, small_dataset
from src.stats.multiscore_support import STAGES, METHODS, load_selector, unit, atomic_json, atomic_csv, file_hash, configuration_digest
from src.stats.multiscore_audit import freeze_rule
from src.ssm.multiscore_screens import canonical_rule, warm_support, same_sources, audit_support
from src.stats.multiscore_metrics import compare, development_status, bootstrap, support_gate, production_spectra
from src.stats.multiscore_jobs import run_job
from src.stats.multiscore_diagnostics import score_rows


class Study(HistoricalStudy):
    def __init__(self, root, config, digest, progress):
        super().__init__(root, config, digest, progress)
        self.phase1_digest = digest
        self.records = {phase: {key: [] for key in ("datasets", "reuse", "support", "support_manifest", "fits", "evaluations",
            "bootstrap", "mechanism", "runtime", "coarse", "coarse_manifest", "geometries")} for phase in ("DEV", "CONF")}
        self.audit = None
        self.selected = None
        self.rule_SHA256 = None
        for records in self.records.values():
            records["scores"] = []

    def save(self, phase):
        if phase not in self.records:
            return
        r = self.records[phase]
        es = r["evaluations"]
        mapping = {"dataset_manifest": r["datasets"], "reused_ind_manifest": r["reuse"], "support_manifest": r["support_manifest"],
            "support_recall": r["support"], "support_precision": r["support"], "fit_summary": r["fits"],
            "latent_recovery": [e["latent"] for e in es], "A_recovery": [e["A_recovery"] for e in es],
            "lag_shape_recovery": [e["A_recovery"] for e in es], "network_ranking_A_norm": [e["ranking_A"] for e in es],
            "network_ranking_integrated_GC": [e["gc_ranking"] for e in es], "spectral_gc_recovery": [e["spectral"] for e in es],
            "runtime_summary": r["runtime"], "memory_summary": r["runtime"], "paired_bootstrap_summary": r["bootstrap"]}
        mapping.update(score_values=r["scores"], score_rankings=r["scores"])
        for name, rows in mapping.items():
            if rows:
                atomic_csv(rows, self.root/STAGES[phase]/(name+".csv"))

    def bind_rule(self, audit):
        self.audit, self.selected, self.rule_SHA256 = audit, audit["selected"], audit["rule_SHA256"]
        if not self.selected["selected"] or freeze_rule(self.root, self.selected) != self.rule_SHA256:
            raise ValueError("Frozen screen artifact mismatch")
        self.digest = configuration_digest({"parent_configuration_digest": self.phase1_digest, "selected_rule_SHA256": self.rule_SHA256})
        self.done = audit["work_units"]

    def stage_rule(self, phase):
        source = self.root/STAGES["P1"]/"selected_screen_rule.json"
        target = self.root/STAGES[phase]/"selected_screen_rule.json"
        if file_hash(source) != self.rule_SHA256:
            raise ValueError("Frozen Phase-1 rule changed")
        if target.exists():
            if file_hash(target) != self.rule_SHA256:
                raise ValueError("Frozen screen copy mismatch")
        else:
            shutil.copyfile(source, target)
        stage_config = {"numerical_configuration": self.config, "phase_2_digest": self.digest, "selected_rule_SHA256": self.rule_SHA256}
        atomic_json(stage_config, self.root/STAGES[phase]/"config.json")

    def data(self, phase, network, rep):
        name = f"{phase}_data_{network}_{rep}"
        def create():
            if phase == "DEV":
                selector = load_selector(network, rep)
                return {"data": selector["data"], "audit": selector["audit"]}
            return small_dataset(network, rep, self.config, "D2")
        payload = unit(self.root, self.digest, name, create)
        meta = {"stage": phase, "split": "development" if phase == "DEV" else "confirmation", "network": network, "replicate": rep}
        self.records[phase]["datasets"].append({**meta, **payload["audit"], "data_SHA256": file_hash(self.root/"artifacts"/(name+".pkl"))})
        return name, payload["data"], meta

    def record_selector(self, meta, value, resource):
        last = value["last_iteration"]
        row = {**meta, "method": "IND-DENSE", **resource, "converged": value["converged"], "n_iter": value["n_iter"],
            "truth_evaluated": False, "spectral_radius_before_projection": last["spectral_radius_before_projection"],
            "stability_correction_applied": last["stability_projection"], "final_radius": value["final_radius"], **value["component_seconds"]}
        row.update(IND_selector_seconds=resource["wall_seconds"], restricted_refit_seconds=0.,
            total_pipeline_wall_seconds=resource["wall_seconds"], pipeline_peak_RAM_bytes=resource["peak_RAM_bytes"])
        self.records[meta["stage"]]["fits"].append(row)
        self.records[meta["stage"]]["runtime"].append(row)
        self.done += 1
        self.save(meta["stage"])

    def baseline(self, phase, data_name, meta):
        name = f"{phase}_{meta['network']}_{meta['replicate']}_IND-DENSE"
        if phase == "DEV":
            original = load_selector(meta["network"], meta["replicate"])
            value = unit(self.root, self.digest, name, lambda: {**original["fit"],
                "evaluation": adapt_evaluation(original["fit"]["evaluation"], "IND-DENSE", meta)})
            resources = original["resources"]
            self.records[phase]["reuse"].append(original["audit"])
            self.record_fit(meta, "IND-DENSE", value, resources, reused=True)
            return name, value, resources
        value, resource = run_job(self.root, self.digest, name, {"kind": "fit", "config": self.config,
            "data_name": data_name, "method": "IND-DENSE", "meta": {**meta, "method": "IND-DENSE"},
            "selector_only": True, "rule_artifact": str(self.root/STAGES["P1"]/"selected_screen_rule.json"),
            "rule_SHA256": self.rule_SHA256, "label": f"CONF {meta['network']} r{meta['replicate']+1} IND-DENSE"}, self.progress)
        if value is None or resource["resource_status"] != "WITHIN_CAPS":
            raise RuntimeError("RESOURCE_CAP_REACHED: confirmation selector checkpoint preserved")
        self.record_selector(meta, value, resource)
        if not value["converged"]:
            raise RuntimeError("PRIMARY_FIT_INCOMPLETE: confirmation IND selector did not converge; no datasets dropped")
        return name, value, resource

    def support(self, phase, meta, selector):
        name = f"{phase}_support_{meta['network']}_{meta['replicate']}"
        values = (unit(self.root, self.phase1_digest, f"DEV_scores_{meta['network']}_{meta['replicate']}")
                  if phase == "DEV" else selector["screen_values"])
        self.records[phase]["scores"].extend(score_rows(values, meta))
        value = unit(self.root, self.digest, name, lambda: {"support": warm_support(
            selector["alpha_mean"], selector["A"], values["ranks"], self.selected, self.rule_SHA256)})
        support = value["support"]
        if phase == "DEV":
            key = "P1B" if self.selected["score_family"] == "UNION" else "P1A"
            original = unit(self.root, self.phase1_digest, f"{key}_{meta['network']}_{meta['replicate']}")
            expected = original["rules"][self.selected["rule_id"]]["sources"]
            if not same_sources(support["sources"], expected):
                raise ValueError("DEVELOPMENT_SUPPORT_REPRODUCTION_FAILURE: source groups differ from Phase 1")
        signature = file_hash(self.root/"artifacts"/(name+".pkl"))
        for i, row in enumerate(support["sources"]):
            self.records[phase]["support_manifest"].extend({**meta, "target": i, "source": int(j), "self_group": int(j) == i,
                "support_size": len(row)-1, "row_dimension": 5*len(row), "dense_row_dimension": 100,
                "row_dimension_ratio": 5*len(row)/100, "rule_id": self.selected["rule_id"], "rule_SHA256": self.rule_SHA256,
                "support_SHA256": signature, "initial_A_SHA256": support["initial_A_SHA256"],
                "initial_alpha_SHA256": support["initial_alpha_SHA256"]} for j in row)
        return name, support, signature

    def spectrum(self, phase, network, data):
        name = f"{phase}_truth_spectrum_{network}"
        self.progress.set(f"{phase} {network} truth GC after support freeze", self.done)
        unit(self.root, self.digest, name, lambda: production_spectra(data["A"], data["Q"], np.linspace(0, np.pi, self.config["n_frequencies"])))
        return name

    def evaluate_selector(self, data_name, meta, selector_name, selector, resource, support_name, spectrum):
        budget = self.config["limits"]["wall_seconds"]-resource["wall_seconds"]
        if budget <= 0:
            raise RuntimeError("RESOURCE_CAP_REACHED: selector exhausted its method budget")
        value, cost = run_job(self.root, self.digest, selector_name+"_evaluation", {"kind": "evaluate", "config": self.config,
            "data_name": data_name, "selector_name": selector_name, "support_name": support_name,
            "truth_spectrum_name": spectrum, "meta": {**meta, "method": "IND-DENSE"},
            "remaining_wall_seconds": budget, "rule_SHA256": self.rule_SHA256,
            "rule_artifact": str(self.root/STAGES["P1"]/"selected_screen_rule.json"),
            "label": f"CONF {meta['network']} r{meta['replicate']+1} IND point/GC evaluation"}, self.progress)
        if value is None or cost["resource_status"] != "WITHIN_CAPS":
            raise RuntimeError("RESOURCE_CAP_REACHED: selector evaluation checkpoint preserved")
        self.records["CONF"]["evaluations"].append(value["evaluation"])
        row = next(r for r in self.records["CONF"]["runtime"] if r["network"] == meta["network"] and r["replicate"] == meta["replicate"] and r["method"] == "IND-DENSE")
        row.update(wall_seconds=resource["wall_seconds"]+cost["wall_seconds"], CPU_seconds=resource["CPU_seconds"]+cost["CPU_seconds"],
            peak_RAM_bytes=max(resource["peak_RAM_bytes"], cost["peak_RAM_bytes"]), truth_evaluated=True,
            spectral_GC_seconds=value["evaluation"]["spectral_GC_seconds"])
        row.update(total_pipeline_wall_seconds=row["wall_seconds"], pipeline_peak_RAM_bytes=row["peak_RAM_bytes"])
        self.save("CONF")

    def refit(self, data_name, meta, method, support_name, signature, spectrum, selector_resource):
        name = f"{meta['stage']}_{meta['network']}_{meta['replicate']}_{method}"
        value, resource = run_job(self.root, self.digest, name, {"kind": "fit", "config": self.config,
            "data_name": data_name, "method": method, "support_name": support_name, "truth_spectrum_name": spectrum,
            "meta": {**meta, "method": method}, "rule_SHA256": self.rule_SHA256,
            "rule_artifact": str(self.root/STAGES["P1"]/"selected_screen_rule.json"),
            "label": f"{meta['stage']} {meta['network']} r{meta['replicate']+1} {method}"}, self.progress)
        if value is None or resource["resource_status"] != "WITHIN_CAPS":
            raise RuntimeError("RESOURCE_CAP_REACHED: refit checkpoint preserved; no numerical settings changed")
        if value["support_SHA256"] != signature:
            raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE")
        self.record_fit(meta, method, value, resource, shared={"selector": selector_resource})
        self.records[meta["stage"]]["fits"][-1].update(support_SHA256=signature, rule_SHA256=self.rule_SHA256)
        self.save(meta["stage"])
        if not value["converged"]:
            raise RuntimeError("PRIMARY_FIT_INCOMPLETE: fixed-cap refit did not converge; no dataset dropped")

    def stage(self, phase):
        self.stage_rule(phase)
        pending = []
        networks = self.config["development_networks" if phase == "DEV" else "confirmation_networks"]
        for network in networks:
            for rep in range(3):
                data_name, data, meta = self.data(phase, network, rep)
                selector_name, selector, resources = self.baseline(phase, data_name, meta)
                support_name, support, signature = self.support(phase, meta, selector)
                pending.append((data_name, data, meta, selector_name, selector, resources, support_name, support, signature))
        # Freeze all nine supports before inspecting the confirmation truth mask.
        for _, data, meta, _, _, _, _, support, _ in pending:
            audit, _ = audit_support(support["sources"], data["mask"], {**meta, "rule_id": self.selected["rule_id"]})
            self.records[phase]["support"].append(audit)
        support_result = support_gate(self.records[phase]["support"], .95, .90)
        atomic_json(support_result, self.root/STAGES[phase]/"support_gate.json")
        if phase == "DEV":
            expected = next(r for r in self.audit["aggregates"] if r["rule_id"] == self.selected["rule_id"])
            reproduced = support_result["aggregate_recall"] == expected["aggregate_recall"] and support_result["aggregate_precision"] == expected["aggregate_precision"]
            atomic_json({"passed": bool(reproduced and support_result["passed"]), "support_sets_identical": True,
                "selected_rule_SHA256": self.rule_SHA256, "phase_1": expected, "phase_2": support_result},
                self.root/STAGES[phase]/"support_reproduction_check.json")
            if not reproduced or not support_result["passed"]:
                raise ValueError("DEVELOPMENT_SUPPORT_REPRODUCTION_FAILURE")
        elif not support_result["passed"]:
            result = {"passed": False, "checks": {"support_recall": False}, "support": support_result}
            self.gates[phase] = result
            atomic_json(result, self.root/STAGES[phase]/"confirmation_gate.json")
            self.save(phase)
            return "MULTISCORE_SCREEN_NOT_CONFIRMED"
        self.save(phase)
        for data_name, data, meta, selector_name, selector, resources, support_name, _, signature in pending:
            spectrum = self.spectrum(phase, meta["network"], data)
            if phase == "CONF":
                self.evaluate_selector(data_name, meta, selector_name, selector, resources, support_name, spectrum)
            for method in ("IND-HARD-REFIT", "HYBRID-GP"):
                self.refit(data_name, meta, method, support_name, signature, spectrum, resources)
        for network in networks:
            for rep in range(3):
                rows = [r for r in self.records[phase]["fits"] if r["network"] == network and r["replicate"] == rep and r["method"] != "IND-DENSE"]
                if len(rows) != 2 or len({r["support_SHA256"] for r in rows}) != 1:
                    raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE")
        identical_starts = all(len({r[key] for r in self.records[phase]["fits"]
            if r["network"] == n and r["replicate"] == rep and r["method"] != "IND-DENSE"}) == 1
            for n in networks for rep in range(3) for key in ("initial_A_SHA256", "initial_alpha_SHA256"))
        if not identical_starts:
            raise ValueError("SUPPORT_MISMATCH_IMPLEMENTATION_FAILURE: paired warm starts differ")
        atomic_json({"passed": True, "paired_datasets": 9, "selected_rule_SHA256": self.rule_SHA256,
            "identical_support_hashes": True, "identical_warm_starts": True}, self.root/STAGES[phase]/"support_hash_check.json")
        historical = json.loads((self.root/"historical_reference_metrics.json").read_text())
        gp_null = historical["37D_method_means"]["GP-DENSE"]["zero_RMSE"] if phase == "DEV" else None
        result = compare(self.records[phase]["evaluations"], self.records[phase]["support"], self.config,
                         self.records[phase]["runtime"], gp_null)
        result["selected_rule_SHA256"] = self.rule_SHA256
        self.gates[phase] = result
        atomic_json(result, self.root/STAGES[phase]/("development_gate.json" if phase == "DEV" else "confirmation_gate.json"))
        atomic_csv([{**result["incremental"], "phase": phase}], self.root/STAGES[phase]/"gp_incremental_value.csv")
        if phase == "DEV":
            atomic_csv([{**result["values"], "historical_dense_GP_null_ratio": result["historical_dense_GP_null_ratio"],
                "MULTISCORE_SCREEN_PRESERVES_NULL_REPAIR": result["null_leakage_repaired"]}], self.root/STAGES[phase]/"null_leakage_repair.csv")
        self.records[phase]["bootstrap"] = bootstrap(self.records[phase]["evaluations"], self.config["bootstrap_seeds"][phase], self.config["bootstrap_samples"])
        self.save(phase)
        if phase == "DEV":
            return development_status(result)
        return None if result["passed"] else "MULTISCORE_HYBRID_SCIENCE_NOT_CONFIRMED"
