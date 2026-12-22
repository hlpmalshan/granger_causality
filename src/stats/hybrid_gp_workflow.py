"""37D: reuse dense estimates, freeze IND support, and run paired latent refits."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from src.stats.hybrid_gp_support import (ROOT, PARENT, STAGES, SMALL_METHODS, LARGE_METHODS, DENSE_MAP,
    configuration, initialize, unit, atomic_json, atomic_csv, file_hash, small_dataset, reused_dense,
    archived_evaluation, adapt_evaluation, verify_reproduced)
from src.stats.hybrid_gp_metrics import support_gate, compare, development_status, bootstrap, mechanism, production_spectra
from src.stats.hybrid_gp_jobs import run_job
from src.ssm.hybrid_gp_refit import select_support, support_audit
from src.stats.gp_moment_meg_data import c2_data, geometry_candidate


class Study:
    def __init__(self, root, config, digest, progress):
        self.root, self.config, self.digest, self.progress = Path(root), config, digest, progress
        self.done, self.gates = 0, {}
        self.records = {stage: {key: [] for key in ("datasets", "reuse", "support", "support_manifest", "fits", "evaluations",
            "bootstrap", "mechanism", "runtime", "coarse", "coarse_manifest", "geometries")} for stage in STAGES}

    def save(self, stage):
        path, r = self.root/STAGES[stage], self.records[stage]
        es = r["evaluations"]
        mapping = {"dataset_manifest": r["datasets"], "reused_37c_manifest": r["reuse"],
            "support_manifest": r["support_manifest"], "support_recall": r["support"], "support_precision": r["support"],
            "final_support_manifest": r["support_manifest"], "final_support_recall": r["support"],
            "fit_summary": r["fits"], "latent_recovery": [e["latent"] for e in es], "A_recovery": [e["A_recovery"] for e in es],
            "lag_shape_recovery": [e["A_recovery"] for e in es], "network_ranking_alpha": [e["ranking_alpha"] for e in es],
            "network_ranking_A_norm": [e["ranking_A"] for e in es], "network_ranking_integrated_GC": [e["gc_ranking"] for e in es],
            "spectral_gc_recovery": [e["spectral"] for e in es], "paired_bootstrap_summary": r["bootstrap"],
            "observability_stratified": [v for e in es for v in e["observability"]], "observability_mechanism": r["mechanism"],
            "runtime_summary": r["runtime"], "memory_summary": r["runtime"], "coarse_screen_manifest": r["coarse_manifest"],
            "coarse_screen_recall": r["coarse"], "ind24_fit_summary": [v for v in r["fits"] if v["method"] == "IND-24"]}
        for name, rows in mapping.items():
            if rows:
                atomic_csv(rows, path/(name+".csv"))

    def dataset(self, stage, network, rep, split, geometry=None):
        name = f"{stage}_data_{network}_{rep}"
        def build():
            if stage != "D3":
                return small_dataset(network, rep, self.config, stage)
            data, audit = c2_data(network, geometry, self.config)
            return {"data": data, "audit": audit}
        result = unit(self.root, self.digest, name, build)
        meta = {"stage": stage, "split": split, "network": network, "replicate": rep}
        path = self.root/"artifacts"/(name+".pkl")
        self.records[stage]["datasets"].append({**meta, **result["audit"], "artifact": str(path), "SHA256": file_hash(path)})
        return name, result["data"], meta

    def spectrum(self, stage, network, data):
        name = f"{stage}_truth_spectrum_{network}"
        self.progress.set(f"{stage} {network} truth GC", self.done)
        unit(self.root, self.digest, name, lambda: production_spectra(data["A"], data["Q"], np.linspace(0, np.pi, self.config["n_frequencies"])))
        return name

    def record_fit(self, meta, method, fit, resources, reused=False, shared=None):
        stage = meta["stage"]
        row = {**meta, "method": method, **resources, "reused_37C": reused, "converged": False}
        if fit is not None and fit.get("diagnostic_metrics_only"):
            row.update(fit["evaluation"]["archived_fit_summary"])
            row.update(meta, method=method, reused_37C=True, diagnostic_metrics_only=True)
            self.records[stage]["evaluations"].append(fit["evaluation"])
        elif fit is not None:
            last = fit["last_iteration"]
            row.update(converged=fit["converged"], n_iter=fit["n_iter"],
                spectral_radius_before_projection=last["spectral_radius_before_projection"],
                stability_correction_applied=last["stability_projection"], final_radius=fit["final_radius"],
                A_relative_change=last["A_relative_change"], alpha_relative_change=last["alpha_relative_change"],
                observed_log_likelihood_relative_change=last["observed_log_likelihood_relative_change"],
                **fit["component_seconds"])
            if hasattr(fit["model"], "initialization_hashes_"):
                row.update(initial_A_SHA256=fit["model"].initialization_hashes_["A"], initial_alpha_SHA256=fit["model"].initialization_hashes_["alpha"])
            e = fit["evaluation"]
            e["row"]["valid_for_comparison"] = resources["resource_status"] == "WITHIN_CAPS"
            self.records[stage]["evaluations"].append(e)
        shared = shared or {}
        coarse = shared.get("coarse", {})
        selector = shared.get("selector", {})
        is_refit = method in ("IND-HARD-REFIT", "HYBRID-GP", "IND-16-REFIT", "HYBRID-GP-16")
        row.update(coarse_screen_seconds=coarse.get("wall_seconds", 0.),
            IND_selector_seconds=selector.get("wall_seconds", 0.) if is_refit else resources["wall_seconds"] if method.startswith("IND-") else 0.,
            restricted_refit_seconds=resources["wall_seconds"] if is_refit else 0.,
            total_pipeline_wall_seconds=resources["wall_seconds"]+coarse.get("wall_seconds", 0.)+(selector.get("wall_seconds", 0.) if is_refit else 0.),
            pipeline_peak_RAM_bytes=max(resources["peak_RAM_bytes"], coarse.get("peak_RAM_bytes", 0), selector.get("peak_RAM_bytes", 0)))
        self.records[stage]["fits"].append(row)
        self.records[stage]["runtime"].append(row)
        self.done += 1
        self.progress.set(f"{stage} {meta['network']} {method} saved", self.done)
        self.save(stage)

    def fit(self, data_name, meta, method, spectrum_name, support_name=None, screen_name=None, shared=None):
        name = f"{meta['stage']}_{meta['network']}_{meta['replicate']}_{method}"
        label = f"{meta['stage']} {meta['network']} r{meta['replicate']+1} {method}"
        self.progress.set(label, self.done)
        value, resource = run_job(self.root, self.digest, name, {"kind": "fit", "config": self.config,
            "data_name": data_name, "method": method, "meta": {**meta, "method": method}, "label": label,
            "truth_spectrum_name": spectrum_name, "support_name": support_name, "screen_name": screen_name}, self.progress)
        self.record_fit(meta, method, value, resource, shared=shared)
        if resource["resource_status"] != "WITHIN_CAPS":
            self.reject(meta["stage"], meta["split"], "RESOURCE_CAP_REACHED", resource)
            raise ResourceStop(meta["stage"])
        if not value["converged"] and method != "GP-DENSE":
            raise RuntimeError(f"37D_PRIMARY_FIT_INCOMPLETE: {label} did not converge at 1200; checkpoint retained and no paired dataset discarded")
        return name, value, resource

    def dense_baseline(self, data_name, data, meta, method, spectrum_name):
        if meta["stage"] != "D1":
            return self.fit(data_name, meta, method, spectrum_name)
        name = f"D1_{meta['network']}_{meta['replicate']}_{method}"
        cached = unit(self.root, self.digest, name)
        resource_path = self.root/"logs"/(name+"_resources.json")
        if cached is not None:
            resources = json.loads(resource_path.read_text())
            if not resources.get("reused_37C", False):
                verify_reproduced(cached["evaluation"], archived_evaluation(meta["network"], meta["replicate"], method), self.config)
            self.records["D1"]["reuse"].append(cached.get("reuse_audit", {"method": method, "network": meta["network"],
                "replicate": meta["replicate"], "reused": resources.get("reused_37C", False), "source": "committed 37D cache"}))
            self.record_fit(meta, method, cached, resources, reused=resources.get("reused_37C", False))
            return name, cached, resources
        value, resources, audit = reused_dense(meta["network"], meta["replicate"], method, data, meta)
        self.records["D1"]["reuse"].append(audit)
        if value is not None:
            value = {**value, "reuse_audit": audit}
            unit(self.root, self.digest, name, lambda: value)
            resources = {**resources, "reused_37C": True, "configuration_digest": self.digest,
                         "source_configuration_digest": audit["parent_configuration_digest"]}
            atomic_json(resources, resource_path)
            self.record_fit(meta, method, value, resources, reused=True)
            return name, value, resources
        if method == "GP-DENSE":
            archived = archived_evaluation(meta["network"], meta["replicate"], method)
            if archived is not None:
                e = adapt_evaluation(archived, method, meta)
                audit.update(reused=True, model_state_reused=False, diagnostic_metrics_only=True)
                value = {"diagnostic_metrics_only": True, "evaluation": e, "converged": e["row"]["converged"], "reuse_audit": audit}
                summary = e["archived_fit_summary"]
                resources = {key: summary[key] for key in ("wall_seconds", "CPU_seconds", "peak_RAM_bytes", "resource_status")}
                resources.update(configuration_digest=self.digest, reused_37C=True, diagnostic_metrics_only=True)
                unit(self.root, self.digest, name, lambda: value)
                atomic_json(resources, resource_path)
                audit.update(reused=True, model_state_reused=False, diagnostic_metrics_only=True)
                self.record_fit(meta, method, value, resources, reused=True)
                return name, value, resources
        # Missing selector state requires a new historical-settings fit in 37D,
        # followed by a numerical comparison with archived 37C point metrics.
        result = self.fit(data_name, meta, method, spectrum_name)
        verify_reproduced(result[1]["evaluation"], archived_evaluation(meta["network"], meta["replicate"], method), self.config)
        return result

    def support(self, meta, data, selector_name, selector, coarse=None):
        name = f"{meta['stage']}_support_{meta['network']}_{meta['replicate']}"
        result = unit(self.root, self.digest, name, lambda: {"support": select_support(
            selector["alpha_mean"], selector["A"], None if coarse is None else coarse["sources"]), "selector_name": selector_name})
        support = result["support"]
        audit = {**meta, **support_audit(support, data["mask"])}
        self.records[meta["stage"]]["support"].append(audit)
        path = self.root/"artifacts"/(name+".pkl")
        signature = file_hash(path)
        for target, sources in enumerate(support["sources"]):
            self.records[meta["stage"]]["support_manifest"].extend({**meta, "target": target, "source": source,
                "self_group": source == target, "IND_support_score": support["scores"][target, source],
                "initial_A_SHA256": support["initial_A_SHA256"], "initial_alpha_SHA256": support["initial_alpha_SHA256"],
                "support_artifact": str(path), "support_SHA256": signature, "shared_by_both_refits": True} for source in sources)
        self.save(meta["stage"])
        return name

    def reject(self, stage, split, event, reason):
        result = {"stage": stage, "split": split, "passed": False, "stage_event": event, "reason": reason}
        self.gates[stage+"_"+split] = result
        atomic_json(result, self.root/STAGES[stage]/(split+"_gate.json"))

    def assess(self, stage, split, expected):
        r = self.records[stage]
        es = [e for e in r["evaluations"] if e["row"]["split"] == split]
        supports = [v for v in r["support"] if v["split"] == split]
        runtime = [v for v in r["runtime"] if v["split"] == split]
        result = compare(es, supports, self.config, large=stage == "D3", expected=expected, runtime=runtime)
        if stage == "D3":
            coarse = support_gate([v for v in r["coarse"] if v["split"] == split], .95, .90)
            result["coarse_screen"] = coarse
            result["checks"]["coarse_screen"] = coarse["passed"]
            result["passed"] = bool(all(result["checks"].values()))
        result.update(stage=stage, split=split)
        if stage == "D1" and result["passed"]:
            result["stage_event"] = "HYBRID_MECHANISM_SUPPORTED_DEVELOPMENT"
        self.gates[stage+"_"+split] = result
        atomic_json(result, self.root/STAGES[stage]/(split+"_gate.json"))
        atomic_csv([{**result["incremental"], "split": split}], self.root/STAGES[stage]/"gp_incremental_value.csv")
        atomic_csv([{**values, "method": method, "split": split, "HARD_SUPPORT_REPAIRS_GP_NULL_LEAKAGE": result["null_leakage_repaired"]}
                    for method, values in result["method_means"].items()], self.root/STAGES[stage]/"null_leakage_mechanism.csv")
        r["mechanism"].extend({"stage": stage, "split": split, **v} for v in mechanism(es, stage == "D3"))
        if stage == "D1":
            r["bootstrap"] = bootstrap(es, self.config["bootstrap_seed"], self.config["bootstrap_samples"])
        self.save(stage)
        atomic_json({"execution_status": "IN_PROGRESS", "last_gate": stage+"_"+split,
                     "passed": result["passed"], "completed_method_results": self.done}, self.root/"progress_status.json")
        return result

    def small_stage(self, stage):
        split = "development" if stage == "D1" else "confirmation"
        pending = []
        for n in self.config[stage+"_networks"]:
            for rep in range(3):
                name, data, meta = self.dataset(stage, n, rep, split)
                spectrum = self.spectrum(stage, n, data)
                selector_name, selector, resources = self.dense_baseline(name, data, meta, "IND-DENSE", spectrum)
                self.dense_baseline(name, data, meta, "GP-DENSE", spectrum)
                support_name = self.support(meta, data, selector_name, selector)
                pending.append((name, meta, spectrum, support_name, resources))
                del data, selector
        # All supports are frozen before either restricted prior is fitted.
        for name, meta, spectrum, support_name, resources in pending:
            for method in ("IND-HARD-REFIT", "HYBRID-GP"):
                self.fit(name, meta, method, spectrum, support_name=support_name, shared={"selector": resources})
        result = self.assess(stage, split, 9)
        if stage == "D1":
            return development_status(result)
        return None if result["passed"] else "HYBRID_MEG_GAIN_NOT_CONFIRMED"

    def geometry(self):
        rows, selected = [], None
        for seed in self.config["geometry_candidates"]:
            self.progress.set(f"D3 geometry {seed}", self.done)
            def build(seed=seed):
                try:
                    return geometry_candidate(seed)
                except ValueError as error:
                    return {"seed": seed, "summary": {"seed": seed, "passed": False, "reason": str(error)}}
            result = unit(self.root, self.digest, f"D3_geometry_{seed}", build)
            rows.append(result["summary"])
            atomic_csv(rows, self.root/STAGES["D3"]/"geometry_candidates.csv")
            if result["summary"]["passed"]:
                selected = result
                break
        atomic_json({"passed": selected is not None, "selected_seed": selected["seed"] if selected else None,
            "summary": selected["summary"] if selected else None, "gates": selected["gates"] if selected else None,
            "selection": "first qualifying frozen candidate; truth/recovery excluded"}, self.root/STAGES["D3"]/"selected_geometry.json")
        return selected

    def large_stage(self):
        geometry = self.geometry()
        if geometry is None:
            return "LARGE_MEG_GEOMETRY_NOT_QUALIFIED"
        for split in ("development", "confirmation"):
            pending = []
            for n in self.config["D3_"+split]:
                name, data, meta = self.dataset("D3", n, 0, split, geometry)
                screen_name = f"D3_coarse_{n}"
                screen, resources = run_job(self.root, self.digest, screen_name, {"kind": "screen", "config": self.config,
                    "data_name": name, "label": f"D3 {split} {n} COARSE-24"}, self.progress)
                if screen is None or resources["resource_status"] != "WITHIN_CAPS":
                    self.reject("D3", split, "RESOURCE_CAP_REACHED", resources)
                    return "HYBRID_VALID_20X40_BUT_NOT_SCALABLE"
                coarse = screen["screen"]
                audit = {**meta, "active_retained": coarse["active_retained"], "active_total": coarse["active_total"],
                         "selected_offdiag": len(data["Q"])*24, "recall": coarse["active_recall"], **resources}
                self.records["D3"]["coarse"].append(audit)
                self.records["D3"]["coarse_manifest"].extend({**meta, "target": i, "source": j,
                    "self_group": i == j, "screening_score": coarse["scores"][i, j]} for i, sources in enumerate(coarse["sources"]) for j in sources)
                pending.append((name, data, meta, screen_name, coarse, resources))
                self.save("D3")
            coarse_gate = support_gate([r for r in self.records["D3"]["coarse"] if r["split"] == split], .95, .90)
            atomic_json(coarse_gate, self.root/STAGES["D3"]/("coarse_"+split+"_gate.json"))
            if not coarse_gate["passed"]:
                self.reject("D3", split, "HYBRID_COARSE_SCREEN_FAILED", coarse_gate)
                return "HYBRID_VALID_20X40_BUT_LARGE_SCREEN_FAILED"
            restricted = []
            for name, data, meta, screen_name, coarse, resources in pending:
                spectrum = self.spectrum("D3", meta["network"], data)
                selector_name, selector, selected_resources = self.fit(name, meta, "IND-24", spectrum,
                    screen_name=screen_name, shared={"coarse": resources})
                support_name = self.support(meta, data, selector_name, selector, coarse)
                restricted.append((name, meta, spectrum, support_name, {"coarse": resources, "selector": selected_resources}))
            final_gate = support_gate([r for r in self.records["D3"]["support"] if r["split"] == split])
            atomic_json(final_gate, self.root/STAGES["D3"]/("final_support_"+split+"_gate.json"))
            if not final_gate["passed"]:
                self.reject("D3", split, "HYBRID_FINAL_SUPPORT_RECALL_INADEQUATE", final_gate)
                return "HYBRID_VALID_20X40_BUT_LARGE_SCREEN_FAILED"
            for name, meta, spectrum, support_name, shared in restricted:
                for method in ("IND-16-REFIT", "HYBRID-GP-16"):
                    self.fit(name, meta, method, spectrum, support_name=support_name, shared=shared)
            result = self.assess("D3", split, 3)
            if not result["passed"]:
                if not all(result["checks"][key] for key in ("runtime", "memory", "absolute_resources")):
                    return "HYBRID_VALID_20X40_BUT_NOT_SCALABLE"
                return "HYBRID_LARGE_SCALE_GAIN_NOT_SUPPORTED" if split == "development" else "HYBRID_SCALE_GAIN_NOT_CONFIRMED"
        return "HYBRID_GP_VALIDATED_READY_FOR_37E"


class ResourceStop(Exception):
    pass


def preflight(study):
    rows = []
    for n in study.config["D1_networks"]:
        for rep in range(3):
            payload = small_dataset(n, rep, study.config, "D1")
            for method in DENSE_MAP:
                study.progress.set(f"verify 37C {n} r{rep+1} {method}")
                _, _, audit = reused_dense(n, rep, method, payload["data"], {})
                rows.append(audit)
    atomic_csv(rows, study.root/STAGES["D1"]/"reused_37c_manifest.csv")
    atomic_json({"execution_status": "PREFLIGHT_PASSED", "reusable_dense_states": sum(r["reused"] for r in rows),
        "dense_states_checked": len(rows), "production_refits_launched": 0}, study.root/"progress_status.json")


def run(root, progress, validate_only=False):
    from src.stats.hybrid_gp_reporting import write_specification, finalize
    progress.set("verify history and configuration")
    config, digest = initialize(root)
    write_specification(root)
    study = Study(root, config, digest, progress)
    if validate_only:
        preflight(study)
        progress.set("preflight passed; refits not launched", 0)
        return "PREFLIGHT_PASSED"
    try:
        primary = study.small_stage("D1")
        if primary is None:
            primary = study.small_stage("D2")
        if primary is None:
            primary = study.large_stage()
    except ResourceStop as event:
        if str(event) != "D3":
            raise RuntimeError("37D_RESOURCE_CAP_REACHED before small-system validation; restart retained, no scientific conclusion assigned")
        primary = "HYBRID_VALID_20X40_BUT_NOT_SCALABLE"
    progress.set("write report and verify history", study.done)
    finalize(study, primary)
    progress.set(primary, study.done)
    return primary
