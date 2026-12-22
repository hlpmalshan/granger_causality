"""Zero-refit, development-only audit. No smoother, fitter or GC is invoked."""
import json
from pathlib import Path
import numpy as np
from src.ssm.high_recall_screens import candidate_rules, select_sources, audit_support, choose_rule
from src.stats.high_recall_support import STAGES, unit, atomic_csv, atomic_json, file_hash, load_selector


def audit_case(selector, network, rep):
    fit, data = selector["fit"], selector["data"]
    outputs = {}
    for rule in candidate_rules():
        sources = select_sources(fit["alpha_mean"], fit["A"], rule)
        metrics, targets = audit_support(sources, data["mask"], {"rule_id": rule["rule_id"], "network": network, "replicate": rep})
        outputs[rule["rule_id"]] = {"sources": sources, "dataset": metrics, "targets": targets}
    return {"rules": outputs, "source_audit": selector["audit"], "new_fits": 0, "Kalman_passes": 0, "new_GC_calls": 0}


def aggregate(cases):
    datasets, targets, networks, summaries = [], [], [], []
    for case in cases:
        for result in case["rules"].values():
            datasets.append(result["dataset"])
            targets.extend(result["targets"])
    for rule in candidate_rules():
        rule_id = rule["rule_id"]
        rows = [r for r in datasets if r["rule_id"] == rule_id]
        group_targets = [r for r in targets if r["rule_id"] == rule_id]
        if len(rows) != 9 or len(set((r["network"], r["replicate"]) for r in rows)) != 9:
            raise ValueError("Phase 1 requires all nine development datasets, without dropping observations")
        ids = {r["network"] for r in rows}
        if len(ids) != 3 or any({r["replicate"] for r in rows if r["network"] == n} != {0, 1, 2} for n in ids):
            raise ValueError("Phase 1 requires three observation replicates for each of three networks")
        per = []
        for network in sorted({r["network"] for r in rows}):
            selected = [r for r in rows if r["network"] == network]
            found, total, count = [sum(r[key] for r in selected) for key in ("active_retained", "active_total", "selected_offdiag")]
            value = {"rule_id": rule_id, "network": network, "active_retained": found, "active_total": total,
                "selected_offdiag": count, "recall": found/total, "precision": found/count}
            networks.append(value)
            per.append(value)
        found, total, count = [sum(r[key] for r in rows) for key in ("active_retained", "active_total", "selected_offdiag")]
        sizes = [r["support_size"] for r in group_targets]
        minimum = min(r["recall"] for r in per)
        recall, precision = found/total, found/count
        summaries.append({**rule, "active_retained": found, "active_total": total, "selected_offdiag": count,
            "aggregate_recall": recall, "aggregate_precision": precision, "minimum_network_recall": minimum,
            "mean_support_size": float(np.mean(sizes)), "median_support_size": float(np.median(sizes)),
            "maximum_support_size": max(sizes), "maximum_row_dimension": 5*(1+max(sizes)),
            "qualified": bool(recall >= .95 and minimum >= .90 and max(sizes) <= 8)})
    return datasets, targets, networks, summaries


def freeze_rule(root, specification):
    path = Path(root)/STAGES["P1"]/"selected_screen_rule.json"
    guard = path.with_suffix(".sha256.json")
    if path.exists():
        if not guard.exists() or file_hash(path) != json.loads(guard.read_text())["SHA256"] or json.loads(path.read_text()) != specification:
            raise ValueError("Frozen Phase-1 rule changed; support-selection configuration cannot be rescued post hoc")
    else:
        atomic_json(specification, path)
        atomic_json({"SHA256": file_hash(path)}, guard)
    return file_hash(path)


def run_audit(root, config, digest, progress, provider=load_selector):
    root = Path(root)
    path = root/STAGES["P1"]
    atomic_csv(candidate_rules(), path/"candidate_rules.csv")
    cases = []
    done = 0
    for network in config["development_networks"]:
        for rep in range(3):
            progress.set(f"Phase 1 {network} r{rep+1}: 13 saved-IND screens", done)
            case = unit(root, digest, f"audit_{network}_{rep}", lambda n=network, r=rep: audit_case(provider(n, r), n, r))
            cases.append(case)
            done += 13
            progress.set(f"Phase 1 {network} r{rep+1} audited", done)
    datasets, targets, networks, summaries = aggregate(cases)
    for name, rows in (("support_rule_dataset_metrics", datasets), ("support_rule_target_metrics", targets),
        ("support_rule_network_metrics", networks), ("support_rule_aggregate_metrics", summaries),
        ("support_size_summary", summaries), ("reused_ind_manifest", [r["source_audit"] for r in cases])):
        atomic_csv(rows, path/(name+".csv"))
    winner = choose_rule(summaries)
    specification = ({"selected": True, **next(r for r in candidate_rules() if r["rule_id"] == winner["rule_id"]),
        "development_aggregate_recall": winner["aggregate_recall"], "development_minimum_network_recall": winner["minimum_network_recall"],
        "development_precision": winner["aggregate_precision"], "development_mean_support_size": winner["mean_support_size"],
        "development_maximum_support_size": winner["maximum_support_size"], "maximum_row_dimension": winner["maximum_row_dimension"],
        "parent_configuration_digest": digest, "selection": config["winner_selection"]} if winner else
        {"selected": False, "primary_status": "HIGH_RECALL_SCREEN_NOT_FOUND", "candidate_rules": 13,
         "aggregate_recall_min": .95, "network_recall_min": .90, "support_size_max": 8, "parent_configuration_digest": digest})
    signature = freeze_rule(root, specification)
    gate = {"passed": winner is not None, "candidate_rules": 13, "development_datasets": 9,
        "selected_rule_id": winner["rule_id"] if winner else None, "selected_rule_SHA256": signature,
        "new_model_fits": 0, "Kalman_passes": 0, "new_spectral_GC_calls": 0,
        "confirmation_accessed": False, "selection_uses_development_truth": True}
    atomic_json(gate, path/"phase_1_gate.json")
    atomic_json({"execution_status": "PHASE_1_COMPLETE", **gate}, root/"progress_status.json")
    return {"gate": gate, "selected": specification, "rule_SHA256": signature, "aggregates": summaries,
            "networks": networks, "datasets": datasets, "work_units": done}
