"""Read-only companion diagnostic for a running 36D, network 360100 only."""
import os
for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS",
              "EXPERIMENT_36A_INNER_THREADS","EXPERIMENT_34R_INNER_THREADS"):
    os.environ[_name] = "1"

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from src.ssm.meg_leadfield_assets import file_hash,array_hash
from src.stats.likelihood_curvature_diagnostic import (canonical_filter,canonical_terms,
    reference_factors,curvature_arithmetic)
from src.stats.observed_information_fd import profile_information,CURVATURE_TOLERANCE
from src.stats.observed_information_workflow import load_source,fitted_data
from src.utils.edge_uq_experiment_support import (configuration_digest,initialize_directory,
    checkpoint_load,checkpoint_save,atomic_csv,atomic_json,measured)
from src.utils.experiment_live_progress import Progress

PARENT = Path("results/experiment_36d_observed_information_repair")
OUTPUT = PARENT/"diagnostics/likelihood_curvature_360100"
STEPS = (3e-3,1e-3,3e-4,1e-4,3e-5)


def isolated_priority():
    if os.name != "nt":
        return "one BLAS thread"
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE,wintypes.DWORD)
    if kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x00004000):
        return "BELOW_NORMAL; own diagnostic process only"
    return "default process priority; one BLAS thread"


def audit_directions(parent_config):
    digest = configuration_digest(parent_config)
    cases,sources = [],[]
    for path in sorted((PARENT/"checkpoints/PRIMARY/network_360100").glob("row_*/row_result.pkl")):
        row = checkpoint_load(path,digest)
        sources.append(path)
        h = .5*(row["raw_information"][1e-4]+row["raw_information"][1e-4].T)
        grouped = {}
        for record in row["curvature"]:
            grouped.setdefault((record["source"],record["direction"]),[]).append(record)
        # All currently failed directions, plus two fixed passing controls.
        for (j,name),records in grouped.items():
            if all(r["stable_curvature"] for r in records) and not (row["target"] == 1 and name in ("lag_1","random_0")):
                continue
            columns = np.arange(5)*20+j
            if name.startswith("profile_"):
                hp,projection,nuisance = profile_information(h,columns)
                _,vectors = np.linalg.eigh(hp)
                group_v = vectors[:,0 if name.endswith("narrow") else -1]
                v = np.zeros(100); v[columns] = group_v; v[nuisance] = -projection.T @ group_v
                v /= np.linalg.norm(v)
            else:
                if name.startswith("lag_"):
                    group_v = np.eye(5)[int(name.split("_")[1])-1]
                elif name.startswith("random_"):
                    rng = np.random.default_rng(360400+row["target"]*1000+j)
                    for _ in range(int(name.split("_")[1])+1):
                        group_v = rng.normal(size=5); group_v /= np.linalg.norm(group_v)
                else:
                    _,vectors = np.linalg.eigh(h[np.ix_(columns,columns)])
                    group_v = vectors[:,0 if name == "narrow" else -1]
                v = np.zeros(100); v[columns] = group_v
            expected = float(v @ h @ v)
            original = next(r for r in records if r["epsilon"] == 1e-4)
            if not np.isclose(expected,original["score_Jacobian_curvature"],rtol=1e-10,atol=1e-9):
                raise ArithmeticError("Reconstructed direction differs from the saved production audit")
            cases.append({"target":row["target"],"source":j,"direction":name,"vector":v,
                "expected_curvature":expected,"original_direction_passed":all(r["stable_curvature"] for r in records),
                "saved_errors":{str(r["epsilon"]):r["curvature_relative_error"] for r in records}})
    if len(cases) != 8:
        raise ValueError(f"Expected six failed directions and two controls; found {len(cases)}")
    return cases,sources


def report(root,rows,config):
    frame = pd.DataFrame(rows)
    atomic_csv(frame,root/"curvature_arithmetic_comparison.csv")
    summaries = []
    for (target,source,direction,method),part in frame.groupby(["target","source","direction","method"]):
        frozen = part.loc[part.epsilon.isin((3e-4,1e-4,3e-5))].sort_values("epsilon",ascending=False)
        errors = frozen.relative_error.to_numpy()
        stable = len(errors) == 3 and any(errors[k] <= CURVATURE_TOLERANCE and errors[k+1] <= CURVATURE_TOLERANCE for k in range(2))
        summaries.append({"target":target,"source":source,"direction":direction,"method":method,
            "original_direction_passed":bool(part.original_direction_passed.iloc[0]),
            "passes_original_adjacent_step_rule":bool(stable),
            "minimum_relative_error":float(part.relative_error.min()),
            "error_at_3e_4":float(frozen.loc[frozen.epsilon == 3e-4,"relative_error"].iloc[0]),
            "error_at_1e_4":float(frozen.loc[frozen.epsilon == 1e-4,"relative_error"].iloc[0]),
            "error_at_3e_5":float(frozen.loc[frozen.epsilon == 3e-5,"relative_error"].iloc[0])})
    atomic_csv(summaries,root/"direction_summary.csv")
    summary = pd.DataFrame(summaries)
    counts = summary.groupby("method").passes_original_adjacent_step_rule.sum().to_dict()
    atomic_json({"directions":len(config["directions"]),"passes_by_method":counts,
        "threshold_unchanged":CURVATURE_TOLERANCE,"production_status_changed":False,
        "interpretation":"Diagnostic arithmetic comparisons only. A passing panel does not certify all 36D rows."},root/"diagnostic_summary.json")
    lines = ["# Isolated 36D likelihood-curvature diagnosis","",
        "Network 360100; six previously failing directions and two fixed passing controls. The production fit, information matrices, thresholds, and checkpoints are unchanged.","",
        "Each evaluation calls the canonical Kalman filter with its existing initial-state, jitter, pinv and observation conventions. Only scalar likelihood aggregation is varied. The relative-innovations calculation additionally uses SPD solves when evaluating the same Gaussian likelihood differences; it never changes filter updates.","",
        "Original frozen adjacent-step rule (two neighbouring steps among 3e-4, 1e-4, 3e-5; relative error <=5e-5):","",
        *[f"- {method}: {int(count)}/{len(config['directions'])} directions pass." for method,count in counts.items()],"",
        "Additional 1e-3 and 3e-3 steps are exploratory numerical diagnostics, not replacements for the frozen production grid. All per-step values, signal sizes and accumulation shifts are retained in the CSV.","",
        "A change caused only by summation on identical per-time terms isolates aggregation roundoff. Residual discrepancies after timewise differences can include filter/linear-algebra roundoff and finite-step truncation. Stable score-Jacobian curvature is a comparison reference, not an independent truth oracle.","",
        "No automatic correction, threshold relaxation, estimator acceleration, or restart of 36D is performed.",""]
    (root/"diagnostic_report.md").write_text("\n".join(lines),encoding="utf8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,4,figsize=(15,7))
    for ax,((i,j,name),part) in zip(axes.flat,frame.groupby(["target","source","direction"])):
        for method,f in part.groupby("method"):
            ax.loglog(f.epsilon,f.relative_error.clip(lower=1e-12),"o-",label=method)
        ax.axhline(CURVATURE_TOLERANCE,color="black",ls=":")
        ax.set_title(f"{j} -> {i}: {name}",fontsize=9); ax.set_xlabel("step"); ax.set_ylabel("relative error")
    axes.flat[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(root/"curvature_error_vs_step.png",dpi=150); plt.close(fig)


def main():
    parent_config = json.loads((PARENT/"experiment_config.json").read_text())
    cases,inputs = audit_directions(parent_config)
    source = next(s for s in parent_config["sources"] if s["true_network_id"] == 360100)
    # Bind immutable inputs and all already-protected .py sources. Never hash or
    # overwrite checkpoints belonging to currently unfinished target rows.
    protected = [Path(p) for p in parent_config["source_hashes"] if Path(p).suffix == ".py"]
    protected += inputs+[PARENT/"experiment_config.json",Path(source["base_path"]),Path(source["artifact"])]
    fingerprints = {str(p):file_hash(p) for p in dict.fromkeys(protected)}
    config = {"experiment":"36D_isolated_likelihood_curvature_diagnostic","results_directory":str(OUTPUT),
        "parent_digest":configuration_digest(parent_config),"network":360100,"steps":list(STEPS),
        "directions":[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in case.items()} for case in cases],
        "protected_inputs":fingerprints,"diagnostic_sources":{p:file_hash(p) for p in (
            "experiments/diagnose_36d_likelihood_curvature.py","src/stats/likelihood_curvature_diagnostic.py")},
        "workers":1,"BLAS_threads":1,"priority":isolated_priority(),"threshold":CURVATURE_TOLERANCE,
        "production_mutations_allowed":False}
    root,digest = initialize_directory(config)
    if (root/"_COMPLETED.json").exists():
        print(f"Isolated diagnostic already complete: {root}",flush=True); return
    bundle = load_source(source)
    data = fitted_data(bundle)
    del bundle
    before = {k:array_hash(v) for k,v in data.items() if isinstance(v,np.ndarray)}
    base = checkpoint_load(root/"checkpoints/base_filter.pkl",digest)
    if base is None:
        base = canonical_filter(data,data["A"])
        base["terms"] = canonical_terms(base)
        checkpoint_save(base,root/"checkpoints/base_filter.pkl",digest)
    factors = reference_factors(base)
    rows = []
    with Progress("Isolated 360100: curvature checks",len(cases)*len(STEPS)) as progress:
        for case in cases:
            for step in STEPS:
                path = root/"checkpoints"/f"row_{case['target']}_source_{case['source']}_{case['direction']}_step_{step:g}.pkl"
                saved = checkpoint_load(path,digest)
                if saved is None:
                    with measured("isolated_likelihood_curvature",target=case["target"],direction=case["direction"],step=step) as timing:
                        values = []
                        for sign in (1.,-1.):
                            A = data["A"].copy()
                            A[:,case["target"],:] += sign*step*case["vector"].reshape(5,20)
                            result = canonical_filter(data,A)
                            result["terms"] = canonical_terms(result)
                            values.append(result)
                        arithmetic = curvature_arithmetic(values[0],base,values[1],values[0]["terms"],base["terms"],values[1]["terms"],step,factors)
                    saved = {"arithmetic":arithmetic,"runtime":timing}
                    checkpoint_save(saved,path,digest)
                for method in ("canonical_total","fsum_totals","timewise_fsum","relative_innovations"):
                    estimate = saved["arithmetic"][method]
                    reference = case["expected_curvature"]
                    rows.append({"target":case["target"],"source":case["source"],"direction":case["direction"],
                        "original_direction_passed":case["original_direction_passed"],"epsilon":step,"method":method,
                        "curvature":estimate,"score_Jacobian_reference":reference,
                        "relative_error":abs(estimate-reference)/max(abs(estimate),abs(reference),1e-8),
                        **{k:v for k,v in saved["arithmetic"].items() if k not in (
                            "canonical_total","fsum_totals","timewise_fsum","relative_innovations")},
                        "wall_seconds":saved["runtime"]["wall_seconds"]})
                progress.update()
                atomic_csv(rows,root/"curvature_arithmetic_comparison.csv")
    if any(array_hash(data[k]) != h for k,h in before.items()):
        raise AssertionError("Read-only fitted-data arrays changed")
    unchanged = {p:file_hash(p) == h for p,h in fingerprints.items()}
    atomic_json({"all_protected_inputs_unchanged":all(unchanged.values()),"files":unchanged},root/"noninterference_verification.json")
    if not all(unchanged.values()):
        raise AssertionError("A protected source changed during the diagnostic")
    report(root,rows,config)
    atomic_json({"status":"completed","configuration_digest":digest,"production_inputs_unchanged":True},root/"_COMPLETED.json")
    print(f"\nDiagnostic complete: {root}",flush=True)


if __name__ == "__main__":
    main()
