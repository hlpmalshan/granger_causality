"""36EA provenance, development-first orchestration and atomic diagnostic caches."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.stats.center_geometry import (DB,VB,RATE_CHANGE,RELATIVE_CHANGE,extract_inputs,evaluate_center,
    compare_saved,center_comparison,development_decision,confirmation_decision,next_step)
from src.stats.edge_uq_reporting import paired_network_bootstrap
from src.ssm.meg_leadfield_assets import file_hash,array_hash
from src.utils.edge_uq_experiment_support import (atomic_json,atomic_csv,checkpoint_load,checkpoint_save,
    configuration_digest,initialize_directory,measured,peak_ram_bytes)
from src.utils.center_geometry_guard import prohibit_expensive_computations

SOURCE = Path("results/experiment_36d_observed_information_repair/precision_continuation")
OUTPUT = Path("results/experiment_36ea_center_geometry")
DEVELOPMENT = (360100,360101,360102)
CONFIRMATION = (360106,360108)


def fingerprints(paths):
    return {str(p):file_hash(p) for p in sorted(set(map(str,paths)))}


def configuration():
    parent = json.loads((SOURCE/"experiment_config.json").read_text())
    completed = json.loads((SOURCE/"_COMPLETED.json").read_text())
    if completed["configuration_digest"] != configuration_digest(parent) or completed["status"] != "completed":
        raise ValueError("36EA requires completed, digest-bound 36D precision continuation")
    if (parent["M_x"],parent["M_y"],parent["T"],parent["p"],parent["nb"],parent["R_scalar"]) != (20,40,1000,5,3,.6):
        raise ValueError("Unexpected frozen simulation setting")
    if parent["materiality"]["absolute_rate_or_correlation_change"] != RATE_CHANGE or parent["materiality"]["relative_error_change"] != RELATIVE_CHANGE:
        raise ValueError("Frozen 36D materiality changed")
    excluded = next(s for s in parent["sources"] if s["true_network_id"] == 360107)
    if excluded["usable"]:raise ValueError("360107 must remain excluded")
    sources = [s for s in parent["sources"] if s["true_network_id"] in DEVELOPMENT+CONFIRMATION]
    if len(sources) != 5 or not all(s["usable"] for s in sources):raise ValueError("Missing frozen usable networks")
    paths = [SOURCE/name for name in ("experiment_config.json","decision_summary.csv","_COMPLETED.json","_PRIMARY_COMPLETED.json")]
    paths += [Path("results/experiment_36c_synthetic_meg_geometry/experiment_config.json"),
              Path(parent["source_36c"])/"experiment_config.json"]
    paths += [Path(p) for p in parent["source_hashes"] if Path(p).suffix == ".py"]
    paths += [Path("src/stats/scalable_debiased_varx_network.py"),Path("src/stats/joint_edge_geometry.py")]
    for s in sources:
        n = s["true_network_id"]
        paths += [Path(s[k]) for k in ("base_path","uq_path","summary_path")]
        paths += [SOURCE/f"artifacts/primary_{n}.pkl"]
        paths += [SOURCE/f"checkpoints/PRIMARY/network_{n}/row_{i}/row_result.pkl" for i in range(20)]
    print("36EA: hashing frozen sources and artifacts; no fitting or HFD calculations.",flush=True)
    protected = fingerprints(paths)
    normalized = {str(Path(p)).replace("\\","/"):h for p,h in parent["source_hashes"].items()}
    for path,h in protected.items():
        expected = normalized.get(path.replace("\\","/"))
        if expected is not None and h != expected:raise ValueError(f"Frozen 36D source/input changed: {path}")
    own = ["experiments/experiment_36ea_center_geometry.py","src/stats/center_geometry.py",
           "src/stats/center_geometry_workflow.py","src/stats/center_geometry_reporting.py",
           "src/utils/center_geometry_guard.py","tests/test_center_geometry.py"]
    return {"experiment":"36EA_center_geometry","results_directory":str(OUTPUT),"parent_directory":str(SOURCE),
            "parent_digest":configuration_digest(parent),"sources":sources,"protected_inputs":protected,
            "implementation_hashes":fingerprints(own),"development_networks":list(DEVELOPMENT),
            "confirmation_networks":list(CONFIRMATION),"excluded_networks":[360107],
            "FPR_materiality":.10,"TPR_loss_max":.10,"continuous_raw_metric_materiality":.25,
            "directional_consistency":"positive FPR reduction in ALL THREE development networks; user selected before evaluation",
            "active_calibration_policy":"coverage drop >=0.10; zSD/D2 raw relative change >=25% AND farther from target (1/5); no relative target-distance threshold",
            "confirmation_policy":"load/evaluate confirmation arrays only after VB_CENTER_PROMISING is frozen",
            "bootstrap_resamples":5000,"bootstrap_seed":360099,"network_weighting":"equal; no edge pseudo-replication",
            "interval_width_policy":"shared 2*1.96*SE; preserve original bound-subtraction widths for ULP audit",
            "reproduction_rtol":1e-10,"reproduction_atol":1e-12,
            "variants":[DB,VB],"BLAS_threads":1,"new_fits":False,"new_HFD":False,"production_method":False}


def verify_sources(config,root):
    verified = {p:Path(p).is_file() and file_hash(p) == h for p,h in config["protected_inputs"].items()}
    value = {"all_protected_inputs_unchanged":all(verified.values()),"files":verified,
             "source_artifacts_written":False,"36C_or_36D_outputs_overwritten":False}
    atomic_json(value,root/"noninterference_verification.json")
    if not value["all_protected_inputs_unchanged"]:raise ValueError("Protected 36C/36D source changed")
    return value


def source_manifest(config,inputs_by_network):
    rows = [{"source_file":p,"source_SHA256":h,"network_id":"","quantity":"protected provenance file",
             "array_shape":"","dtype":"","loaded_for_candidate_assessment":False} for p,h in config["protected_inputs"].items()]
    for n,inputs in inputs_by_network.items():
        primary = str(SOURCE/f"artifacts/primary_{n}.pkl")
        for name in ("point","center","truth","mask","covariance","alpha"):
            value = inputs[name]
            rows.append({"source_file":primary,"source_SHA256":config["protected_inputs"][primary],
                         "network_id":n,"quantity":name,"array_shape":str(value.shape),"dtype":str(value.dtype),
                         "array_SHA256":array_hash(value),"loaded_for_candidate_assessment":n in inputs_by_network,
                         "stored_location":{"point":"point (also exact 36C summary.point)","center":"center (also exact 36C UQ M2-A-db.center)",
                             "truth":"baseline_summary.truth (also exact 36C summary.truth)","mask":"evaluations.M2-HFD-db.group_details[].true_link",
                             "covariance":"rows[target].edge_results[source].covariance; separately verified row checkpoints",
                             "alpha":"baseline_summary.alpha (also exact 36C summary.alpha)"}[name]})
    return rows


def load_reproduction(source,config,root,digest):
    n = source["true_network_id"]
    path = root/f"checkpoints/reproduction_{n}.pkl"
    saved = checkpoint_load(path,digest)
    if saved is not None:return saved
    primary = checkpoint_load(SOURCE/f"artifacts/primary_{n}.pkl",config["parent_digest"])
    summary = checkpoint_load(source["summary_path"],source["source_digest"])
    uq = checkpoint_load(source["uq_path"],source["uq_digest"])
    row_checks = {i:checkpoint_load(SOURCE/f"checkpoints/PRIMARY/network_{n}/row_{i}/row_result.pkl",config["parent_digest"]) for i in range(20)}
    inputs = extract_inputs(primary,summary,uq,row_checks)
    db = evaluate_center(inputs,DB)
    reproduction = compare_saved(db,primary["evaluations"]["M2-HFD-db"])
    expected = next(r for r in primary["metrics"] if r["covariance_estimator"] == "M2-HFD-db")
    from src.stats.joint_edge_geometry import network_metrics
    metrics = network_metrics(db)
    for key,v in metrics.items():
        if not np.isclose(v,expected[key],rtol=1e-10,atol=1e-12,equal_nan=True):
            reproduction["passed"] = False;reproduction["failures"].append("network_metrics."+key)
    saved = {"inputs":inputs,"db":db,"reproduction":reproduction}
    checkpoint_save(saved,path,digest)
    return saved


def scientific_network(saved,root,digest):
    inputs = saved["inputs"]; n = inputs["meta"]["true_network_id"]
    if not saved["reproduction"]["passed"]:raise ValueError("Historical DB-center reproduction failed")
    path = root/f"artifacts/network_{n}.pkl"
    result = checkpoint_load(path,digest)
    if result is not None:return result
    covariance_hash = array_hash(inputs["covariance"])
    vb = evaluate_center(inputs,VB)
    result = center_comparison(inputs,saved["db"],vb)
    if array_hash(inputs["covariance"]) != covariance_hash:raise AssertionError("Saved HFD covariance changed")
    result["covariance_hash"] = covariance_hash
    checkpoint_save(result,path,digest)
    reloaded = checkpoint_load(path,digest)
    # Serialize the shared input once and compare its exact covariance bytes.
    checkpoint_save(inputs,root/f"artifacts/inputs_{n}.pkl",digest)
    persisted = checkpoint_load(root/f"artifacts/inputs_{n}.pkl",digest)
    if array_hash(persisted["covariance"]) != covariance_hash:raise AssertionError("Covariance changed in serialization")
    return reloaded


def check_unique(results):
    for key,indices in (("coefficients",["true_network_id","target","source","lag"]),
                        ("edges",["true_network_id","target","source"]),("geometry",["true_network_id","target","source"]),
                        ("metrics",["true_network_id","covariance_estimator"])):
        frame = pd.DataFrame([v for r in results for v in r[key]])
        if frame.duplicated(indices).any():raise AssertionError("Duplicate network/edge/coefficient output rows")


def verify_tests():
    import io
    import unittest
    from contextlib import redirect_stdout,redirect_stderr
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_center_geometry")
    # Existing pure-array regression tests only: none fits, filters, samples or
    # writes into a historical experiment directory.
    for name in ("tests.test_joint_edge_geometry.GeometryTests.test_rho_preserves_every_marginal_variance_and_endpoints",
                 "tests.test_joint_edge_geometry.GeometryTests.test_floor_uses_p5_not_number_of_sources_and_mahalanobis_decomposes",
                 "tests.test_joint_edge_geometry.GeometryTests.test_pilot_raw_and_OAS_on_same_unbiased_scale",
                 "tests.test_edge_orthogonal_uq.EdgeOrthogonalUQTests.test_network_bootstrap_uses_paired_network_differences"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    stream = io.StringIO()
    with redirect_stdout(stream),redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    return {"passed":result.wasSuccessful(),"tests_run":result.testsRun,"log":stream.getvalue()}


def run(verify_only=False):
    from src.stats.center_geometry_reporting import finish
    started = time.perf_counter()
    config = configuration()
    root,digest = initialize_directory(config)
    if (root/"_COMPLETED.json").exists():
        verify_sources(config,root)
        print(f"36EA already complete: {root/'execution_report.md'}",flush=True);return
    timings,inputs,results,reproductions,boot = [],{},[],[],[]
    sources = {s["true_network_id"]:s for s in config["sources"]}
    try:
        verification = verify_tests()
        atomic_json(verification,root/"implementation_verification.json")
        if not verification["passed"]:raise RuntimeError("36EA implementation/regression tests failed")
        with prohibit_expensive_computations() as guard:
            # Reproduction of ALL development networks precedes ANY VB comparison.
            saved_development = []
            for n in DEVELOPMENT:
                with measured("development_load_and_DB_reproduction",true_network_id=n) as timing:
                    saved = load_reproduction(sources[n],config,root,digest)
                timings.append(timing); saved_development.append(saved); inputs[n] = saved["inputs"]
                reproductions.append({"true_network_id":n,**saved["reproduction"]})
            atomic_json({"passed":all(r["passed"] for r in reproductions),"networks":reproductions,
                         "confirmation_reproduction":"held out until development candidate gate passes"},root/"reproduction_check.json")
            atomic_csv(source_manifest(config,inputs),root/"source_manifest.csv")
            if not all(r["passed"] for r in reproductions):raise ValueError("STOP: 36D DB-center reproduction discrepancy")
            if verify_only:
                atomic_json({"status":"verified_only","VB_center_evaluated":False,"confirmation_arrays_opened":False,
                             "wall_seconds":time.perf_counter()-started,"peak_RAM_bytes":peak_ram_bytes()},root/"verification_summary.json")
            else:
                for n,saved in zip(DEVELOPMENT,saved_development):
                    with measured("development_center_comparison",true_network_id=n) as timing:
                        results.append(scientific_network(saved,root,digest))
                    timings.append(timing)
                metrics = [v for r in results for v in r["metrics"]]
                geometry = [v for r in results for v in r["geometry"]]
                decision = development_decision(metrics,geometry)
                decision_path = root/"development_decision.json"
                if decision_path.exists() and json.loads(decision_path.read_text()) != decision:
                    raise ValueError("Frozen development decision changed on resume")
                atomic_json(decision,decision_path)
                print(f"36EA development: {decision['mechanism_conclusion']} / {decision['candidate_conclusion']}",flush=True)
                confirmation = {"status":"NOT_RUN_DEVELOPMENT_GATE_FAILED"}
                if decision["candidate_conclusion"] == "VB_CENTER_PROMISING":
                    for n in CONFIRMATION:
                        with measured("confirmation_load_reproduction_and_comparison",true_network_id=n) as timing:
                            saved = load_reproduction(sources[n],config,root,digest)
                            reproductions.append({"true_network_id":n,**saved["reproduction"]})
                            if not saved["reproduction"]["passed"]:raise ValueError("Confirmation DB-center reproduction discrepancy")
                            inputs[n] = saved["inputs"]
                            results.append(scientific_network(saved,root,digest))
                        timings.append(timing)
                    metrics = [v for r in results for v in r["metrics"]]
                    confirmation = confirmation_decision(metrics)
                    frame = pd.DataFrame(metrics).query("split == 'confirmation'")
                    db = frame.loc[frame.covariance_estimator == DB].sort_values("true_network_id")
                    vb = frame.loc[frame.covariance_estimator == VB].sort_values("true_network_id")
                    for key in ("zero_FPR","TPR","active_marginal_coverage","active_zSD","active_group_coverage","active_D2"):
                        boot.append({"split":"confirmation","difference":"VBCENTER minus DBCENTER",
                                     **paired_network_bootstrap(vb[key].to_numpy(),db[key].to_numpy(),key,5000,360099),
                                     "interpretation":"two independent networks; extremely limited bootstrap resolution"})
                check_unique(results)
                recommendation = next_step(decision,confirmation)
                finish(root,config,results,decision,confirmation,boot,recommendation)
                atomic_json({"passed":all(r["passed"] for r in reproductions),"networks":reproductions},root/"reproduction_check.json")
                atomic_csv(source_manifest(config,inputs),root/"source_manifest.csv")
        atomic_json(guard,root/"expensive_computation_guard.json")
        verify_sources(config,root)
        timings.append({"operation":"whole_invocation_including_provenance_and_verification",
                        "wall_seconds":time.perf_counter()-started,"peak_RAM_bytes":peak_ram_bytes(),
                        "peak_RAM_scope":"process_lifetime","peak_GPU_memory_bytes":0})
        atomic_csv(timings,root/"runtime_summary.csv")
        if not verify_only:
            report = root/"execution_report.md"
            # Keep the report's final line as exactly one next-step recommendation.
            text = report.read_text(encoding="utf8")
            text = text.replace("RUNTIME_PLACEHOLDER",f"{timings[-1]['wall_seconds']:.2f} seconds; peak process RAM {peak_ram_bytes()/2**20:.1f} MiB")
            report.write_text(text,encoding="utf8")
            atomic_json({"status":"completed","configuration_digest":digest,"recommendation":recommendation,
                         "no_expensive_computations":True,"source_inputs_unchanged":True,
                         "confirmation_status":confirmation["status"]},root/"_COMPLETED.json")
            print(f"36EA complete in {timings[-1]['wall_seconds']:.1f}s: {recommendation}",flush=True)
        else:print("36EA provenance and development DB-center reproduction verified. No VB-center comparison run.",flush=True)
    except Exception as error:
        atomic_json({"status":"stopped","reason":str(error),"recommended_next_step":"MANUAL_REVIEW_REQUIRED"},root/"_STOPPED.json")
        atomic_csv([{"status":"stopped","reason":str(error),"recommended_next_experiment":"MANUAL_REVIEW_REQUIRED"}],root/"decision_summary.csv")
        (root/"execution_report.md").write_text("# 36EA stopped\n\n"+str(error)+"\n\nNo scientific success claim; inspect provenance/reproduction.\n\nMANUAL_REVIEW_REQUIRED\n",encoding="utf8")
        verify_sources(config,root)
        raise
