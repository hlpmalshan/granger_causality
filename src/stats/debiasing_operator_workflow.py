"""36EB orchestration: saved arrays only; reproduction before candidate analysis."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from src.stats import center_geometry_workflow as ea
from src.stats.center_geometry import extract_inputs,DB,VB,bitwise_equal
from src.stats.debiasing_operator_geometry import reconstruct_old,row_analysis,evaluate_three,decide,NEW,OLD
from src.stats.edge_uq_reporting import paired_network_bootstrap
from src.ssm.meg_leadfield_assets import file_hash,array_hash
from src.utils.edge_uq_experiment_support import (initialize_directory,configuration_digest,checkpoint_load,checkpoint_save,
    atomic_csv,atomic_json,measured,peak_ram_bytes)
from src.utils.debiasing_operator_guard import prohibit_expensive_computations

SOURCE=Path("results/experiment_36d_observed_information_repair/precision_continuation")
EA=Path("results/experiment_36ea_center_geometry")
OUTPUT=Path("results/experiment_36eb_debiasing_operator_geometry")
DEVELOPMENT=(360100,360101,360102)
CONFIRMATION=(360106,360108)


def configuration():
    parent=json.loads((SOURCE/"experiment_config.json").read_text())
    ea_config=json.loads((EA/"experiment_config.json").read_text())
    if json.loads((SOURCE/"_COMPLETED.json").read_text())["configuration_digest"] != configuration_digest(parent):
        raise ValueError("36D completion/configuration mismatch")
    if json.loads((EA/"_COMPLETED.json").read_text())["configuration_digest"] != configuration_digest(ea_config):
        raise ValueError("36EA completion/configuration mismatch")
    if parent["nuisance_scope"] != "A" or parent["local_dimension"] != 100 or parent["base_estimator_configuration"]["N_FFBS_SAMPLES"] != 50:
        raise ValueError("HFD_CONSISTENT_CORRECTION_NOT_WELL_DEFINED: saved old/HFD nuisance scopes differ")
    if next(s for s in parent["sources"] if s["true_network_id"] == 360107)["usable"]:
        raise ValueError("360107 must remain excluded")
    protected=dict(ea_config["protected_inputs"])
    paths=[p for p in EA.rglob("*") if p.is_file()]
    paths += [SOURCE/f"checkpoints/PRIMARY/network_{n}/old_information.pkl" for n in DEVELOPMENT+CONFIRMATION]
    paths += [Path(p) for p in ("src/ssm/vb_ard_varx_ssm.py","src/ssm/vb_ard_varx_ssm_b_controls.py",
        "src/ssm/vb_ard_varx_ssm_bq_controls.py","src/ssm/vb_ard_bq_continuation.py")]
    print("36EB: verifying frozen saved arrays and source hashes; no fitting/filtering/HFD.",flush=True)
    protected.update(ea.fingerprints(paths))
    for path,expected in ea_config["protected_inputs"].items():
        if file_hash(path) != expected:raise ValueError("Historical 36EA input changed: "+path)
    own=["experiments/experiment_36eb_debiasing_operator_geometry.py","src/stats/debiasing_operator_geometry.py",
         "src/stats/debiasing_operator_workflow.py","src/stats/debiasing_operator_reporting.py",
         "src/utils/debiasing_operator_guard.py","tests/test_debiasing_operator_geometry.py"]
    return {"experiment":"36EB_debiasing_operator_geometry","results_directory":str(OUTPUT),
        "parent_digest":configuration_digest(parent),"ea_digest":configuration_digest(ea_config),
        "sources":parent["sources"],"protected_inputs":protected,"implementation_hashes":ea.fingerprints(own),
        "development_networks":list(DEVELOPMENT),"confirmation_networks":list(CONFIRMATION),"excluded_networks":[360107],
        "map":"beta_new = beta_VB + solve(sym(H), sum_t Fisher_score_A); lag-major row coordinates; scope A",
        "HFD_substitution":"sym(saved raw_information[1e-4]); same saved SUM score; no penalty or extra T factor",
        "tail_rule":"user approved: >=25% reduction in BOTH q99 and max of off-diagonal correction norm AND correction D2",
        "FPR_materiality":.10,"TPR_loss_max":.10,"continuous_materiality":.25,
        "calibration_majority":"at least three of four MATERIAL improvements; same raw-metric change convention as 36EA",
        "near_VB_extreme":"no added FPR-proximity threshold; frozen TPR guardrail excludes signal-loss endpoint",
        "mechanism_rule":"operator support: tail rule + material FPR gain + TPR guardrail; residual score-equation evidence: >=25% mean truth-distance inflation versus VB in BOTH active/null groups and failed eligibility, without a promising candidate; otherwise conservative ambiguity",
        "reproduction_rtol":1e-10,"reproduction_atol":1e-12,
        "solve_residual_rule":"norm(H delta-g)/norm(g) <= 1e-10 + 1e-12/norm(g)",
        "spectral_roundoff_rule":"relative reconstruction <= max(1e-10, dimension*eps*condition)",
        "numerical_rank_rule":"unchanged conditioning(): sigma > dimension*eps*sigma_max",
        "confirmation_gate":"HFD_DB_PROMISING only; fixed formula; no candidate tuning",
        "bootstrap_resamples":5000,"bootstrap_seed":360099,"BLAS_threads":1,
        "new_fits":False,"new_HFD":False,"36EC_executed":False}


def load_network(n,config):
    source=next(s for s in config["sources"] if s["true_network_id"] == n)
    rows={i:checkpoint_load(SOURCE/f"checkpoints/PRIMARY/network_{n}/row_{i}/row_result.pkl",config["parent_digest"]) for i in range(20)}
    if n in DEVELOPMENT:
        inputs=checkpoint_load(EA/f"artifacts/inputs_{n}.pkl",config["ea_digest"])
        ea_saved=checkpoint_load(EA/f"artifacts/network_{n}.pkl",config["ea_digest"])
        if inputs is None:raise ValueError("Missing exact saved 36EA inputs")
        # Verify the covariance against its authoritative 36D source too.
        for i,row in rows.items():
            for j,edge in row["edge_results"].items():
                if not bitwise_equal(inputs["covariance"][i,j],edge["covariance"]):raise ValueError("36EA/36D covariance mismatch")
    else:
        primary=checkpoint_load(SOURCE/f"artifacts/primary_{n}.pkl",config["parent_digest"])
        summary=checkpoint_load(source["summary_path"],source["source_digest"])
        uq=checkpoint_load(source["uq_path"],source["uq_digest"])
        inputs=extract_inputs(primary,summary,uq,rows);ea_saved=None
    old=checkpoint_load(SOURCE/f"checkpoints/PRIMARY/network_{n}/old_information.pkl",config["parent_digest"])
    reconstructed,reproduction=reconstruct_old(inputs,old)
    if ea_saved is not None:
        # Reproduce the endpoints before any HFD replacement is evaluated.
        endpoints=evaluate_three(inputs,inputs["center"],ea_saved)
        del endpoints
    for value in inputs.values():
        if isinstance(value,np.ndarray):value.flags.writeable=False
    return {"inputs":inputs,"old":old,"rows":rows,"ea_saved":ea_saved,"reconstructed":reconstructed,"reproduction":reproduction}


def analyze(saved,root,digest):
    inputs=saved["inputs"];n=inputs["meta"]["true_network_id"]
    path=root/f"artifacts/network_{n}.pkl"
    result=checkpoint_load(path,digest)
    if result is not None:return result
    covariance_hash=array_hash(inputs["covariance"])
    result=row_analysis(inputs,saved["old"],saved["rows"])
    result.update(evaluate_three(inputs,result["center"],saved["ea_saved"]))
    if covariance_hash != array_hash(inputs["covariance"]):raise AssertionError("HFD covariance changed")
    result["covariance_hash"]=covariance_hash
    result["reproduction"]=saved["reproduction"]
    checkpoint_save(result,path,digest)
    loaded=checkpoint_load(path,digest)
    if not bitwise_equal(result["center"],loaded["center"]):raise AssertionError("Candidate center changed in serialization")
    return loaded


def manifest(config,saved_by_network):
    rows=[{"source_file":p,"source_SHA256":h,"quantity":"protected provenance file","network_id":"","shape":"","dtype":""} for p,h in config["protected_inputs"].items()]
    for n,saved in saved_by_network.items():
        old_path=str(SOURCE/f"checkpoints/PRIMARY/network_{n}/old_information.pkl")
        for key,value in (("OLD_information",saved["old"]["information"]),("saved_Fisher_scores",saved["old"]["scores"]),
                          ("A_VB",saved["inputs"]["point"]),("saved_beta_db",saved["inputs"]["center"])):
            p=old_path if key in ("OLD_information","saved_Fisher_scores") else str(EA/f"artifacts/inputs_{n}.pkl" if n in DEVELOPMENT else SOURCE/f"artifacts/primary_{n}.pkl")
            rows.append({"source_file":p,"source_SHA256":config["protected_inputs"][p],"quantity":key,"network_id":n,
                "shape":str(value.shape),"dtype":str(value.dtype),"array_SHA256":array_hash(value)})
        for i,row in saved["rows"].items():
            p=str(SOURCE/f"checkpoints/PRIMARY/network_{n}/row_{i}/row_result.pkl")
            value=row["raw_information"][1e-4]
            rows.append({"source_file":p,"source_SHA256":config["protected_inputs"][p],"quantity":"HFD_raw_information_epsilon_1e-4",
                "network_id":n,"target":i,"shape":str(value.shape),"dtype":str(value.dtype),"array_SHA256":array_hash(value)})
    return rows


def verification_tests():
    import io,unittest
    from contextlib import redirect_stdout,redirect_stderr
    stream=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromName("tests.test_debiasing_operator_geometry")
    suite.addTests(unittest.defaultTestLoader.loadTestsFromName("tests.test_center_geometry"))
    for name in ("tests.test_joint_edge_geometry.GeometryTests.test_rho_preserves_every_marginal_variance_and_endpoints",
                 "tests.test_joint_edge_geometry.GeometryTests.test_floor_uses_p5_not_number_of_sources_and_mahalanobis_decomposes",
                 "tests.test_joint_edge_geometry.GeometryTests.test_pilot_raw_and_OAS_on_same_unbiased_scale",
                 "tests.test_edge_orthogonal_uq.EdgeOrthogonalUQTests.test_network_bootstrap_uses_paired_network_differences"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    with redirect_stdout(stream),redirect_stderr(stream):result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    return {"passed":result.wasSuccessful(),"tests_run":result.testsRun,"log":stream.getvalue()}


def run(verify_only=False):
    from src.stats.debiasing_operator_reporting import finish,write_design_notes
    started=time.perf_counter();config=configuration();root,digest=initialize_directory(config)
    if (root/"_COMPLETED.json").exists():
        ea.verify_sources(config,root);print("36EB already complete.",flush=True);return
    tests=verification_tests();atomic_json(tests,root/"implementation_verification.json")
    if not tests["passed"]:raise RuntimeError("36EB verification tests failed")
    saved_by_network={};results=[];timings=[];checks=[];bootstrap=[]
    try:
        with prohibit_expensive_computations() as guard:
            write_design_notes(root)
            for n in DEVELOPMENT:
                with measured("load_and_reproduce_OLD_map",true_network_id=n) as timing:
                    saved_by_network[n]=load_network(n,config)
                timings.append(timing)
                checks.append({"true_network_id":n,"rows":saved_by_network[n]["reproduction"],"passed":True})
            atomic_json({"passed":True,"networks":checks,"36EA_endpoints_reproduced":True},root/"reproduction_check.json")
            atomic_csv(manifest(config,saved_by_network),root/"source_manifest.csv")
            if not verify_only:
                for n in DEVELOPMENT:
                    with measured("saved_operator_SVD_solves_and_center_comparison",true_network_id=n) as timing:
                        results.append(analyze(saved_by_network[n],root,digest))
                    timings.append(timing)
                metrics=[v for r in results for v in r["metrics"]];edges=[v for r in results for v in r["edges"]];rows=[v for r in results for v in r["rows"]]
                decision=decide(metrics,edges,rows)
                path=root/"development_decision.json"
                if path.exists() and json.loads(path.read_text()) != decision:raise ValueError("Frozen development decision changed on resume")
                atomic_json(decision,path)
                print("36EB development:",decision["mechanism"],decision["candidate_status"],flush=True)
                confirmation={"status":"NOT_RUN_DEVELOPMENT_GATE_FAILED"}
                if decision["candidate_status"] == "HFD_DB_PROMISING":
                    for n in CONFIRMATION:
                        with measured("confirmation_saved_operator_comparison",true_network_id=n) as timing:
                            saved_by_network[n]=load_network(n,config)
                            results.append(analyze(saved_by_network[n],root,digest))
                        timings.append(timing)
                    confirm_metrics=[v for r in results for v in r["metrics"] if v["split"] == "confirmation"]
                    df=pd.DataFrame(confirm_metrics)
                    old=df.loc[df.covariance_estimator == OLD].sort_values("true_network_id")
                    new=df.loc[df.covariance_estimator == NEW].sort_values("true_network_id")
                    confirmation={"status":"evaluated_frozen_candidate","FPR_reduction_vs_OLD":float(old.zero_FPR.mean()-new.zero_FPR.mean()),
                        "TPR_change_vs_OLD":float(new.TPR.mean()-old.TPR.mean()),"independent_networks":2}
                    confirmation["replicated_material_FPR_and_TPR_guardrail"]=bool(confirmation["FPR_reduction_vs_OLD"] >= .1 and confirmation["TPR_change_vs_OLD"] >= -.1)
                    for metric in ("zero_FPR","TPR","active_marginal_coverage","active_zSD","active_group_coverage","active_D2"):
                        bootstrap.append({"difference":"HFD-CONSISTENT minus OLD-DB",**paired_network_bootstrap(new[metric].to_numpy(),old[metric].to_numpy(),metric,5000,360099),
                            "interpretation":"two independent networks; descriptive sensitivity only"})
                finish(root,config,results,decision,confirmation,bootstrap)
                atomic_csv(manifest(config,saved_by_network),root/"source_manifest.csv")
                atomic_json({"passed":True,"networks":[{"true_network_id":n,"passed":True,"rows":s["reproduction"]} for n,s in saved_by_network.items()],
                    "36EA_endpoints_reproduced":True},root/"reproduction_check.json")
        atomic_json(guard,root/"expensive_computation_guard.json")
        ea.verify_sources(config,root)
        total={"operation":"whole_invocation_including_provenance","wall_seconds":time.perf_counter()-started,
            "peak_RAM_bytes":peak_ram_bytes(),"peak_RAM_scope":"process_lifetime"}
        atomic_csv(timings+[total],root/"runtime_summary.csv")
        if not verify_only:
            report=root/"execution_report.md";report.write_text(report.read_text(encoding="utf8").replace("RUNTIME_PLACEHOLDER",f"{total['wall_seconds']:.2f} seconds; peak RAM {total['peak_RAM_bytes']/2**20:.1f} MiB"),encoding="utf8")
            atomic_json({"status":"completed","configuration_digest":digest,"recommendation":decision["recommendation"],
                "source_inputs_unchanged":True,"confirmation_status":confirmation["status"],"36EC_executed":False},root/"_COMPLETED.json")
            print(f"36EB complete in {total['wall_seconds']:.1f}s: {decision['recommendation']}",flush=True)
        else:print("36EB OLD correction and 36EA endpoint reproduction passed. HFD candidate not evaluated.",flush=True)
    except Exception as error:
        atomic_json({"status":"stopped","reason":str(error),"recommendation":"MANUAL_REVIEW_REQUIRED"},root/"_STOPPED.json")
        (root/"execution_report.md").write_text("# 36EB stopped\n\n"+str(error)+"\n\nMANUAL_REVIEW_REQUIRED\n",encoding="utf8")
        ea.verify_sources(config,root)
        raise
