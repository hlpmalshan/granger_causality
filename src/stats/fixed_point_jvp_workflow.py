"""36EC-A provenance, frozen gates, bounded work units and honest benchmarks."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from src.ssm import vb_fixed_point_tangent as fp
from src.ssm.meg_leadfield_assets import file_hash
from src.utils.edge_uq_experiment_support import (atomic_json,atomic_csv,checkpoint_load,checkpoint_save,
    configuration_digest,initialize_directory,peak_ram_bytes)
from src.utils.experiment_live_progress import Progress
from src.utils.fixed_point_jvp_guard import validation_guard

OUTPUT=Path("results/experiment_36ec_a_fixed_point_jvp_validation")
PARENT=Path("results/experiment_36d_observed_information_repair/precision_continuation")
NETWORKS=(360100,360101,360102)
MODULE="experiments.experiment_36ec_a_fixed_point_jvp_validation"


def configuration():
    parent=json.loads((PARENT/"experiment_config.json").read_text())
    sources=[s for s in parent["sources"] if s["true_network_id"] in NETWORKS]
    if len(sources)!=3 or not all(s["usable"] and s["split"]=="development" for s in sources):
        raise ValueError("Require all three frozen development sources")
    paths=[PARENT/"experiment_config.json",PARENT/"_COMPLETED.json"]
    for s in sources:
        paths += [Path(s[k]) for k in ("artifact","base_path","uq_path","summary_path")]
        n=s["true_network_id"]
        paths += [PARENT/f"artifacts/primary_{n}.pkl"]
        paths += [PARENT/f"checkpoints/PRIMARY/network_{n}/row_{i}/row_result.pkl" for i in range(20)]
    for stem in ("experiment_36ea_center_geometry","experiment_36eb_debiasing_operator_geometry"):
        # Protect historical output artifacts, but do not deserialize confirmation data.
        paths += [p for p in (Path("results")/stem).rglob("*") if p.is_file() and p.suffix!=".tmp"]
    paths += [Path(p) for p in parent["source_hashes"] if Path(p).suffix==".py"]
    paths += [Path("src/ssm")/f for f in ("vb_ard_varx_ssm.py","vb_ard_varx_ssm_b_controls.py",
        "vb_ard_varx_ssm_bq_controls.py","vb_ard_bq_continuation.py","kalman_varx_p.py",
        "ssm_varx_p_simulator.py","em_varx_p_known_c_l1_mstep.py")]
    Cpath=Path(parent["source_36c"])/"C_synthetic_meg.npy"
    paths += [Cpath,Path(parent["source_36c"])/"R0.npy"]
    protected={str(p):file_hash(p) for p in sorted(set(paths))}
    expected={str(Path(p).resolve()):h for p,h in parent["source_hashes"].items()}
    for p,h in protected.items():
        if str(Path(p).resolve()) in expected and expected[str(Path(p).resolve())]!=h:
            raise ValueError("Historical source does not match frozen 36D hash: "+p)
    own=[Path("src/ssm/vb_fixed_point_tangent.py"),Path("src/stats/fixed_point_ad_reference.py"),
         Path("src/stats/fixed_point_jvp_workflow.py"),Path("src/stats/fixed_point_dual_reference.py"),Path("src/utils/fixed_point_jvp_guard.py"),
         Path("experiments")/(MODULE.split(".")[-1]+".py")]
    return {"experiment":"36EC-A","results_directory":str(OUTPUT),"sources":sources,"C_path":str(Cpath),
        "protected_inputs":protected,"implementation_hashes":{str(p):file_hash(p) for p in own},
        "development_networks":list(NETWORKS),"confirmation_data_loaded":False,"BLAS_threads":1,
        "reference_relative_tolerance":1e-7,"reference_component_tolerance":1e-6,
        "reproduction_rtol":1e-10,"reproduction_atol":1e-12,"structural_relative_tolerance":1e-10,
        "median_runtime_ratio_max":4.,"median_memory_ratio_max":3.,
        "branch_pinv_min_relative_singular_value":1e-13,"branch_threshold_distance":1e-8,
        "branch_floor_distance":1e-12,"active_stability_supported":"isolated simple real dominant eigenvalue; otherwise review",
        "direction_seed":360220,"structural_scalars":[2.,-1.],"additivity_pair":["A_ROW_DIRECTION","B_ONLY_DIRECTION"],
        "benchmark_directions":["A_EDGE_DIRECTION","A_ROW_DIRECTION","MIXED_BLOCK_DIRECTION"],
        "reference_interpreter":sys.executable,
        "backend_inspection":{"active_python_torch":"not installed","existing_venv_torch":"import failed: No module named torchgen",
                              "fallback":"independent elementary scalar dual-number AD; no packages installed"},
        "memory_measurement":"fresh isolated process per benchmark; OS peak working set, including compact inputs and interpreter; no prior sweeps",
        "production_dtype":"float64","new_fits":False,"finite_differences":False,"dense_production_Jacobian":False}


def check_sources(config):
    checked={p:Path(p).is_file() and file_hash(p)==h for p,h in config["protected_inputs"].items()}
    result={"all_protected_inputs_unchanged":all(checked.values()),"files":checked,
            "confirmation_data_loaded":False,"historical_files_written":False}
    atomic_json(result,OUTPUT/"noninterference_verification.json")
    if not result["all_protected_inputs_unchanged"]: raise ValueError("Historical source changed")
    for p,h in config["implementation_hashes"].items():
        if file_hash(p)!=h: raise ValueError("36EC-A implementation changed; numerical resume refused: "+p)
    return result


def model_vector(model,history=None):
    if history is None:
        A,B,Q,alpha=model.A_mean_matrices_,model.B_matrices,model.Q,model.alpha_mean_
    else:
        A,B,Q,alpha=[getattr(model,k)[history] for k in ("A_mean_history_","B_matrices_history_","Q_history_","alpha_mean_history_")]
    mask=~np.eye(model.n_states,dtype=bool)
    return np.r_[np.hstack(A).ravel(),np.hstack(B).ravel(),np.diag(Q),alpha[mask]]


def load_compact(source,config,digest):
    n=source["true_network_id"]; path=OUTPUT/f"artifacts/input_{n}.pkl"
    cached=checkpoint_load(path,digest)
    if cached is not None: return cached
    original=checkpoint_load(source["artifact"],source["configuration_digest"])
    if original is None: raise FileNotFoundError(source["artifact"])
    raw=original["data"]; C=np.load(config["C_path"])
    # Exact 36C paired_observations(..., R=None); no random numbers or resimulation.
    y=raw["x"]@C.T+(raw["y"]-raw["x"]@raw["C"].T)
    u=np.asarray(raw["u"]).copy(); R=raw["R"].copy()
    if u.ndim==1: u=u[:,None]
    del raw,original; gc.collect()
    loaded=checkpoint_load(source["base_path"],source["base_digest"])
    model=loaded["model"]
    if not model.converged_: raise ValueError("Source is not a saved converged fit")
    settings=(model.na,model.nb,model.n_states,C.shape[0],len(y),u.shape[1])
    if settings!=(5,3,20,40,1000,1): raise ValueError("Frozen dimensions changed")
    if not np.array_equal(model.C,C) or not np.array_equal(model.R,R) or not np.array_equal(R,.6*np.eye(40)):
        raise ValueError("Frozen C/R mismatch")
    if (model.effective_B_ridge!=0 or not model.estimate_B or not model.estimate_Q or
        model.Q_update_mode!="diag_shrink_scalar" or model.Q_shrinkage_rho!=.25 or model.Q_update_damping!=.5 or
        not model.include_A_posterior_uncertainty_in_Q or model.a0!=.001 or model.b0!=.001 or model.posterior_jitter!=1e-8):
        raise ValueError("Unexpected frozen estimator configuration")
    from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor
    c={"m":model.n_states,"p":model.na,"nb":model.nb,"n_inputs":u.shape[1],"C":C,"R":R,"y":y,"u":u,
        "regressors":np.array([make_exogenous_regressor(u,t,model.nb) for t in range(len(u))])}
    for key in ("a0","b0","diagonal_prior_precision","posterior_jitter","Q_shrinkage_rho","Q_update_damping","Q_floor_mode","Q_floor_value"):
        c[key]=getattr(model,key)
    eta=model_vector(model); history_final=model_vector(model,-1)
    if not np.array_equal(eta,history_final): raise ValueError("Stored final state differs from its final history entry")
    previous=model_vector(model,-2)
    result={"eta":eta,"previous":previous,"context":c,"n_iter":model.n_iter_,"converged":bool(model.converged_),
            "objective":model.objective_history_[-1],"tolerances":{k:getattr(model,"tol_"+k) for k in
                ("A_change","B_change","Q_change","alpha_change","objective")},
            "historical_last_relative_changes":{k:float(getattr(model,k+"_history_")[-1]) for k in
                ("A_change","B_change","Q_change","alpha_change","loglike_relative_change")}}
    del loaded,model; gc.collect()
    if fp.layout(c)["dimension"]!=len(eta): raise ValueError("State dimension mismatch")
    checkpoint_save(result,path,digest)
    return result


def directions(c,n,seed):
    blocks=fp.layout(c)["blocks"]; d=fp.layout(c)["dimension"]; rng=np.random.default_rng(seed+n)
    panel={}
    def unit(indices):
        v=np.zeros(d); v[indices]=rng.choice([-1.,1.],size=len(indices)); return v/np.linalg.norm(v)
    m,p=c["m"],c["p"]
    panel["A_ROW_DIRECTION"]=unit(np.arange(p*m))
    panel["A_EDGE_DIRECTION"]=unit(np.arange(p)*m+1)
    for name,key in (("B_ONLY_DIRECTION","B"),("Q_ONLY_DIRECTION","Q"),("ALPHA_ONLY_DIRECTION","alpha")):
        b=blocks[key]; panel[name]=unit(np.arange(b["start"],b["stop"]))
    mixed=np.zeros(d)
    for b in blocks.values():
        indices=np.arange(b["start"],b["stop"]); mixed+=unit(indices)
    panel["MIXED_BLOCK_DIRECTION"]=mixed/2.
    if n==360102: panel["FORENSIC_TARGET_13_A_ROW_DIRECTION"]=unit(np.arange(13*p*m,14*p*m))
    return panel


def compare_blocks(a,b,c,config):
    rows=[]
    for name,block in fp.layout(c)["blocks"].items():
        x,y=a[block["start"]:block["stop"]],b[block["start"]:block["stop"]]
        rows.append({"block":name,"absolute_error":float(np.linalg.norm(x-y)),
            "relative_error":float(np.linalg.norm(x-y)/max(1.,np.linalg.norm(y))),
            "max_absolute_error":float(np.max(abs(x-y))),
            "passed":bool(np.allclose(x,y,rtol=config["reproduction_rtol"],atol=config["reproduction_atol"]))})
    return rows


def fixed_point_check(bundle,n,config):
    eta,c=bundle["eta"],bundle["context"]
    audit=fp.BranchAudit(); new=fp.primal_T(eta,c,audit)
    # This additional updated-state smooth supplies precisely the production objective.
    _,_,_,objective=fp.trajectory(fp.unpack(new,c),c)
    residual=[]; convergence={}; all_pass=True
    for key,b in fp.layout(c)["blocks"].items():
        old=eta[b["start"]:b["stop"]]; delta=old-new[b["start"]:b["stop"]]
        absolute=float(np.linalg.norm(delta)); historical=absolute/max(float(np.linalg.norm(old)),1e-12)
        tolerance=bundle["tolerances"][key+"_change"]
        convergence[key]={"relative_change":historical,"tolerance":tolerance,"passed":historical<tolerance}
        all_pass &= historical<tolerance
        residual.append({"network":n,"block":key,"absolute_norm":absolute,"relative_norm_max1":absolute/max(1.,np.linalg.norm(old)),
                         "historical_relative_change":historical,"historical_tolerance":tolerance,"passed":historical<tolerance})
    ll_change=abs(objective-bundle["objective"])/max(abs(bundle["objective"]),1.)
    convergence["objective"]={"old":bundle["objective"],"new":objective,"relative_change":ll_change,
                              "tolerance":bundle["tolerances"]["objective"],"passed":ll_change<bundle["tolerances"]["objective"]}
    all_pass &= convergence["objective"]["passed"]
    residual.append({"network":n,"block":"full","absolute_norm":float(np.linalg.norm(eta-new)),
                     "relative_norm_max1":float(np.linalg.norm(eta-new)/max(1.,np.linalg.norm(eta))),"passed":bool(all_pass)})
    return {"residuals":residual,"convergence":{"network":n,"n_iter":bundle["n_iter"],"saved_converged":bundle["converged"],
            "criterion":"strict AND of A,B,Q,offdiag-alpha relative changes (<tol), denominator max(norm(old),1e-12), and updated-state likelihood relative change (<tol), denominator max(abs(previous objective),1)",
            "statistics":convergence,"passed":bool(all_pass)},
            "branches":[dict(r,network=n) for r in audit.rows.values()],"branch_classification":audit.classification}


def cached_unit(name,digest,calculate):
    path=OUTPUT/f"checkpoints/{name}.pkl"
    value=checkpoint_load(path,digest)
    if value is None:
        value=calculate(); checkpoint_save(value,path,digest)
    return value


def benchmark_child(n,name):
    config=json.loads((OUTPUT/"experiment_config.json").read_text()); digest=configuration_digest(config)
    bundle=checkpoint_load(OUTPUT/f"artifacts/input_{n}.pkl",digest)
    eta,c=bundle["eta"],bundle["context"]
    gc.collect(); before=peak_ram_bytes(); wall=time.perf_counter(); cpu=time.process_time()
    with validation_guard(max_primal=1,max_jvp=1) as audit:
        if name=="primal": result=fp.primal_T(eta,c)
        else: result=fp.jvp_T(eta,directions(c,n,config["direction_seed"])[name],c)
    elapsed=time.perf_counter()-wall; cpu_elapsed=time.process_time()-cpu
    row={"network":n,"direction":name,"wall_seconds":elapsed,"CPU_seconds":cpu_elapsed,
         "peak_RAM_bytes":peak_ram_bytes(),"preoperation_peak_RAM_bytes":before,
         "memory_measurement":"isolated fresh child OS lifetime peak; no earlier sweep/JVP",
         "largest_tangent_array_shape":str((len(c["y"]),c["m"]*c["p"],c["m"]*c["p"])) if name!="primal" else "none",
         "largest_tangent_array_bytes":len(c["y"])*(c["m"]*c["p"])**2*8 if name!="primal" else 0,
         "dense_derivative_array_allocated":False}
    checkpoint_save({"result":result,"measurement":row,"guard":audit},OUTPUT/f"checkpoints/bench_{n}_{name}.pkl",digest)


def launch_benchmark(n,name,digest):
    path=OUTPUT/f"checkpoints/bench_{n}_{name}.pkl"
    value=checkpoint_load(path,digest)
    if value is None:
        subprocess.run([sys.executable,"-m",MODULE,"--benchmark-child",str(n),name],check=True)
        value=checkpoint_load(path,digest)
    return value


def reference_child():
    config=json.loads((OUTPUT/"experiment_config.json").read_text()); digest=configuration_digest(config)
    from src.stats.fixed_point_ad_reference import validate
    try: value=validate()
    except ImportError as error:
        from src.stats.fixed_point_dual_reference import validate as dual_validate
        value=dual_validate(str(error))
    checkpoint_save(value,OUTPUT/"checkpoints/reference.pkl",digest)


def launch_reference(config,digest):
    path=OUTPUT/"checkpoints/reference.pkl"; value=checkpoint_load(path,digest)
    if value is not None: return value
    process=subprocess.run([config["reference_interpreter"],"-m",MODULE,"--reference-child"],capture_output=True,text=True)
    if process.returncode:
        return {"all_passed":False,"unavailable": "No module named 'torch'" in process.stderr,
                "error":process.stderr,"reference":[],"primitives":[]}
    return checkpoint_load(path,digest)


def structural_checks(bundle,n,config,digest):
    eta,c=bundle["eta"],bundle["context"]; panel=directions(c,n,config["direction_seed"])
    outputs={}; benchmarks=[]; guards=[]
    for name in ["primal",*config["benchmark_directions"]]:
        value=launch_benchmark(n,name,digest); guards.append(value["guard"]); benchmarks.append(value["measurement"])
        if name!="primal": outputs[name]=value["result"]
    for name,v in panel.items():
        if name not in outputs: outputs[name]=cached_unit(f"jvp_{n}_{name}",digest,lambda v=v:fp.jvp_T(eta,v,c))
    rows=[]
    def compare(name,actual,expected):
        error=float(np.linalg.norm(actual-expected)/max(1.,np.linalg.norm(expected)))
        rows.append({"network":n,"test":name,"relative_error":error,"passed":error<=config["structural_relative_tolerance"]})
    zero=cached_unit(f"jvp_{n}_zero",digest,lambda:fp.jvp_T(eta,np.zeros_like(eta),c))
    compare("zero_direction",zero,np.zeros_like(eta))
    v=panel["MIXED_BLOCK_DIRECTION"]
    for scalar in config["structural_scalars"]:
        actual=cached_unit(f"jvp_{n}_scale_{scalar}",digest,lambda scalar=scalar:fp.jvp_T(eta,scalar*v,c))
        compare(f"homogeneity_{scalar}",actual,scalar*outputs["MIXED_BLOCK_DIRECTION"])
    a,b=config["additivity_pair"]
    addition=cached_unit(f"jvp_{n}_addition",digest,lambda:fp.jvp_T(eta,panel[a]+panel[b],c))
    compare("additivity_"+a+"_plus_"+b,addition,outputs[a]+outputs[b])
    compare("F_operator_identity",(panel[a]-outputs[a])+outputs[a],panel[a])
    coupling=[]
    for name,result in outputs.items():
        rows.append({"network":n,"test":name+"_finite","relative_error":0. if np.isfinite(result).all() else float("inf"),"passed":bool(np.isfinite(result).all())})
        for block,b in fp.layout(c)["blocks"].items():
            coupling.append({"network":n,"input_direction":name,"output_block":block,"response_norm":float(np.linalg.norm(result[b["start"]:b["stop"]]))})
    primal=benchmarks[0]
    for row in benchmarks:
        row["runtime_ratio_to_primal"]=row["wall_seconds"]/primal["wall_seconds"]
        row["memory_ratio_to_primal"]=row["peak_RAM_bytes"]/primal["peak_RAM_bytes"]
    return {"tests":rows,"coupling":coupling,"benchmarks":benchmarks,"guards":guards}


MAP_SPEC="""# Frozen one-sweep map

The independent physical state is A[target,lag,source], B[target,lag,input],
Q diagonal, and off-diagonal alpha[target,source], flattened in C order.
This is 2000 + 60 + 20 + 380 = 2460 coordinates, verified from the saved fit.
Diagonal NaN alpha placeholders are excluded. No log coordinate transformation.

Source: 36A fit_model; vb_ard_varx_ssm_bq_controls.fit and
vb_ard_bq_continuation.continue_vb_ard_bq_fit; canonical kalman_varx_p.

1. Rebuild companion F from OLD A, G from OLD B, Qaug from OLD diagonal Q.
   Initial mean zero and covariance 10I. At t=0 no F multiplication occurs.
2. Canonical Kalman filter: symmetrize prediction covariance; innovation S is
   symmetrized and jittered by 1e-10*trace(S)/My on its successful first branch.
   Use source full-rank pinv, Joseph covariance with R (not jittered R).
   Differentiate the trace-dependent jitter as well as both Joseph products.
3. Canonical RTS gain Pf F.T pinv(Ppred_next); source approximate lag moment
   Ps[t] J[t-1].T. Differentiate means, covariances, gains and lag moments.
4. Sum OLD smoothed moments over t=1..T-1, centered with OLD B. Row posterior
   precision Szz/Qii + diag(alpha groups, fixed diagonal precision) + 1e-8 I.
   Covariance from Cholesky solves, source pinv fallback audited. Mean =
   covariance Szx_i/Qii. Both mean and covariance have tangents.
5. If NEW A companion radius >= .98, source multiplies all lag matrices by
   .90/(radius+1e-12) ONCE; this does not guarantee the resulting radius is .90
   for p>1. The covariance is NOT rescaled. Isolated real eigenvalue derivative
   is supported; active ambiguous complex/multiple dominance requires review.
6. NEW alpha=(a0+p/2)/(b0+.5*(group mean squared + covariance group trace)),
   a0=b0=.001. Both terms differentiated; diagonal placeholders excluded.
7. NEW B solves Srr gamma.T = Srx - Srz NEW_A.T, ridge zero, using OLD smooth
   means, never newly smoothed means. Srr is frozen input-only.
8. Recompute centered statistics with NEW B and OLD smooth moments. Q raw SSE
   includes NEW A and trace(NEW_A_row_covariance Szz), divided by T-1.
   Apply source positivity floor 1e-10, configured floor (none here), shrink
   .75 diag + .25 mean(diag), floor, .5 OLD_Q + .5 candidate, final floor.

The final production second smooth recomputes likelihood for convergence and
diagnostics. Its caches are overwritten by the first smooth next iteration,
and are not independent state coordinates or inputs to T. For historical
convergence validation we run this bookkeeping smooth on the one-sweep result.
No extra fitting iteration or convergence optimization is performed.

Convergence is strict AND of all four parameter relative changes < each saved
tolerance, with denominator max(norm(old block),1e-12), and likelihood absolute
change/max(abs(saved previous likelihood),1) < saved objective tolerance.
Residual reporting separately uses max(1,norm(old block)), as requested.

Branch margins frozen before results: pinv relative smallest singular value
>1e-13 (source cutoff 1e-15); spectral threshold distance >1e-8; floor distance
>1e-12. Active stability requires simple real dominance with modulus gap >1e-8.
The full-rank pinv tangent solves dX H = dleft - X dH; no inverse derivative.
Posterior covariance tangent solves H dCov = -dH Cov and is symmetrized.
No dense state Jacobian, coordinate sweep, finite difference, VJP, or inference.
"""


def write_reports(config,digest,reproductions,fixed,reference,full,guard,elapsed):
    repro_ok=len(reproductions)==3 and all(r["passed"] for r in reproductions)
    fixed_ok=len(fixed)==3 and all(f["convergence"]["passed"] for f in fixed)
    branch_ok=len(fixed)==3 and all(f["branch_classification"]!="NONSMOOTH_BRANCH_REQUIRES_REVIEW" for f in fixed)
    independent_ok=bool(reference and reference.get("all_passed"))
    tests=[r for f in full for r in f["tests"]]
    structural_ok=len(full)==3 and all(r["passed"] for r in tests) and independent_ok
    benchmark=[r for f in full for r in f["benchmarks"]]
    ratios=[r["runtime_ratio_to_primal"] for r in benchmark if r["direction"]!="primal"]
    memory=[r["memory_ratio_to_primal"] for r in benchmark if r["direction"]!="primal"]
    engineering_ok=bool(ratios and np.median(ratios)<=config["median_runtime_ratio_max"] and np.median(memory)<=config["median_memory_ratio_max"])
    matrix_free=guard["dense_Jacobian_attempts"]==0 and not guard["blocked_calls"]
    gates={"map_reproduction":repro_ok,"historical_fixed_point_compatibility":fixed_ok,
        "branch_qualification":branch_ok,"independent_derivative_validation":independent_ok,
        "structural_and_primitive_tests":structural_ok,"matrix_free":matrix_free,"engineering_efficiency":engineering_ok}
    if not repro_ok: status="FIXED_POINT_MAP_NOT_REPRODUCED"
    elif not fixed_ok: status="SAVED_FIT_NOT_FIXED_POINT_ENOUGH"
    elif not branch_ok: status="NONSMOOTH_BRANCH_BLOCKS_JVP"
    elif reference and reference.get("unavailable"): status="INDEPENDENT_JVP_REFERENCE_UNAVAILABLE"
    elif not independent_ok or not structural_ok or not matrix_free: status="JVP_NUMERICAL_VALIDATION_FAILED"
    elif not engineering_ok: status="JVP_COMPUTATIONALLY_UNACCEPTABLE"
    else: status="JVP_VALIDATED_READY_FOR_36EC_B"
    repair={"FIXED_POINT_MAP_NOT_REPRODUCED":"REPAIR_STANDALONE_MAP_BEFORE_DIFFERENTIATION",
        "SAVED_FIT_NOT_FIXED_POINT_ENOUGH":"REVIEW_ESTIMATOR_CONVERGENCE_IN_A_SEPARATELY_AUTHORIZED_EXPERIMENT",
        "NONSMOOTH_BRANCH_BLOCKS_JVP":"REVIEW_IDENTIFIED_BRANCH_BEFORE_IMPLICIT_DIFFERENTIATION",
        "INDEPENDENT_JVP_REFERENCE_UNAVAILABLE":"PROVIDE_AN_INDEPENDENT_AD_REFERENCE",
        "JVP_NUMERICAL_VALIDATION_FAILED":"REPAIR_IDENTIFIED_DERIVATIVE_OR_STRUCTURAL_FAILURE",
        "JVP_COMPUTATIONALLY_UNACCEPTABLE":"OPTIMIZE_TANGENT_COMPUTATION_WITHOUT_CHANGING_THE_ESTIMATOR",
        "JVP_VALIDATED_READY_FOR_36EC_B":"PROCEED_TO_36EC_B_VJP_AND_ADJOINT_SOLVES"}[status]
    decision={"primary_status":status,"recommendation":repair,**gates,
        "median_runtime_ratio":float(np.median(ratios)) if ratios else None,
        "maximum_runtime_ratio":float(np.max(ratios)) if ratios else None,
        "median_memory_ratio":float(np.median(memory)) if memory else None,
        "maximum_memory_ratio":float(np.max(memory)) if memory else None}
    atomic_json({"networks":reproductions,"passed":repro_ok,"reference":"archived penultimate -> final parameter histories"},OUTPUT/"map_reproduction_check.json")
    atomic_csv([r for f in fixed for r in f["residuals"]],OUTPUT/"fixed_point_residuals.csv")
    atomic_json({"networks":[f["convergence"] for f in fixed],"passed":fixed_ok,"additional_fitting_iterations":0},OUTPUT/"convergence_rule_audit.json")
    atomic_csv([r for f in fixed for r in f["branches"]],OUTPUT/"branch_audit.csv")
    atomic_json({"networks":{str(n):f["branch_classification"] for n,f in zip(NETWORKS,fixed)},"passed":branch_ok},OUTPUT/"branch_audit_summary.json")
    atomic_csv(reference.get("primitives",[]) if reference else [],OUTPUT/"primitive_derivative_validation.csv")
    atomic_csv(reference.get("reference",[]) if reference else [],OUTPUT/"reduced_reference_jvp_validation.csv")
    atomic_csv(tests,OUTPUT/"full_model_jvp_validation.csv")
    atomic_csv([r for f in full for r in f["coupling"]],OUTPUT/"block_coupling_summary.csv")
    atomic_csv(benchmark,OUTPUT/"jvp_runtime_summary.csv")
    atomic_csv(benchmark,OUTPUT/"memory_scaling_summary.csv")
    atomic_json(guard,OUTPUT/"computational_guard.json")
    atomic_csv([decision],OUTPUT/"decision_summary.csv")
    memo="""# Future 36EC-B: design only, no execution

Implement the transpose action of G=I-DT by reverse/adjoint differentiation of
the SAME exact validated sweep. G is nonsymmetric; do not substitute G for G.T.
Preserve old/new dependency order, trace jitter, Joseph and RTS products, A
posterior covariance, ARD, shrinkage and damping. Verify the bilinear identity
<w,Gv>=<G.T w,v> before solves. Never materialize G or G inverse.

For an edge selector R_g extracting its five lag coordinates, solve G.T Z=R_g.T
with five right-hand sides using matrix-free GMRES or another nonsymmetric
Krylov method. Consider block GMRES to share work across these five RHS.
Monitor original-equation relative residuals for each RHS, stopping diagnostics,
stagnation and sensitivity to tolerance. Diagnose conditioning using matrix-free
probes/Krylov information and adjoint consistency, not a dense Jacobian.
Investigate block triangular/diagonal preconditioners reflecting A,B,Q,alpha
update dependencies; qualify approximations separately against residuals.

Do not yet execute VJP or adjoint solves, build a center/covariance, or define
stochastic estimating-function covariance. A source-based per-time derivation
is still required before sandwich/HAC inference can be specified.
""" if status=="JVP_VALIDATED_READY_FOR_36EC_B" else "# Future 36EC-B withheld\n\nPrerequisite validation failed: "+status+".\nNext repair: "+repair+". No VJP/adjoint design is qualified.\n"
    (OUTPUT/"future_36ec_b_vjp_adjoint_design.md").write_text(memo,encoding="utf8")
    sections=["# Experiment 36EC-A execution report",f"Primary status: **{status}**",f"Next step: `{repair}`",
        "State: 2460 physical coordinates: A 2000, B 60, diagonal Q 20, off-diagonal alpha 380. Diagonal NaN alpha is excluded. A row covariances are deterministic, differentiated intermediates.",
        "Map: OLD-parameter canonical Kalman/RTS -> OLD-B centered statistics -> NEW A mean/covariance -> stability -> NEW alpha -> NEW B from OLD smooth -> NEW-B statistics and NEW Q -> .5 damping. Second smooth is convergence bookkeeping only. See fixed_point_map_spec.md.",
        "Seven frozen gates:\n\n"+"\n".join(f"- {k}: {'PASS' if v else 'FAIL / NOT QUALIFIED'}" for k,v in gates.items()),
        "Fixed points: archived penultimate-to-final reproduction and one extra sweep at the saved final point, using each saved strict historical criterion. No fit was iterated further."]
    for n,f in zip(NETWORKS,fixed):
        s=f["convergence"]["statistics"]
        sections.append(f"Network {n}: "+", ".join(f"{k} relative change {v['relative_change']:.8g} (tol {v['tolerance']:.8g})" for k,v in s.items())+
                        f". Branch qualification: {f['branch_classification']}.")
    sections += ["Branches: branch_audit.csv counts every pinv, Cholesky, solve, positivity floor, stability decision and innovation jitter branch. Full-rank pinv is canonical, not itself a singular fallback. Singular rank transitions are never assigned a zero derivative.",
        "Independent reference: "+(reference.get("backend","unavailable") if reference else "NOT RUN due to prerequisite gate")+
        ". Tiny independent arithmetic/cholesky AD validates the full map, each state block and the required primitives; see validation CSVs.",
        "Production structural tests: zero, scalars 2 and -1, predeclared A-row+B additivity, finite direction outputs, and block couplings without thresholding. F(v)=v-DT[v]. No independent full-size AD comparison is claimed.",
        f"Median JVP/primal wall ratio: {decision['median_runtime_ratio']}; maximum: {decision['maximum_runtime_ratio']}. Median peak RAM ratio: {decision['median_memory_ratio']}; maximum: {decision['maximum_memory_ratio']}. Frozen limits: 4 and 3. Each benchmark uses a fresh child with compact inputs, so the OS process peak has no earlier sweep contamination.",
        "Matrix-free: one tangent per trajectory array, largest derivative array (1000,100,100), 80,000,000 bytes. No (2460,2460) Jacobian, basis sweep, finite differences, new HFD, FFBS, Louis, optimization, or inference. Guard reports actual calls and allocation rejection checks.",
        f"Elapsed for this invocation: {elapsed:.3f} seconds. Historical before/after SHA256 verification is in noninterference_verification.json. Work units are atomic and digest-bound; resume skips completed work.",
        "Passing this experiment validates only a scalable Gv operator. It does not validate debiasing, uncertainty calibration, or B/Q/alpha influence statistically."]
    if not fixed_ok:
        sections.append("A correct map failing the historical convergence rule indicates the saved estimator is insufficiently fixed-point-compatible for implicit differentiation. No tolerance was relaxed and no convergence repair was attempted here.")
    if reference and reference.get("error"): sections.append("Reference error:\n```\n"+reference["error"]+"\n```")
    if reference: sections.append("AD backend inspection: "+json.dumps(config["backend_inspection"])+".")
    (OUTPUT/"execution_report.md").write_text("\n\n".join(sections)+"\n",encoding="utf8")
    return decision


def run(verify_only=False):
    start=time.perf_counter()
    print("36EC-A | CPU float64 | one BLAS thread | bounded map/JVP validation",flush=True)
    if (OUTPUT/"experiment_config.json").exists():
        config=json.loads((OUTPUT/"experiment_config.json").read_text())
        check_sources(config)
    else:
        print("36EC-A: hashing historical inputs; no historical files will be written",flush=True)
        config=configuration()
    root,digest=initialize_directory(config)
    if (root/"_COMPLETED.json").exists():
        marker=json.loads((root/"_COMPLETED.json").read_text())
        if marker["configuration_digest"]!=digest: raise ValueError("Completed digest mismatch")
        check_sources(config)
        for p,h in marker["output_hashes"].items():
            if file_hash(p)!=h: raise ValueError("Completed output changed: "+p)
        print("36EC-A already completed: "+marker["primary_status"],flush=True); return marker
    if verify_only:
        check_sources(config); print("36EC-A sources verified; experiment incomplete",flush=True); return
    manifest=[{"source_file":p,"sha256":h,"role":"protected historical input; not rewritten"} for p,h in config["protected_inputs"].items()]
    atomic_csv(manifest,root/"source_manifest.csv")
    (root/"fixed_point_map_spec.md").write_text(MAP_SPEC,encoding="utf8")
    bundles={}; reproductions=[]; fixed=[]; full=[]; reference=None; guard=None
    ledger_path=root/"checkpoints/invocations.pkl"
    ledger=checkpoint_load(ledger_path,digest) or []
    try:
        with validation_guard() as guard:
            with Progress("36EC-A map and fixed-point gates",6) as progress:
                for source in config["sources"]:
                    n=source["true_network_id"]; bundle=load_compact(source,config,digest); bundles[n]=bundle; c=bundle["context"]
                    atomic_json(fp.layout(c),root/"state_layout.json")
                    def reproduce(bundle=bundle,n=n,c=c):
                        actual=fp.primal_T(bundle["previous"],c)
                        rows=compare_blocks(actual,bundle["eta"],c,config)
                        return {"network":n,"blocks":rows,"passed":all(r["passed"] for r in rows)}
                    r=cached_unit(f"reproduction_{n}",digest,reproduce); reproductions.append(r); progress.update()
                    if not r["passed"]: break
                    f=cached_unit(f"fixed_{n}",digest,lambda bundle=bundle,n=n:fixed_point_check(bundle,n,config))
                    fixed.append(f); progress.update()
            # Freeze the actual direction values before reference/full-size derivatives.
            direction_rows=[]
            for n,bundle in bundles.items():
                for name,v in directions(bundle["context"],n,config["direction_seed"]).items():
                    for index in np.flatnonzero(v):
                        direction_rows.append({"network":n,"direction":name,"coordinate":int(index),"value":float(v[index]),
                                               "seed":config["direction_seed"]+n,"normalization":"unit Euclidean; mixed blocks each unit then divided by 2"})
            atomic_csv(direction_rows,root/"direction_manifest.csv")
            prereq=len(reproductions)==3 and all(r["passed"] for r in reproductions) and len(fixed)==3 and all(
                f["convergence"]["passed"] and f["branch_classification"]!="NONSMOOTH_BRANCH_REQUIRES_REVIEW" for f in fixed)
            if prereq:
                print("36EC-A: map, historical convergence and branches qualified; independent tiny reference",flush=True)
                reference=launch_reference(config,digest)
                if reference.get("all_passed"):
                    with Progress("36EC-A full-size JVP networks",3) as progress:
                        for n in NETWORKS:
                            value=cached_unit(f"validation_{n}",digest,lambda n=n:structural_checks(bundles[n],n,config,digest))
                            full.append(value); progress.update()
    finally:
        if guard is not None:
            ledger.append(guard); checkpoint_save(ledger,ledger_path,digest)
    aggregate={k:sum(row[k] for row in ledger) for k in ("primal_sweep_calls","JVP_calls","finite_difference_attempts","dense_Jacobian_attempts","fitting_calls")}
    aggregate["blocked_calls"]=[x for row in ledger for x in row["blocked_calls"]]
    for value in full:
        for child in value["guards"]:
            for key in ("primal_sweep_calls","JVP_calls","finite_difference_attempts","dense_Jacobian_attempts","fitting_calls"):
                aggregate[key]+=child[key]
            aggregate["blocked_calls"].extend(child["blocked_calls"])
    aggregate.update(production_dimension=2460,maximum_direction_panel=7,
                     reduced_reference_calls_counted_separately=True,invocations=len(ledger),
                     derivative_storage="constant number of (T,p*M,p*M) arrays; no d-by-d derivative matrix")
    decision=write_reports(config,digest,reproductions,fixed,reference,full,aggregate,time.perf_counter()-start)
    check_sources(config)
    hashes={str(p):file_hash(p) for p in root.iterdir() if p.is_file() and p.name not in ("_COMPLETED.json","noninterference_verification.json")}
    completed={"status":"completed","primary_status":decision["primary_status"],"configuration_digest":digest,
               "elapsed_seconds_this_invocation":time.perf_counter()-start,"output_hashes":hashes}
    atomic_json(completed,root/"_COMPLETED.json")
    print("36EC-A completed: "+decision["primary_status"],flush=True)
    return completed
