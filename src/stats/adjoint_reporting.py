"""36EC-B reports distinguish measured gates, censored solves and pending work."""
import json
import numpy as np
from src.utils.edge_uq_experiment_support import atomic_json,atomic_csv,checkpoint_load,configuration_digest


SPEC="""# Exact fixed-point adjoint

The immutable forward operator is 36EC-A's Gv = v - DT(eta)[v]. The new
transpose is G.T w = w - DT(eta).T[w], in the same 2460 physical coordinates.
No dense production Jacobian, transpose, inverse, coordinate sweep or finite
difference is constructed. Diagonal NaN alpha placeholders are excluded.

Forward values are computed by the existing 36EC-A filter, RTS, statistics,
posterior, ARD, B, stability and Q routines. Scoped capture retains only named
filter/RTS caches: predicted/filtered means and covariances, smoothed means and
covariances, Kalman/RTS gains, and Cholesky factors of full-rank innovation and
predicted covariances. Lag primal is released after sufficient statistics.
There is no generic reverse-mode tape. Gains/factors are reused across RHS.

Reverse order: damped/shrunk/floored Q -> NEW-B-centered statistics -> B solve ->
NEW alpha -> stability -> A posterior mean AND covariance -> OLD-B-centered
statistics -> approximate lag moment -> RTS -> canonical Joseph-form filter.
All downstream moment contributions accumulate before trajectory adjoints.
RTS forward runs backward in time; its reverse runs forward. The filter adjoint
runs backward. Initial mean zero and covariance 10I are fixed. At t=0 there is
no F multiplication. Q damping sends .5 of its incoming adjoint directly to old Q.

For Hx=b, bar_b=solve(H.T,bar_x), bar_H=-bar_b x.T. For XH=L,
bar_L=solve(H,bar_X.T).T and bar_H=-X.T bar_L. Full-rank symmetric systems use
cached Cholesky factors, never a differentiated inverse. Symmetric covariance
adjoints are symmetrized. The source trace-dependent jitter adds
1e-10*trace(bar_S)/My * I to the raw innovation covariance adjoint. Floors and
active spectral scaling use the exact 36EC-A qualified branch derivative.

The posterior covariance adjoint receives BOTH ARD group trace and Q trace-SSE
contributions. Alpha diagonal placeholders never receive an independent adjoint.
B sends contributions to NEW A and OLD smooth means. Q uses NEW A/B/covariance
with OLD moments and divides by T-1, exactly as the validated primal.

Dominant storage scales as O(T*(p*M)^2), not O(d^2). The largest single cache or
adjoint is (1000,100,100), 80 MB. Reverse RTS overwrites the smooth adjoint
buffers with filtered adjoints and uses a separate prediction-adjoint buffer.
At companion dimension 400 each such trajectory becomes 1.28 GB (16x the
current size); retaining all caches/factors would be expensive. Future time-block
recomputation/checkpointing needs its own validation. It is not implemented here.

The optional four-term preconditioner is a FIXED LINEAR polynomial in the
transpose of the same update tail with trajectory moments held fixed. It is
sum_{k=0}^3 (DT_tail.T)^k, a numerical accelerator only. It omits smoothing
feedback as an approximation to the inverse, never from the target operator.
It is activated only after the frozen unpreconditioned baseline fails a gate.
No HFD or OLD likelihood matrix is substituted for G. Original residuals always
use the complete validated VJP. No tolerance-stopped nonlinear inner solve is
used as a standard GMRES preconditioner.

GMRES solves five independent selector RHS, restart 40, at most 400 iterations
per RHS (user selected prospectively), internal rtol 1e-10, true residual target
1e-8. Each restart iterate/history is atomic and digest-bound. Resume skips
completed RHS/edges and resumes partial RHS only from a saved restart boundary.
True residual and dual identity targets are never relaxed after observing results.
Every completed linearization build is recorded separately. Interrupted workers
count each necessary rebuilt cache in cumulative edge cost and preserve saved
RHS memory peaks. If all RHS are complete, rebuilding the linearization is skipped.
The optional target-row audit defines all 100 A coordinates, shares a single
linearization and has a prospective 100-primal-sweep soft budget checked at
safe work boundaries; censored work is reported explicitly and is not a gate.
"""


def quality(regressions,reduced,validations,config):
    benchmarks=[r for v in validations for r in v["benchmarks"]]
    vjp=[r for r in benchmarks if r["mode"]=="VJP"]
    gates={"36ECA_regression":len(regressions)==3 and all(r["passed"] for r in regressions),
        "reduced_VJP":bool(reduced and all(r["passed"] for r in reduced["reference"]+reduced["primitives"])),
        "full_adjoint_identity":len(validations)==3 and all(v["passed"] for v in validations),
        "VJP_efficiency":len(vjp)==3 and np.median([r["runtime_ratio_to_primal"] for r in vjp])<=4 and np.median([r["memory_ratio_to_primal"] for r in vjp])<=3,
        "reduced_linear_solve":bool(reduced and all(r["passed"] for r in reduced["solves"]))}
    return gates


def feasibility(results):
    if not results: return False
    s=[r["summary"] for r in results]
    return all(r["passed"] for r in s) and np.median([r["primal_sweep_equivalents"] for r in s])<=50 and np.quantile([r["primal_sweep_equivalents"] for r in s],.9)<=100 and max(r["RAM_ratio_to_primal"] for r in s)<=4


def write(root,config,regressions,reduced,validations,panel,selectors,baseline,primary,sensitivities,rows,guard,
          elapsed,pending=False,method=None):
    gates=quality(regressions,reduced,validations,config)
    gates["production_solve_correctness"]=bool(primary and len(primary)==len(panel) and all(r["summary"]["passed"] for r in primary))
    gates["matrix_free"]=not guard.get("blocked_calls",[])
    gates["solve_feasibility"]=len(primary)==len(panel) and feasibility(primary)
    expected_sensitivity=sum(e["sensitivity"] for e in panel)
    gates["fixed_point_sensitivity"]=len(sensitivities)==expected_sensitivity and all(r["both_solutions_qualified"] and not r["material_25_percent"] for r in sensitivities)
    status=None
    if not gates["36ECA_regression"]: status="36ECA_REGRESSION_FAILURE"
    elif not gates["reduced_VJP"] or not gates["full_adjoint_identity"] or not gates["matrix_free"]: status="VJP_VALIDATION_FAILED"
    elif not gates["VJP_efficiency"]: status="VJP_COMPUTATIONALLY_UNACCEPTABLE"
    elif not gates["reduced_linear_solve"]: status="ADJOINT_SOLVE_NUMERICAL_FAILURE"
    elif pending: status=None
    elif not gates["production_solve_correctness"] or any(not r["both_solutions_qualified"] for r in sensitivities): status="ADJOINT_SOLVE_NUMERICAL_FAILURE"
    elif not gates["solve_feasibility"]: status="ADJOINT_SOLVE_COMPUTATIONALLY_UNACCEPTABLE"
    elif not gates["fixed_point_sensitivity"]: status="TIGHTER_FIXED_POINT_REQUIRED_BEFORE_INFLUENCE_UQ"
    else: status="VJP_ADJOINT_SOLVES_VALIDATED_READY_FOR_36EC_C"
    recommendation={None:"RUN_FROZEN_ADJOINT_SOLVE_AUDIT", "36ECA_REGRESSION_FAILURE":"REPAIR_FORWARD_REGRESSION_BEFORE_ADJOINT_WORK",
        "VJP_VALIDATION_FAILED":"REPAIR_IDENTIFIED_TRANSPOSE_OR_ADJOINT_ERROR",
        "VJP_COMPUTATIONALLY_UNACCEPTABLE":"OPTIMIZE_REVERSE_CACHES_AND_RECOMPUTATION_WITHOUT_CHANGING_G",
        "ADJOINT_SOLVE_NUMERICAL_FAILURE":"REVIEW_RESTART_CONDITIONING_AND_PRECONDITIONER_WITHOUT_RELAXING_RESIDUALS",
        "ADJOINT_SOLVE_COMPUTATIONALLY_UNACCEPTABLE":"IMPROVE_MATRIX_FREE_SOLVER_AND_PRECONDITIONER_ARCHITECTURE",
        "TIGHTER_FIXED_POINT_REQUIRED_BEFORE_INFLUENCE_UQ":"TIGHTER_FIXED_POINT_REQUIRED_BEFORE_INFLUENCE_UQ",
        "VJP_ADJOINT_SOLVES_VALIDATED_READY_FOR_36EC_C":"PROCEED_TO_36EC_C_ESTIMATING_FUNCTION_GEOMETRY"}[status]
    decision={"execution_state":"OPERATORS_VALIDATED_SOLVES_PENDING" if pending and status is None else "completed",
              "primary_status":status,"recommendation":recommendation,**gates}
    benchmarks=[r for v in validations for r in v["benchmarks"]]
    op=[r for r in benchmarks if r["mode"]=="VJP"]
    for label,key in (("median_VJP_runtime_ratio","runtime_ratio_to_primal"),("median_VJP_RAM_ratio","memory_ratio_to_primal")):
        decision[label]=float(np.median([r[key] for r in op])) if op else None
    for label,fn in (("median",np.median),("q90",lambda x:np.quantile(x,.9)),("maximum",np.max)):
        for field in ("primal_sweep_equivalents","operator_calls"):
            decision[label+"_edge_"+field]=float(fn([r["summary"][field] for r in primary])) if primary else None
    clean_regressions=[{k:v for k,v in r.items() if k!="eta_plus"} for r in regressions]
    atomic_json({"networks":clean_regressions,"passed":gates["36ECA_regression"],"BLAS_threads":1},root/"36eca_regression_check.json")
    (root/"adjoint_map_spec.md").write_text(SPEC,encoding="utf8")
    atomic_csv(reduced["primitives"] if reduced else [],root/"primitive_adjoint_validation.csv")
    atomic_csv(reduced["reference"] if reduced else [],root/"reduced_reference_vjp_validation.csv")
    atomic_csv(reduced["solves"] if reduced else [],root/"reduced_reference_linear_solve_validation.csv")
    atomic_csv([r for v in validations for r in v["identities"]],root/"full_model_adjoint_identity.csv")
    atomic_csv([r for v in validations for r in v["structural"]],root/"full_model_VJP_structural_checks.csv")
    atomic_csv(benchmarks,root/"vjp_runtime_summary.csv"); atomic_csv(benchmarks,root/"vjp_memory_summary.csv")
    atomic_csv(panel,root/"edge_audit_manifest.csv"); atomic_csv(selectors,root/"selector_mapping_validation.csv")
    atomic_csv([r["summary"] for r in baseline],root/"unpreconditioned_gmres_summary.csv")
    atomic_csv([r["summary"] for r in primary],root/"edge_adjoint_solve_summary.csv")
    all_edges={}
    plus_results=[checkpoint_load(p,configuration_digest(config)) for p in (root/"checkpoints").glob("edge_*_plus.pkl")]
    for result in baseline+primary+plus_results:
        s=result["summary"]; all_edges[(s["network"],s["target"],s["source"],s["method"],s["point"])]=result
    histories=[]; dual=[]; rhs_summaries=[]
    for result in all_edges.values():
        summary=result["summary"]
        keys={k:summary[k] for k in ("network","target","source","method","point")}
        dual.extend(result["dual"])
        for lag,s in enumerate(result["RHS"]):
            histories.extend({**keys,"lag":lag+1,**h} for h in s["history"])
            rhs_summaries.append({**keys,"lag":lag+1,**{k:v for k,v in s.items() if k not in ("x","history")}})
    for path in (root/"checkpoints").glob("rowrhs_*.pkl"):
        _,network,coordinate=path.stem.split("_")
        s=checkpoint_load(path,configuration_digest(config))
        keys={"network":int(network),"target":config["exploratory_target_row"][network],"source":int(coordinate)%20,
              "method":method,"point":"base_optional_row","lag":int(coordinate)//20+1}
        histories.extend({**keys,**h} for h in s["history"])
        rhs_summaries.append({**keys,**{k:v for k,v in s.items() if k not in ("x","history")}})
    atomic_csv(histories,root/"gmres_iteration_history.csv"); atomic_csv(rhs_summaries,root/"gmres_RHS_diagnostics.csv")
    atomic_csv(dual,root/"dual_consistency_validation.csv")
    atomic_csv([{"method":"FOUR_TERM_FROZEN_MOMENT_POLYNOMIAL","activated":method=="poly","terms":4,
                 "baseline_qualified":feasibility(baseline),"target_equation":"G.T z = r, unchanged",
                 "HFD_or_OLD_information_used":False,"linear_fixed_preconditioner":True}],root/"preconditioner_audit.csv")
    atomic_csv(sensitivities,root/"fixed_point_adjoint_sensitivity.csv")
    atomic_csv([{k:v for k,v in r.items() if k not in ("solutions","guard")} for r in rows],root/"target_row_batch_benchmark.csv")
    atomic_json(guard,root/"computational_guard.json"); atomic_csv([decision],root/"decision_summary.csv")
    memo="""# Future 36EC-C: design only

The next scientific task is defining F(eta,P) for an explicitly chosen empirical
time-series perturbation. Do not automatically reuse the observed-likelihood
score. G d_eta + F_P d_P = 0 gives targeted response -Z.T F_P d_P for
G.T Z=R_g.T. This is an operator relationship, not a covariance estimator.

Smoothing-dependent moments require the response of the entire forward/backward
conditional distribution to the chosen data perturbation; independently weighting
already-smoothed sums omits that response and changes the estimating equation.
ARD hyperparameters are fixed global prior terms; their moment-dependent update
must propagate through A mean and covariance, with a prospectively justified
normalization relative to empirical sums. They are not independent per-time scores.
B depends on old smoothing and new A, including both input and latent cross sums.
Q depends on new B/A/covariance, old moments, T-1 normalization, shrinkage and
damping. All of these dependencies must remain in F_P as well as in G.
Do not drop damping by analogy with a likelihood estimating equation.

Initial covariance 10I, first-step input convention, lagged input padding and the
t=1..T-1 transition boundary require explicit perturbation/boundary treatment.
Temporal dependence requires specifying a time-series resampling or perturbation
law before any long-run variance argument. A simple independent per-time psi_t
decomposition is not established. Resolve that derivation prospectively, then
validate targeted perturbation responses against the adjoint relationship on a
tiny system. No psi_t, HAC, covariance, center or inference is implemented here.
""" if status=="VJP_ADJOINT_SOLVES_VALIDATED_READY_FOR_36EC_C" else "# Future 36EC-C withheld\n\nPrerequisite: complete and qualify all 36EC-B gates. Current next step: "+recommendation+". No stochastic covariance or estimating function is defined.\n"
    (root/"future_36ec_c_estimating_function_design.md").write_text(memo,encoding="utf8")
    maxref=max((r["relative_VJP_error"] for r in reduced["reference"]),default=None) if reduced else None
    maxadj=max((r["relative_error"] for v in validations for r in v["identities"]),default=None)
    sections=["# Experiment 36EC-B execution report",
        "Execution state: "+decision["execution_state"],"Primary status: "+(status or "NOT ASSIGNED: solver audit remains pending"),
        "Next step: "+recommendation,
        "All calculations use the frozen 36EC-A state/order (2460 physical coordinates) and one BLAS thread. Historical files are never written. See noninterference_verification.json.",
        "1. Transpose correctness: independent scalar-dual dense reference dimension 16 only; maximum relative VJP error "+str(maxref)+
        "; maximum production bilinear discrepancy "+str(maxadj)+". Structural VJP zero, scale 2/-1 and additivity checks are in the accompanying CSV.",
        "2. Efficiency: cold VJP includes one complete forward linearization and one reverse, measured in an isolated fresh child. Median wall ratio "+
        str(decision["median_VJP_runtime_ratio"])+"; median RAM ratio "+str(decision["median_VJP_RAM_ratio"])+". Warm reverse cost is recorded separately; no amortized timing is substituted for the cold gate.",
        "3. Solve accuracy: each five-lag selector is verified against A[target,lag,source]. GMRES has restart 40, cap 400 iterations per RHS, internal rtol 1e-10 and required original residual <=1e-8. Every restart explicitly recomputes that residual; every successful RHS is checked with predeclared JVP dual probes. See RHS diagnostics and full iteration histories. Budget failures are retained.",
        "4. Cost: median/q90/maximum five-RHS primal equivalents = "+str([decision[k+"_edge_primal_sweep_equivalents"] for k in ("median","q90","maximum")])+"; VJP calls = "+str([decision[k+"_edge_operator_calls"] for k in ("median","q90","maximum")])+". Edge cost includes every recorded cold linearization build (including resumed workers) and all five saved-restart solve times, including original residual checks. Validation-only JVP probes are outside that cost. Completed RHS do not require rebuilding a cache.",
        "5. Preconditioning: unpreconditioned ordinary-null baselines precede any preconditioned solve. If baseline accuracy/cost/RAM fails, the frozen four-term analytic tail polynomial is used; it never changes G.T. Baseline results are always retained. Selected method: "+str(method)+".",
        "6. Batching: five independent GMRES RHS share one linearization. No custom block solver is used. Optional target-row audit requests all 100 coordinates with the prospective soft time budget and reports completed/censored RHS explicitly; it does not determine success.",
        "7. Frozen-fit sensitivity: ordinary-null edges plus network 360102 target13 compare the primary state with exactly T(eta), reused from regression. No refit. Materiality is S_Z>=.25; comparison requires qualified solutions at BOTH points. Missing/failed sensitivities are unqualified, not reported as stable.",
        "8. Scale-up: largest trajectory/adjoint is (1000,100,100), 80 MB; at companion dimension 400 each becomes 1.28 GB. Explicit caches/factors and streaming reverse buffers avoid a generic tape but still need future time-block checkpoint/recompute validation for larger models.",
        "9. Next step: "+recommendation+". No debiased center, stochastic estimating-function covariance, HAC, p-values, coverage or recovery metrics were computed.",
        "Gates:\n\n"+"\n".join(f"- {k}: {'PASS' if v else 'NOT QUALIFIED / PENDING' if pending else 'FAIL'}" for k,v in gates.items()),
        f"Elapsed in this invocation: {elapsed:.3f} seconds. Restart checkpoints are retained. Ctrl+C stops at the most recent saved restart/RHS boundary; resume never duplicates completed work."]
    (root/"execution_report.md").write_text("\n\n".join(sections)+"\n",encoding="utf8")
    return decision
