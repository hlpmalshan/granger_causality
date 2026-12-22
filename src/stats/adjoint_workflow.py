"""36EC-B scientific gates, prospective panels, restart-safe solves and reports."""
import gc
import json
import os
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import scipy
from src.ssm import vb_fixed_point_tangent as fp
from src.ssm.vb_fixed_point_adjoint import LinearizedSweep
from src.ssm.meg_leadfield_assets import file_hash
from src.stats import fixed_point_jvp_workflow as ea
from src.stats.adjoint_validation import direction_pairs,discrepancy,error,reduced_validation,selector_validation
from src.stats.adjoint_krylov import solve_rhs,selector_rhs
from src.utils.edge_uq_experiment_support import (atomic_json,atomic_csv,checkpoint_load,checkpoint_save,
    configuration_digest,initialize_directory,peak_ram_bytes)
from src.utils.experiment_live_progress import Progress
from src.utils.adjoint_validation_guard import adjoint_guard

OUTPUT=Path("results/experiment_36ec_b_vjp_adjoint_validation")
SOURCE=ea.OUTPUT
NETWORKS=ea.NETWORKS
MODULE="experiments.experiment_36ec_b_vjp_adjoint_validation"


def fingerprints(paths):
    return {str(p):file_hash(p) for p in sorted(set(map(Path,paths)))}


def configuration():
    parent=json.loads((SOURCE/"experiment_config.json").read_text())
    completed=json.loads((SOURCE/"_COMPLETED.json").read_text())
    if completed["configuration_digest"]!=configuration_digest(parent) or completed["primary_status"]!="JVP_VALIDATED_READY_FOR_36EC_B":
        raise ValueError("36EC-A completed validation is required")
    protected=dict(parent["protected_inputs"])
    # Hash all 36EC-A output and implementation files; never write them.
    paths=[p for p in SOURCE.rglob("*") if p.is_file() and p.suffix!=".tmp"]
    paths += list(parent["implementation_hashes"])
    paths += [p for p in (OUTPUT/"validation_preflight_v1").rglob("*") if p.is_file()]
    for stem in ("experiment_36ea_center_geometry","experiment_36eb_debiasing_operator_geometry"):
        paths += [Path("results")/stem/"experiment_config.json"]
        paths += [Path("results")/stem/f"artifacts/network_{n}.pkl" for n in NETWORKS]
    protected.update(fingerprints(paths))
    own=["src/ssm/vb_fixed_point_adjoint.py","src/stats/adjoint_krylov.py","src/stats/adjoint_validation.py",
         "src/stats/adjoint_workflow.py","src/stats/adjoint_reporting.py","src/utils/adjoint_validation_guard.py",f"experiments/{MODULE.split('.')[-1]}.py"]
    return {"experiment":"36EC-B","results_directory":str(OUTPUT),"parent_digest":configuration_digest(parent),
        "protected_inputs":protected,"implementation_hashes":fingerprints(own),"development_networks":list(NETWORKS),
        "dtype":"float64","BLAS_threads":1,"confirmation_data_loaded":False,
        "numerical_environment":{"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__},
        "VJP_relative_tolerance":1e-7,"scaled_component_tolerance":1e-6,"adjoint_identity_tolerance":1e-9,
        "structural_tolerance":1e-10,"solve_residual_tolerance":1e-8,"dual_consistency_tolerance":1e-8,
        "reduced_solution_tolerance":1e-7,"median_VJP_runtime_ratio_max":4.,"median_VJP_memory_ratio_max":3.,
        "median_edge_cost_max":50.,"q90_edge_cost_max":100.,"solve_memory_ratio_max":4.,"sensitivity_materiality":.25,
        "GMRES":{"restart":40,"max_iterations":400,"internal_rtol":1e-10,"true_residual_tolerance":1e-8},
        "iteration_budget_authorization":"User selected 400 iterations per RHS before solve evaluation",
        "baseline_panel":"ordinary null edge per network, all five RHS; then full panel if baseline qualifies",
        "preconditioner":"only after baseline fails correctness or cost gate: fixed four-term frozen-moment transpose polynomial",
        "preconditioner_terms":4,"exploratory_row_time_cap_primal_equivalents":100.,
        "exploratory_target_row":{str(n):13 if n==360102 else 0 for n in NETWORKS},
        "edge_panel_policy":"lexicographic active; median-shift ordinary null; lexicographic historical OLD false positive; maximum 36EA shift; maximum OLD condition row; forensic target13. Deterministic tie breaks. Merge duplicate roles.",
        "direction_seed_v":360220,"direction_seed_w":360320,"structural_scalars":[2.,-1.],
        "sensitivity_panel":"ordinary null per network plus forensic target13 in 360102; exactly one extra sweep, no refit",
        "primal_cache_strategy":"explicit filter/RTS cache and reusable Cholesky factors; release lag primal after statistics; stream recursion adjoints; no generic tape",
        "optional_block_solver":False,"new_inference":False}


def verify(config):
    current={"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__}
    if current!=config["numerical_environment"]: raise ValueError("Numerical Python/NumPy/SciPy environment changed; refusing resume")
    checked={p:Path(p).is_file() and file_hash(p)==h for p,h in config["protected_inputs"].items()}
    own={p:Path(p).is_file() and file_hash(p)==h for p,h in config["implementation_hashes"].items()}
    result={"all_protected_inputs_unchanged":all(checked.values()),"implementation_matches":all(own.values()),
            "files":checked,"own_files":own,"historical_files_written":False,"confirmation_data_loaded":False}
    atomic_json(result,OUTPUT/"noninterference_verification.json")
    if not result["all_protected_inputs_unchanged"] or not result["implementation_matches"]:
        raise ValueError("36EC-B provenance/implementation mismatch; refusing resume")
    return result


def load_bundle(n,config):
    if n not in NETWORKS: raise ValueError("Development networks only")
    bundle=checkpoint_load(SOURCE/f"artifacts/input_{n}.pkl",config["parent_digest"])
    if bundle is None: raise FileNotFoundError(f"36EC-A frozen input {n}")
    return bundle


def unit(name,digest,calculate):
    path=OUTPUT/f"checkpoints/{name}.pkl"
    result=checkpoint_load(path,digest)
    if result is None:
        result=calculate(); checkpoint_save(result,path,digest)
    return result


def edge_panel():
    panels=[]
    for n in NETWORKS:
        historical={}
        for stem,key in (("experiment_36ea_center_geometry","ea"),("experiment_36eb_debiasing_operator_geometry","eb")):
            root=Path("results")/stem; cfg=json.loads((root/"experiment_config.json").read_text())
            historical[key]=checkpoint_load(root/f"artifacts/network_{n}.pkl",configuration_digest(cfg))
        rows=sorted(historical["eb"]["edges"],key=lambda r:(r["target"],r["source"]))
        shifts={(r["target"],r["source"]):r["shift_L2"] for r in historical["ea"]["geometry"]}
        selected={}
        def add(row,role):
            i,j=row["target"],row["source"]
            entry=selected.setdefault((i,j),{"network":n,"target":i,"source":j,"true_active_historical":bool(row["true_link"]),
                "OLD_false_positive_historical":bool(not row["true_link"] and row["OLD_detected"]),
                "historical_36EA_shift_L2":float(shifts[(i,j)]),"roles":[]})
            entry["roles"].append(role)
        add(next(r for r in rows if r["true_link"]),"active")
        ordinary=[r for r in rows if not r["true_link"] and not r["OLD_detected"]]
        median=float(np.median([shifts[(r["target"],r["source"])] for r in ordinary]))
        add(min(ordinary,key=lambda r:(abs(shifts[(r["target"],r["source"]) ]-median),r["target"],r["source"])),"ordinary_null")
        add(next(r for r in rows if not r["true_link"] and r["OLD_detected"]),"historical_OLD_false_positive")
        add(min(rows,key=lambda r:(-shifts[(r["target"],r["source"])],r["target"],r["source"])),"large_36EA_center_shift")
        difficult=min((r for r in historical["eb"]["rows"] if r["operator"]=="OLD"),key=lambda r:(-r["condition_number"],r["target"]))["target"]
        candidates=[r for r in rows if r["target"]==difficult and (r["target"],r["source"]) not in selected]
        add(candidates[0] if candidates else next(r for r in rows if r["target"]==difficult),"difficult_historical_geometry_row")
        if n==360102:
            add(min((r for r in rows if r["target"]==13),key=lambda r:(-shifts[(r["target"],r["source"])],r["source"])),"forensic_target13")
        for row in selected.values():
            row["baseline"]= "ordinary_null" in row["roles"]
            row["sensitivity"]=row["baseline"] or "forensic_target13" in row["roles"]
            row["roles"]=";".join(row["roles"]); panels.append(row)
    return panels


def regression(bundle,n,config):
    c,eta=bundle["context"],bundle["eta"]
    meta=fp.layout(c); saved=json.loads((SOURCE/"state_layout.json").read_text())
    parent=json.loads((SOURCE/"experiment_config.json").read_text())
    reproduction=ea.compare_blocks(fp.primal_T(bundle["previous"],c),eta,c,parent)
    audit=fp.BranchAudit(); eta_plus=fp.primal_T(eta,c,audit)
    rows=[]
    for name in ("A_EDGE_DIRECTION","MIXED_BLOCK_DIRECTION"):
        v=ea.directions(c,n,parent["direction_seed"])[name]
        actual=fp.jvp_T(eta,v,c)
        old=checkpoint_load(SOURCE/f"checkpoints/bench_{n}_{name}.pkl",config["parent_digest"])["result"]
        rel,component=error(actual,old)
        rows.append({"direction":name,"relative_error":rel,"maximum_scaled_error":component,
                     "passed":bool(np.allclose(actual,old,rtol=1e-10,atol=1e-12))})
    return {"network":n,"dimension":meta["dimension"],"layout_unchanged":meta==saved,"map_blocks":reproduction,"eta_plus":eta_plus,
        "branch":audit.classification,"JVP_regression":rows,
        "passed":meta==saved and meta["dimension"]==2460 and all(r["passed"] for r in reproduction+rows) and audit.classification=="SMOOTH_BRANCH_QUALIFIED"}


def benchmark_child(n,mode):
    config=json.loads((OUTPUT/"experiment_config.json").read_text()); digest=configuration_digest(config)
    b=load_bundle(n,config); eta,c=b["eta"],b["context"]
    v=direction_pairs(c,n)[-1][1] if n!=360102 else direction_pairs(c,n)[-2][1]
    w=direction_pairs(c,n)[-1][2]
    gc.collect(); baseline=peak_ram_bytes(); start=time.perf_counter(); cpu=time.process_time()
    L=None; warm=None
    with adjoint_guard() as audit:
        if mode=="primal": result=fp.primal_T(eta,c)
        elif mode=="JVP": result=fp.jvp_F(eta,v,c)
        elif mode=="VJP":
            L=LinearizedSweep(eta,c); result=L.vjp_F(w)
        else: raise ValueError(mode)
        wall=time.perf_counter()-start; cpu_elapsed=time.process_time()-cpu
        cold_peak=peak_ram_bytes()
        if L is not None:
            start=time.perf_counter(); warm_cpu=time.process_time(); L.vjp_F(w)
            warm={"wall_seconds":time.perf_counter()-start,"CPU_seconds":time.process_time()-warm_cpu}
    row={"network":n,"mode":mode,"wall_seconds":wall,"CPU_seconds":cpu_elapsed,"peak_RAM_bytes":cold_peak,
        "preoperation_peak_RAM_bytes":baseline,"measurement":"fresh isolated process; VJP includes one forward linearization and one reverse",
        "largest_adjoint_array_shape":"(1000,100,100)" if L else "none","largest_adjoint_array_bytes":80000000 if L else 0,
        "forward_recomputations":1 if L else int(mode in ("primal","JVP")),
        "linear_solves_one_reverse":(c["m"]+1+2*len(c["y"])-1) if L else None,
        "warm_VJP_wall_seconds":warm["wall_seconds"] if warm else None,"linearization_cache_bytes":L.cache_bytes if L else None}
    checkpoint_save({"measurement":row,"result":result,"guard":audit},OUTPUT/f"checkpoints/bench_{n}_{mode}.pkl",digest)


def benchmark(n,mode,digest):
    path=OUTPUT/f"checkpoints/bench_{n}_{mode}.pkl"; result=checkpoint_load(path,digest)
    if result is None:
        subprocess.run([sys.executable,"-m",MODULE,"--benchmark-child",str(n),mode],check=True)
        result=checkpoint_load(path,digest)
    return result


def full_validation(bundle,n,config,digest):
    eta,c=bundle["eta"],bundle["context"]; L=LinearizedSweep(eta,c)
    pairs=direction_pairs(c,n); values={}; forward={}; identities=[]; structural=[]
    for name,v,w,vname,wname in pairs:
        if vname not in forward: forward[vname]=unit(f"forward_{n}_{vname}",digest,lambda v=v:fp.jvp_F(eta,v,c))
        if wname not in values: values[wname]=unit(f"reverse_{n}_{wname}",digest,lambda w=w:L.vjp_F(w))
        lhs=float(w@forward[vname]); rhs=float(values[wname]@v); e=discrepancy(lhs,rhs)
        identities.append({"network":n,"direction_pair":name,"v_direction":vname,"w_direction":wname,
                           "left_w_Gv":lhs,"right_GTw_v":rhs,"relative_error":e,"passed":e<=config["adjoint_identity_tolerance"]})
    mixed=next(w for name,v,w,a,b in pairs if name=="mixed_mixed")
    for name,actual,target in [("zero",L.vjp_F(np.zeros_like(eta)),np.zeros_like(eta)),
        ("scale_2",L.vjp_F(2*mixed),2*values["MIXED_BLOCK_DIRECTION"]),
        ("scale_minus1",L.vjp_F(-mixed),-values["MIXED_BLOCK_DIRECTION"]),
        ("additivity",L.vjp_F(mixed+pairs[0][2]),values["MIXED_BLOCK_DIRECTION"]+values["A_EDGE_DIRECTION"])]:
        e,_=error(actual,target); structural.append({"network":n,"test":name,"relative_error":e,"passed":e<=config["structural_tolerance"]})
    del L; gc.collect()
    benches=[]; guards=[]
    for mode in ("primal","JVP","VJP"):
        value=benchmark(n,mode,digest); benches.append(value["measurement"]); guards.append(value["guard"])
    for row in benches:
        row["runtime_ratio_to_primal"]=row["wall_seconds"]/benches[0]["wall_seconds"]
        row["memory_ratio_to_primal"]=row["peak_RAM_bytes"]/benches[0]["peak_RAM_bytes"]
    return {"identities":identities,"structural":structural,"benchmarks":benches,"guards":guards,
        "passed":all(r["passed"] for r in identities+structural)}


def solve_edge(n,target,source,method,point,config,digest):
    """Worker for one five-RHS edge: fresh OS memory peak and restart checkpoints."""
    bundle=load_bundle(n,config); eta,c=bundle["eta"],bundle["context"]
    if point=="plus": eta=checkpoint_load(OUTPUT/f"checkpoints/regression_{n}.pkl",digest)["eta_plus"]
    tag=f"{n}_{target}_{source}_{method}_{point}"
    setup_path=OUTPUT/f"checkpoints/setup_{tag}.pkl"
    setups=checkpoint_load(setup_path,digest) or []
    rhs_paths=[OUTPUT/f"checkpoints/rhs_{tag}_{lag}.pkl" for lag in range(c["p"])]
    saved_rhs=[checkpoint_load(path,digest) for path in rhs_paths]
    L=None
    if any(s is None or not s["done"] for s in saved_rhs):
        start=time.perf_counter(); cpu=time.process_time()
        L=LinearizedSweep(eta,c)
        setups.append({"wall_seconds":time.perf_counter()-start,"CPU_seconds":time.process_time()-cpu,
                       "peak_RAM_bytes":peak_ram_bytes()})
        # A fresh cache after an interrupted worker is actual work, counted once.
        checkpoint_save(setups,setup_path,digest)
    build_wall=sum(s["wall_seconds"] for s in setups)
    build_cpu=sum(s["CPU_seconds"] for s in setups)
    R=selector_rhs(c,target,source)
    results=[]
    for lag in range(c["p"]):
        path=rhs_paths[lag]
        saved=saved_rhs[lag]
        if saved is not None and saved["done"]:
            results.append(saved); continue
        initial=0 if saved is None else saved["iterations"]
        warm=checkpoint_load(OUTPUT/f"checkpoints/bench_{n}_VJP.pkl",digest)["measurement"]["warm_VJP_wall_seconds"]
        with Progress(f"36EC-B {n} {source}->{target} lag {lag+1}/5",config["GMRES"]["max_iterations"],
                      initial=initial,seconds_per_unit=warm) as progress:
            atomic_json({"stage":"adjoint_solve","network":n,"target":target,"source":source,"lag":lag+1,
                "method":method,"point":point,"iterations":initial,"iteration_cap":config["GMRES"]["max_iterations"],
                "status":"running","started_unix_seconds":time.time(),
                "true_residual":1. if saved is None else saved["true_residual"]},OUTPUT/"progress.json")
            def persist(state):
                state["peak_RAM_bytes"]=max(state.get("peak_RAM_bytes",0),peak_ram_bytes())
                checkpoint_save(state,path,digest)
                atomic_json({"stage":"adjoint_solve","network":n,"target":target,"source":source,"lag":lag+1,
                    "method":method,"point":point,"iterations":state["iterations"],"iteration_cap":config["GMRES"]["max_iterations"],
                    "true_residual":state["true_residual"],"wall_seconds":state["wall_seconds"],"status":state["status"],
                    "updated_unix_seconds":time.time()},OUTPUT/"progress.json")
            state=solve_rhs(L.vjp_F,R[:,lag],config["GMRES"],resume=saved,save=persist,
                precondition=(lambda w:L.polynomial_preconditioner(w,config["preconditioner_terms"])) if method=="poly" else None,
                progress=lambda s:progress.update(s["iterations"]-progress.done))
            if state["status"]=="converged":
                progress.total=state["iterations"]
                progress.render()
            results.append(state)
    solve_peak=max([peak_ram_bytes(),*[s.get("peak_RAM_bytes",0) for s in results],*[s["peak_RAM_bytes"] for s in setups]])
    Z=np.column_stack([x["x"] for x in results]); dual=[]
    for direction in ("A_EDGE_DIRECTION","MIXED_BLOCK_DIRECTION"):
        v=ea.directions(c,n,360220)[direction]
        key=f"forward_{n}_{direction}" if point=="base" else f"plus_forward_{n}_{direction}"
        Gv=unit(key,digest,lambda v=v:fp.jvp_F(eta,v,c))
        for lag,state in enumerate(results):
            lhs=float(state["x"]@Gv); rhs=float(R[:,lag]@v); err=discrepancy(lhs,rhs)
            dual.append({"network":n,"target":target,"source":source,"method":method,"point":point,"lag":lag+1,
                "direction":direction,"left_z_Gv":lhs,"right_selector_v":rhs,"relative_error":err,
                "solve_converged":state["status"]=="converged","passed":state["status"]=="converged" and err<=config["dual_consistency_tolerance"]})
    wall=build_wall+sum(s["wall_seconds"] for s in results)
    cpu_total=build_cpu+sum(s["CPU_seconds"] for s in results)
    primal=checkpoint_load(OUTPUT/f"checkpoints/bench_{n}_primal.pkl",digest)["measurement"]
    summary={"network":n,"target":target,"source":source,"method":method,"point":point,
        "baseline_label":"UNPRECONDITIONED_BASELINE" if method=="baseline" else "FOUR_TERM_FROZEN_MOMENT_POLYNOMIAL",
        "all_RHS_converged":all(s["status"]=="converged" for s in results),
        "maximum_true_residual":max(s["true_residual"] for s in results),"maximum_dual_error":max(d["relative_error"] for d in dual),
        "operator_calls":sum(s["operator_calls"] for s in results),"preconditioner_calls":sum(s["preconditioner_calls"] for s in results),
        "GMRES_iterations":sum(s["iterations"] for s in results),"wall_seconds":wall,"CPU_seconds":cpu_total,
        "linearization_build_seconds":build_wall,"primal_sweep_equivalents":wall/primal["wall_seconds"],
        "peak_RAM_bytes":solve_peak,"RAM_ratio_to_primal":solve_peak/primal["peak_RAM_bytes"],
        "solution_Frobenius_norm":float(np.linalg.norm(Z)),"restart":config["GMRES"]["restart"],
        "iteration_cap_per_RHS":config["GMRES"]["max_iterations"],"forward_recomputations":len(setups),
        "memory_measurement":"fresh edge worker OS peak, includes necessary forward cache and all five independent RHS; no prior edge",
        "passed":all(s["status"]=="converged" for s in results) and all(r["passed"] for r in dual)}
    reverse_solves=sum(s["operator_calls"] for s in results)*(c["m"]+1+2*len(c["y"])-1)
    preconditioner_solves=sum(s["preconditioner_calls"] for s in results)*(config["preconditioner_terms"]-1)*(c["m"]+1)
    return {"summary":summary,"Z":Z,"RHS":results,"dual":dual,"linear_solves":reverse_solves+preconditioner_solves,
            "cache_builds":setups}


def solve_child(n,target,source,method,point):
    config=json.loads((OUTPUT/"experiment_config.json").read_text()); digest=configuration_digest(config)
    ledger_path=OUTPUT/f"checkpoints/edgeguard_{n}_{target}_{source}_{method}_{point}.pkl"
    ledger=checkpoint_load(ledger_path,digest) or []
    try:
        with adjoint_guard() as audit:
            result=solve_edge(n,target,source,method,point,config,digest)
    finally:
        ledger.append(audit); checkpoint_save(ledger,ledger_path,digest)
    result["guard_ledger"]=ledger
    checkpoint_save(result,OUTPUT/f"checkpoints/edge_{n}_{target}_{source}_{method}_{point}.pkl",digest)


def launch_edge(edge,method,point,config,digest):
    n,i,j=edge["network"],edge["target"],edge["source"]
    path=OUTPUT/f"checkpoints/edge_{n}_{i}_{j}_{method}_{point}.pkl"
    result=checkpoint_load(path,digest)
    if result is None:
        subprocess.run([sys.executable,"-m",MODULE,"--solve-child",str(n),str(i),str(j),method,point],check=True)
        result=checkpoint_load(path,digest)
    return result


def row_child(n):
    config=json.loads((OUTPUT/"experiment_config.json").read_text()); digest=configuration_digest(config)
    bundle=load_bundle(n,config); eta,c=bundle["eta"],bundle["context"]
    method=checkpoint_load(OUTPUT/"checkpoints/solve_method.pkl",digest)["method"]
    target=config["exploratory_target_row"][str(n)]
    primal=checkpoint_load(OUTPUT/f"checkpoints/bench_{n}_primal.pkl",digest)["measurement"]["wall_seconds"]
    cap=config["exploratory_row_time_cap_primal_equivalents"]*primal
    row_path=OUTPUT/f"checkpoints/row_{n}.pkl"
    result=checkpoint_load(row_path,digest) or {"network":n,"target":target,"requested_RHS":c["p"]*c["m"],
        "completed_RHS":0,"converged_RHS":0,"wall_seconds":0.,"CPU_seconds":0.,"operator_calls":0,"mode":"independent_RHS shared linearization",
        "method":method,"optional":True,"time_cap_seconds":cap,"solutions":[]}
    with adjoint_guard() as audit:
        start=time.perf_counter(); L=LinearizedSweep(eta,c); result["wall_seconds"]+=time.perf_counter()-start
        with Progress(f"36EC-B {n} optional target row {target}",result["requested_RHS"],initial=result["completed_RHS"]) as progress:
            for coordinate in range(result["completed_RHS"],result["requested_RHS"]):
                if result["wall_seconds"]>=cap: break
                rhs=np.zeros_like(eta); rhs[target*c["p"]*c["m"]+coordinate]=1.
                path=OUTPUT/f"checkpoints/rowrhs_{n}_{coordinate}.pkl"
                saved=checkpoint_load(path,digest)
                state=solve_rhs(L.vjp_F,rhs,config["GMRES"],resume=saved,
                    precondition=(lambda w:L.polynomial_preconditioner(w,config["preconditioner_terms"])) if method=="poly" else None,
                    save=lambda s,path=path:checkpoint_save(s,path,digest))
                result["completed_RHS"]+=1; result["converged_RHS"]+=state["status"]=="converged"
                result["wall_seconds"]+=state["wall_seconds"]; result["CPU_seconds"]+=state["CPU_seconds"]
                result["operator_calls"]+=state["operator_calls"]
                result["solutions"].append(state["x"])
                checkpoint_save(result,row_path,digest); progress.update()
        result["peak_RAM_bytes"]=peak_ram_bytes()
        result["status"]="completed" if result["completed_RHS"]==result["requested_RHS"] else "optional_time_budget_exhausted_at_RHS_boundary"
        result["guard"]=audit
    checkpoint_save(result,row_path,digest)


def sensitivity_record(edge,base,plus,bundle,regression_result):
    Z,Zplus=base["Z"],plus["Z"]
    qualified=base["summary"]["passed"] and plus["summary"]["passed"]
    value=float(np.linalg.norm(Zplus-Z)/max(1.,np.linalg.norm(Z))) if qualified else float("nan")
    row={"network":edge["network"],"target":edge["target"],"source":edge["source"],"roles":edge["roles"],
        "S_Z":value,"material_25_percent":value>=.25,"baseline_maximum_residual":base["summary"]["maximum_true_residual"],
        "one_sweep_maximum_residual":plus["summary"]["maximum_true_residual"],
        "both_solutions_qualified":qualified}
    for key,b in fp.layout(bundle["context"])["blocks"].items():
        old=bundle["eta"][b["start"]:b["stop"]]; new=regression_result["eta_plus"][b["start"]:b["stop"]]
        row["relative_change_"+key]=float(np.linalg.norm(new-old)/max(np.linalg.norm(old),1e-12))
    return row


def process_alive(pid):
    if os.name!="nt":
        try: os.kill(pid,0); return True
        except ProcessLookupError: return False
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype=wintypes.BOOL
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    kernel.CloseHandle.restype=wintypes.BOOL
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle: return kernel.GetLastError()==5
    code=wintypes.DWORD()
    try:
        return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code)) and code.value==259)
    finally: kernel.CloseHandle(handle)


@contextmanager
def run_lock():
    path=OUTPUT/"RUNNING.lock"
    if path.exists():
        saved=json.loads(path.read_text())
        if process_alive(saved["pid"]): raise RuntimeError(f"36EC-B is already running as PID {saved['pid']}; use --status")
        path.unlink()
    with path.open("x",encoding="utf8") as handle: json.dump({"pid":os.getpid(),"started_unix_seconds":time.time()},handle)
    try: yield
    finally:
        if path.exists() and json.loads(path.read_text())["pid"]==os.getpid(): path.unlink()


def status():
    marker=OUTPUT/"_COMPLETED.json"
    if marker.exists(): print(marker.read_text()); return
    progress=OUTPUT/"progress.json"
    if progress.exists(): print(progress.read_text())
    else: print("36EC-B has no saved progress yet")
    lock=OUTPUT/"RUNNING.lock"
    if lock.exists():
        saved=json.loads(lock.read_text()); print("Runner PID:",saved["pid"],"active:",process_alive(saved["pid"]))


def aggregate_guard(parent_ledger,digest):
    ledgers=list(parent_ledger)
    for path in sorted((OUTPUT/"checkpoints").glob("bench_*.pkl")):
        ledgers.append(checkpoint_load(path,digest)["guard"])
    for path in sorted((OUTPUT/"checkpoints").glob("edgeguard_*.pkl")):
        ledgers.extend(checkpoint_load(path,digest))
    for path in sorted((OUTPUT/"checkpoints").glob("row_*.pkl")):
        value=checkpoint_load(path,digest)
        if "guard" in value: ledgers.append(value["guard"])
    keys=("primal_sweep_calls","JVP_calls","VJP_calls","linearization_builds","fitting_attempts","optimization_attempts",
          "finite_difference_attempts","dense_production_Jacobian_attempts","inverse_attempts","HFD_attempts",
          "FFBS_Louis_attempts","inference_covariance_HAC_attempts")
    result={k:sum(r.get(k,0) for r in ledgers) for k in keys}
    result["blocked_calls"]=[x for r in ledgers for x in r.get("blocked_calls",[])]
    result.update(dense_reference_dimension=16,production_dimension=2460,
        counter_scope="actual parent and isolated worker calls, including tiny operator validation; independent dual scalar arithmetic is recorded by its 16-column reduced reference",
        independent_reduced_reference_columns=16,all_production_transpose_actions="explicit reverse recursion",
        checkpoint_boundaries="completed map/operator units, GMRES restart iterates, completed RHS and edges")
    return result


def run(operators_only=False,verify_only=False):
    from src.stats.adjoint_reporting import write,quality,feasibility
    start=time.perf_counter()
    print("36EC-B | CPU float64 | one BLAS thread | restart 40, 400 iterations per RHS",flush=True)
    if (OUTPUT/"experiment_config.json").exists(): config=json.loads((OUTPUT/"experiment_config.json").read_text())
    else:
        print("36EC-B: hashing frozen sources and completed 36EC-A outputs",flush=True)
        config=configuration()
    root,digest=initialize_directory(config)
    with run_lock():
        verify(config)
        if (root/"_COMPLETED.json").exists():
            marker=json.loads((root/"_COMPLETED.json").read_text())
            if marker["configuration_digest"]!=digest: raise ValueError("Completed configuration mismatch")
            for p,h in marker["output_hashes"].items():
                if file_hash(p)!=h: raise ValueError("Completed output hash mismatch: "+p)
            print("36EC-B already completed: "+marker["primary_status"],flush=True); return marker
        if verify_only:
            print("36EC-B frozen inputs verified; full experiment not completed",flush=True); return
        atomic_csv([{"source_file":p,"sha256":h,"historical_file_written":False} for p,h in config["protected_inputs"].items()],root/"source_manifest.csv")
        panel=unit("edge_panel",digest,edge_panel)
        atomic_csv(panel,root/"edge_audit_manifest.csv")
        bundles={n:load_bundle(n,config) for n in NETWORKS}
        direction_manifest=[]
        for n,bundle in bundles.items():
            for name,v,w,_,_ in direction_pairs(bundle["context"],n):
                for kind,vector,seed in (("v",v,360220+n),("w",w,360320+n)):
                    direction_manifest.extend({"network":n,"pair":name,"kind":kind,"coordinate":int(k),"value":float(vector[k]),"seed":seed} for k in np.flatnonzero(vector))
        atomic_csv(direction_manifest,root/"adjoint_direction_manifest.csv")
        selectors=[r for n,b in bundles.items() for r in selector_validation(b,n,[e for e in panel if e["network"]==n])]
        atomic_csv(selectors,root/"selector_mapping_validation.csv")
        if not all(r["passed"] for r in selectors): raise ValueError("Selector mapping failed")
        ledger_path=root/"checkpoints/invocations.pkl"; ledger=checkpoint_load(ledger_path,digest) or []
        regressions=[]; validations=[]; reduced=None; baseline=[]; primary=[]; sensitivities=[]; rows=[]; method=None
        try:
            with adjoint_guard() as audit:
                with Progress("36EC-B 36EC-A regressions",3) as progress:
                    for n in NETWORKS:
                        r=unit(f"regression_{n}",digest,lambda n=n:regression(bundles[n],n,config)); regressions.append(r); progress.update()
                        if not r["passed"]: break
                if len(regressions)==3 and all(r["passed"] for r in regressions):
                    reduced=unit("reduced_reference",digest,reduced_validation)
                    if reduced["passed"]:
                        with Progress("36EC-B full-size VJP networks",3) as progress:
                            for n in NETWORKS:
                                r=unit(f"validation_{n}",digest,lambda n=n:full_validation(bundles[n],n,config,digest))
                                validations.append(r); progress.update()
                prelim=quality(regressions,reduced,validations,config)
                all_operators=all(prelim.values())
                if all_operators:
                    atomic_json({"status":"operators_validated","configuration_digest":digest,"gates":prelim},root/"_OPERATORS_VALIDATED.json")
                    atomic_json({"stage":"operators_validated","solver_audit":"pending" if operators_only else "starting",
                        "iteration_cap_per_RHS":400},root/"progress.json")
                if all_operators and not operators_only:
                    # A prospectively frozen one-edge-per-network baseline, all five RHS.
                    for edge in (e for e in panel if e["baseline"]):
                        baseline.append(launch_edge(edge,"baseline","base",config,digest))
                        write(root,config,regressions,reduced,validations,panel,selectors,baseline,primary,sensitivities,rows,
                              aggregate_guard(ledger+[audit],digest),time.perf_counter()-start,pending=True,method=method)
                    selection=unit("solve_method",digest,lambda:{"method":"baseline" if feasibility(baseline) else "poly",
                        "baseline_qualified":feasibility(baseline),"baseline_summaries":[r["summary"] for r in baseline]})
                    method=selection["method"]
                    for edge in panel:
                        primary.append(launch_edge(edge,method,"base",config,digest))
                        write(root,config,regressions,reduced,validations,panel,selectors,baseline,primary,sensitivities,rows,
                              aggregate_guard(ledger+[audit],digest),time.perf_counter()-start,pending=True,method=method)
                    for edge in (e for e in panel if e["sensitivity"]):
                        base=next(r for r in primary if all(r["summary"][k]==edge[k] for k in ("network","target","source")))
                        if base["summary"]["passed"]:
                            plus=launch_edge(edge,method,"plus",config,digest)
                            row=sensitivity_record(edge,base,plus,bundles[edge["network"]],next(r for r in regressions if r["network"]==edge["network"]))
                        else:
                            row={"network":edge["network"],"target":edge["target"],"source":edge["source"],
                                "both_solutions_qualified":False,"S_Z":float("nan"),"material_25_percent":False,
                                "reason":"primary solve not qualified; no unsupported sensitivity comparison"}
                        sensitivities.append(row)
                        checkpoint_save(sensitivities,root/"checkpoints/sensitivities.pkl",digest)
                    if feasibility(primary):
                        for n in NETWORKS:
                            path=root/f"checkpoints/row_{n}.pkl"
                            saved=checkpoint_load(path,digest)
                            if saved is None or "status" not in saved:
                                subprocess.run([sys.executable,"-m",MODULE,"--row-child",str(n)],check=True)
                            rows.append(checkpoint_load(path,digest))
        finally:
            if "audit" in locals():
                ledger.append(audit); checkpoint_save(ledger,ledger_path,digest)
        guard=aggregate_guard(ledger,digest)
        decision=write(root,config,regressions,reduced,validations,panel,selectors,baseline,primary,sensitivities,rows,
                       guard,time.perf_counter()-start,pending=operators_only and all_operators,method=method)
        verify(config)
        if decision["primary_status"] is None:
            print("36EC-B operators validated; full solver audit pending. Resume with the same module without --operators-only.",flush=True)
            return decision
        hashes={str(p):file_hash(p) for p in root.iterdir() if p.is_file() and p.name not in
            ("_COMPLETED.json","noninterference_verification.json","RUNNING.lock","progress.json")}
        marker={"status":"completed","primary_status":decision["primary_status"],"configuration_digest":digest,
                "elapsed_seconds_this_invocation":time.perf_counter()-start,"output_hashes":hashes}
        atomic_json(marker,root/"_COMPLETED.json")
        atomic_json({"stage":"completed","primary_status":decision["primary_status"]},root/"progress.json")
        print("36EC-B completed: "+decision["primary_status"],flush=True)
        return marker
