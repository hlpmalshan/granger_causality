"""Independent tiny dense validation, frozen direction pairs and selectors."""
import numpy as np
from src.ssm import vb_fixed_point_tangent as fp
from src.ssm.vb_fixed_point_adjoint import LinearizedSweep,solve_adjoint
from src.stats.fixed_point_ad_reference import reduced_fixture
from src.stats.fixed_point_dual_reference import dual_array,extract,reference_sweep
from src.stats.fixed_point_jvp_workflow import directions
from src.stats.adjoint_krylov import selector_rhs,edge_indices,solve_rhs


def direction_pairs(c,n):
    v=directions(c,n,360220)  # exact 36EC-A forward conventions
    w=directions(c,n,360320)
    panel=[("edge_edge","A_EDGE_DIRECTION","A_EDGE_DIRECTION"),
           ("row_mixed","A_ROW_DIRECTION","MIXED_BLOCK_DIRECTION"),
           ("B_edge","B_ONLY_DIRECTION","A_EDGE_DIRECTION"),
           ("Q_mixed","Q_ONLY_DIRECTION","MIXED_BLOCK_DIRECTION"),
           ("alpha_mixed","ALPHA_ONLY_DIRECTION","MIXED_BLOCK_DIRECTION"),
           ("mixed_mixed","MIXED_BLOCK_DIRECTION","MIXED_BLOCK_DIRECTION")]
    if n==360102: panel.append(("forensic_row13_mixed","FORENSIC_TARGET_13_A_ROW_DIRECTION","MIXED_BLOCK_DIRECTION"))
    return [(name,v[a],w[b],a,b) for name,a,b in panel]


def discrepancy(a,b):
    return float(abs(a-b)/max(1.,abs(a),abs(b)))


def error(actual,reference):
    return float(np.linalg.norm(actual-reference)/max(1.,np.linalg.norm(reference))),float(np.max(abs(actual-reference))/max(1.,np.max(abs(reference))))


def reduced_validation():
    eta,c=reduced_fixture(); d=len(eta); identity=np.eye(d)
    # Independent scalar AD basis sweep is allowed ONLY on this tiny d=16 model.
    J=np.column_stack([extract(reference_sweep(dual_array(eta,identity[:,i]),c)[0],True) for i in range(d)])
    G=identity-J
    L=LinearizedSweep(eta,c); rng=np.random.default_rng(360321)
    rows=[]; primitives=[]; solves=[]
    for name,b in [*fp.layout(c)["blocks"].items(),("mixed",{"start":0,"stop":d})]:
        w=np.zeros(d); w[b["start"]:b["stop"]]=rng.normal(size=b["stop"]-b["start"]); w/=np.linalg.norm(w)
        actual=L.vjp_F(w); target=G.T@w
        rel,component=error(actual,target)
        jrel,jcomponent=error(fp.jvp_F(eta,w,c),G@w)
        rows.append({"direction":name,"relative_VJP_error":rel,"maximum_scaled_component_error":component,
            "relative_JVP_error":jrel,"passed":rel<=1e-7 and component<=1e-6 and jrel<=1e-7 and jcomponent<=1e-6})
    # Test five selector-like RHS across different state blocks on tiny system.
    settings={"restart":16,"max_iterations":64,"internal_rtol":1e-12,"true_residual_tolerance":1e-10}
    for k in (0,3,8,12,14):
        rhs=identity[:,k]; direct=np.linalg.solve(G.T,rhs)
        solve=solve_rhs(L.vjp_F,rhs,settings)
        rel,_=error(solve["x"],direct)
        solves.append({"coordinate":k,"relative_solution_error":rel,"true_residual":solve["true_residual"],
            "iterations":solve["iterations"],"passed":rel<=1e-7 and solve["true_residual"]<=1e-8})
    H=rng.normal(size=(4,4)); H=H@H.T+np.eye(4); b=rng.normal(size=(4,2)); x=np.linalg.solve(H,b)
    dH=rng.normal(size=(4,4)); db=rng.normal(size=(4,2)); w=rng.normal(size=(4,2))
    dx=np.linalg.solve(H,db-dH@x); barH,barb=solve_adjoint(H,x,w)
    lhs=np.sum(w*dx); rhs=np.sum(barH*dH)+np.sum(barb*db)
    primitives.append({"primitive":"linear_solve_adjoint_identity","relative_error":discrepancy(lhs,rhs),"passed":discrepancy(lhs,rhs)<=1e-12})
    # Verify all individual stages of the tail, filter and RTS with independent
    # scalar AD via state-block output cotangents. Cross-block probes catch lost
    # covariance-to-ARD/Q contributions that whole-state random tests can mask.
    for output,ob in fp.layout(c)["blocks"].items():
        w=np.zeros(d); w[ob["start"]:ob["stop"]]=rng.normal(size=ob["stop"]-ob["start"])
        actual=L.vjp_T(w); expected=J.T@w
        for input_name,ib in fp.layout(c)["blocks"].items():
            rel,comp=error(actual[ib["start"]:ib["stop"]],expected[ib["start"]:ib["stop"]])
            primitives.append({"primitive":output+"_reverse_to_"+input_name,"relative_error":rel,
                               "maximum_scaled_component_error":comp,"passed":rel<=1e-7 and comp<=1e-6})
    # Separately isolate covariance-only ARD and Q output cotangents.
    for name in ("alpha","Q"):
        b=fp.layout(c)["blocks"][name]; w=np.zeros(d); w[b["start"]:b["stop"]]=1.
        rel,comp=error(L.vjp_T(w),J.T@w)
        primitives.append({"primitive":name+"_posterior_covariance_path","relative_error":rel,"maximum_scaled_component_error":comp,"passed":rel<=1e-7 and comp<=1e-6})
    return {"reference":rows,"primitives":primitives,"solves":solves,"G_small":G,
        "backend":"36EC-A independent scalar dual-number AD; dense dimension 16 only",
        "passed":all(r["passed"] for r in rows+primitives+solves)}


def selector_validation(bundle,n,edges):
    c,eta=bundle["context"],bundle["eta"]
    A=fp.unpack(eta,c)[0].value.reshape(c["m"],c["p"],c["m"]).transpose(1,0,2)
    rows=[]
    for edge in edges:
        i,j=edge["target"],edge["source"]
        R=selector_rhs(c,i,j); selected=R.T@eta
        expected=A[:,i,j]
        rows.append({"network":n,"target":i,"source":j,"indices":str(edge_indices(c,i,j).tolist()),
                     "selected":str(selected.tolist()),"expected":str(expected.tolist()),"passed":bool(np.array_equal(selected,expected))})
    return rows
