"""36EB: saved-score debiasing systems and their spectral amplification.

The source all_edge_sandwich uses sym(H_OLD) and SUM scores, scope A.
No prior is added to this operator and there is no extra factor of T.
Only vector right-hand-side solves are needed here; no inverse is formed.
"""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve,solve,subspace_angles
from src.stats.edge_orthogonal_uq import sym,conditioning
from src.stats.center_geometry import (DB,VB,bitwise_equal,evaluate_center,center_comparison,
    REPRODUCTION_RTOL,REPRODUCTION_ATOL,RATE_CHANGE,RELATIVE_CHANGE)

OLD = "HFD-OLD-DBCENTER"
NEW = "HFD-CONSISTENT-DB"


def solve_system(h,g):
    """Unchanged numerical-rank policy; strict forward/backward error audit."""
    h,g = np.asarray(h,float),np.asarray(g,float)
    if not np.isfinite(h).all() or not np.isfinite(g).all():
        return np.full_like(g,np.nan),{"status":"unusable_rank_or_nonfinite","solver":"none","numerical_rank":0}
    diagnostic = conditioning(h)
    if diagnostic["numerical_rank"] != len(h):
        return np.full_like(g,np.nan),{**diagnostic,"status":"unusable_rank_or_nonfinite","solver":"none"}
    symmetric = np.array_equal(h,h.T)
    if symmetric and diagnostic["minimum_eigenvalue"] > 0:
        delta = cho_solve(cho_factor(h,lower=True),g);solver = "Cholesky vector RHS"
    else:
        delta = solve(h,g,assume_a="sym" if symmetric else "gen")
        solver = "symmetric-indefinite vector RHS" if symmetric else "general vector RHS"
    residual = np.linalg.norm(h @ delta-g)
    normg = np.linalg.norm(g)
    forward = residual/max(normg,1e-30)
    backward = residual/max(np.linalg.norm(h,2)*np.linalg.norm(delta)+normg,1e-30)
    passed = bool(forward <= REPRODUCTION_RTOL+REPRODUCTION_ATOL/max(normg,1e-30))
    return delta,{**diagnostic,"status":"success" if passed else "unusable_forward_residual",
        "solver":solver,"relative_residual":float(forward),"backward_error":float(backward),
        "rank_policy":"sigma > dimension * machine_epsilon * sigma_max; unchanged 36D conditioning"}


def spectral_diagnostic(h,g,delta):
    u,s,vh = np.linalg.svd(h,full_matrices=False)
    projection = u.T @ g
    amplitudes = projection/s
    energy = amplitudes**2
    reconstructed = vh.T @ amplitudes
    error = np.linalg.norm(reconstructed-delta)/max(np.linalg.norm(delta),1e-30)
    # SVD and direct factorization may differ by conditioning-amplified
    # roundoff. This is a numerical bound, not a scientific tuning threshold.
    budget = max(REPRODUCTION_RTOL,len(h)*np.finfo(float).eps*s[0]/s[-1])
    if error > budget:raise ArithmeticError("Spectral correction reconstruction exceeds roundoff bound")
    fraction = s/s.sum()
    eigen = np.linalg.eigvalsh(sym(h))
    summary = {"sigma_min":float(s[-1]),"sigma_max":float(s[0]),"condition_number":float(s[0]/s[-1]),
        "eigenvalue_nearest_zero":float(eigen[np.argmin(abs(eigen))]),
        "minimum_eigenvalue":float(eigen[0]),"maximum_eigenvalue":float(eigen[-1]),
        "operator_inverse_norm_2":float(1/s[-1]),"operator_inverse_norm_F":float(np.linalg.norm(1/s)),
        "singular_effective_rank":float(np.exp(-np.sum(fraction*np.log(fraction)))),
        "spectral_reconstruction_relative_error":float(error),"spectral_roundoff_budget":float(budget)}
    for k in (1,2,5,10):
        summary[f"correction_energy_smallest_{k}_fraction"] = float(energy[-k:].sum()/max(energy.sum(),1e-30))
        summary[f"driving_energy_smallest_{k}_fraction"] = float(np.sum(projection[-k:]**2)/max(g @ g,1e-30))
    directions = [{"spectral_direction":r+1,"singular_value":float(s[r]),"driving_projection":float(projection[r]),
        "correction_amplitude":float(amplitudes[r]),"correction_energy":float(energy[r]),
        "correction_energy_fraction":float(energy[r]/max(energy.sum(),1e-30)),
        "signed_right_direction_curvature":float(vh[r] @ h @ vh[r])} for r in range(len(s))]
    return summary,directions,{"vh":vh,"amplitudes":amplitudes,"u":u,"singular":s}


def reconstruct_old(inputs,saved):
    point,center = inputs["point"],inputs["center"]
    p,m = point.shape[:2]
    reconstructed = np.full_like(point,np.nan)
    rows=[]
    for i in range(m):
        h = sym(saved["information"][i,:p*m,:p*m])
        g = saved["scores"][i,:,:p*m].sum(axis=0)
        delta,diagnostic = solve_system(h,g)
        if diagnostic["status"] != "success":raise ArithmeticError("DEBIASING_MAP_NOT_REPRODUCIBLE: old system solve failed")
        reconstructed[:,i,:] = (point[:,i,:].ravel()+delta).reshape(p,m)
        expected = center[:,i,:].ravel()
        actual = reconstructed[:,i,:].ravel()
        difference = abs(actual-expected)
        rows.append({"target":i,"maximum_absolute_error":float(difference.max()),
            "maximum_scaled_error":float(np.max(difference/(REPRODUCTION_ATOL+REPRODUCTION_RTOL*abs(expected)))),
            "passed":bool(np.allclose(actual,expected,rtol=REPRODUCTION_RTOL,atol=REPRODUCTION_ATOL,equal_nan=True)),
            "relative_residual":diagnostic["relative_residual"]})
    if not all(r["passed"] for r in rows):raise ArithmeticError("DEBIASING_MAP_NOT_REPRODUCIBLE")
    return reconstructed,rows


def row_analysis(inputs,saved,row_checkpoints):
    p,m = inputs["point"].shape[:2]
    n = inputs["meta"]["true_network_id"]
    meta = {"true_network_id":n,"split":inputs["meta"]["split"]}
    candidate = np.full_like(inputs["point"],np.nan)
    diagnostics,summaries,directions,comparisons,forensic = [],[],[],[],[]
    systems = {}
    for i in range(m):
        h_old = sym(saved["information"][i,:p*m,:p*m])
        h_hfd = sym(row_checkpoints[i]["raw_information"][1e-4])
        g = saved["scores"][i,:,:p*m].sum(axis=0)
        if not row_checkpoints[i]["validation"]["valid"]:raise ValueError("Saved HFD row is not numerically validated")
        driver_hash = g.tobytes()
        values = {}
        for operator,h in (("OLD",h_old),("HFD",h_hfd)):
            delta,solve_diagnostic = solve_system(h,g)
            record = {**meta,"target":i,"operator":operator,**solve_diagnostic,
                "driving_norm":float(np.linalg.norm(g)),"correction_norm":float(np.linalg.norm(delta)),
                "amplification_ratio":float(np.linalg.norm(delta)/max(np.linalg.norm(g),1e-30)),
                "driving_dot_VB_error":float(g @ (inputs["point"][:,i,:]-inputs["truth"][:,i,:]).ravel())}
            if solve_diagnostic["status"] == "success":
                spectral,entries,vectors = spectral_diagnostic(h,g,delta)
                record.update(spectral)
                summaries.append({**meta,"target":i,"operator":operator,**spectral})
                directions.extend({**meta,"target":i,"operator":operator,**entry} for entry in entries)
                values[operator] = {"delta":delta,"h":h,"g":g,"spectral":spectral,"vectors":vectors}
                if operator == "HFD":candidate[:,i,:] = (inputs["point"][:,i,:].ravel()+delta).reshape(p,m)
            diagnostics.append(record)
        if g.tobytes() != driver_hash:raise AssertionError("Correction-driving vector changed between operators")
        if len(values) == 2:
            a,b = values["OLD"],values["HFD"]
            angle = np.degrees(subspace_angles(a["vectors"]["vh"][-5:].T,b["vectors"]["vh"][-5:].T))
            comparisons.append({**meta,"target":i,"relative_operator_Frobenius_difference":float(np.linalg.norm(h_old-h_hfd)/np.linalg.norm(h_hfd)),
                "fragile_5_max_principal_angle_degrees":float(angle.max()),"OLD_condition":a["spectral"]["condition_number"],
                "HFD_condition":b["spectral"]["condition_number"],"OLD_sigma_min":a["spectral"]["sigma_min"],"HFD_sigma_min":b["spectral"]["sigma_min"],
                "OLD_correction_norm":float(np.linalg.norm(a["delta"])),"HFD_correction_norm":float(np.linalg.norm(b["delta"])),
                "same_driving_vector_bitwise":bitwise_equal(a["g"],b["g"]),
                "HFD_residual_of_OLD_correction":float(np.linalg.norm(h_hfd @ a["delta"]-g)/max(np.linalg.norm(g),1e-30)),
                "OLD_residual_of_HFD_correction":float(np.linalg.norm(h_old @ b["delta"]-g)/max(np.linalg.norm(g),1e-30)),
                "OLD_fragile_direction_curvature_under_HFD":float(a["vectors"]["vh"][-1] @ h_hfd @ a["vectors"]["vh"][-1])})
        systems[i] = values
        if n == 360102 and i == 13:
            for operator,value in values.items():
                delta=value["delta"];v=value["vectors"]
                fragile=v["vh"][-1]*v["amplitudes"][-1]
                for j in range(m):
                    columns=np.arange(p)*m+j
                    forensic.append({**meta,"target":i,"source":j,"operator":operator,"record_type":"source_edge",
                        "true_link":bool(inputs["mask"][i,j]),"is_diagonal":i==j,
                        "correction_norm":float(np.linalg.norm(delta[columns])),"VB_norm":float(np.linalg.norm(inputs["point"][:,i,j])),
                        "remaining_after_smallest_1_norm":float(np.linalg.norm(delta[columns]-fragile[columns])),
                        "smallest_1_component_norm":float(np.linalg.norm(fragile[columns])),
                        "row_correction_energy_smallest_1_fraction":value["spectral"]["correction_energy_smallest_1_fraction"]})
    return {"center":candidate,"rows":diagnostics,"spectral_summary":summaries,"directions":directions,
            "comparison":comparisons,"forensic":forensic,"systems":systems}


def evaluate_three(inputs,candidate,ea_saved=None):
    db,vb = [evaluate_center(inputs,v) for v in (DB,VB)]
    original = center_comparison(inputs,db,vb)
    if ea_saved is not None:
        for actual,expected in zip(original["metrics"],ea_saved["metrics"]):
            for key,value in expected.items():
                if isinstance(value,(int,float,np.number)) and not np.isclose(actual[key],value,rtol=REPRODUCTION_RTOL,atol=REPRODUCTION_ATOL,equal_nan=True):
                    raise ValueError("36EA reuse discrepancy: "+key)
        for actual,expected in zip(original["geometry"],ea_saved["geometry"]):
            if actual["transition_VB_to_DB"] != expected["transition_VB_to_DB"] or actual["shift_L2"] != expected["shift_L2"]:
                raise ValueError("36EA transition/correction reuse discrepancy")
    changed = {**inputs,"center":candidate}
    corrected = center_comparison(changed,evaluate_center(changed,DB),vb)
    metrics = [dict(original["metrics"][1]),{**original["metrics"][0],"covariance_estimator":OLD},
               {**corrected["metrics"][0],"covariance_estimator":NEW}]
    edges=[]
    for old,new in zip(original["geometry"],corrected["geometry"]):
        row = {"true_network_id":old["true_network_id"],"split":old["split"],"target":old["target"],"source":old["source"],
            "true_link":old["true_link"],"36EA_transition_VB_to_OLDDB":old["transition_VB_to_DB"],
            "VB_norm":old["group_norm_VB"],"OLD_center_norm":old["group_norm_DB"],"HFD_center_norm":new["group_norm_DB"],
            "E_VB":old["E_VB"],"E_OLD":old["E_DB"],"E_HFD":new["E_DB"],
            "OLD_correction_norm":old["shift_L2"],"HFD_correction_norm":new["shift_L2"],
            "OLD_correction_D2":old["shift_D2"],"HFD_correction_D2":new["shift_D2"],
            "VB_Wald":old["Wald_statistic_VBCENTER"],"OLD_Wald":old["Wald_statistic_DBCENTER"],"HFD_Wald":new["Wald_statistic_DBCENTER"],
            "OLD_detected":old["detected_alpha_0p05_DBCENTER"],"HFD_detected":new["detected_alpha_0p05_DBCENTER"],
            "covariance_difference_Frobenius":0.,"same_saved_covariance":True,
            "HFD_closer_than_VB":new["E_DB"] < old["E_VB"],"HFD_closer_than_OLD":new["E_DB"] < old["E_DB"]}
        edges.append(row)
    for metric in metrics:
        center = inputs["point"] if metric["covariance_estimator"] == VB else (inputs["center"] if metric["covariance_estimator"] == OLD else candidate)
        for active,label in ((True,"active"),(False,"null")):
            norms=[np.linalg.norm(center[:,e["target"],e["source"]]) for e in edges if e["true_link"] == active]
            metric[label+"_mean_group_norm"] = float(np.mean(norms))
    coefficients=[]
    for old,new in zip(original["coefficients"],corrected["coefficients"]):
        coefficients.append({k:old[k] for k in ("true_network_id","split","target","source","lag","coefficient_type","true_value","A_VB","beta_db")}
            | {"beta_HFD_db":new["beta_db"],"SE":old["SE_DBCENTER"],"width_VB":old["interval_width_VBCENTER"],
               "width_OLD":old["interval_width_DBCENTER"],"width_HFD":new["interval_width_DBCENTER"]})
        if not np.array_equal(np.asarray(old["SE_DBCENTER"]),np.asarray(new["SE_DBCENTER"]),equal_nan=True):
            raise AssertionError("Operator substitution changed coefficient SE")
    return {"metrics":metrics,"edges":edges,"coefficients":coefficients,"36EA_reproduced":ea_saved is not None}


def tail_quantiles(edges):
    frame=pd.DataFrame(edges);rows=[]
    for variant in ("OLD","HFD"):
        for metric in ("correction_norm","correction_D2"):
            values=frame[variant+"_"+metric]
            rows.append({"variant":variant,"metric":metric,**{name:float(values.quantile(q)) for name,q in (("median",.5),("q90",.9),("q95",.95),("q99",.99))},"maximum":float(values.max())})
    return rows


def decide(metrics,edges,rows):
    frame=pd.DataFrame(metrics).query("split == 'development'")
    means=frame.groupby("covariance_estimator").mean(numeric_only=True)
    old,new,vb = [means.loc[k] for k in (OLD,NEW,VB)]
    fpr_gain=float(old.zero_FPR-new.zero_FPR);tpr_change=float(new.TPR-old.TPR)
    improvements={}
    for key in ("active_marginal_coverage","active_group_coverage"):
        improvements[key]=bool(new[key]-old[key] >= RATE_CHANGE)
    for key,target in (("active_zSD",1.),("active_D2",5.)):
        relative=abs(new[key]-old[key])/max(abs(old[key]),1e-30)
        improvements[key]=bool(relative >= RELATIVE_CHANGE and abs(new[key]-target) < abs(old[key]-target))
    quantiles=tail_quantiles(edges)
    tail={}
    for metric in ("correction_norm","correction_D2"):
        a=next(q for q in quantiles if q["variant"] == "OLD" and q["metric"] == metric)
        b=next(q for q in quantiles if q["variant"] == "HFD" and q["metric"] == metric)
        for q in ("q99","maximum"):tail[metric+"_"+q]=bool(b[q] <= .75*a[q])
    numerical=bool(all(r["status"] == "success" for r in rows if r["operator"] == "HFD") and (frame.finite_covariance_fraction == 1).all())
    # No additional FPR proximity cutoff: the frozen TPR-loss rule directly
    # rules out achieving low FPR through the VB endpoint's loss of signal.
    tpr_ok=tpr_change >= -RATE_CHANGE
    promising=bool(fpr_gain >= RATE_CHANGE and tpr_ok and sum(improvements.values()) >= 3 and all(tail.values()) and numerical)
    fully_eligible=bool(.90 <= new.active_marginal_coverage <= .98 and .8 <= new.active_zSD <= 1.2
        and new.active_group_coverage >= .85 and 3.5 <= new.active_D2 <= 7.5 and .02 <= new.zero_FPR <= .08 and tpr_ok and numerical)
    operator_evidence=bool(all(tail.values()) and fpr_gain >= RATE_CHANGE and tpr_ok)
    # Conservative score evidence: persistent material truth-error inflation
    # after operator replacement, together with failure of frozen calibration.
    # This is evidence about the correction-driving equation, not proof that
    # the canonical likelihood score calculation is algebraically incorrect.
    edge_frame=pd.DataFrame(edges)
    active=edge_frame.loc[edge_frame.true_link];null=edge_frame.loc[~edge_frame.true_link]
    residual_truth_inflation=bool(active.E_HFD.mean() >= 1.25*active.E_VB.mean() and null.E_HFD.mean() >= 1.25*null.E_VB.mean())
    score_evidence=bool(residual_truth_inflation and not fully_eligible and not promising)
    if operator_evidence and score_evidence:mechanism="OPERATOR_AND_SCORE_BOTH_IMPLICATED"
    elif operator_evidence:mechanism="OLD_OPERATOR_AMPLIFICATION_SUPPORTED"
    elif score_evidence and not all(tail.values()):mechanism="DRIVING_SCORE_MISMATCH_SUPPORTED"
    else:mechanism="MECHANISM_AMBIGUOUS"
    if not numerical:recommendation="MANUAL_REVIEW_REQUIRED"
    elif promising:recommendation="PROCEED_WITH_HFD_CONSISTENT_DEBIASING_VALIDATION"
    elif mechanism == "OPERATOR_AND_SCORE_BOTH_IMPLICATED":recommendation="INVESTIGATE_BOTH_OPERATOR_AND_SCORE_GEOMETRY"
    else:recommendation="PROCEED_TO_36EC_ESTIMATOR_ALIGNED_GEOMETRY"
    return {"mechanism":mechanism,"candidate_status":"HFD_DB_PROMISING" if promising else "HFD_DB_NOT_PROMISING",
        "full_eligibility":fully_eligible,"FPR_reduction_vs_OLD":fpr_gain,"TPR_change_vs_OLD":tpr_change,
        "TPR_preserved":tpr_ok,"material_active_calibration_improvements":improvements,"tail_reduction_checks":tail,
        "numerically_valid":numerical,"operator_evidence":operator_evidence,"residual_score_equation_evidence":score_evidence,
        "residual_truth_inflation_both_active_and_null":residual_truth_inflation,"recommendation":recommendation}
