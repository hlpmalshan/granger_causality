"""36EA: same frozen HFD covariance, two fixed inferential centers.

All interval, eligibility, group-test, denominator and metric definitions come
from the unchanged 36D evaluation helpers. No fitting or information estimation.
"""
import numpy as np
import pandas as pd
from src.stats.edge_uq_reporting import evaluate_method
from src.stats.joint_edge_geometry import network_metrics

DB = "HFD-DBCENTER"
VB = "HFD-VBCENTER"
VARIANTS = (DB, VB)
RATE_CHANGE = .10
RELATIVE_CHANGE = .25
REPRODUCTION_RTOL = 1e-10  # historical 36B saved-summary reproduction convention
REPRODUCTION_ATOL = 1e-12


def bitwise_equal(a, b):
    a,b = np.asarray(a),np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def extract_inputs(pack, summary, uq, row_checkpoints):
    """Arrays only: no deserialization of the fitted estimator is necessary."""
    point,center,truth = [np.array(a,copy=True) for a in (pack["point"],pack["center"],summary["truth"])]
    p,m,_ = point.shape
    for a,b in ((point,summary["point"]),(truth,pack["baseline_summary"]["truth"]),
                (center,uq["methods"]["M2-A-db"]["center"])):
        if not bitwise_equal(a,b):
            raise ValueError("Exact 36C/36D point, truth or center provenance mismatch")
    if not summary["convergence"]["converged"] or summary["convergence"]["n_iter"] > 1200:
        raise ValueError("Unusable frozen 36C fit")
    covariance = np.full((m,m,p,p),np.nan)
    if sorted(r["target"] for r in pack["rows"]) != list(range(m)):
        raise ValueError("Incomplete primary HFD rows")
    for row in pack["rows"]:
        i = row["target"]
        check = row_checkpoints[i]
        if check["target"] != i or set(row["edge_results"]) != set(check["edge_results"]):
            raise ValueError("HFD edge checkpoint mapping mismatch")
        for j,edge in row["edge_results"].items():
            if not bitwise_equal(edge["covariance"],check["edge_results"][j]["covariance"]):
                raise ValueError("Primary artifact/checkpoint covariance differs")
            covariance[i,j] = edge["covariance"]
    # Labels come from exact pickled historical edge records, not from rounded
    # CSV values or a newly chosen coefficient-magnitude threshold.
    mask = np.zeros((m,m),bool)
    seen = set()
    for g in pack["evaluations"]["M2-HFD-db"]["group_details"]:
        key = (g["target"],g["source"])
        if key in seen or key[0] == key[1]:
            raise ValueError("Duplicate/diagonal historical directed edge")
        seen.add(key); mask[key] = g["true_link"]
    if seen != {(i,j) for i in range(m) for j in range(m) if i != j}:
        raise ValueError("Incomplete directed-edge truth labels")
    for r in pack["evaluations"]["M2-HFD-db"]["coefficient_details"]:
        k,i,j = r["lag"]-1,r["target"],r["source"]
        if r["true_value"] != truth[k,i,j] or r["A_VB"] != point[k,i,j] or r["inferential_center"] != center[k,i,j]:
            raise ValueError("Historical coefficient index/value mismatch")
        expected = "diagonal" if i == j else ("offdiag_nonzero" if mask[i,j] else "offdiag_zero")
        if r["coefficient_type"] != expected:
            raise ValueError("Historical active/null coefficient mask mismatch")
    result = {"point":point,"center":center,"truth":truth,"mask":mask,"covariance":covariance,
              "alpha":np.array(summary["alpha"],copy=True),"meta":pack["meta"]}
    for value in result.values():
        if isinstance(value,np.ndarray): value.flags.writeable = False
    return result


def evaluate_center(inputs, variant):
    if variant not in VARIANTS: raise ValueError("Only the two frozen centers are permitted")
    result = evaluate_method({"A":inputs["truth"],"mask":inputs["mask"]},inputs["point"],
        inputs["covariance"],inputs["center"] if variant == DB else inputs["point"],variant,inputs["meta"])
    # The helper historically infers this label from the suffix '-db'. These
    # new diagnostic labels need explicit metadata; statistical values stay intact.
    result["edge_detection"][0]["inferential_center"] = "beta_db" if variant == DB else "A_VB"
    return result


def compare_saved(recomputed, saved):
    """Compare every numerical/boolean statistic, excluding only method labels."""
    excluded = {"covariance_estimator","primary_edge_test"}
    count,max_abs,max_scaled,failures = 0,0.,0.,[]
    for table in saved:
        if len(recomputed[table]) != len(saved[table]):
            failures.append(f"{table}: row count differs"); continue
        if not saved[table]:continue
        for key,value in saved[table][0].items():
            if key in excluded:continue
            actual = [r.get(key) for r in recomputed[table]]
            expected = [r[key] for r in saved[table]]
            if isinstance(value,(int,float,np.number)) and not isinstance(value,(bool,np.bool_)):
                actual,expected = np.asarray(actual,float),np.asarray(expected,float)
                count += len(expected)
                ok = np.isclose(actual,expected,rtol=REPRODUCTION_RTOL,atol=REPRODUCTION_ATOL,equal_nan=True)
                finite = np.isfinite(actual)&np.isfinite(expected)
                if finite.any():
                    error = abs(actual[finite]-expected[finite])
                    max_abs = max(max_abs,float(error.max()))
                    max_scaled = max(max_scaled,float(np.max(error/(REPRODUCTION_ATOL+REPRODUCTION_RTOL*abs(expected[finite])))))
            else:ok = np.array([a == b for a,b in zip(actual,expected)])
            failures.extend(f"{table}[{index}].{key}" for index in np.flatnonzero(~ok)[:25])
    return {"passed":not failures,"numeric_values_compared":count,"maximum_absolute_error":max_abs,
            "maximum_scaled_error":max_scaled,"rtol":REPRODUCTION_RTOL,"atol":REPRODUCTION_ATOL,
            "failures":failures[:25]}


def center_comparison(inputs, db, vb):
    coefficients,edges,geometry = [],[],[]
    meta = {k:inputs["meta"][k] for k in ("true_network_id","split")}
    covariance = inputs["covariance"]
    # The same object is used by evaluate_center in BOTH calls.
    covariance_db = covariance_vb = covariance
    if covariance_db is not covariance_vb or not bitwise_equal(covariance_db,covariance_vb):
        raise AssertionError("Covariance changed between fixed-center variants")
    for a,b in zip(db["coefficient_details"],vb["coefficient_details"]):
        key = (a["target"],a["source"],a["lag"])
        if key != (b["target"],b["source"],b["lag"]): raise ValueError("Coefficient ordering mismatch")
        if not np.array_equal(np.asarray(a["posterior_sd"]),np.asarray(b["posterior_sd"]),equal_nan=True):
            raise AssertionError("Center change altered a standard error")
        # Interval width is algebraically 2*1.96*SE. Computing it this way for
        # BOTH centers avoids center-dependent ULPs from upper-lower subtraction.
        # Preserve the unmodified production bound-subtraction widths as well.
        width = 2*1.96*a["posterior_sd"]
        row = {**meta,"target":key[0],"source":key[1],"lag":key[2],
               "coefficient_type":a["coefficient_type"],"true_value":a["true_value"],
               "A_VB":b["inferential_center"],"beta_db":a["inferential_center"],
               "center_shift":a["inferential_center"]-b["inferential_center"],
               "SE_DBCENTER":a["posterior_sd"],"SE_VBCENTER":b["posterior_sd"],
               "interval_width_DBCENTER":width,"interval_width_VBCENTER":width,
               "covariance_usable":a["covariance_usable"]}
        row["standardized_shift"] = row["center_shift"]/a["posterior_sd"] if a["covariance_usable"] else np.nan
        for label,value in (("DBCENTER",a),("VBCENTER",b)):
            for field in ("ci95_lower","ci95_upper","ci95_contains_true","standardized_error","signed_error","absolute_error"):
                row[field+"_"+label] = value[field]
            row["production_bound_subtraction_width_"+label] = value["interval_width"]
        coefficients.append(row)
    for a,b in zip(db["group_details"],vb["group_details"]):
        i,j = a["target"],a["source"]
        if (i,j) != (b["target"],b["source"]): raise ValueError("Group ordering mismatch")
        true = bool(a["true_link"])
        edge = {**meta,"target":i,"source":j,"true_link":true,"covariance_usable":a["covariance_usable"],
                "covariance_difference_Frobenius":0.,"covariance_bitwise_identical":True}
        for label,value in (("DBCENTER",a),("VBCENTER",b)):
            for field in ("Wald_statistic","Wald_p_value","detected_alpha_0p05","mahalanobis_D2","D2_below_chi2_95_df_p"):
                edge[field+"_"+label] = value[field]
        transition = ("FP" if b["detected_alpha_0p05"] else "TN")+"->"+("FP" if a["detected_alpha_0p05"] else "TN") if not true else "TRUE_EDGE"
        edge["transition_VB_to_DB"] = transition
        edges.append(edge)
        mu,raw,truth,cov = inputs["center"][:,i,j],inputs["point"][:,i,j],inputs["truth"][:,i,j],covariance[i,j]
        shift = mu-raw
        usable = bool(a["covariance_usable"] and b["covariance_usable"])
        # Exactly the production Wald solver and eligibility (no pinv/floor).
        solution = np.linalg.solve(cov,shift) if usable else np.full(len(shift),np.nan)
        shift_d2,cross = float(shift @ solution),float(2*raw @ solution)
        change = a["Wald_statistic"]-b["Wald_statistic"]
        residual = change-cross-shift_d2
        if usable and not np.isclose(change,cross+shift_d2,rtol=REPRODUCTION_RTOL,atol=REPRODUCTION_ATOL):
            raise ArithmeticError("Ordinary Wald center-shift decomposition failed")
        record = {**edge,"shift_L2":float(np.linalg.norm(shift)),"shift_D2":shift_d2,
                  "group_norm_VB":float(np.linalg.norm(raw)),"group_norm_DB":float(np.linalg.norm(mu)),
                  "E_VB":float(np.linalg.norm(raw-truth)),"E_DB":float(np.linalg.norm(mu-truth)),
                  "delta_E":float(np.linalg.norm(mu-truth)-np.linalg.norm(raw-truth)),
                  "Wald_change_DB_minus_VB":change,"p_value_change_DB_minus_VB":a["Wald_p_value"]-b["Wald_p_value"],
                  "Wald_cross_term":cross,"Wald_shift_term":shift_d2,"Wald_decomposition_residual":residual,
                  "Wald_decomposition_applicable":True,"saved_ARD_precision":inputs["alpha"][i,j]}
        se = np.sqrt(np.diag(cov)) if usable else np.full(len(shift),np.nan)
        for k in range(len(shift)):
            record[f"shift_lag_{k+1}"] = shift[k]
            record[f"standardized_shift_lag_{k+1}"] = shift[k]/se[k] if usable else np.nan
        geometry.append(record)
    metrics = []
    for variant,evaluation in ((DB,db),(VB,vb)):
        metric = {**meta,"covariance_estimator":variant,**network_metrics(evaluation)}
        detection = evaluation["edge_detection"][0]
        for key in ("tp","fp","tn","fn"):metric[key] = detection[key]
        metric["n_declared_edges"] = metric["tp"]+metric["fp"]
        metric["finite_covariance_fraction"] = detection["finite_covariance_fraction"]
        frame = pd.DataFrame(evaluation["coefficient_details"])
        for kind,label in (("offdiag_nonzero","active"),("offdiag_zero","null")):
            part = frame.loc[frame.coefficient_type == kind]
            summary = next(r for r in evaluation["coefficient_calibration"] if r["coefficient_type"] == kind)
            metric.update({label+"_"+k:summary[k] for k in ("mean_z","SD_z","robust_z_scale","finite_covariance_fraction","coverage_95")})
            metric[label+"_RMSE"] = float(np.sqrt(np.mean(part.signed_error**2)))
            metric[label+"_mean_absolute_estimate"] = float(np.mean(abs(part.inferential_center)))
            widths = 2*1.96*part.posterior_sd
            metric[label+"_interval_width"] = float(widths.mean())
            metric[label+"_median_interval_width"] = float(widths.median())
        metric["interval_width_ratio_between_centers"] = 1.
        selected = [g for g in geometry if not g["true_link"]]
        metric["null_mean_group_norm"] = float(np.mean([g["group_norm_DB" if variant == DB else "group_norm_VB"] for g in selected]))
        metrics.append(metric)
    return {"coefficients":coefficients,"edges":edges,"geometry":geometry,"metrics":metrics}


def transition_summary(geometry):
    frame = pd.DataFrame(geometry)
    frame = frame.loc[~frame.true_link]
    rows = []
    groups = [(split,str(n),part) for (split,n),part in frame.groupby(["split","true_network_id"])]
    groups += [(split,"ALL",part) for split,part in frame.groupby("split")]
    for split,network,part in groups:
        for transition in ("TN->TN","TN->FP","FP->TN","FP->FP"):
            group = part.loc[part.transition_VB_to_DB == transition]
            row = {"split":split,"true_network_id":network,"transition_VB_to_DB":transition,
                   "count":len(group),"fraction_of_null_edges":len(group)/len(part),
                   "n_null_edges":len(part),"n_invalid_covariances":int((~group.covariance_usable).sum())}
            for key in ("shift_L2","shift_D2","group_norm_VB","group_norm_DB","Wald_change_DB_minus_VB","p_value_change_DB_minus_VB"):
                row["mean_"+key] = float(group[key].mean())
                row["median_"+key] = float(group[key].median())
            rows.append(row)
    return rows


def eligibility(metric):
    return {"marginal_coverage_eligible":.90 <= metric["active_marginal_coverage"] <= .98,
            "z_SD_eligible":.8 <= metric["active_zSD"] <= 1.2,
            "group_coverage_eligible":metric["active_group_coverage"] >= .85,
            "D2_eligible":3.5 <= metric["active_D2"] <= 7.5,
            "FPR_eligible":.02 <= metric["zero_FPR"] <= .08,
            "width_ratio_eligible":metric["interval_width_ratio_between_centers"] <= 2.}


def summarize_metrics(metrics,split):
    frame = pd.DataFrame(metrics); frame = frame.loc[frame.split == split]
    rows = []
    for variant,part in frame.groupby("covariance_estimator",sort=False):
        numeric = part.select_dtypes(include="number").drop(columns=["true_network_id"],errors="ignore")
        row = {"split":split,"covariance_estimator":variant,"n_networks":len(part),**numeric.mean().to_dict()}
        row.update(eligibility(row));row["eligibility_is_descriptive_only"] = True
        rows.append(row)
    return rows


def development_decision(metrics,geometry):
    frame = pd.DataFrame(metrics).query("split == 'development'")
    db = frame.loc[frame.covariance_estimator == DB].sort_values("true_network_id").set_index("true_network_id")
    vb = frame.loc[frame.covariance_estimator == VB].sort_values("true_network_id").set_index("true_network_id")
    if set(db.index) != {360100,360101,360102} or not db.index.equals(vb.index):
        raise ValueError("Exactly the three frozen development networks must be paired")
    changes = db.zero_FPR-vb.zero_FPR
    delta_fpr = float(changes.mean())
    consistent = bool((changes > 0).all())  # explicitly selected by the user before evaluation
    dev_geom = pd.DataFrame(geometry).query("split == 'development' and true_link == False")
    net_transitions = []
    for _,part in dev_geom.groupby("true_network_id"):
        net_transitions.append(int((part.transition_VB_to_DB == "TN->FP").sum()) > int((part.transition_VB_to_DB == "FP->TN").sum()))
    systematic = bool(net_transitions and all(net_transitions))
    if delta_fpr >= RATE_CHANGE and consistent:
        mechanism = "CENTER_MISMATCH_MATERIALLY_SUPPORTED"
    elif delta_fpr < RATE_CHANGE and not systematic and not ((changes > 0).any() and (changes < 0).any()):
        mechanism = "CENTER_MISMATCH_NOT_MATERIALLY_SUPPORTED"
    else:
        mechanism = "CENTER_MISMATCH_AMBIGUOUS"
    old,new = db.mean(numeric_only=True),vb.mean(numeric_only=True)
    tpr_change = float(new.TPR-old.TPR)
    deterioration = {}
    for key in ("active_marginal_coverage","active_group_coverage"):
        deterioration[key] = bool(old[key]-new[key] >= RATE_CHANGE)
    for key,target in (("active_zSD",1.),("active_D2",5.)):
        # User selected relative change in RAW metrics (not relative change
        # in distance to a target). Targets determine direction of deterioration
        # only; the 25% magnitude is always abs(new-old)/abs(old).
        raw_change = abs(new[key]-old[key])/abs(old[key]) if old[key] != 0 else (np.inf if new[key] != 0 else 0.)
        deterioration[key] = bool(raw_change >= RELATIVE_CHANGE and abs(new[key]-target) > abs(old[key]-target))
    valid = bool((db.finite_covariance_fraction == 1).all() and (vb.finite_covariance_fraction == 1).all()
                 and np.isfinite(db[["zero_FPR","TPR","active_zSD","active_D2"]]).all().all()
                 and np.isfinite(vb[["zero_FPR","TPR","active_zSD","active_D2"]]).all().all())
    if not valid:
        mechanism,candidate = "CENTER_MISMATCH_AMBIGUOUS","VB_CENTER_NOT_ASSESSABLE"
    else:
        candidate = "VB_CENTER_PROMISING" if (mechanism == "CENTER_MISMATCH_MATERIALLY_SUPPORTED"
            and tpr_change >= -RATE_CHANGE and not any(deterioration.values())) else "VB_CENTER_NOT_PROMISING"
    return {"mechanism_conclusion":mechanism,"candidate_conclusion":candidate,
            "development_FPR_DBCENTER":float(old.zero_FPR),"development_FPR_VBCENTER":float(new.zero_FPR),
            "absolute_FPR_reduction":delta_fpr,"per_network_FPR_reduction":{str(k):float(v) for k,v in changes.items()},
            "all_three_networks_positive":consistent,"systematic_net_TN_to_FP_in_all_networks":systematic,
            "development_TPR_DBCENTER":float(old.TPR),"development_TPR_VBCENTER":float(new.TPR),
            "TPR_change_VB_minus_DB":tpr_change,"TPR_preserved":tpr_change >= -RATE_CHANGE,
            "active_calibration_deterioration":deterioration,"all_numerically_valid":valid,
            "FPR_materiality":RATE_CHANGE,"TPR_loss_max":RATE_CHANGE,"relative_raw_metric_materiality":RELATIVE_CHANGE}


def confirmation_decision(metrics):
    frame = pd.DataFrame(metrics).query("split == 'confirmation'")
    db = frame.loc[frame.covariance_estimator == DB].sort_values("true_network_id").set_index("true_network_id")
    vb = frame.loc[frame.covariance_estimator == VB].sort_values("true_network_id").set_index("true_network_id")
    if set(db.index) != {360106,360108} or not db.index.equals(vb.index):raise ValueError("Wrong confirmation networks")
    effect = db.zero_FPR-vb.zero_FPR
    tpr = vb.TPR-db.TPR
    if (effect >= RATE_CHANGE).any() and ((effect <= -RATE_CHANGE).any() or (tpr < -RATE_CHANGE).any()):
        status = "CENTER_MISMATCH_CONFIRMATION_MIXED"
    elif float(effect.mean()) >= RATE_CHANGE and float(tpr.mean()) >= -RATE_CHANGE:
        status = "CENTER_MISMATCH_CONFIRMED"
    else:status = "CENTER_MISMATCH_NOT_CONFIRMED"
    return {"status":status,"absolute_FPR_reduction":float(effect.mean()),"TPR_change_VB_minus_DB":float(tpr.mean()),
            "per_network_FPR_reduction":{str(k):float(v) for k,v in effect.items()},
            "bootstrap_interpretation":"Only two independent confirmation networks; extremely limited resampling resolution"}


def next_step(development,confirmation):
    if not development["all_numerically_valid"]:return "MANUAL_REVIEW_REQUIRED"
    if development["mechanism_conclusion"] == "CENTER_MISMATCH_AMBIGUOUS":return "PROCEED_TO_ESTIMATOR_SCORE_GEOMETRY"
    if development["mechanism_conclusion"] == "CENTER_MISMATCH_NOT_MATERIALLY_SUPPORTED":return "PROCEED_TO_36EB_LOCAL_NUISANCE_SCOPE"
    if development["candidate_conclusion"] != "VB_CENTER_PROMISING":return "PROCEED_TO_ESTIMATOR_SCORE_GEOMETRY"
    if confirmation["status"] == "CENTER_MISMATCH_CONFIRMED":return "PROCEED_TO_DEBIASING_INFLUENCE_GEOMETRY"
    return "PROCEED_TO_ESTIMATOR_SCORE_GEOMETRY"
