"""Exactly thirteen predeclared IND screens; scores never receive truth."""
import numpy as np
from src.ssm.hybrid_gp_refit import array_hash


def candidate_rules():
    rules = []
    for family in ("ALPHA", "ANORM"):
        for k in range(4, 9):
            rules.append({"rule_id": f"{family}_K{k}", "score_family": family, "K": k,
                          "support_size_bound": k, "tie_rule": "ascending source index"})
    for m in (2, 3, 4):
        rules.append({"rule_id": f"UNION_M{m}", "score_family": "UNION", "m": m,
                      "support_size_bound": 2*m, "tie_rule": "ascending source index", "fill_union": False})
    return rules


def canonical_rule(rule):
    matches = [r for r in candidate_rules() if r["rule_id"] == rule["rule_id"]]
    if len(matches) != 1 or any(rule.get(k) != v for k, v in matches[0].items()):
        raise ValueError("Unregistered or modified 37E screening rule")
    return matches[0]


def select_sources(alpha, A, rule):
    rule = canonical_rule(rule)
    alpha, A = np.asarray(alpha), np.asarray(A)
    m = len(alpha)
    if alpha.shape != (m, m) or A.shape != (5, m, m):
        raise ValueError("Invalid converged IND selector dimensions")
    if m-1 < rule.get("K", rule.get("m", 0)):
        raise ValueError("Insufficient candidate sources for the declared screen")
    off = ~np.eye(m, dtype=bool)
    if not np.all(np.isfinite(alpha[off])&(alpha[off] > 0)) or not np.all(np.isfinite(A)):
        raise ValueError("Screening requires finite converged IND A/alpha")
    score_alpha = np.full((m, m), -np.inf)
    score_alpha[off] = -np.log(alpha[off])
    score_A = np.linalg.norm(A, axis=0)
    sources = []
    for i in range(m):
        candidates = [j for j in range(m) if j != i]
        by_alpha = sorted(candidates, key=lambda j: (-score_alpha[i, j], j))
        by_A = sorted(candidates, key=lambda j: (-score_A[i, j], j))
        family = rule["score_family"]
        if family == "UNION":
            selected = sorted(set(by_alpha[:rule["m"]])|set(by_A[:rule["m"]]))
        else:
            selected = (by_alpha if family == "ALPHA" else by_A)[:rule["K"]]
        if len(selected) > 8 or len(selected) > rule["support_size_bound"]:
            raise ValueError("Frozen maximum support size exceeded")
        row = np.array([i, *selected], dtype=int)
        row.setflags(write=False)
        sources.append(row)
    return tuple(sources)


def same_sources(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def retained_mask(sources):
    m = len(sources)
    retained = np.zeros((m, m), bool)
    for i, row in enumerate(sources):
        if i not in row or len(set(row)) != len(row) or np.any((row < 0)|(row >= m)):
            raise ValueError("Invalid fixed source set")
        retained[i, row] = True
    return retained


def warm_support(alpha, A, rule, rule_SHA256):
    sources = select_sources(alpha, A, rule)
    retained = retained_mask(sources)
    initial_A = np.array(A, copy=True)
    initial_A[:, ~retained] = 0.
    initial_alpha = np.full_like(alpha, np.nan, dtype=float)
    selected = retained & ~np.eye(len(alpha), dtype=bool)
    initial_alpha[selected] = alpha[selected]
    sizes = [len(row)-1 for row in sources]
    return {"sources": sources, "retained": retained, "initial_A": initial_A, "initial_alpha": initial_alpha,
        "initial_A_SHA256": array_hash(initial_A), "initial_alpha_SHA256": array_hash(initial_alpha),
        "rule_id": rule["rule_id"], "rule_SHA256": rule_SHA256, "support_sizes": sizes,
        "maximum_row_dimension": 5*(1+max(sizes)), "row_dimension_ratio_vs_dense": 5*(1+max(sizes))/(5*len(alpha)),
        "truth_used_in_selection": False}


def audit_support(sources, truth, meta):
    truth = np.asarray(truth, bool)
    selected = retained_mask(sources)&~np.eye(len(sources), dtype=bool)
    targets = []
    for i in range(len(sources)):
        found, total, count = int(np.sum(selected[i]&truth[i])), int(truth[i].sum()), int(selected[i].sum())
        targets.append({**meta, "target": i, "active_retained": found, "active_total": total, "selected_offdiag": count,
            "recall": found/total if total else np.nan, "precision": found/count if count else np.nan,
            "support_size": count, "row_dimension": 5*(1+count)})
    found, total, count = [sum(t[key] for t in targets) for key in ("active_retained", "active_total", "selected_offdiag")]
    sizes = [t["support_size"] for t in targets]
    dataset = {**meta, "active_retained": found, "active_total": total, "selected_offdiag": count,
        "recall": found/total if total else np.nan, "precision": found/count if count else np.nan,
        "mean_support_size": float(np.mean(sizes)), "median_support_size": float(np.median(sizes)),
        "maximum_support_size": max(sizes), "truth_used_in_selection": False}
    return dataset, targets


def choose_rule(aggregates):
    pool = [r for r in aggregates if r["qualified"] and r["maximum_support_size"] <= 8]
    if not pool:
        return None
    smallest = min(r["mean_support_size"] for r in pool)
    pool = [r for r in pool if r["mean_support_size"] <= smallest+1e-12]
    for key in ("minimum_network_recall", "aggregate_recall", "aggregate_precision"):
        best = max(r[key] for r in pool)
        pool = [r for r in pool if r[key] == best]
    return min(pool, key=lambda r: r["rule_id"])
