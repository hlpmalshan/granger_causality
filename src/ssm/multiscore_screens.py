"""37F's four fixed scores, deterministic ranks and predeclared union grid."""
from itertools import combinations
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from src.ssm.high_recall_screens import retained_mask, same_sources, audit_support
from src.ssm.hybrid_gp_refit import array_hash

SCORES = ("ALPHA", "ANORM", "MOMENT", "RES")
PAIRS = tuple(combinations(SCORES, 2))
ASYMMETRIC = ((8,2),(8,4),(8,6),(8,8),(10,2),(10,4),(10,6),(12,2),(12,4),(14,2))


def single_rules():
    return [{"rule_id": f"{s}_K{k:02d}", "score_family": s, "scores": [s], "budgets": [k],
             "support_size_bound": k, "tie_rule": "ascending source index", "fill_union": False}
            for s in SCORES for k in range(4,17)]


def primary_score(pair, aggregates):
    rows = {s: next(r for r in aggregates if r["rule_id"] == f"{s}_K08") for s in pair}
    return min(pair, key=lambda s: (-rows[s]["aggregate_recall"], -rows[s]["minimum_network_recall"],
                                    -rows[s]["aggregate_precision"], s))


def union_rules(decisions, aggregates):
    rules = []
    for row in decisions:
        if not row["COMPLEMENTARY"]:
            continue
        pair = row["score_1"], row["score_2"]
        primary = primary_score(pair, aggregates)
        secondary = next(s for s in pair if s != primary)
        grid = [("SYM", n,n) for n in (4,6,8)]+[("ASYM", a,b) for a,b in ASYMMETRIC]
        for kind, a,b in grid:
            scores = list(pair) if kind == "SYM" else [primary,secondary]
            rules.append({"rule_id": f"UNION_{scores[0]}_{scores[1]}_{kind}_{a:02d}_{b:02d}",
                "score_family": "UNION", "scores": scores, "budgets": [a,b], "union_type": kind,
                "support_size_bound": a+b, "tie_rule": "ascending source index", "fill_union": False,
                "pair_primary": primary, "pair_secondary": secondary})
    # SYM_08_08 and ASYM_08_08 are both explicitly requested. They retain
    # distinct preregistered IDs even when their source sets coincide.
    return rules


def canonical_rule(rule):
    scores, budgets = rule["scores"], rule["budgets"]
    if rule.get("fill_union") is not False or rule.get("tie_rule") != "ascending source index":
        raise ValueError("Unregistered 37F screen definition")
    if rule["score_family"] != "UNION":
        matches = [r for r in single_rules() if r["rule_id"] == rule["rule_id"]]
        if len(matches) != 1 or any(rule.get(k) != v for k,v in matches[0].items()):
            raise ValueError("Unregistered 37F single score")
    else:
        if len(scores) != 2 or len(set(scores)) != 2 or any(s not in SCORES for s in scores):
            raise ValueError("Invalid complementary score pair")
        kind = rule["union_type"]
        allowed = ([(n,n) for n in (4,6,8)] if kind == "SYM" else ASYMMETRIC if kind == "ASYM" else [])
        expected = f"UNION_{scores[0]}_{scores[1]}_{kind}_{budgets[0]:02d}_{budgets[1]:02d}"
        if tuple(budgets) not in allowed or rule["rule_id"] != expected or rule["support_size_bound"] != sum(budgets):
            raise ValueError("Unregistered 37F union grid")
    return rule


def quadratic_score(vector, solved):
    q = float(vector@solved)
    if not np.isfinite(q) or q < -1e-12:
        raise FloatingPointError("SCREEN_SCORE_NUMERICAL_FAILURE: invalid quadratic form")
    return np.sqrt(max(q,0.))


def score_values(alpha, A, S_zz, S_zx):
    alpha, A, gram, cross = map(np.asarray,(alpha,A,S_zz,S_zx))
    m = len(alpha)
    if alpha.shape != (m,m) or A.shape != (5,m,m) or gram.shape != (5*m,5*m) or cross.shape != (5*m,m):
        raise ValueError("Invalid 37F score input dimensions")
    off = ~np.eye(m,dtype=bool)
    if not np.all(np.isfinite(alpha[off]) & (alpha[off]>0)) or not all(np.all(np.isfinite(v)) for v in (A,gram,cross)):
        raise FloatingPointError("SCREEN_SCORE_NUMERICAL_FAILURE: nonfinite inputs")
    scores = {s: np.full((m,m),np.nan) for s in SCORES}
    scores["ALPHA"][off] = -np.log(alpha[off])
    scores["ANORM"][off] = np.linalg.norm(A,axis=0)[off]
    beta = np.concatenate(A,axis=1)
    fallback, ridges = 0, []
    for j in range(m):
        group = np.arange(5)*m+j
        other = np.setdiff1d(np.arange(5*m),group)
        G = gram[np.ix_(group,group)]
        ridge = 1e-8*max(float(np.trace(G))/5,1.)
        stabilized = (G+G.T)/2+ridge*np.eye(5)
        c = cross[group,:]
        residual = c-gram[np.ix_(group,other)]@beta[:,other].T
        rhs = np.concatenate((c,residual),axis=1)
        try:
            solved = cho_solve(cho_factor(stabilized,lower=True),rhs)
        except np.linalg.LinAlgError:
            eigenvalues, vectors = eigh(stabilized)
            if not np.all(np.isfinite(eigenvalues)) or np.any(eigenvalues <= 0):
                raise FloatingPointError("SCREEN_SCORE_NUMERICAL_FAILURE: stabilized Gram is not positive definite")
            solved = vectors@((vectors.T@rhs)/eigenvalues[:,None])
            fallback += 1
        for i in range(m):
            if i != j:
                scores["MOMENT"][i,j] = quadratic_score(c[:,i],solved[:,i])
                scores["RES"][i,j] = quadratic_score(residual[:,i],solved[:,m+i])
        ridges.append(ridge)
    if any(not np.all(np.isfinite(scores[s][off])) for s in SCORES):
        raise FloatingPointError("SCREEN_SCORE_NUMERICAL_FAILURE: nonfinite scores")
    return {"scores":scores,"ranks":score_ranks(scores),"eigen_fallback_groups":fallback,"group_ridges":ridges}


def score_ranks(scores):
    m = len(scores[SCORES[0]])
    ranks = {s: np.zeros((m,m),dtype=int) for s in SCORES}
    for s in SCORES:
        for i in range(m):
            candidates = [j for j in range(m) if j != i]
            if not np.all(np.isfinite(scores[s][i,candidates])):
                raise FloatingPointError("SCREEN_SCORE_NUMERICAL_FAILURE")
            ordered = sorted(candidates,key=lambda j: (-scores[s][i,j],j))
            ranks[s][i,ordered] = np.arange(1,m)
    return ranks


def select_sources(ranks, rule):
    canonical_rule(rule)
    m = len(ranks[SCORES[0]])
    if any(k>m-1 for k in rule["budgets"]):
        raise ValueError("Insufficient candidate sources")
    result=[]
    for i in range(m):
        selected=set()
        for score,k in zip(rule["scores"],rule["budgets"]):
            selected.update(j for j in range(m) if j!=i and ranks[score][i,j]<=k)
        if len(selected)>16 or len(selected)>rule["support_size_bound"]:
            raise ValueError("Frozen support cap exceeded")
        row=np.array([i,*sorted(selected)],dtype=int)
        row.setflags(write=False)
        result.append(row)
    return tuple(result)


def warm_support(alpha,A,ranks,rule,rule_SHA256):
    sources=select_sources(ranks,rule)
    mask=retained_mask(sources)
    initial_A=np.array(A,copy=True)
    initial_A[:,~mask]=0.
    initial_alpha=np.full_like(alpha,np.nan,dtype=float)
    selected=mask & ~np.eye(len(alpha),dtype=bool)
    initial_alpha[selected]=alpha[selected]
    sizes=[len(r)-1 for r in sources]
    return {"sources":sources,"retained":mask,"initial_A":initial_A,"initial_alpha":initial_alpha,
        "initial_A_SHA256":array_hash(initial_A),"initial_alpha_SHA256":array_hash(initial_alpha),
        "rule_id":rule["rule_id"],"rule_SHA256":rule_SHA256,"support_sizes":sizes,
        "maximum_row_dimension":5*(1+max(sizes)),"row_dimension_ratio_vs_dense":(1+max(sizes))/len(alpha),
        "truth_used_in_selection":False}


def choose_rule(rows):
    pool=[r for r in rows if r["qualified"] and r["maximum_support_size"]<=16]
    if not pool:
        return None
    minimum=min(r["mean_support_size"] for r in pool)
    pool=[r for r in pool if r["mean_support_size"] <= minimum+1e-12]
    return min(pool,key=lambda r:(-r["minimum_network_recall"],-r["aggregate_recall"],-r["aggregate_precision"],
                                  r["maximum_support_size"],r["rule_id"]))
