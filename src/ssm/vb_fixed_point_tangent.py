"""One frozen B/Q/ARD sweep and analytic, scalar-direction forward tangents.

The small Pair type stores one value and (optionally) ONE directional tangent.
There is no coordinate axis, tape, Jacobian, finite difference, or fitting loop.
The formulas follow the historical canonical filter (including Joseph update,
trace-scaled innovation jitter and its derivative) and approximate RTS lag moment.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Pair:
    value: np.ndarray
    tangent: object = None

    __array_priority__ = 1000

    def __add__(self, other):
        other = pair(other)
        return Pair(self.value + other.value, combine(self.tangent, other.tangent))

    __radd__ = __add__

    def __neg__(self):
        return Pair(-self.value, None if self.tangent is None else -self.tangent)

    def __sub__(self, other):
        return self + -pair(other)

    def __rsub__(self, other):
        return pair(other) + -self

    def __mul__(self, other):
        other = pair(other)
        d = combine(None if self.tangent is None else self.tangent * other.value,
                    None if other.tangent is None else self.value * other.tangent)
        return Pair(self.value * other.value, d)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = pair(other)
        value = self.value / other.value
        d = combine(self.tangent, None if other.tangent is None else -value * other.tangent)
        return Pair(value, None if d is None else d / other.value)

    def __matmul__(self, other):
        other = pair(other)
        d = combine(None if self.tangent is None else self.tangent @ other.value,
                    None if other.tangent is None else self.value @ other.tangent)
        return Pair(self.value @ other.value, d)

    def __rmatmul__(self, other):
        return pair(other) @ self

    def __getitem__(self, key):
        return Pair(self.value[key], None if self.tangent is None else self.tangent[key])

    @property
    def T(self):
        return Pair(self.value.T, None if self.tangent is None else self.tangent.T)


def combine(a, b):
    if a is None: return b
    if b is None: return a
    return a + b


def pair(x):
    return x if isinstance(x, Pair) else Pair(np.asarray(x))


def sym(x):
    return .5 * (x + x.T)


def diag(x):
    return Pair(np.diag(x.value), None if x.tangent is None else np.diag(x.tangent))


def trace(x):
    return Pair(np.trace(x.value), None if x.tangent is None else np.trace(x.tangent))


def mean(x):
    return Pair(np.mean(x.value), None if x.tangent is None else np.mean(x.tangent))


def outer(a, b):
    return a[:, None] @ b[None, :]


def solve(H, b):
    H, b = pair(H), pair(b)
    value = np.linalg.solve(H.value, b.value)
    rhs = combine(b.tangent, None if H.tangent is None else -H.tangent @ value)
    return Pair(value, None if rhs is None else np.linalg.solve(H.value, rhs))


class BranchAudit:
    """Aggregated branch margins; counts cover every execution, not one example."""
    def __init__(self):
        self.rows = {}
        self.review = False
        self.piecewise = False

    def record(self, name, margin, branch, qualified=True, **detail):
        row = self.rows.setdefault((name, branch), {"operation": name, "branch": branch,
            "count": 0, "minimum_margin": float("inf"), "qualified": True})
        row["count"] += 1
        row["minimum_margin"] = min(row["minimum_margin"], float(margin))
        row["qualified"] = bool(row["qualified"] and qualified)
        row.update(detail)
        self.review |= not qualified

    @property
    def classification(self):
        if self.review: return "NONSMOOTH_BRANCH_REQUIRES_REVIEW"
        if self.piecewise: return "PIECEWISE_SMOOTH_BRANCH_QUALIFIED"
        return "SMOOTH_BRANCH_QUALIFIED"


def right_pinv(left, H, audit=None, name="pinv"):
    """Source pinv primal; full-rank tangent from dX H + X dH = dleft.

    SVD expression and cutoff match numpy.linalg.pinv's default rcond=1e-15.
    Singular branches are recorded and never assigned an invented derivative.
    """
    U, singular, Vh = np.linalg.svd(H.value, full_matrices=False)
    cutoff = 1e-15 * np.max(singular)
    retained = singular > cutoff
    inv = np.divide(1., singular, where=retained, out=np.zeros_like(singular))
    inverse = Vh.T @ (inv[:, None] * U.T)
    value = left.value @ inverse
    ratio = float(singular[-1] / singular[0])
    qualified = bool(retained.all() and ratio > 1e-13)
    if audit is not None:
        audit.record(name, ratio - 1e-15, "full_rank_pinv" if retained.all() else "rank_truncated_pinv",
                     qualified, minimum_relative_singular_value=ratio,
                     cutoff_relative=1e-15, qualification_relative=1e-13)
    rhs = combine(left.tangent, None if H.tangent is None else -value @ H.tangent)
    if rhs is not None and not qualified:
        raise ValueError(f"Unqualified pinv tangent: {name}, singular ratio {ratio}")
    return Pair(value, None if rhs is None else np.linalg.solve(H.value.T, rhs.T).T)


def innovation_covariance(raw, audit=None):
    raw = sym(raw)
    n = len(raw.value)
    scale = trace(raw) / max(n, 1)
    fallback = bool(scale.value <= 0 or not np.isfinite(scale.value))
    if fallback: scale = pair(1.)
    for attempt in range(8):
        candidate = raw + (1e-10 * 10**attempt) * scale * np.eye(n)
        sign, logdet = np.linalg.slogdet(candidate.value)
        if sign > 0 and np.isfinite(logdet):
            if audit is not None:
                audit.record("innovation_logdet_jitter", abs(float(scale.value)),
                             f"attempt_{attempt}_scale_fallback_{fallback}", not fallback and attempt == 0,
                             jitter_coefficient=1e-10 * 10**attempt)
            return candidate, logdet
    raise np.linalg.LinAlgError("Could not stabilize innovation covariance")


def filter_step(previous_mean, previous_cov, F, G, Q, C, R, r, y, first=False, audit=None):
    if first:
        mp, Pp = previous_mean + G @ r, previous_cov + Q
    else:
        mp = F @ previous_mean + G @ r
        Pp = F @ previous_cov @ F.T + Q
    Pp = sym(Pp)
    innovation = y - C @ mp
    S, logdet = innovation_covariance(C @ Pp @ C.T + R, audit)
    K = right_pinv(Pp @ C.T, S, audit, "filter_innovation_pinv")
    mf = mp + K @ innovation
    H = np.eye(len(mp.value)) - K @ C
    Pf = sym(H @ Pp @ H.T + K @ R @ K.T)
    # Objective is bookkeeping; no tangent enters the parameter map from it.
    quad = innovation.value @ np.linalg.pinv(S.value) @ innovation.value
    ll = -.5 * (len(y) * np.log(2*np.pi) + logdet + quad)
    return mp, Pp, mf, Pf, float(ll)


def rts_step(mf, Pf, mp_next, Pp_next, ms_next, Ps_next, F, audit=None):
    J = right_pinv(Pf @ F.T, Pp_next, audit, "RTS_prediction_pinv")
    ms = mf + J @ (ms_next - mp_next)
    Ps = sym(Pf + J @ (Ps_next - Pp_next) @ J.T)
    lag_next = Ps_next @ J.T
    return ms, Ps, lag_next


def trajectory(eta, context, audit=None):
    A, B, q, _ = eta
    m, p, nb = context["m"], context["p"], context["nb"]
    n, T = m*p, len(context["y"])
    active = A.tangent is not None
    def storage(shape):
        return Pair(np.zeros(shape), np.zeros(shape) if active else None)
    def assign(target, i, value):
        target.value[i] = value.value
        if active: target.tangent[i] = 0. if value.tangent is None else value.tangent
    F, G, Q = storage((n,n)), storage((n, B.value.shape[1])), storage((n,n))
    F.value[:m] = A.value
    F.value[m:,:n-m] = np.eye(n-m)
    G.value[:m] = B.value
    Q.value[:m,:m] = np.diag(q.value)
    if active:
        F.tangent[:m] = A.tangent
        G.tangent[:m] = B.tangent
        Q.tangent[:m,:m] = np.diag(q.tangent)
    C = np.pad(context["C"], ((0,0),(0,n-m)))
    R = context["R"]
    xp, Pp, xf, Pf = storage((T,n)), storage((T,n,n)), storage((T,n)), storage((T,n,n))
    previous_mean, previous_cov = pair(np.zeros(n)), pair(10.*np.eye(n))
    ll = 0.
    for t in range(T):
        mp, pp, mf, pf, likelihood = filter_step(previous_mean,previous_cov,F,G,Q,C,R,
            context["regressors"][t],context["y"][t],t==0,audit)
        for target, value in ((xp,mp),(Pp,pp),(xf,mf),(Pf,pf)): assign(target,t,value)
        previous_mean, previous_cov = mf, pf
        ll += likelihood
    xs, Ps, lag = storage((T,n)), storage((T,n,n)), storage((T,n,n))
    assign(xs,-1,xf[-1]); assign(Ps,-1,Pf[-1])
    for t in range(T-2,-1,-1):
        ms, ps, cross = rts_step(xf[t],Pf[t],xp[t+1],Pp[t+1],xs[t+1],Ps[t+1],F,audit)
        assign(xs,t,ms); assign(Ps,t,ps); assign(lag,t+1,cross)
    return xs, Ps, lag, ll


def statistics(xs, Ps, lag, B, context):
    m, n = context["m"], xs.value.shape[1]
    zz, zx, xx = pair(np.zeros((n,n))), pair(np.zeros((n,m))), pair(np.zeros(m))
    for t in range(1,len(xs.value)):
        offset = B @ context["regressors"][t]
        z, x = xs[t-1], xs[t,:m]
        zz = zz + Ps[t-1] + outer(z,z)
        zx = zx + lag[t,:m,:].T + outer(z,x) - outer(z,offset)
        centered = x - offset
        xx = xx + diag(Ps[t,:m,:m]) + centered*centered
    return sym(zz), zx, xx


def posterior_covariance(H, audit=None):
    try:
        chol = np.linalg.cholesky(.5*(H.value+H.value.T))
        value = np.linalg.solve(chol.T,np.linalg.solve(chol,np.eye(len(H.value))))
        if audit is not None: audit.record("A_posterior_factorization",np.min(np.diag(chol)),"cholesky",True)
    except np.linalg.LinAlgError:
        value = np.linalg.pinv(H.value)
        if audit is not None: audit.record("A_posterior_factorization",0.,"pinv_fallback",False)
        if H.tangent is not None: raise ValueError("A posterior pinv branch requires review")
    value = .5*(value+value.T)
    d = None if H.tangent is None else np.linalg.solve(H.value,-H.tangent @ value)
    result = Pair(value,None if d is None else .5*(d+d.T))
    if np.any(np.diag(value)<=0) or not np.isfinite(value).all():
        raise FloatingPointError("Invalid q(A) posterior covariance")
    return result


def posterior_update(zz, zx, q, alpha, context, audit=None):
    m, p = context["m"], context["p"]
    n = m*p
    means, covs = [], []
    for i in range(m):
        prior = Pair(np.tile(alpha.value[i],p),None if alpha.tangent is None else np.tile(alpha.tangent[i],p))
        prior.value[np.arange(p)*m+i] = context["diagonal_prior_precision"]
        if prior.tangent is not None: prior.tangent[np.arange(p)*m+i] = 0.
        H = zz/q[i] + diag(prior) + context["posterior_jitter"]*np.eye(n)
        cov = posterior_covariance(H,audit)
        means.append(cov @ (zx[:,i]/q[i])); covs.append(cov)
    return stack(means), stack(covs)


def stack(values):
    return Pair(np.stack([x.value for x in values]),None if all(x.tangent is None for x in values)
                else np.stack([np.zeros_like(x.value) if x.tangent is None else x.tangent for x in values]))


def stabilize(A, context, audit=None):
    m, p = context["m"], context["p"]
    n = m*p
    F = np.zeros((n,n)); F[:m] = A.value; F[m:,:n-m] = np.eye(n-m)
    eigen, vectors = np.linalg.eig(F)
    order = np.argsort(-abs(eigen)); k = order[0]
    radius = float(abs(eigen[k]))
    gap = float(abs(eigen[k])-abs(eigen[order[1]])) if len(eigen)>1 else radius
    active = radius >= .98
    # An isolated real eigenvalue is the only active branch implemented here.
    simple_real = bool(abs(eigen[k].imag)<1e-12 and gap>1e-8)
    qualified = abs(radius-.98)>1e-8 and (not active or simple_real)
    if audit is not None:
        audit.record("A_stability",abs(radius-.98),"active" if active else "inactive",qualified,
                     radius=radius,threshold=.98,target=.90,dominant_real=float(eigen[k].real),
                     dominant_imag=float(eigen[k].imag),modulus_gap=gap,
                     active_derivative_supported=simple_real)
        audit.piecewise |= active and qualified
    if not active: return A
    if A.tangent is not None and not qualified: raise ValueError("Active spectral-radius branch requires review")
    dr = None
    if A.tangent is not None:
        dF = np.zeros_like(F); dF[:m] = A.tangent
        # Left eigenvector from inverse eigenbasis, normalized against right.
        left = np.linalg.solve(vectors.T,np.eye(n)[:,k])
        dlambda = left @ dF @ vectors[:,k]
        dr = float(np.real(np.conj(eigen[k])*dlambda)/radius)
    return A * (pair(.90)/Pair(np.asarray(radius+1e-12),dr))


def ard_update(A, cov, context, contribution="both"):
    m, p = context["m"],context["p"]
    values, derivatives = np.full((m,m),np.nan), np.zeros((m,m))
    for i in range(m):
        for j in range(m):
            if i==j: continue
            cols = np.arange(p)*m+j
            group = A[i,cols]
            moment = group @ group + trace(cov[i][np.ix_(cols,cols)])
            rate = context["b0"]+.5*moment
            values[i,j] = (context["a0"]+.5*p)/rate.value
            if rate.tangent is not None:
                dmean = 0. if A.tangent is None else 2*A.value[i,cols] @ A.tangent[i,cols]
                dcov = 0. if cov.tangent is None else np.trace(cov.tangent[i][np.ix_(cols,cols)])
                dsecond = dmean if contribution=="mean" else dcov if contribution=="covariance" else dmean+dcov
                derivatives[i,j] = -values[i,j]/rate.value*.5*dsecond
    return Pair(values,None if A.tangent is None and cov.tangent is None else derivatives)


def B_update(xs, A, context, audit=None):
    m, n = context["m"],xs.value.shape[1]
    rdim = context["regressors"].shape[1]
    rr, rx, rz = pair(np.zeros((rdim,rdim))),pair(np.zeros((rdim,m))),pair(np.zeros((rdim,n)))
    for t in range(1,len(xs.value)):
        r = pair(context["regressors"][t])
        rr = rr+outer(r,r); rx = rx+outer(r,xs[t,:m]); rz = rz+outer(r,xs[t-1])
    if audit is not None:
        singular = np.linalg.svd(rr.value,compute_uv=False)
        audit.record("B_system",singular[-1]/singular[0],"standard_solve",singular[-1]/singular[0]>1e-13)
    return solve(rr,rx-rz @ A.T).T


def floor(x, bound, audit=None, name="Q_floor"):
    bound = pair(bound)
    margin = x.value-bound.value
    mask = margin>0
    if audit is not None:
        audit.record(name,np.min(abs(margin)),"active" if not mask.all() else "inactive",
                     bool(np.min(abs(margin))>1e-12),active_coordinates=np.flatnonzero(~mask).tolist(),bound=float(bound.value))
        audit.piecewise |= not mask.all()
    d = None
    if x.tangent is not None or bound.tangent is not None:
        d = np.where(mask,0. if x.tangent is None else x.tangent,
                     0. if bound.tangent is None else bound.tangent)
    return Pair(np.maximum(x.value,bound.value),d)


def shrink_damp(raw, oldq, context, audit=None):
    q = floor(raw,1e-10,audit,"Q_raw_floor")
    if context["Q_floor_mode"]!="none":
        bound = context["Q_floor_value"]
        if context["Q_floor_mode"]=="relative_to_mean_diag": bound = mean(q)*bound
        q = floor(q,bound,audit,"Q_configured_floor")
    rho,damp = context["Q_shrinkage_rho"],context["Q_update_damping"]
    candidate = floor((1-rho)*q+rho*mean(q),1e-10,audit,"Q_candidate_floor")
    return floor((1-damp)*oldq+damp*candidate,1e-10,audit,"Q_damped_floor")


def sweep(eta, context, audit=None, capture=False):
    """Exactly one map evaluation; eta=(A row-lag-source,B row-lag-input,q,alpha)."""
    A,B,q,alpha = eta
    xs,Ps,lag,ll = trajectory(eta,context,audit)
    zz,zx,_ = statistics(xs,Ps,lag,B,context)
    Anew,cov = posterior_update(zz,zx,q,alpha,context,audit)
    Anew = stabilize(Anew,context,audit)
    anew = ard_update(Anew,cov,context)
    Bnew = B_update(xs,Anew,context,audit)
    zz,zx,xx = statistics(xs,Ps,lag,Bnew,context)
    raw = []
    for i in range(context["m"]):
        beta = Anew[i]
        value = xx[i]-2.*(beta @ zx[:,i])+beta @ zz @ beta+trace(cov[i] @ zz)
        raw.append(value/max(len(xs.value)-1,1))
    qnew = shrink_damp(stack(raw),q,context,audit)
    result = (Anew,Bnew,qnew,anew)
    intermediate = {"A_covariance":cov,"xs":xs,"Ps":Ps,"lag":lag,"raw_Q":stack(raw)} if capture else None
    return result,intermediate


def layout(context):
    m,p,nb,nu = (context[k] for k in ("m","p","nb","n_inputs"))
    shapes = {"A":(m,p*m),"B":(m,nb*nu),"Q":(m,),"alpha":(m*(m-1),)}
    offset,blocks = 0,{}
    for key,shape in shapes.items():
        size = int(np.prod(shape)); blocks[key] = {"shape":list(shape),"start":offset,"stop":offset+size,
            "independent":True,"differentiable":True,"coordinates":"physical"}; offset+=size
    return {"dimension":offset,"blocks":blocks,"ordering":"A[target,lag,source]; B[target,lag,input]; Q[target]; alpha[target,source] excluding diagonal; C-order",
            "excluded":"NaN diagonal alpha placeholders; deterministic A row covariances, moments, filter/RTS caches, objective",
            "dependent_intermediates_differentiated":["A_row_covariances","filter","RTS","lag_moments","sufficient_statistics"]}


def pack(eta, context, tangent=False):
    mask = ~np.eye(context["m"],dtype=bool)
    arrays = [x.tangent if tangent else x.value for x in eta]
    arrays[-1] = arrays[-1][mask]
    return np.concatenate([x.ravel() for x in arrays])


def unpack(vector, context, direction=None):
    meta = layout(context)
    if np.shape(vector)!=(meta["dimension"],): raise ValueError("State layout mismatch")
    values = []
    for name,block in meta["blocks"].items():
        a,b = block["start"],block["stop"]
        val = np.asarray(vector[a:b]).reshape(block["shape"]).copy()
        d = None if direction is None else np.asarray(direction[a:b]).reshape(block["shape"]).copy()
        if name=="alpha":
            mask = ~np.eye(context["m"],dtype=bool)
            full = np.full(mask.shape,np.nan); full[mask] = val; val = full
            if d is not None:
                full = np.zeros(mask.shape); full[mask] = d; d = full
        values.append(Pair(val,d))
    return tuple(values)


def primal_T(eta, context, audit=None):
    result,_ = sweep(unpack(eta,context),context,audit)
    return pack(result,context)


def jvp_T(eta, v, context):
    if np.shape(v)!=np.shape(eta) or not np.isfinite(v).all(): raise ValueError("Invalid direction")
    result,_ = sweep(unpack(eta,context,v),context)
    return pack(result,context,tangent=True)


def jvp_F(eta, v, context):
    return v-jvp_T(eta,v,context)
