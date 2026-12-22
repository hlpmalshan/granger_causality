"""36EC-C numerical coordinates and low-rank inverse; no estimator changes."""
import time
import numpy as np
from src.ssm import vb_fixed_point_tangent as fp


def block_scales(eta, context):
    diagonal = np.empty_like(eta)
    rows = []
    for name, block in fp.layout(context)["blocks"].items():
        a, b = block["start"], block["stop"]
        rms = float(np.linalg.norm(eta[a:b]) / np.sqrt(b-a))
        scale = max(rms, 1e-12)
        diagonal[a:b] = scale
        rows.append({"block": name, "dimension": b-a, "RMS": rms, "scale": scale})
    return diagonal, rows


def tail_forward(linearization, vector):
    """Transpose partner of the existing frozen-moment tail preconditioner.

    Reuse the authoritative small update primitives with cached fixed moments.
    No filter/RTS derivative, production Jacobian, or full-map reconstruction.
    """
    L = linearization
    c, m = L.context, L.m
    _, B, q, alpha = fp.unpack(L.eta, c, vector)
    zz = fp.Pair(L.zz, np.zeros_like(L.zz))
    zx = fp.Pair(L.zx, -L.rz.T @ B.tangent.T)
    A, cov = fp.posterior_update(zz, zx, q, alpha, c)
    A = fp.stabilize(A, c)
    anew = fp.ard_update(A, cov, c)
    dB = np.linalg.solve(L.rr, -L.rz @ A.tangent.T).T
    newB = fp.Pair(L.new_B, dB)
    zxQ = fp.Pair(L.zxQ, -L.rz.T @ dB.T)
    dxx = np.zeros(m)
    for t in range(1, L.T):
        r = c["regressors"][t]
        dxx -= 2*(L.xs[t, :m]-L.new_B @ r)*(dB @ r)
    raw = []
    for i in range(m):
        a = A[i]
        derivative = (-2*(a.tangent @ L.zxQ[:, i] + a.value @ zxQ.tangent[:, i])
                      + 2*a.tangent @ L.zzQ @ a.value
                      + np.trace(cov.tangent[i] @ L.zzQ) + dxx[i]) / max(L.T-1, 1)
        raw.append(fp.Pair(np.asarray(L.raw_Q[i]), np.asarray(derivative)))
    qnew = fp.shrink_damp(fp.stack(raw), q, c)
    return fp.pack((A, newB, qnew, anew), c, tangent=True)


def polynomial_forward(linearization, vector):
    result = np.asarray(vector).copy()
    term = result.copy()
    for _ in range(3):
        term = tail_forward(linearization, term)
        result += term
    return result


class MultisecantInverse:
    """M=M0+(S-M0Y)Y+, SVD cutoff fixed at 1e-8. Stores O(d*m)."""
    def __init__(self, S, Y, base_forward, base_transpose, cutoff=1e-8):
        start = time.perf_counter()
        self.S, self.Y = np.asarray(S), np.asarray(Y)
        self.base_forward, self.base_transpose = base_forward, base_transpose
        U, singular, Vh = np.linalg.svd(Y, full_matrices=False)
        self.singular_values = singular
        keep = singular >= cutoff*singular[0] if len(singular) and singular[0] > 0 else np.zeros(len(singular), bool)
        self.rank = int(keep.sum())
        self.pseudoinverse = (Vh[keep].T / singular[keep]) @ U[:, keep].T
        self.factorization_seconds = time.perf_counter()-start
        start = time.perf_counter()
        self.correction = S - np.column_stack([base_forward(y) for y in Y.T])
        self.base_application_seconds = time.perf_counter()-start
        # Small QR factors give the spectral norm of correction*Y+ exactly.
        _, Ra = np.linalg.qr(self.correction, mode="reduced")
        _, Rb = np.linalg.qr(self.pseudoinverse.T, mode="reduced")
        self.correction_norm = float(np.linalg.norm(Ra @ Rb.T, 2))

    def forward(self, vector):
        return self.base_forward(vector) + self.correction @ (self.pseudoinverse @ vector)

    def transpose(self, vector):
        return self.base_transpose(vector) + self.pseudoinverse.T @ (self.correction.T @ vector)

    @property
    def storage_bytes(self):
        return sum(a.nbytes for a in (self.S, self.Y, self.pseudoinverse, self.correction))


def secant_matrices(states):
    """Chronological consecutive triples; m pairs require m+2 saved states."""
    steps = np.diff(np.asarray(states), axis=0)
    return steps[:-1].T.copy(), (steps[:-1]-steps[1:]).T.copy()


def probe_stability(preconditioner, vectors, amplification_limit=1e8, roundoff_limit=1e-6):
    rows = []
    eps = np.finfo(float).eps
    for index, vector in enumerate(vectors):
        a = preconditioner(vector)
        b = preconditioner(vector)
        perturbed = preconditioner(vector*(1+eps))
        amplification = float(np.linalg.norm(a)/max(np.linalg.norm(vector), 1e-300))
        sensitivity = float(np.linalg.norm(perturbed-a)/max(1., np.linalg.norm(a)))
        finite = bool(np.isfinite(a).all() and np.isfinite(perturbed).all())
        deterministic = bool(np.array_equal(a, b))
        rows.append({"probe": index, "amplification": amplification, "roundoff_sensitivity": sensitivity,
                     "finite": finite, "deterministic": deterministic,
                     "passed": finite and deterministic and amplification <= amplification_limit and sensitivity <= roundoff_limit})
    return rows
