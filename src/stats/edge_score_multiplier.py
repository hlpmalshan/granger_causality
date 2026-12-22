"""Dependent nonoverlapping block multiplier inference, with SUM scaling.

The local row solve produces influence_t = H_eff^-1 s_eff,t exactly.
Block summation before multiplication avoids a B x edges x time x p tensor.
No model refits, likelihood derivatives, or covariance inflation are introduced.
"""
import time
import numpy as np
from src.stats.edge_orthogonal_uq import conditioning, scope_dimension


def edge_influences(bundle, scope, return_information=False):
    model = bundle["model"]
    p, m = len(model.A_mean_matrices_), model.n_states
    n = scope_dimension(scope, p*m, np.hstack(model.B_matrices).shape[1])
    scores = bundle["inference"]["moments"]["scores"]
    information = bundle["inference"]["information"]
    pairs, values, effective_information = [], [], []
    diagnostics = {(r["target"], r["source"]): r for r in bundle["bread"] if r["scope"] == scope}
    for i in range(m):
        h = information[i, :n, :n]
        good = conditioning(h)["numerical_rank"] == n
        influence = np.linalg.solve(h, scores[i, :, :n].T).T if good else None
        basis_solve = np.linalg.solve(h, np.eye(n)) if good and return_information else None
        for j in range(m):
            if i == j:
                continue
            pairs.append((i, j))
            usable = good and diagnostics[i, j]["row_solve_status"].startswith("success")
            values.append(influence[:, np.arange(p)*m+j] if usable else
                          np.full((scores.shape[1], p), np.nan))
            if return_information:
                columns = np.arange(p)*m+j
                effective_information.append(np.linalg.solve(basis_solve[np.ix_(columns, columns)], np.eye(p))
                                             if usable else np.full((p, p), np.nan))
    result = pairs, np.asarray(values)
    return (*result, np.asarray(effective_information)) if return_information else result


def block_sums(influence, length):
    if length < 1:
        raise ValueError("Block length must be positive")
    return np.add.reduceat(influence, np.arange(0, influence.shape[1], length), axis=1)


def multiplier_draws(blocked, xi, backend="numpy", batch=250, information=None):
    """Return B x E x p draws; CPU-generated Xi is identical on both backends."""
    e, blocks, p = blocked.shape
    if xi.shape[1] != blocks:
        raise ValueError("Multiplier and score blocks do not match")
    if backend == "numpy":
        matrix = blocked.transpose(1, 0, 2).reshape(blocks, e*p)
        values = []
        for k in range(0, len(xi), batch):
            sums = (xi[k:k+batch] @ matrix).reshape(-1, e, p)
            values.append(np.linalg.solve(information[None], sums[..., None])[..., 0]
                          if information is not None else sums)
        return np.concatenate(values)
    if backend != "cuda":
        raise ValueError("Unknown multiplier backend")
    import torch
    matrix = torch.as_tensor(blocked.transpose(1, 0, 2).reshape(blocks, e*p),
                             dtype=torch.float64, device="cuda")
    ht = torch.as_tensor(information, dtype=torch.float64, device="cuda") if information is not None else None
    values = []
    for k in range(0, len(xi), batch):
        weights = torch.as_tensor(xi[k:k+batch], dtype=torch.float64, device="cuda")
        sums = (weights @ matrix).reshape(-1, e, p)
        delta = torch.linalg.solve(ht[None], sums[..., None])[..., 0] if ht is not None else sums
        values.append(delta.cpu().numpy())
    return np.concatenate(values)


def draw_summaries(draws, covariance, center, counts):
    precision_draws = np.linalg.solve(covariance[None], draws[..., None])[..., 0]
    w = np.einsum("bep,bep->be", draws, precision_draws)
    out = {}
    for count in counts:
        d = draws[:count]
        lower, upper = np.quantile(d, [.025, .975], axis=0)
        out[count] = {"SE": d.std(axis=0, ddof=1), "lower": center-upper,
                      "upper": center-lower, "critical": np.quantile(w[:count], .95, axis=0)}
    return out


def validate_cuda(cases):
    """Two dev networks, 20 seeded edges, 500 common draws before GPU use."""
    records = []
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.use_deterministic_algorithms(True)
        for network, influence, information in cases:
            rng = np.random.default_rng(network+360022)
            chosen = rng.choice(len(influence), min(20, len(influence)), replace=False)
            information = information[chosen]
            effective = np.einsum("etp,eqp->etq", influence[chosen], information)
            blocked = block_sums(effective, 10)
            if not np.isfinite(blocked).all():
                raise ValueError("Representative GPU validation edges contain unusable scores")
            xi = rng.normal(size=(500, blocked.shape[1]))
            multiplier_draws(blocked, xi[:10], "cuda", information=information)
            torch.cuda.synchronize()
            start = time.perf_counter()
            cpu = multiplier_draws(blocked, xi, information=information)
            cpu_seconds = time.perf_counter()-start
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            gpu = multiplier_draws(blocked, xi, "cuda", information=information)
            torch.cuda.synchronize()
            gpu_seconds = time.perf_counter()-start
            delta_error = np.linalg.norm(cpu-gpu)/max(np.linalg.norm(cpu), 1e-30)
            raw_cpu = multiplier_draws(blocked, xi)
            raw_gpu = multiplier_draws(blocked, xi, "cuda")
            error = np.linalg.norm(raw_cpu-raw_gpu)/max(np.linalg.norm(raw_cpu), 1e-30)
            covariance_error = np.linalg.norm(np.einsum("bep,beq->epq", cpu, cpu)
                - np.einsum("bep,beq->epq", gpu, gpu))/max(np.linalg.norm(np.einsum("bep,beq->epq", cpu, cpu)), 1e-30)
            quantile_error = np.linalg.norm(np.quantile(cpu, [.025, .975], axis=0)
                - np.quantile(gpu, [.025, .975], axis=0))/max(np.linalg.norm(np.quantile(cpu, [.025, .975], axis=0)), 1e-30)
            records.append({"true_network_id": network, "edges": len(chosen), "draws": 500,
                "score_relative_error": error, "linearized_draw_relative_error": delta_error,
                "covariance_relative_error": covariance_error,
                "quantile_relative_error": quantile_error, "CPU_seconds": cpu_seconds,
                "GPU_seconds": gpu_seconds, "speedup": cpu_seconds/gpu_seconds,
                "peak_GPU_memory_bytes": torch.cuda.max_memory_allocated(),
                "equivalence_pass": bool(error <= 1e-8 and covariance_error <= 1e-6 and quantile_error <= 1e-6)})
        use = len(records) == 2 and all(r["equivalence_pass"] and r["speedup"] >= 1.5 for r in records)
        return use, records
    except (ImportError, RuntimeError, ValueError, OSError) as error:
        return False, records + [{"equivalence_pass": False, "reason": str(error), "CUDA_used": False}]
