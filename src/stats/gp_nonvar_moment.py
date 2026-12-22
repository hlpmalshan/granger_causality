"""Descriptive, unchanged 37A GP-MOMENT baseline for new 37B datasets."""
import numpy as np
from src.ssm.gp_ard_smoother_cache import CachedGPGroupARDLatent
from src.ssm.gp_nonvar_core import kernel_bank
from src.stats.gp_nonvar_oracle import seed_for
from src.stats.gp_nonvar_diagnostics import stability
from src.stats.gp_nonvar_support import ROOT, old_configuration
from src.utils.gp_nonvar_model_checkpoint import load_model, save_model


def moment_fit(data, network, digest, stage, prior="GP-FIXED"):
    cfg = old_configuration()
    label = "IND-MOMENT" if prior == "IND" else "GP-MOMENT"
    path = ROOT/"checkpoints"/f"{stage}_{network}_{label}_iteration.pkl"
    saved = load_model(path, digest)
    if saved is None:
        model = CachedGPGroupARDLatent(na=5, nb=3, C=data["C"], B_matrices=data["B"], Q=data["Q"], R=data["R"],
            kernel=None if prior == "IND" else kernel_bank("GP-FIXED")[0], **{key: cfg[key] for key in
            ("max_iter", "tol_A_change", "tol_alpha_change", "tol_objective", "a0", "b0", "diagonal_prior_precision", "posterior_jitter")})
    else:
        model = CachedGPGroupARDLatent.from_checkpoint(saved)
    model.fit_latent(data["y"], data["u"], lambda value: save_model(value, path, digest))
    rng = np.random.default_rng(seed_for(stage, network, label, prior))
    mean, cov = model._beta_means_, model.A_row_covariances_
    draws = np.array([mean[row]+rng.standard_normal((200, len(mean[row])))@np.linalg.cholesky(v).T for row, v in enumerate(cov)])
    draws = draws.transpose(1, 0, 2)[None]
    return {"mean": mean, "covariance": cov, "draws": draws,
        "diagnostics": {"convergence_passed": model.converged_, **stability(draws, mean, 5),
                        "posterior_role": "historical descriptive baseline only"},
        "passed": model.converged_, "wall_seconds": model.fit_wall_seconds_, "CPU_seconds": model.fit_CPU_seconds_,
        "model": model}
