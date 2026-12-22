"""Deterministic CPU execution, without importing 37B's inference environment."""
import os


def configure():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("MPLCONFIGDIR", os.path.abspath("results/experiment_37c_gp_moment_realistic_meg_scale/_matplotlib"))
