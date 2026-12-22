"""37A: GP structure within off-diagonal VAR lag groups; frozen sequential gates.

Closest parent: 36A p=5 controlled Gaussian-C simulation. 37A uses its exact
truth generator, fixed known B/Q, and the historical independent-ARD baseline.
Run from repository root: python -m experiments.experiment_37a_gp_structured_group_ard
"""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"

from src.stats.gp_ard_workflow import configuration, run


def main():
    cfg = configuration()
    status = run(cfg)
    print(f"37A status: {status}", flush=True)


if __name__ == "__main__":
    main()
