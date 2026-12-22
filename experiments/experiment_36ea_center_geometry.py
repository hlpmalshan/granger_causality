"""36EA: isolate the center effect using completed 36D HFD covariances."""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS",
             "EXPERIMENT_36A_INNER_THREADS","EXPERIMENT_34R_INNER_THREADS"):
    os.environ[_key] = "1"

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true",help="Verify provenance, tests and historical DB-center reproduction; no VB-center comparison")
    args = parser.parse_args()
    from src.stats.center_geometry_workflow import run
    run(verify_only=args.verify_only)


if __name__ == "__main__":main()
