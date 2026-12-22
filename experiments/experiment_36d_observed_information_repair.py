"""36D: directly validated observed information, then development-only B/Q controls.

Run from the repository root; the same command resumes matching checkpoints.
"""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS",
             "EXPERIMENT_36A_INNER_THREADS","EXPERIMENT_34R_INNER_THREADS"):
    os.environ[_key] = "1"

import argparse
from experiments.experiment_36c_meg_leadfield_qualification import memory_worker_limit
from src.stats.observed_information_workflow import configuration, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1,help="Concurrent local rows; capped by available RAM")
    parser.add_argument("--verify-only",action="store_true",help="Verify code and frozen source lineage without production calculations")
    parser.add_argument("--primary-only",action="store_true",help="Finish primary analysis; defer Louis/BQ diagnostics until a normal resume")
    parser.add_argument("--resume-precision",action="store_true",help="Preserve stopped run; reuse its HFD work in a separate precision continuation")
    parser.add_argument("--validate-only",action="store_true",help="Run development numerical audits only; do not launch full-network inference")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    workers = memory_worker_limit(args.workers)
    print(f"36D | CPU float64 | {workers} row worker(s), one BLAS thread each | verifying frozen 36C sources",flush=True)
    run(configuration(workers,resume_precision=args.resume_precision),verify_only=args.verify_only,
        primary_only=args.primary_only,validate_only=args.validate_only)


if __name__ == "__main__":
    main()
