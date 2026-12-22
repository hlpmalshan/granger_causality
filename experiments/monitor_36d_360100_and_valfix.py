"""External 36D completion/STOP supervisor; never starts or resumes production."""
import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
              "EXPERIMENT_36A_INNER_THREADS", "EXPERIMENT_34R_INNER_THREADS"):
    os.environ[_name] = "1"

import argparse
from pathlib import Path
from src.utils.observed_information_valfix_supervisor import supervise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-root", type=Path, required=True,
                        help="Actual active result root (precision_continuation for --resume-precision)")
    parser.add_argument("--production-pid", type=int, required=True,
                        help="PID of the existing production process; held by a read-only Windows handle")
    parser.add_argument("--poll-seconds", type=float, default=1., help="Silent artifact polling interval")
    args = parser.parse_args()
    if args.production_pid <= 0 or args.poll_seconds < .25 or args.poll_seconds > 60:
        parser.error("Positive production PID and poll interval between .25 and 60 seconds required")
    supervise(args.production_root, args.production_pid, args.poll_seconds)


if __name__ == "__main__":
    main()
