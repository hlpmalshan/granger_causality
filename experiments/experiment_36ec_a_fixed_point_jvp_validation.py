"""36EC-A: bounded, resumable fixed-point map and analytic JVP validation."""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS",
             "EXPERIMENT_36A_INNER_THREADS","EXPERIMENT_34R_INNER_THREADS"):
    os.environ[_key]="1"
import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true",help="Check completed outputs and protected historical hashes")
    parser.add_argument("--benchmark-child",nargs=2,metavar=("NETWORK","DIRECTION"),help=argparse.SUPPRESS)
    parser.add_argument("--reference-child",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    from src.stats.fixed_point_jvp_workflow import run,benchmark_child,reference_child
    if args.benchmark_child: benchmark_child(int(args.benchmark_child[0]),args.benchmark_child[1])
    elif args.reference_child: reference_child()
    else: run(verify_only=args.verify_only)


if __name__=="__main__": main()
