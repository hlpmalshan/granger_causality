"""36EC-B: exact VJP and targeted, resumable matrix-free adjoint solves."""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS",
             "EXPERIMENT_36A_INNER_THREADS","EXPERIMENT_34R_INNER_THREADS"):
    os.environ[_key]="1"
import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operators-only",action="store_true",help="Validate regression/VJP/benchmarks; retain solve checkpoints for full resume")
    parser.add_argument("--verify-only",action="store_true",help="Verify frozen sources and existing completed outputs")
    parser.add_argument("--status",action="store_true",help="Read saved progress without evaluating any operator")
    parser.add_argument("--benchmark-child",nargs=2,help=argparse.SUPPRESS)
    parser.add_argument("--solve-child",nargs=5,help=argparse.SUPPRESS)
    parser.add_argument("--row-child",type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    from src.stats.adjoint_workflow import run,benchmark_child,status,solve_child,row_child
    if args.status: status()
    elif args.benchmark_child: benchmark_child(int(args.benchmark_child[0]),args.benchmark_child[1])
    elif args.solve_child:
        n,i,j,method,point=args.solve_child; solve_child(int(n),int(i),int(j),method,point)
    elif args.row_child is not None: row_child(args.row_child)
    else: run(operators_only=args.operators_only,verify_only=args.verify_only)


if __name__=="__main__": main()
