"""36EC-C: frozen staged scaling/multisecant/recycling of validated adjoints."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS',
              'EXPERIMENT_36A_INNER_THREADS','EXPERIMENT_34R_INNER_THREADS'):
    os.environ[_name]='1'
import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true',help='Validate provenance, operators, scaling and historical secants; save for full resume')
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--request-stop',action='store_true',help='Request a graceful stop at the next restart/RHS boundary')
    parser.add_argument('--resume-history-repair',action='store_true',help='Resume the stopped run in an audited repair directory, preserving completed solves')
    parser.add_argument('--prepare-network',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    from src.stats import scalable_adjoint_workflow as workflow
    if args.resume_history_repair: workflow.select_history_repair()
    if args.status: workflow.status()
    elif args.request_stop:
        import time
        from src.utils.edge_uq_experiment_support import atomic_json
        atomic_json(dict(requested_unix_seconds=time.time()),workflow.OUTPUT/'STOP_REQUESTED.json')
        print('36EC-C graceful stop requested.')
    elif args.prepare_network is not None: workflow.prepare_child(args.prepare_network)
    elif args.worker is not None: workflow.worker_loop(args.worker)
    else: workflow.run(prepare_only=args.prepare_only,verify_only=args.verify_only)


if __name__=='__main__': main()
