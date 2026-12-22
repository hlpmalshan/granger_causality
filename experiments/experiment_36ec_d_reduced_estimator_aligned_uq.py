"""36EC-D: reduced estimator-aligned UQ statistical GO/NO-GO study."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS',
              'EXPERIMENT_36A_INNER_THREADS','EXPERIMENT_34R_INNER_THREADS'):
    os.environ[_name]='1'
import argparse
import json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--prepare-only',action='store_true',help='Freeze configuration, geometry, truth and seeds without fitting')
    action.add_argument('--status',action='store_true',help='Read checkpoint counts and the current work unit')
    action.add_argument('--request-stop',action='store_true',help='Save a graceful stop request; rerun the normal command to resume')
    action.add_argument('--validate-only',action='store_true',help='Run reduced numerical and checkpoint regression tests without starting the study')
    args=parser.parse_args()
    from src.stats import reduced_estimator_uq_workflow as workflow
    if args.status:print(json.dumps(workflow.status(),indent=2))
    elif args.request_stop:
        if not (workflow.OUTPUT/'_RUNNING.json').exists():
            print('36EC-D has no active runner. Saved checkpoints are ready for the normal resume command.')
        else:
            (workflow.OUTPUT/'STOP').write_text('Graceful stop requested.\n')
            print('36EC-D will stop at the next saved work-unit boundary.')
    elif args.validate_only:
        import unittest
        suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_fixed_point_data_tangent','tests.test_reduced_estimator_uq'])
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
    else:
        print('36EC-D | CPU float64 | one numerical process, one BLAS thread | atomic automatic resume')
        result=workflow.run(workflow.configuration(),prepare_only=args.prepare_only)
        if args.prepare_only:
            print('36EC-D prepared: geometry, three truth networks, 60 dataset seeds and all settings saved. No fits started.')
        elif result.get('status')=='completed':
            print('36EC-D is already completed: '+result['primary_status'])


if __name__=='__main__':main()
