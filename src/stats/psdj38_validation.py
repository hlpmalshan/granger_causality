"""38J implementation qualification in a separate, never-promoted draft root."""
from src.utils.psdj38_environment import configure
configure()
import io
import unittest
from src.stats.psdj38_support import *
from src.stats.psdj38_execution import Executor
from src.stats.psdj38_qualification import controlled_covariances


class ImplementationFailure(RuntimeError):
    category='38J_IMPLEMENTATION_FAILURE'


def validate(root,cfg,digest,progress):
    draft=root/'_checks'/digest[:10]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if (draft/'passed.json').exists():
        promote(root,draft,digest); return
    progress.set('38J covariance algebra, exact OAS/RBLW, guarded CV, gates and checkpoint tests')
    stream=io.StringIO(); suite=unittest.TestLoader().discover('tests',pattern='test_psdj38_*.py')
    # This is the exact reused historical profile/filter implementation.
    suite.addTests(unittest.TestLoader().discover('tests',pattern='test_ncyw38_profiles.py'))
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    configure(); (draft/'unittest.log').write_text(stream.getvalue(),encoding='utf8')
    atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures)),draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise ImplementationFailure('38J tests failed; inspect '+str(draft/'unittest.log'))
    progress.set('fixed d=20 errors-in-variables covariance checks, N=100/300/1000/5000')
    controlled=controlled_covariances(); atomic_json(controlled,draft/'controlled_validation.json')
    if not controlled['passed']:
        raise ImplementationFailure('Controlled covariance qualification failed')
    n,r,rho=370102,0,0.; k=prepare_case(draft,digest,n,r,rho)
    executor=Executor(draft,draft/'_cache',cfg,digest,'NO_ITERATIVE_ESTIMATOR',1,progress)
    progress.executor=executor
    try:
        progress.set('native 20x40 conditional covariance/Schur identities and historical filter equivalence')
        value,cost=executor.run('CHECK_NATIVE',dict(kind='VALIDATE',case_key=k,methods=list(METHODS),meta=metadata(n,r,rho,'IMPLEMENTATION_QUALIFICATION')))
        atomic_json(dict(value['validation'],configuration_digest=digest,production_cases_promoted=0),draft/'native_validation.json')
        if not value['validation']['passed']:
            raise ImplementationFailure('Native covariance/projection/filter algebra qualification failed')
        atomic_json(dict(native_worker_wall_seconds=cost['wall_seconds'],core_runtime_components=value['runtime'],
            no_scientific_outcomes_used_for_tuning=True,production_cases_promoted=0),draft/'runtime_pilot.json')
    finally:
        executor.close(); progress.executor=None
    verify_history(root)
    atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0,confirmation_used=False),draft/'passed.json')
    promote(root,draft,digest)


def promote(root,draft,digest):
    for name in ('unit_test_summary.json','controlled_validation.json','native_validation.json','runtime_pilot.json'):
        atomic_json(json.loads((draft/name).read_text()),root/'stage_1_validation'/name)
    from src.utils.qshrink38_io import atomic_csv
    atomic_csv(json.loads((draft/'controlled_validation.json').read_text())['results'],root/'stage_1_validation'/'controlled_covariance_errors.csv')
    atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0),root/'implementation_validation.json')
