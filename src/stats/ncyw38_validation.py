"""38I fixed implementation qualification, with no production performance tuning."""
from src.utils.ncyw38_environment import configure
configure()
import io
import unittest
from src.stats.ncyw38_support import *
from src.stats.ncyw38_execution import Executor
from src.stats.ncyw38_qualification import increasing_noise_check
from src.utils.qshrink38_io import unit,atomic_json


class ImplementationFailure(RuntimeError):
    category='NC_VARX_IMPLEMENTATION_FAILURE'


def validate(root,cfg,digest,progress):
    draft=root/'_checks'/digest[:10]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if (draft/'passed.json').exists():
        promote(root,draft,digest); return
    progress.set('38I GLS, moment/IV, exact-boundary, profile-resume and report tests')
    stream=io.StringIO(); suite=unittest.TestLoader().discover('tests',pattern='test_ncyw38_*.py')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    configure(); (draft/'unittest.log').write_text(stream.getvalue(),encoding='utf8')
    atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures)),draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise ImplementationFailure('38I implementation tests failed; see '+str(draft/'unittest.log'))
    controlled=increasing_noise_check(); atomic_json(controlled,draft/'controlled_validation.json')
    if not controlled['passed']:
        raise ImplementationFailure('Fixed independent noise/OLS qualification failed; no scientific evaluation is allowed')
    n,r,rho=370102,0,0.; k=prepare_case(draft,digest,n,r,rho)
    executor=Executor(draft,draft/'_cache',cfg,digest,'NO_ITERATIVE_ESTIMATOR',1,progress)
    if hasattr(progress,'executor'):
        progress.executor=executor
    try:
        progress.set('native 20x40 GLS/noise checks and filter-only likelihood equivalence')
        value,cost=executor.run('CHECK_NATIVE',dict(kind='VALIDATE',case_key=k,meta=metadata(n,r,rho,'IMPLEMENTATION_QUALIFICATION')))
        atomic_json(dict(value['validation'],configuration_digest=digest,production_cases_promoted=0),draft/'native_validation.json')
        if not value['validation']['passed']:
            raise ImplementationFailure('Native GLS/noise/filter qualification failed; raw moment recovery outcomes are not qualification thresholds')
        atomic_json(dict(native_worker_wall_seconds=cost['wall_seconds'],core_runtime_components=value['runtime'],
            note='native qualification only; no scientific case or likelihood candidate is promoted; no production thresholds changed'),draft/'runtime_pilot.json')
    finally:
        executor.close()
        if hasattr(progress,'executor'):
            progress.executor=None
    verify_history(root)
    atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0,confirmation_used=False),draft/'passed.json')
    promote(root,draft,digest)


def promote(root,draft,digest):
    for name in ('unit_test_summary.json','controlled_validation.json','native_validation.json','runtime_pilot.json'):
        atomic_json(json.loads((draft/name).read_text()),root/'stage_1_validation'/name)
    atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0),root/'implementation_validation.json')
