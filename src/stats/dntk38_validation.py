"""Separate draft-only implementation checks before any scientific comparison."""
from src.utils.dntk38_environment import configure
configure()
import io
import unittest
from src.stats.dntk38_support import *
from src.stats.dntk38_execution import Executor


class ImplementationFailure(RuntimeError):
    category='38K_IMPLEMENTATION_FAILURE'


def validate(root,cfg,digest,progress):
    draft=root/'_checks'/digest[:10]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if (draft/'passed.json').exists():
        promote(root,draft,digest); return
    progress.set('38K exact-quadratic, profiling, standardization, solver, support and checkpoint tests')
    stream=io.StringIO(); suite=unittest.TestLoader().discover('tests',pattern='test_dntk38_*.py')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    configure(); (draft/'unittest.log').write_text(stream.getvalue(),encoding='utf8')
    atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures)),draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise ImplementationFailure('38K tests failed; inspect '+str(draft/'unittest.log'))
    if cfg.get('execution_revision',{}).get('kind')=='BOUNDED_COORDINATOR_MEMORY_V4':
        from src.stats.dntk38_memory_resume import validate_saved
        progress.set('memory-only resume:verify saved results and partial paths; no posterior or estimate recomputation')
        value=validate_saved(root,cfg,digest)
        atomic_json(value,draft/'native_validation.json')
        atomic_json(dict(posterior_smoother_calls=0,completed_estimates_recomputed=0,production_cases_promoted=0),draft/'runtime_pilot.json')
        verify_history(root); atomic_json(dict(passed=True,configuration_digest=digest),draft/'passed.json')
        promote(root,draft,digest); return
    if cfg.get('execution_revision',{}).get('kind')=='GROUP_LASSO_KKT_STOP_V3':
        from src.stats.dntk38_group_resume import validate_and_repair
        progress.set('resume checks:repair412-iteration Group Lasso point from saved frozen moments')
        value=validate_and_repair(root,cfg,digest)
        atomic_json(dict(value,configuration_digest=digest),draft/'native_validation.json')
        atomic_json(dict(posterior_smoother_calls=0,completed_estimates_recomputed=0,production_cases_promoted=0),draft/'runtime_pilot.json')
        verify_history(root); atomic_json(dict(passed=True,configuration_digest=digest),draft/'passed.json')
        promote(root,draft,digest); return
    if cfg.get('execution_revision',{}).get('kind')=='LASSO_KKT_STOP_V2':
        from src.stats.dntk38_resume import validate_frozen_lasso
        progress.set('reproduce failed550-iteration point; certify corrected Lasso on saved posteriors only')
        value=validate_frozen_lasso(root,cfg,digest)
        atomic_json(dict(value,configuration_digest=digest),draft/'native_validation.json')
        atomic_json(dict(posterior_smoother_calls=0,production_cases_promoted=0,
            note='User-authorized stopping-rule revision; all54 original posterior replays and completed estimates reused unchanged'),draft/'runtime_pilot.json')
        verify_history(root)
        atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0,confirmation_used=False),draft/'passed.json')
        promote(root,draft,digest); return
    n,r,rho=370102,0,0.; k=prepare_case(draft,digest,n,r,rho)
    executor=Executor(draft,draft/'_cache',cfg,digest,'FROZEN_POSTERIOR_ONLY',1,progress); progress.executor=executor
    try:
        progress.set('native20x40 exact replay in all3 regimes; all5 native target0 paths')
        value,cost=executor.run('CHECK_NATIVE',dict(kind='VALIDATE',case_key=k,meta=metadata(n,r,rho,'IMPLEMENTATION_QUALIFICATION')))
        atomic_json(dict(value['validation'],configuration_digest=digest),draft/'native_validation.json')
        if not value['validation']['passed']:
            raise ImplementationFailure('Native posterior/solver qualification failed')
        atomic_json(dict(native_worker_wall_seconds=cost['wall_seconds'],production_cases_promoted=0,
            note='Three fixed E-steps and target0 paths only. No outcome tuning or science promotion.'),draft/'runtime_pilot.json')
    finally:
        executor.close(); progress.executor=None
    verify_history(root)
    atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0,confirmation_used=False),draft/'passed.json')
    promote(root,draft,digest)


def promote(root,draft,digest):
    for name in ('unit_test_summary.json','native_validation.json','runtime_pilot.json'):
        atomic_json(json.loads((draft/name).read_text()),root/'stage_1_validation'/name)
    atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0,confirmation_used=False),root/'implementation_validation.json')
