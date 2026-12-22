"""Controlled tests and a short native qualification, separate from science."""
from src.utils.plik38_environment import configure
configure()
import io
import unittest
from src.stats.plik38_support import *
from src.stats.plik38_execution import Executor


def validate(root,cfg,digest,progress):
    draft=Path(root)/'_checks'/digest[:12]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if not (draft/'passed.json').exists():
        progress.set('38M constrained quadratic, exact likelihood, Q, stability, geometry and resume tests')
        stream=io.StringIO(); tests=unittest.TestLoader().discover('tests',pattern='test_plik38_*.py')
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(tests); configure()
        (draft/'unittest.log').write_text(stream.getvalue(),encoding='utf8')
        atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures)),draft/'unit_test_summary.json')
        if not result.wasSuccessful():
            raise ImplementationFailure('38M controlled qualification failed; inspect '+str(draft/'unittest.log'))
        if cfg.get('execution_revision',{}).get('kind')=='WINDOWS_EXTENDED_OUTPUT_PATHS_V2':
            from src.stats.plik38_resume import validate_resume
            value=validate_resume(root,cfg,digest,draft,progress)
            atomic_json(value,draft/'native_validation.json')
            verify_history(root); atomic_json(dict(passed=True),draft/'passed.json')
            for name in ('unit_test_summary.json','native_validation.json'):
                atomic_json(json.loads((draft/name).read_text()),Path(root)/name)
            atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0,
                full_profile_convergence_claimed=False),Path(root)/'implementation_validation.json')
            return
        item=next(r for r in freeze_panels(root)['L3'] if r['edge_kind']=='MISSED')
        prepare_case(draft,digest,item)
        executor=Executor(draft,draft/'_cache',cfg,digest,'EXACT_PROFILE',1,progress); progress.executor=executor
        try:
            value,cost=executor.run('CHECK_NATIVE',dict(kind='QUALIFY',item=item,meta=metadata(item,scope='QUALIFICATION')))
            if not value.get('passed'):
                raise ImplementationFailure('Native profile qualification failed')
            atomic_json(dict(value,configuration_digest=digest,worker_wall_seconds=cost['wall_seconds']),draft/'native_validation.json')
        finally:
            executor.close(); progress.executor=None
        verify_history(root); atomic_json(dict(passed=True),draft/'passed.json')
    for name in ('unit_test_summary.json','native_validation.json'):
        atomic_json(json.loads((draft/name).read_text()),Path(root)/name)
    atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0,full_profile_convergence_claimed=False),Path(root)/'implementation_validation.json')
