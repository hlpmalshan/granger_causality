"""Controlled tests plus a resumable20x40 replay/hybrid pilot, never promoted."""
from src.utils.pblk38_environment import configure
configure()
import io
import unittest
from src.stats.pblk38_support import *
from src.stats.pblk38_execution import Executor


def validate(root,cfg,digest,progress):
    draft=Path(root)/'_checks'/digest[:12]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if not (draft/'passed.json').exists():
        progress.set('38L factorial, intervention, exact-moment, replay and resume tests')
        stream=io.StringIO(); suite=unittest.TestLoader().discover('tests',pattern='test_pblk38_*.py')
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite); configure()
        (draft/'unittest.log').write_text(stream.getvalue(),encoding='utf8')
        atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures)),draft/'unit_test_summary.json')
        if not result.wasSuccessful():
            raise ImplementationFailure('38L tests failed; inspect '+str(draft/'unittest.log'))
        case=(370102,0,0.); prepare_case(draft,digest,case)
        executor=Executor(draft,draft/'_cache',cfg,digest,'FROZEN_POSTERIOR_ONLY',1,progress); progress.executor=executor
        try:
            progress.set('native20x40:TTT/III replay plus one hybrid and both frozen readouts')
            value,cost=executor.run('CHECK_NATIVE',dict(kind='QUALIFY',case=case,meta=meta(case,'ITT','QUALIFICATION')))
            if not value.get('passed') or not value['complete_decomposition']:
                raise ImplementationFailure('Native38L qualification failed')
            atomic_json(dict(value,configuration_digest=digest,worker_wall_seconds=cost['wall_seconds']),draft/'native_validation.json')
        finally:
            executor.close(); progress.executor=None
        verify_history(root); atomic_json(dict(passed=True,configuration_digest=digest),draft/'passed.json')
    for name in ('unit_test_summary.json','native_validation.json'):
        atomic_json(json.loads((draft/name).read_text()),Path(root)/name)
    atomic_json(dict(passed=True,configuration_digest=digest,production_cases_promoted=0,confirmation_used=False),Path(root)/'implementation_validation.json')
