"""Short 38H algebra/resume/report tests and native 20x40 qualification."""
from src.utils.srh38_environment import configure
configure()
import io
import json
import unittest
import numpy as np
from src.stats.srh38_support import *
from src.stats.srh38_execution import Executor
from src.stats.srh38_workflow import specification
from src.utils.qshrink38_io import atomic_json,unit


def validate(root,cfg,digest,progress):
    draft=root/'_checks'/digest[:10]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if (draft/'passed.json').exists():
        promote(root,draft,digest); return
    progress.set('38H algebra, full-covariance Q, gate and exact-resume tests')
    stream=io.StringIO(); suite=unittest.TestLoader().discover('tests',pattern='test_srh38_*.py')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    configure(); (draft/'unittest.log').write_text(stream.getvalue(),encoding='utf8')
    atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures)),draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise RuntimeError('38H unit qualification failed; see '+str(draft/'unittest.log'))
    n,r,rho=370102,0,0.; k=prepare_case(draft,digest,n,r,rho)
    atomic_json(json.loads((PARENT/'frozen_screen_rule.json').read_text()),draft/'frozen_screen_rule.json')
    hard=unit(draft,digest,'T_'+k+'_e025'); support=unit(draft,digest,'S_'+k)['support']
    np.testing.assert_array_equal(hard['A'][:,~support['retained']],0.)
    name,spec=specification(n,r,rho,1.); name='CHECK_NATIVE'; spec.update(kind='VALIDATE',preflight_step_limit=10)
    executor=Executor(draft,draft/'_cache',cfg,digest,cfg['solver'],1,progress)
    if hasattr(progress,'executor'):
        progress.executor=executor
    try:
        progress.set('native 20x40: 10 A-only iterations, joint-B probe, full-covariance Q probe')
        value,cost=executor.run(name,spec)
        if not value['validation']['passed'] or value['completed']:
            raise AssertionError('Native smoke cannot satisfy a production fit')
        if not value['validation']['native_covariance_finite'] or not value['validation']['GC_finite'] or value['validation']['final_radius']>=1:
            raise AssertionError('Native posterior/GC/stability check failed')
        atomic_json(dict(value['validation'],configuration_digest=digest,unit_tests_passed=True,confirmation_used=False),draft/'native_smoke.json')
        normalization=unit(draft,digest,'R_'+k)
        if normalization['N_eff']!=999:
            raise AssertionError('Historical ghost-lag transition boundary changed')
        atomic_json(dict(passed=True,N_eff=999,normalization_frozen=True,hard_reference_A_zero_exact=True,
            support_truth_free=True,source='exact saved 38F support; converged IND S_zz/Q'),draft/'prior_validation.json')
        atomic_json(dict(measured_native_wall_seconds=cost['wall_seconds'],iterations=10,one_worker=True,
            note='includes normalization, readout and independent B/Q probes; not a convergence ETA',
            maximum_new_production_fits=68,no_grid_reduction=True),draft/'runtime_pilot.json')
    finally:
        executor.close()
        if hasattr(progress,'executor'):
            progress.executor=None
    verify_history(root)
    atomic_json(dict(passed=True,configuration_digest=digest,normalization='R_'+k,production_fits_promoted=0),draft/'passed.json')
    promote(root,draft,digest)


def promote(root,draft,digest):
    record=json.loads((draft/'passed.json').read_text())
    # Only exact fixed normalization is reused. Partial native fits remain
    # isolated from every triage and production fit identity.
    name=record['normalization']; value=unit(draft,digest,name); unit(root,digest,name,lambda:value)
    for name in ('unit_test_summary.json','native_smoke.json','prior_validation.json','runtime_pilot.json'):
        value=json.loads((draft/name).read_text()); atomic_json(value,root/'stage_1_validation'/name)
    atomic_json(dict(passed=True,configuration_digest=digest,production_fits_promoted=0),root/'implementation_validation.json')
