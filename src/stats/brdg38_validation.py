"""Isolated cheap bridge gates, including native endpoint equivalence/replay."""
from src.utils.brdg38_environment import configure
configure()
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from contextlib import nullcontext
import numpy as np
from src.stats.brdg38_support import PARENT,parent_unit,data_name,reference_name,verify_history
from src.stats.brdg38_execution import Executor
from src.stats.brdg38_workflow import posterior_job,regression_job,metadata
from src.stats.brdg38_curves import interpolate_states,state_error
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.brdg38_io import posterior_unit
from src.stats.gp_moment_meg_support import file_hash
configure()


def validate(root,config,digest,progress):
    draft=root/'_checks'/digest[:10]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources','plots'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if (draft/'passed.json').exists():
        promote(root,draft,config,digest); return
    loader=unittest.TestLoader(); log=io.StringIO()
    suites=[loader.discover('tests',pattern=p) for p in ('test_brdg38_*.py','test_trfb38_*.py','test_qshrink38_model.py')]
    legacy=sys.modules.get('test_trfb38_pipeline'); context=nullcontext()
    if legacy is not None and not (legacy.PARENT/'frozen_screen_rule.json').exists():
        context=patch.object(legacy,'PARENT',PARENT)
        atomic_json(dict(test='test_trfb38_pipeline',replacement=str(PARENT),
            SHA256=file_hash(PARENT/'frozen_screen_rule.json'),reason='Read-only identical frozen 38C fixture replaces unavailable old 38A absolute path'),
            draft/'fixture_path_override.json')
    with context:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.TestSuite(suites))
    configure(); (draft/'unittest.log').write_text(log.getvalue(),encoding='utf8')
    summary=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),configuration_digest=digest)
    atomic_json(summary,draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise RuntimeError('38D tests failed; see '+str(draft/'unittest.log'))
    atomic_json(json.loads((PARENT/'frozen_screen_rule.json').read_text()),draft/'frozen_screen_rule.json')
    executor=Executor(draft,draft/'_cache',config,digest,config['solver'],1,progress)
    n,rep,rho=370106,0,0.
    promoted=[]
    try:
        data=parent_unit(data_name(n,rep,rho))['data']
        spec=dict(kind='ORACLE_CHECK',n=n,rep=rep,rho=rho,meta=metadata(n,rep,rho,branch='TRUE_STATE_ORACLE'))
        actual,cost=executor.run('CHECK_ORACLE',spec)
        expected=parent_unit(reference_name(n,rep,rho,'ORACLE'))
        equal={k:bool(np.array_equal(actual['core'][k],expected[k],equal_nan=True)) for k in ('A','B','Theta','Q','alpha')}
        if not all(equal.values()):
            raise AssertionError('alpha=0 new oracle is not bitwise identical to 38C: '+str(equal))
        atomic_json(dict(passed=True,bitwise_arrays=equal,E_steps_in_refit=actual['E_steps_in_refit']),draft/'oracle_equivalence.json')
        posteriors={}
        for family in ('TP','LP'):
            name,spec=posterior_job(n,rep,rho,family)
            value,cost=executor.run(name,spec); promoted.append(name)
            post=posterior_unit(draft,digest,value['posterior_name']); posteriors[family]=post
            mean=post['arrays']['state_mean']
            for alpha in config['alphas']:
                trajectory=interpolate_states(data['x'],mean,alpha)
                if alpha==0:
                    np.testing.assert_array_equal(trajectory,data['x'])
                if alpha==1:
                    np.testing.assert_array_equal(trajectory,mean)
                measured=state_error(trajectory,data['x'])['state_error_MSE']
                endpoint=state_error(mean,data['x'])['state_error_MSE']
                np.testing.assert_allclose(measured,alpha**2*endpoint,rtol=1e-12,atol=1e-14)
        # Coefficient work must never invoke a smoother after the posterior was fixed.
        name,spec=regression_job(n,rep,rho,'TP',moments=True)
        moment_fit,cost=executor.run(name,spec); promoted.append(name)
        if moment_fit['E_steps_in_refit']!=0:
            raise AssertionError('Unexpected E-step in frozen moment fit')
        for family in ('TP','LP'):
            name,spec=regression_job(n,rep,rho,family,1.)
            value,cost=executor.run(name,spec); promoted.append(name)
            if value['E_steps_in_refit']!=0:
                raise AssertionError('Unexpected E-step in mean refit')
        atomic_json(dict(passed=True,exact_alpha_endpoints=True,alpha_squared_state_MSE=True,
            PSD_min_TP=posteriors['TP']['info']['minimum_companion_covariance_eigenvalue'],
            PSD_min_LP=posteriors['LP']['info']['minimum_companion_covariance_eigenvalue'],
            frozen_posterior_N_eff=posteriors['TP']['info']['N_eff'],no_E_steps_in_refits=True),draft/'bridge_validation.json')
    finally:
        executor.close()
    verify_history(root)
    atomic_json(dict(passed=True,configuration_digest=digest,promote=promoted),draft/'passed.json')
    promote(root,draft,config,digest)


def promote(root,draft,config,digest):
    record=json.loads((draft/'passed.json').read_text())
    for name in record['promote']:
        value=unit(draft,digest,name)
        if name.startswith('P_'):
            posterior_name=value['posterior_name']
            posterior_unit(root,digest,posterior_name,lambda posterior_name=posterior_name:posterior_unit(draft,digest,posterior_name))
        else:
            value['row']={**value['row'],'reused':True,'reuse_source':'identical completed preflight','runtime_seconds':0.}
        cost=json.loads((draft/'logs'/(name+'_cost.json')).read_text())
        cost.update(wall_seconds=0.,CPU_seconds=0.,resource_status='REUSED_IDENTICAL_PREFLIGHT',reference_root=str(draft))
        atomic_json(cost,root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda value=value:value)
    for name in ('unit_test_summary.json','oracle_equivalence.json','bridge_validation.json'):
        atomic_json(json.loads((draft/name).read_text()),root/name)
