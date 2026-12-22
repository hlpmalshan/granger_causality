"""Unit gates, native baseline continuation equivalence and two GP smoke fits."""
from src.utils.intg38_environment import configure
configure()
import io
import json
from pathlib import Path
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
from src.stats.intg38_support import data,core,key,baseline_checkpoint,checkpoint_record,CROOT,verify_history,M0
from src.stats.intg38_workflow import job,metadata
from src.stats.intg38_execution import Executor
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.opt38_io import atomic_copy
from src.utils.gp_nonvar_model_checkpoint import load_model


def validate(root,config,digest,progress):
    draft=root/'_checks'/digest[:10]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if (draft/'passed.json').exists():
        promote(root,draft,digest); return
    progress.set('unit tests: GP equivalence, native packing, resume, TRF and Q')
    loader=unittest.TestLoader(); output=io.StringIO()
    suites=[loader.discover('tests',pattern=p) for p in ('test_intg38_*.py','test_trfb38_*.py','test_qshrink38_model.py')]
    legacy=sys.modules.get('test_trfb38_pipeline'); context=nullcontext()
    if legacy is not None and not (legacy.PARENT/'frozen_screen_rule.json').exists():
        context=patch.object(legacy,'PARENT',CROOT)
        atomic_json(dict(test='test_trfb38_pipeline',replacement=str(CROOT),reason='identical frozen read-only fixture'),draft/'fixture_path_override.json')
    with context:
        result=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.TestSuite(suites))
    configure(); (draft/'unittest.log').write_text(output.getvalue(),encoding='utf8')
    atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors)),draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise RuntimeError('38E tests failed: '+str(draft/'unittest.log'))
    atomic_json(json.loads((CROOT/'frozen_screen_rule.json').read_text()),draft/'frozen_screen_rule.json')
    executor=Executor(draft,draft/'_cache',config,digest,config['solver'],1,progress)
    promoted=[]
    try:
        n,rep,rho=370106,0,0.; k=key(n,rep,rho)
        unit(draft,digest,'DATA_'+k,lambda:data(n,rep,rho))
        pointer=baseline_checkpoint(n,rep,rho); record=checkpoint_record(pointer)
        snapshots=json.loads((root/'stage_0_inventory'/'baseline_snapshots.json').read_text())[k]
        final=record['iteration']; prior=max(int(i) for i in snapshots if int(i)<final)
        spec=dict(data_name='DATA_'+k,method=M0,q_method='Q_FIX_010',
            meta=metadata(n,rep,rho,M0),replay_checkpoint=snapshots[str(prior)],replay_digest=record['configuration_digest'])
        progress.set(f'baseline replay {prior} -> {final}: historical trajectory unchanged')
        actual,_=executor.run('CHECK_BASELINE',spec); expected=core(n,rep,rho)
        for field in ('A','B','Theta','Q','alpha','smoothed_mean'):
            np.testing.assert_allclose(actual[field],expected[field],rtol=1e-11,atol=1e-12,equal_nan=True)
        native=load_model(pointer,record['configuration_digest'])
        np.testing.assert_allclose(actual['native_A_row_covariances'],native.A_row_covariances_,rtol=1e-11,atol=1e-12)
        if actual['row']['iterations']!=final or not actual['row']['converged']:
            raise AssertionError('Baseline continuation convergence mismatch')
        atomic_json(dict(passed=True,initial_iteration=prior,final_iteration=final,rtol=1e-11,atol=1e-12,
            covariance='native last A update; no recomputation',cold_initialization_checked_by_unit_tests=True),draft/'baseline_equivalence.json')
        smoke=[]
        for rho in (0.,.95):
            n,rep=370106,0; k=key(n,rep,rho)
            unit(draft,digest,'DATA_'+k,lambda n=n,rep=rep,rho=rho:data(n,rep,rho))
            name,spec=job(n,rep,rho); spec['preflight_step_limit']=20
            progress.set('GP integrated 20-iteration native smoke '+k)
            value,_=executor.run(name,spec); row=value['row']
            passed=bool(row['native_covariance_finite'] and np.isfinite(value['smoothed_mean']).all() and
                np.isfinite(value['B']).all() and np.diag(value['Q']).min()>0 and row['final_radius']<1 and
                np.isfinite(row['GC_NRMSE']) and np.isfinite(row['GC_AUPRC']))
            smoke.append(dict(rho_u=rho,passed=passed,iterations=row['iterations'],
                A_relative_change=row['A_relative_change'],alpha_relative_change=row['alpha_relative_change'],
                B_relative_change=row['B_relative_change'],Q_relative_change=row['Q_relative_change'],
                final_radius=row['final_radius'],Q_min=row['Q_min']))
            if not passed:
                raise AssertionError('GP native smoke failed at rho='+str(rho))
            promoted.append(name)
        atomic_json(dict(passed=True,smoke=smoke,no_truth_based_tuning=True,iteration_cap_unchanged=1600),draft/'gp_smoke.json')
    finally:
        executor.close()
    verify_history(root)
    atomic_json(dict(passed=True,configuration_digest=digest,promote=promoted),draft/'passed.json')
    promote(root,draft,digest)


def promote(root,draft,digest):
    # Only promote continuation checkpoints, never treat a partial smoke as a fit.
    record=json.loads((draft/'passed.json').read_text())
    for name in record['promote']:
        pointer=draft/'checkpoints'/(name+'.pkl.model.json'); current=json.loads(pointer.read_text())
        destination=root/'checkpoints'/pointer.name
        if destination.exists():
            existing=json.loads(destination.read_text())
            if existing['configuration_digest']!=digest:
                raise ValueError('Smoke checkpoint configuration mismatch')
            if existing['iteration']>=current['iteration']:
                continue
        for field in ('state_file','previous_state_file'):
            if current.get(field):
                atomic_copy(pointer.parent/current[field],destination.parent/current[field])
        atomic_json(current,destination)
    for filename in ('unit_test_summary.json','baseline_equivalence.json','gp_smoke.json'):
        atomic_json(json.loads((draft/filename).read_text()),root/'stage_1_validation'/filename)
