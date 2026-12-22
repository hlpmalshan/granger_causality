"""38M execution modes sharing existing science and the original run lock."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import sys
import time
import traceback
import unittest
from pathlib import Path
import psutil

from src.utils.plik38_environment import ROOT, CACHE, configure
from src.utils.qshrink38_io import atomic_json
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.oracle_boundary_support import exclusive_run
from src.stats.plik38_execution import Executor
from src.stats.plik38_support import verify_history
from src.stats.priority38m_state import execution_config, preserved, verify_execution
from src.stats.priority38m_evidence import freeze_priority, evidence, inventory, triage
from src.stats.priority38m_fits import job
from src.stats.priority38m_workflow import screen, refine, t_sensitivity, scheduler_state
from src.stats.priority38m_reporting import save, console


def qualification(root,cfg,digest,execution_digest,progress,panel):
    draft=Path(root)/'_priority_checks'/execution_digest[:12]
    marker=draft/'passed.json'
    if marker.exists():
        return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    suite=unittest.TestSuite()
    loader=unittest.TestLoader()
    for pattern in ('test_plik38_*.py','test_priority38m_*.py'):
        suite.addTests(loader.discover('tests',pattern=pattern))
    output=io.StringIO()
    result=unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not result.wasSuccessful():
        raise ValueError('Priority tests failed; inspect '+str(draft/'tests.log'))
    configure()
    # One native two-iteration dispatcher/checkpoint test, never a production
    # endpoint. Existing native mathematical qualification is also retained.
    pilot_cfg=dict(cfg,profile_max_iterations=2)
    pilot_digest=configuration_digest(dict(execution_digest=execution_digest,test_cap=2))
    executor=Executor(draft,draft/'_cache',pilot_cfg,pilot_digest,'PRIORITY_QUALIFICATION',1,progress)
    progress.executor=executor
    try:
        progress.set('two-iteration L3 dispatcher/checkpoint test; no production fits')
        name,spec=job(panel[0],1.,'S0_IND')
        value,cost=executor.run(name,spec)
        if value['row']['n_iterations']!=2 or value['row']['tested_edge_constraint_error']>=1e-12:
            raise ValueError('Priority native dispatcher/constraint test failed')
        if any(h['observed_loglik']<h['previous_observed_loglik']-1e-8*max(1,abs(h['previous_observed_loglik'])) for h in value['result']['history']):
            raise ValueError('Native constrained pilot violated likelihood safeguard')
        again,again_cost=executor.run(name,spec)
        if again['row']['n_iterations']!=2 or again_cost!=cost:
            raise ValueError('Committed priority fit was not reused')
    finally:
        executor.close(); progress.executor=None
    preserved(root)
    value=dict(passed=True,tests=result.testsRun,execution_digest=execution_digest,
               original_numerical_digest=digest,native_test_iterations=2,
               production_fits_run=0,completed_outputs_recomputed=0,
               optimizer_and_tolerances_unchanged=True)
    atomic_json(value,marker)
    atomic_json(value,Path(root)/'priority_implementation_validation.json')
    return value


def print_inventory(info,stream):
    print('Existing completed work units: '+str(info['existing_completed_work_units']),file=stream)
    print('Existing incomplete work units: '+str(info['existing_incomplete_work_units']),file=stream)
    for label,phase in [('L0 status','L0_FIXED'),('Complete-data status','COMPLETE'),
                        ('L1 completed','L1_ROW_PROFILE'),('L2 completed','L2_ROW_Q_PROFILE'),('L3 completed','L3 MULTISTART'),
                        ('T-sensitivity completed','T L3 MULTISTART')]:
        print(label+': '+str(info['phases'][phase]),file=stream)
    print('L1 converged: '+str(info['L1_converged'])+'; L1 max-iteration capped: '+str(info['L1_max_iteration_capped']),file=stream)
    print('Partially completed fits: '+str(info['partially_completed_fits']),file=stream)


def execute(args,Progress):
    configure()
    mode=args.mode
    status='PRIORITY_PREFLIGHT'; error=None; decision=None; executor=None
    cfg=digest=panel=gate=info=triage_result=None
    with exclusive_run(ROOT/'_RUNNING.lock'):
        cfg,digest,execution_digest=execution_config(ROOT)
        if mode!='full':
            # Full mode may intentionally continue original L1 states. Their
            # pre-patch copies always remain pinned in the revision archive.
            preserved(ROOT,check_live_checkpoints=not (ROOT/'priority_full_resume_started.json').exists())
        verify_history(ROOT)
        settings=freeze_priority(ROOT); panel=settings['priority_panel_members']
        info,fits=inventory(ROOT,digest)
        atomic_json(info,ROOT/'priority_existing_inventory.json')
        print_inventory(info,sys.stdout)
        gate=evidence(ROOT,digest)
        triage_result=triage(ROOT,fits,panel)
        atomic_json(gate,ROOT/'priority_p0_gate.json')
        # The previous stop remains in the immutable archive. Clearing only
        # this active signal happens under the same lock as production.
        (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
        session=ROOT/'priority_sessions'/time.strftime('%Y%m%d_%H%M%S')
        session.mkdir(parents=True,exist_ok=False)
        atomic_json(dict(mode=mode,numerical_digest=digest,execution_digest=execution_digest,
                         old_status=json.loads((ROOT/'terminal_status.json').read_text())),session/'start.json')
        with (ROOT/'logs'/'priority_execution.log').open('a',encoding='utf8') as log:
            with redirect_stdout(log),redirect_stderr(log),Progress(sys.__stderr__) as progress:
                try:
                    if args.through_stage>=1:
                        qualification(ROOT,cfg,digest,execution_digest,progress,panel)
                    if args.through_stage<2:
                        status='PRIORITY_PATCH_READY'
                        scheduler_state(ROOT,mode,[])
                    elif mode=='l1-triage':
                        status='L1_TRIAGE_COMPLETE'
                        previous=ROOT/'priority_decision_details.json'
                        if previous.exists():
                            decision=json.loads(previous.read_text())
                    else:
                        needs_fit=mode!='priority-screen' or gate['PRIORITY_L3_SCREEN_OPENED']
                        if needs_fit:
                            memory=psutil.virtual_memory()
                            workers=min(args.workers,2 if memory.available>=3*1024**3 else 1)
                            atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,
                                             available_RAM_bytes=memory.available),ROOT/'priority_selected_worker_count.json')
                            executor=Executor(ROOT,CACHE,cfg,digest,'DECISION_FIRST_GATED_PROFILE',workers,progress)
                            progress.executor=executor
                        atomic_json(dict(execution_status='RUNNING',mode=mode,configuration_digest=digest,
                                         execution_digest=execution_digest),ROOT/'terminal_status.json')
                        if mode=='priority-screen':
                            decision=screen(ROOT,cfg,digest,executor,progress,panel,gate)
                            status='PRIORITY_SCREEN_COMPLETE'
                        elif mode=='priority-refine':
                            decision=refine(ROOT,cfg,digest,executor,progress,panel,gate)
                            status='PRIORITY_REFINEMENT_COMPLETE'
                        elif mode=='t-sensitivity':
                            decision=t_sensitivity(ROOT,cfg,digest,executor,progress)
                            status='PRIORITY_T_SENSITIVITY_COMPLETE'
                        elif mode=='full':
                            from src.stats.plik38_workflow import run
                            atomic_json(dict(explicit_full_resume=True),ROOT/'priority_full_resume_started.json')
                            status=run(ROOT,cfg,digest,executor,progress)
                    verify_execution(cfg); verify_history(ROOT)
                    preserved(ROOT,check_live_checkpoints=not (ROOT/'priority_full_resume_started.json').exists())
                except BaseException as failure:
                    error=failure
                    status='GRACEFUL_STOPPED' if (ROOT/'GRACEFUL_STOP.json').exists() else getattr(failure,'category','PRIORITY_EXECUTION_FAILURE')
                    if executor is not None:
                        executor.request_stop(str(failure),status)
                    traceback.print_exc()
                finally:
                    if executor is not None:
                        executor.close()
                    progress.executor=None
                    if mode=='full' and error is None and status=='COMPLETED':
                        from src.stats.plik38_reporting import save_results
                        full=save_results(ROOT,cfg,digest,status,None,plots=True)
                        if not full['complete']:
                            raise ValueError('Full completion requires all prescribed original jobs')
                        atomic_json(dict(execution_status=status,configuration_digest=digest),ROOT/'_COMPLETED.json')
                    decision=save(ROOT,digest,panel,gate,triage_result,info,status,decision,
                                  str(error) if error else None)
                    terminal=dict(execution_status=status,mode=mode,configuration_digest=digest,
                                  execution_digest=execution_digest,reason=str(error) if error else None)
                    atomic_json(terminal,ROOT/'terminal_status.json')
                    atomic_json(terminal,session/'end.json')
                    if error is None and status=='PRIORITY_SCREEN_COMPLETE':
                        atomic_json(terminal,ROOT/'_PRIORITY_SCREEN_COMPLETED.json')
                    # Session copies prevent later reporting from replacing scheduler history.
                    for name in ('priority_scheduler_state.json','priority_decision_details.json'):
                        if (ROOT/name).exists():
                            atomic_json(json.loads((ROOT/name).read_text()),session/name)
        if error is not None:
            print('38M stopped: '+str(error),file=sys.stderr)
            raise SystemExit(1)
    if mode=='full' and status=='COMPLETED':
        from experiments.experiment_38m_profiled_edge_likelihood import console_summary
        console_summary(full)
    else:
        console(decision,panel)
