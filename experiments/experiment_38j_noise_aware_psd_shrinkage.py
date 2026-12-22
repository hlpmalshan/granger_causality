"""38J: noise-aware PSD/shrinkage of the independent latent regressor Gram."""
from src.utils.psdj38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.utils.psdj38_environment import ROOT,CACHE
from src.stats.psdj38_support import inventory,configuration,initialize,verify_history,cases
from src.stats.psdj38_validation import validate
from src.stats.psdj38_execution import Executor
from src.stats.psdj38_workflow import Study
from src.stats.psdj38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=18,stream=stream)
        self.task='38J historical inventory and covariance qualification'; self.phase_name='PREFLIGHT'; self.executor=None

    def phase(self,label,total):
        with self.lock:
            self.phase_name=label; self.total=total; self.done=0

    def render(self):
        extra=0
        if self.phase_name=='DEV PROFILES' and self.executor is not None:
            with self.executor.lock:
                active=list(self.executor.active)
            for name in active:
                try:
                    record=json.loads((self.executor.cache/'logs'/(name+'_progress.json')).read_text())
                    extra+=int(record.get('completed_edges',0))
                except (OSError,ValueError):
                    pass
        with self.lock:
            columns=max(20,shutil.get_terminal_size(fallback=(155,24)).columns)-1; done=min(self.total,self.done+extra)
            filled=int(14*min(1,done/max(1,self.total)))
            prefix=f'38J [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line))); self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 inventory; 1 qualification; 2 full development and gated confirmation/profiles')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38J graceful stop requested. Completed cases, profile edges and filter evaluations remain resumable.'); return
    terminal=sys.stderr; decision=None; status='INVENTORY_COMPLETE'
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(terminal) as progress:
            inventory(ROOT); cfg=configuration(ROOT); digest=configuration_digest(cfg)
            existing=ROOT/'experiment_config.json'
            if existing.exists() and json.loads(existing.read_text())!=cfg:
                raise ValueError('38J source/numerical configuration changed; existing work preserved')
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            if (ROOT/'_COMPLETED.json').exists() or (ROOT/'_GATE_CLOSED.json').exists():
                verify_history(ROOT); print('38J already completed its prescribed workflow; outputs preserved.',file=terminal); return
            executor=None; error=None; reason=None
            try:
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress)
                    actual,actual_digest=initialize(ROOT)
                    if actual!=cfg or actual_digest!=digest:
                        raise ValueError('38J implementation changed during qualification')
                    Study(ROOT,cfg,digest,None,progress).prepare(cases('DEV')); status='READY_TO_RUN'
                if args.through_stage>=2:
                    memory=psutil.virtual_memory(); workers=min(args.workers,2 if memory.available>=3*1024**3 else 1)
                    atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,available_RAM_bytes=memory.available,
                        two_worker_minimum_available_GiB=3.),ROOT/'selected_worker_count.json')
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,'NO_ITERATIVE_ESTIMATOR',workers,progress); progress.executor=executor
                    save_results(ROOT,cfg,digest,'RUNNING')
                    status=Study(ROOT,cfg,digest,executor,progress,lambda:save_results(ROOT,cfg,digest,'RUNNING')).run()
                if configuration(ROOT)!=cfg:
                    raise ValueError('Frozen 38J implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'; status=getattr(failure,'category','VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                progress.executor=None; configure(); progress.set('saving covariance, edge, decomposition and conditional evidence')
                try:
                    decision=save_results(ROOT,cfg,digest,status,reason,plots=True)
                    result=dict(execution_status=status,reason=reason,configuration_digest=digest,primary_diagnosis=decision['primary_diagnosis'])
                    atomic_json(result,ROOT/'terminal_status.json')
                    if error is None and status in ('COMPLETED','DEVELOPMENT_GATE_CLOSED'):
                        counts=json.loads((ROOT/'progress_status.json').read_text())
                        if not counts['complete']:
                            raise AssertionError('38J requires all prescribed cases, decomposition units and opened profiles before completion')
                        atomic_json(result,ROOT/('_COMPLETED.json' if status=='COMPLETED' else '_GATE_CLOSED.json'))
                except BaseException as reporting_error:
                    if error is None:
                        error=reporting_error; reason=str(reporting_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json'); traceback.print_exc()
            if error is not None:
                print('38J stopped: '+reason,file=terminal); raise SystemExit(1)
    print(f'38J: {status}. Results: {ROOT}')
    if status in ('COMPLETED','DEVELOPMENT_GATE_CLOSED'):
        console_summary(decision)


def console_summary(decision):
    import pandas as pd
    print('EXPERIMENT 38J COMPLETE')
    print('IMPLEMENTATION VALID: '+str(json.loads((ROOT/'implementation_validation.json').read_text())['passed']))
    dev=decision['development']; selected=dev['selected_method']; ref=selected or dev['diagnostic_reference']
    print('SELECTED SHRINKAGE METHOD: '+str(selected)); print('SELECTED METHOD FAMILY: '+('blocked CV' if selected and 'BCV' in selected else 'reference formula' if selected else 'none'))
    print('RAW 38I / POST-SHRINKAGE GEOMETRY AND COEFFICIENT EXPLOSION:')
    geom=pd.read_csv(ROOT/'conditional_covariance_diagnostics.csv')
    print(geom.groupby(['scope','method'])[['raw_latent_negative_eig_count','raw_latent_min_eig','post_latent_min_eig','post_latent_condition_number','A_abs_max']].median().to_string())
    print('SHRINKAGE:')
    print(geom.groupby(['scope','method']).shrinkage_rho.quantile([.1,.5,.9]).to_string())
    table=pd.read_csv(ROOT/'principal_comparison_summary.csv')
    columns=['scope','rho_u','method','A_active_RMSE','A_zero_RMSE','A_norm_AUPRC','pooled_recall','minimum_network_recall',
        'n_missed','MISSED_ACTIVE_RANK_MEDIAN','MISSED_ACTIVE_LAG_VECTOR_RMSE','MISSED_ACTIVE_IN_TOP_K_FRACTION',
        'ESCAPE2_MISSED_ACTIVE_RESCUE_RATE','GC_AONLY_NRMSE','GC_AONLY_AUPRC','AONLY_FP_GC_ENERGY_Q95']
    print('DEVELOPMENT / CONFIRMATION:')
    print(table[table.aggregation_level.isin(['SCOPE','SCOPE_RHO'])][columns].to_string(index=False))
    print('NETWORK 370102:')
    print(table[(table.aggregation_level=='NETWORK')&(table.network_seed==370102)][['method','pooled_recall','MISSED_ACTIVE_RANK_MEDIAN']].to_string(index=False))
    print('DIAGNOSTIC DECOMPOSITION: '+json.dumps(decision['primary_bottleneck']))
    print('PROFILE OPENED: '+str(json.loads((ROOT/'profile_opening.json').read_text())['opened']))
    print('PROFILE SUPPORTS CANDIDATES: '+str(decision['profile_supports_candidates']))
    print('RUNTIME:')
    runtime=pd.read_csv(ROOT/'runtime_summary.csv')
    print(runtime.groupby('scope')[['independent_branch_runtime','historical_EM_runtime','runtime_ratio_to_EM','evaluation_runtime']].mean().to_string())
    print('OVERALL 38J DIAGNOSIS: '+decision['primary_diagnosis'])
    print('INDEPENDENT EDGE IDENTIFIER VALIDATED: '+str(decision['independent_edge_identifier_success']))
    print('FULL POINT ESTIMATOR VALIDATED: '+str(decision['full_point_estimator_success']))
    print('SCALE READY: False'); print('NEXT EXPERIMENT: '+decision['next_experiment'])


if __name__=='__main__':
    main()
