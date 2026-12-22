"""38K: frozen-posterior generalized Dantzig M-step diagnostic."""
from src.utils.dntk38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.utils.dntk38_environment import ROOT,CACHE
from src.stats.dntk38_support import inventory,configuration,initialize,verify_history,cases
from src.stats.dntk38_validation import validate
from src.stats.dntk38_execution import Executor
from src.stats.dntk38_workflow import Study
from src.stats.dntk38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=54,stream=stream)
        self.task='38K historical inventory and posterior/solver qualification'; self.phase_name='PREFLIGHT'; self.executor=None

    def phase(self,label,total):
        with self.lock:
            self.phase_name=label; self.total=total; self.done=0

    def render(self):
        with self.lock:
            columns=max(20,shutil.get_terminal_size(fallback=(155,24)).columns)-1; done=min(self.total,self.done)
            filled=int(14*min(1,done/max(1,self.total)))
            prefix=f'38K [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line))); self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 inventory; 1 qualification; 2 all development frozen-posterior comparisons')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38K graceful stop requested. Completed posteriors, target paths and convex solves remain resumable.'); return
    terminal=sys.stderr; decision=None; status='INVENTORY_COMPLETE'
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(terminal) as progress:
            inventory(ROOT); cfg=configuration(ROOT); digest=configuration_digest(cfg)
            existing=ROOT/'experiment_config.json'
            if existing.exists() and json.loads(existing.read_text())!=cfg:
                from src.stats.dntk38_resume import authorize
                authorize(ROOT,cfg,digest)
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            if (ROOT/'_COMPLETED.json').exists() or (ROOT/'_GATE_CLOSED.json').exists():
                verify_history(ROOT); print('38K already completed its prescribed workflow; outputs preserved.',file=terminal); return
            executor=None; error=None; reason=None
            try:
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress)
                    actual,actual_digest=initialize(ROOT)
                    if actual!=cfg or actual_digest!=digest:
                        raise ValueError('38K implementation changed during qualification')
                    Study(ROOT,cfg,digest,None,progress).prepare(); status='READY_TO_RUN'
                if args.through_stage>=2:
                    if cfg.get('execution_revision',{}).get('kind')=='GROUP_LASSO_KKT_STOP_V3':
                        from src.stats.dntk38_group_resume import console
                        with progress.lock:
                            console(ROOT,cfg,terminal)
                    memory=psutil.virtual_memory(); workers=min(args.workers,2 if memory.available>=3*1024**3 else 1)
                    atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,available_RAM_bytes=memory.available,
                        two_worker_minimum_available_GiB=3.),ROOT/'selected_worker_count.json')
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,'FROZEN_POSTERIOR_ONLY',workers,progress); progress.executor=executor
                    save_results(ROOT,cfg,digest,'RUNNING')
                    status=Study(ROOT,cfg,digest,executor,progress,lambda:save_results(ROOT,cfg,digest,'RUNNING')).run()
                if configuration(ROOT)!=cfg:
                    raise ValueError('Frozen 38K implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'; status=getattr(failure,'category','VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                progress.executor=None; configure(); progress.set('saving frozen-posterior, sparse-path, pressure and mechanism comparisons')
                try:
                    decision=save_results(ROOT,cfg,digest,status,reason,plots=True)
                    result=dict(execution_status=status,reason=reason,configuration_digest=digest,primary_diagnosis=decision['primary_diagnosis'])
                    atomic_json(result,ROOT/'terminal_status.json')
                    if error is None and status=='COMPLETED':
                        counts=json.loads((ROOT/'progress_status.json').read_text())
                        if not counts['complete']:
                            raise AssertionError('38K requires all54 posteriors and all270 one-shot M-step estimates before completion')
                        atomic_json(result,ROOT/'_COMPLETED.json')
                except BaseException as reporting_error:
                    if error is None:
                        error=reporting_error; reason=str(reporting_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json'); traceback.print_exc()
            if error is not None:
                print('38K stopped: '+reason,file=terminal); raise SystemExit(1)
    print(f'38K: {status}. Results: {ROOT}')
    if status=='COMPLETED':
        console_summary(decision)


def console_summary(decision):
    import pandas as pd
    print('EXPERIMENT 38K COMPLETE')
    print('IMPLEMENTATION VALID: '+str(json.loads((ROOT/'implementation_validation.json').read_text())['passed']))
    replay=pd.read_csv(ROOT/'posterior_moment_diagnostics.csv')
    print('POSTERIOR REPLAY / NUISANCE PROFILING:')
    print(replay.groupby('posterior_regime')[['historical_replay_error','direct_expected_quadratic_error','max_nuisance_profile_replay_error']].max().to_string())
    solvers=pd.read_csv(ROOT/'solver_diagnostics.csv')
    print('LP / SOCP FEASIBILITY:')
    print(solvers.groupby('method').relative_constraint_violation.max().to_string())
    table=pd.read_csv(ROOT/'principal_comparison_summary.csv')
    columns=['posterior_regime','method','A_active_RMSE','A_zero_RMSE','A_norm_AUPRC','fixedK_pooled_recall',
        'MISSED_ACTIVE_TOPK_FRACTION','MISSED_ACTIVE_RANK_MEDIAN','ESCAPE2_MISSED_ACTIVE_RESCUE_RATE','GC_AONLY_AUPRC','AONLY_FP_GC_ENERGY_Q95']
    print(table[table.aggregation_level=='SCOPE'][columns].to_string(index=False))
    print('DANTZIG PRESSURE: '+json.dumps(decision['pressure_comparison']))
    summaries=decision['summaries']['IND_POST']; group=summaries['PM_GROUP_DANTZIG']; lasso=summaries['PM_GROUP_LASSO']
    print('GROUP DANTZIG VS GROUP LASSO: '+json.dumps({k:group[k]-lasso[k] for k in
        ('A_norm_AUPRC','fixedK_pooled_recall','MISSED_ACTIVE_TOPK_FRACTION','MISSED_ACTIVE_RANK_MEDIAN')}))
    print('POSTERIOR GAP:')
    gap=pd.read_csv(ROOT/'posterior_regime_gap.csv'); print(gap[gap.aggregation_level=='SCOPE'].to_string(index=False))
    print('DIAGNOSIS: '+decision['primary_diagnosis'])
    for k,v in decision['flags'].items():
        print(k+': '+str(v))
    print('FULL_DANTZIG_EM_RECOMMENDED: '+str(decision['FULL_DANTZIG_EM_RECOMMENDED']))
    print('LYU_INFERENCE_EXTENSION_WORTH_DERIVING: '+str(decision['LYU_INFERENCE_EXTENSION_WORTH_DERIVING']))
    print('SCALE_READY: false'); print('NEXT EXPERIMENT: '+decision['NEXT_EXPERIMENT'])


if __name__=='__main__':
    main()


