"""38I: independent noise-corrected moment/HOYW VARX edge identification."""
from src.utils.ncyw38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.utils.ncyw38_environment import ROOT,CACHE
from src.stats.ncyw38_support import inventory,configuration,initialize,verify_history,cases
from src.stats.ncyw38_validation import validate
from src.stats.ncyw38_execution import Executor
from src.stats.ncyw38_workflow import Study
from src.stats.ncyw38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=36,stream=stream)
        self.task='38I historical inventory and independent-moment qualification'; self.phase_name='PREFLIGHT'; self.executor=None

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
            prefix=f'38I [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line))); self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 inventory; 1 fixed unit/native qualification; 2 complete gated study')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38I graceful stop requested; complete cases/profiles/filter evaluations are preserved.'); return
    terminal=sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(terminal) as progress:
            inventory(ROOT); cfg=configuration(ROOT); digest=configuration_digest(cfg)
            p=ROOT/'experiment_config.json'
            if p.exists() and json.loads(p.read_text())!=cfg:
                raise ValueError('38I source/numerical configuration changed; existing work preserved')
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            if (ROOT/'_COMPLETED.json').exists() or (ROOT/'_GATE_CLOSED.json').exists():
                verify_history(ROOT); print('38I already completed its prescribed workflow; outputs preserved.',file=terminal); return
            executor=None; error=None; reason=None; status='INVENTORY_COMPLETE'; decision=None
            try:
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress)
                    actual,actual_digest=initialize(ROOT)
                    if actual!=cfg or actual_digest!=digest:
                        raise ValueError('38I implementation changed during qualification')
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
                    raise ValueError('Frozen 38I implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'; status=getattr(failure,'category','VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                progress.executor=None; configure(); progress.set('saving independent-edge, Gram, oracle and profile evidence')
                try:
                    decision=save_results(ROOT,cfg,digest,status,reason,plots=True)
                    result=dict(execution_status=status,reason=reason,configuration_digest=digest,primary_diagnosis=decision['primary_diagnosis'])
                    atomic_json(result,ROOT/'terminal_status.json')
                    if error is None and status=='COMPLETED':
                        counts=json.loads((ROOT/'progress_status.json').read_text())
                        if not counts['complete'] or counts['completed_independent_fits']!=144:
                            raise AssertionError('38I requires all 36 cases x4 methods and every opened development profile')
                        atomic_json(result,ROOT/'_COMPLETED.json')
                    elif error is None and status not in ('READY_TO_RUN','INVENTORY_COMPLETE'):
                        atomic_json(result,ROOT/'_GATE_CLOSED.json')
                except BaseException as reporting_error:
                    if error is None:
                        error=reporting_error; reason=str(reporting_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json'); traceback.print_exc()
            if error is not None:
                print('38I stopped: '+reason,file=terminal); raise SystemExit(1)
    print(f'38I: {status}. Results: {ROOT}')
    if status=='COMPLETED':
        import pandas as pd
        print('EXPERIMENT 38I COMPLETE')
        print('IMPLEMENTATION VALID: '+str(json.loads((ROOT/'implementation_validation.json').read_text())['passed']))
        projection=pd.read_csv(ROOT/'projection_diagnostics.csv'); noise=pd.read_csv(ROOT/'proxy_noise_validation.csv')
        print('GLS PROJECTION: rank(C) min='+str(projection.rank_C.min())+'; max cond(CtRinvC)='+str(projection.cond_CtRinvC.max())+
            '; max ||WC-I||='+str(projection.WC_identity_error.max())+'; median noise covariance error='+str(noise.proxy_noise_cov_relative_error.median()))
        geometry=pd.read_csv(ROOT/'corrected_gram_diagnostics.csv')
        print('CORRECTED GRAM:')
        print(geometry.groupby('scope')[['negative_eigenvalue_count','n_floored_eigenvalues','relative_frobenius_repair','raw_condition_number','post_condition_number']].mean().to_string())
        columns=['scope','rho_u','method','A_active_RMSE','A_zero_RMSE','A_norm_AUPRC','A_norm_AUROC',
            'MISSED_ACTIVE_LAG_VECTOR_RMSE','MISSED_ACTIVE_RANK_MEDIAN','GC_AONLY_NRMSE','GC_AONLY_AUPRC','Q_RMSE']
        print(pd.read_csv(ROOT/'principal_comparison_summary.csv')[columns].to_string(index=False))
        support=pd.read_csv(ROOT/'fixed_cardinality_support_summary.csv')
        print('FIXED-CARDINALITY SUPPORT:')
        print(support[support.aggregation_level=='SCOPE'][['scope','method','pooled_recall','minimum_network_recall']].to_string(index=False))
        print('ESCAPE-2:')
        escape=pd.read_csv(ROOT/'escape2_summary.csv'); print(escape[escape.aggregation_level=='SCOPE'].to_string(index=False))
        print('NETWORK 370102:')
        print(support[(support.aggregation_level=='NETWORK_RHO')&(support.network_seed==370102)][['rho_u','method','pooled_recall']].to_string(index=False))
        print('TARGETED PROFILE: '+json.dumps(decision['profile_summary']))
        runtime=pd.read_csv(ROOT/'runtime_summary.csv'); runtime=runtime[runtime.operation=='FOUR_INDEPENDENT_METHODS_AND_EVALUATION']
        print('RUNTIME:')
        print(runtime.groupby('scope')[['total_NC_runtime','HOYW_runtime','historical_EM_runtime','runtime_ratio_NC_to_EM','evaluation_wall_seconds']].mean().to_string())
        print('PRIMARY DIAGNOSIS: '+decision['primary_diagnosis'])
        print('INDEPENDENT EDGE IDENTIFIER VALIDATED: '+str(decision['edge_identification_success']))
        print('NEXT PIPELINE STEP: '+decision['next_pipeline_step'])


if __name__=='__main__':
    main()
