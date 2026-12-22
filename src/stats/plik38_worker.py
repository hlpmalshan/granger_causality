"""One replay/profile/baseline work unit under the inherited resource supervisor."""
from src.utils.plik38_environment import configure
configure()
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import psutil
from src.stats.plik38_support import *
from src.stats.plik38_profiles import run_profile,l0_replay,context,fixed_edge
from src.stats.plik38_data import common_prefix,baseline
from src.ssm.plik38_profile import optimize,complete_profile
from src.ssm.plik38_likelihood import innovations,features,expectation
from src.utils.restart38_environment import verify_threads
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.opt38_io import flush_tree
from src.stats.intg38_worker import ResourceStop
configure()


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    cfg,digest,spec,name=job['config'],job['digest'],job['spec'],job['name']; started=time.perf_counter(); pools=[]
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38M',sample=False,metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
    control=cache/'logs'/(name+'_control.json'); live=cache/'logs'/(name+'_progress.json')
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:
                raise ResourceStop('Coordinator PID changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if (root/'GRACEFUL_STOP.json').exists() or (ROOT/'GRACEFUL_STOP.json').exists():
            raise ResourceStop('User requested graceful stop')
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:
            raise ResourceStop('38M work-unit lifetime wall limit')
    def progress(message):
        atomic_json(dict(iteration=message),live); guard()
    try:
        pools=verify_threads()
        for file,sha in {**cfg['implementation_hashes'],**cfg['dependency_hashes']}.items():
            if file_hash(file)!=sha:
                raise ImplementationFailure('Frozen38M implementation changed: '+file)
        item=spec['item']; kind=spec['kind']
        if kind!='IO_CHECK':
            prepare_case(root,digest,item)
        if kind=='IO_CHECK':
            # Regression-only unit: exercise the real worker's final metadata
            # and resource flush with the formerly failing long unit name.
            result=dict(completed=True,io_only=True,model_calculations=0)
        elif kind=='REPLAY':
            result=l0_replay(root,digest,item,cfg,guard)
        elif kind=='COMMON':
            result=common_prefix(unit(root,digest,'DATA_'+key(*case(item)))['data'],item,cfg)
        elif kind=='BASELINE':
            result=baseline(root,digest,item,spec['T'],cfg,monitor,guard,progress)
        elif kind=='PRIORITY_FIT':
            from src.stats.priority38m_fits import run_fit
            result=run_fit(root,digest,spec,cfg,guard,progress)
        elif kind=='PROFILE':
            T,level,scope=spec['T'],spec['level'],spec['scope']
            alias=None
            if scope=='T' and T==1000 and unit(root,digest,'COMMON_'+key(*case(item)))['T_PANEL_REUSES_HISTORICAL_PREFIX']:
                alias=unit(root,digest,'PROFILE_'+edge_key(item)+'_T1000_PRIMARY_L'+str(level))
            if alias is not None:
                result=copy.deepcopy(alias); result['scope']='T'; result['reused_primary_T1000']=True
                for row in result['points']:
                    row['scope']='T'
            else:
                result=run_profile(root,digest,item,T,level,scope,cfg,guard,progress)
        elif kind=='QUALIFY':
            replay=l0_replay(root,digest,item,cfg,guard)
            control_item=dict(item,edge_kind='RETAINED',source=int(item['control_source']))
            control_replay=l0_replay(root,digest,control_item,cfg,guard)
            data,base=context(root,digest,item,1000,'PRIMARY'); ind=base['param']; i,j=int(item['target']),int(item['source'])
            ll=innovations(data,ind,guard=guard); reference=expectation(data,ind,guard=guard)
            if abs(ll-reference['observed_loglik'])>=1e-7:
                raise ReplayFailure('Forward-only likelihood bridge failed')
            local=dict(cfg,profile_max_iterations=2)
            checks=[]
            for level in (1,2,3):
                fixed=fixed_edge(data,ind,item,.5)
                value=optimize(data,ind,i,j,fixed,level,local,root/'checkpoints'/f'CHECK_L{level}'/'model.pkl',digest,
                    dict(qualification=True,level=level,cap=2),guard,progress)
                if value['n_iterations']<1:
                    raise ImplementationFailure('Native profile pilot did not accept a constrained step')
                if any(r['observed_loglik']<r['previous_observed_loglik']-1e-8*max(1,abs(r['previous_observed_loglik'])) for r in value['history']):
                    raise ImplementationFailure('Native constrained profile decreased likelihood')
                if np.max(abs(value['param']['A'][:,i,j]-fixed))>=1e-12:
                    raise ImplementationFailure('Native fixed edge was not preserved')
                checks.append(dict(level=level,iterations=value['n_iterations'],status=value['profile_status'],constraint_error=float(np.max(abs(value['param']['A'][:,i,j]-fixed)))))
            oracle=complete_profile(data,i,j,fixed_edge(data,ind,item,1.))
            prefix=common_prefix(data,item,cfg)
            from src.ssm.intg38_model import make_model,M0
            baseline_model=make_model(data,M0,cfg['baseline_configuration'],'Q_FIX_010',monitor,guard=guard)
            baseline_model.fit_latent(data['y'],data['u'],step_limit=1)
            result=dict(completed=True,passed=True,replay=replay,likelihood_bridge_error=abs(ll-reference['observed_loglik']),
                native_dimensions=[20,40],profile_checks=checks,complete_N_eff=oracle['complete_data_N_eff'],
                retained_control_replay=control_replay,baseline_factory_pilot_iterations=baseline_model.n_iter_,
                prefix_errors=prefix['prefix_errors'],T_PANEL_REUSES_HISTORICAL_PREFIX=prefix['T_PANEL_REUSES_HISTORICAL_PREFIX'],
                production_cases_promoted=0,qualification_only=True,full_profile_convergence_claimed=False)
        else:
            raise ValueError('Unknown38M work-unit kind')
        guard(); unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category=getattr(error,'category','RESOURCE_STOP' if isinstance(error,ResourceStop) else '38M_IMPLEMENTATION_FAILURE'),
            reason=str(error),exception=type(error).__name__)
        atomic_json(failure,cache/'logs'/(name+'_failure.json')); print('PLIK_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True); raise
    finally:
        try:
            monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
            atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))
        except Exception as error:
            failure_path=cache/'logs'/(name+'_failure.json')
            failure=json.loads(failure_path.read_text()) if failure_path.exists() else dict(
                category='OUTPUT_FINALIZATION_FAILURE',reason=str(error),exception=type(error).__name__)
            failure['finalization_error']=repr(error)
            try:
                atomic_json(failure,failure_path)
            except OSError:
                print('PLIK_FINALIZATION_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True)
            raise


if __name__=='__main__':
    worker(sys.argv[1])
