"""Bounded 38I case/profile workers, with resumable complete filter evaluations."""
from src.utils.ncyw38_environment import configure
configure()
import json
from pathlib import Path
import sys
import time
import numpy as np
import psutil
from src.stats.ncyw38_support import NC,PARENT
from src.stats.ncyw38_case import calculate
from src.stats.ncyw38_profiles import profile_direction,likelihood_cache
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.restart38_environment import verify_threads
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.opt38_io import flush_tree
from src.utils.qshrink38_io import unit,atomic_json
from src.stats.gp_moment_meg_support import file_hash
from src.stats.intg38_worker import ResourceStop


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    cfg,digest,spec,name=job['config'],job['digest'],job['spec'],job['name']; started=time.perf_counter(); pools=[]
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38I',sample=False,metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
    control=cache/'logs'/(name+'_control.json'); progress=cache/'logs'/(name+'_progress.json')
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:
                raise ResourceStop('Coordinator PID changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:
            raise ResourceStop('38I work-unit lifetime wall limit')
    try:
        pools=verify_threads()
        for p,sha in cfg['implementation_hashes'].items():
            if file_hash(p)!=sha:
                raise ValueError('Frozen 38I implementation changed: '+p)
        k=spec['case_key']; data=unit(root,digest,'DATA_'+k)['data']
        ind=unit(root,digest,'B_'+k); hard=unit(root,digest,'T_'+k+'_e025'); support=unit(root,digest,'S_'+k)['support']
        if spec['kind'] in ('CASE','VALIDATE'):
            atomic_json(dict(iteration='GLS and four non-iterative moment solves'),progress)
            result=calculate(data,ind,hard,support,cfg,spec['meta'],k,guard)
            if spec['kind']=='VALIDATE':
                from src.ssm.kalman_varx_p import kalman_filter_varx_p_companion
                from src.ssm.ssm_varx_p_simulator import build_var_companion_matrix,build_companion_process_covariance,build_companion_observation_matrix
                A=hard['A']; m=len(hard['Q']); drive=result['phi']@hard['Theta'].reshape(m,-1).T
                G=np.zeros((cfg['p']*m,m)); G[:m]=np.eye(m)
                atomic_json(dict(iteration='filter-only likelihood versus canonical historical filter'),progress)
                actual=observed_loglikelihood(data['y'],drive,A,data['C'],hard['Q'],data['R'],guard)
                canonical=kalman_filter_varx_p_companion(data['y'],drive,build_var_companion_matrix(A),G,
                    build_companion_process_covariance(hard['Q'],cfg['p']),data['R'],build_companion_observation_matrix(data['C'],cfg['p']),1)['log_likelihood']
                relative=abs(actual-canonical)/max(1.,abs(canonical))
                noise=result['proxy_noise']['row']
                result['validation']=dict(passed=bool(result['numerically_valid'] and noise['covariance_check_pass'] and
                    noise['white_noise_check_pass'] and relative<=1e-9),likelihood_relative_error=relative,
                    likelihood_absolute_error=abs(actual-canonical),WC_identity_error=result['projection']['row']['WC_identity_error'],
                    V_equivalence_error=result['projection']['row']['V_identity_relative_error'],N_eff=cfg['N_eff'],
                    first_valid_t=cfg['first_valid_t'],last_valid_t=cfg['last_valid_t'],
                    noise_covariance_check_pass=noise['covariance_check_pass'],noise_white_check_pass=noise['white_noise_check_pass'],
                    no_scientific_performance_gate=True,production_cases_promoted=0)
        elif spec['kind']=='PROFILE':
            if spec['meta']['scope']!='DEV':
                raise ValueError('38I profiles are explicitly development-only')
            case=unit(root,digest,'CASE_'+k); drive=case['phi']@hard['Theta'].reshape(len(hard['Q']),-1).T
            identity={field:array_hash(value) for field,value in dict(y=data['y'],drive=drive,A=hard['A'],Q=hard['Q'],C=data['C'],R=data['R']).items()}
            null=unit(root,digest,'LL0_'+k,lambda:dict(identity=identity,loglik=observed_loglikelihood(data['y'],drive,hard['A'],data['C'],hard['Q'],data['R'],guard)))
            if null['identity']!=identity:
                raise ValueError('Profile fixed nuisance identity changed')
            rows=[]; names=[]
            for index,edge in enumerate(spec['edges']):
                guard(); i,j=edge['target'],edge['source']; edge_name=f'LP_{k}_{i:02d}{j:02d}'
                if np.any(hard['A'][:,i,j]!=0):
                    raise ValueError('Profile candidate must be historically hard-excluded')
                direction=case['fits'][NC]['A'][:,i,j]
                def heartbeat(c):
                    atomic_json(dict(iteration=f'profile {index+1}/{len(spec["edges"])} c={c:.5g}',completed_edges=index),progress); guard()
                cache_identity=dict(identity,target=i,source=j,direction=array_hash(direction))
                local=likelihood_cache(root/'checkpoints'/(edge_name+'_eval.pkl'),digest,cache_identity,heartbeat)
                def fit_profile():
                    value=profile_direction(data['y'],drive,hard['A'],data['C'],hard['Q'],data['R'],i,j,direction,
                        cfg['profile_optimizer'],null['loglik'],guard,local)
                    value.update(edge); value.update(spec['meta'])
                    value['likelihood_Q_policy']='38F_POINT_A_Q_POLICY_FIXED_NUISANCE'
                    return value
                value=unit(root,digest,edge_name,fit_profile); rows.append(value); names.append(edge_name)
                atomic_json(dict(iteration=f'profile {index+1}/{len(spec["edges"])} committed',completed_edges=index+1),progress)
            result=dict(completed=True,rows=rows,edge_names=names,meta=spec['meta'])
        else:
            raise ValueError('Unregistered 38I work unit')
        guard()
        atomic_json(dict(**spec['meta'],configuration_digest=digest,wall_seconds=job['elapsed_before']+time.perf_counter()-started,
            CPU_seconds=time.process_time(),peak_RAM_bytes=monitor.peak_self_rss),root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else 'NC_VARX_NUMERICAL_FAILURE' if isinstance(error,(np.linalg.LinAlgError,FloatingPointError)) else 'WORKER_FAILURE',
            reason=str(error),exception=type(error).__name__)
        atomic_json(failure,cache/'logs'/(name+'_failure.json'))
        print('NCYW_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True); raise
    finally:
        monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])
