"""Supervised one-E-step and frozen-path workers with atomic safe boundaries."""
from src.utils.dntk38_environment import configure
configure()
import json
from pathlib import Path
import sys
import time
import numpy as np
import psutil
from src.stats.dntk38_support import *
from src.ssm.dntk38_moments import smooth,ReplayFailure
from src.varx.dntk38_profile import profile
from src.varx.dntk38_path import path
from src.stats.dntk38_case import posterior_summary,fit_regime,REGCODE
from src.utils.dntk38_io import unit,posterior_unit
from src.utils.restart38_environment import verify_threads
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.opt38_io import flush_tree
from src.stats.intg38_worker import ResourceStop
configure()


def anchors(data,references,regime):
    if regime==TRUE_POST:
        return dict(A=data['A'],Theta=data['Theta_true'],B=data['B'],Q=data['Q']),None
    reference=references[IND if regime==IND_POST else HARD]
    if regime==IND_POST and not reference['row'].get('converged',False):
        raise ReplayFailure('IND_POST requires a converged saved IND fit')
    return {k:reference[k] for k in ('A','Theta','B','Q')},reference.get('smoothed_mean')


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    cfg,digest,spec,name=job['config'],job['digest'],job['spec'],job['name']; started=time.perf_counter(); pools=[]
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38K',sample=False,metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
    control=cache/'logs'/(name+'_control.json'); status=cache/'logs'/(name+'_progress.json')
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:
                raise ResourceStop('Coordinator PID changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if (ROOT/'GRACEFUL_STOP.json').exists():
            raise ResourceStop('User requested graceful stop, including qualification')
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:
            raise ResourceStop('38K work-unit lifetime wall limit')
    def progress(message):
        atomic_json(dict(iteration=message),status); guard()
    try:
        pools=verify_threads()
        for p,sha in {**cfg['implementation_hashes'],**cfg['dependency_hashes']}.items():
            if file_hash(p)!=sha:
                raise ValueError('Frozen 38K implementation/dependency changed: '+p)
        k=spec['case_key']; data=unit(root,digest,'DATA_'+k)['data']; historical=unit(root,digest,'HIST_'+k)
        retained=unit(root,digest,'S_'+k)['support']['retained']
        references={IND:unit(root,digest,'B_'+k),HARD:unit(root,digest,'T_'+k+'_e025')}
        for method,original in references.items():
            for field in ('A','Theta','B','Q'):
                if not np.array_equal(original[field],historical['fits'][method][field]):
                    raise ReplayFailure('Original historical parameters differ from reused comparator: '+method+'/'+field)
        def construct(regime):
            anchor,saved_mean=anchors(data,references,regime)
            label=spec['meta'].copy(); label['posterior_regime']=regime
            progress(regime+' one frozen historical E-step')
            saved=posterior_unit(root,digest,'LAT_'+k+'_'+REGCODE[regime],lambda:smooth(data['y'],data['u'],data['input_prehistory'],
                anchor['A'],anchor['Theta'],anchor['B'],anchor['Q'],data['C'],data['R'],cfg,guard,saved_mean))
            info=posterior_summary(saved,data,historical['fits'][IND],historical['fits'][HARD],cfg,label)
            for row in info['pressure']:
                row['historically_missed_38F']=bool(row['true_active'] and not retained[row['target'],row['source']])
            return info
        if spec['kind']=='POSTERIOR':
            result=construct(spec['posterior_regime'])
        elif spec['kind']=='FIT':
            regime=spec['posterior_regime']; post=unit(root,digest,'POST_'+k+'_'+REGCODE[regime]); anchor,_=anchors(data,references,regime)
            result=fit_regime(root,digest,k,post,data,historical,retained,regime,anchor['Q'],cfg,spec['meta'],guard,progress)
        elif spec['kind']=='VALIDATE':
            checks=[]; solver_checks=[]; moments_hashes=[]
            from src.ssm.hybrid_gp_refit import array_hash
            for regime in REGIMES:
                post=unit(root,digest,'VPOST_'+k+'_'+REGCODE[regime],lambda regime=regime:construct(regime))
                checks.append(dict(post['info']['diagnostics'],posterior_regime=regime))
                problem=profile(post['G'],post['H'][:,0],0,cfg['p'],cfg['M_x']); K=int(np.sum(retained[0])-bool(retained[0,0]))
                before=array_hash(post['G'])+array_hash(post['H']); moments_hashes.append(before)
                for method in METHODS:
                    progress(regime+' native target 0 '+method)
                    result_path=unit(root,digest,'VP_'+REGCODE[regime]+'_'+str(METHODS.index(method)),lambda method=method:path(
                        problem['Gs'],problem['hs'],problem['groups'],method,K,cfg['solver_options'],guard=guard))
                    row=result_path['selected']['row']; solver_checks.append(dict(row,posterior_regime=regime,
                        n_path_points=len(result_path['points']),native_groups=len(problem['groups']),native_group_size=cfg['p']))
                if before!=array_hash(post['G'])+array_hash(post['H']):
                    raise ReplayFailure('M-step mutated frozen posterior sufficient statistics')
            result=dict(completed=True,meta=spec['meta'],validation=dict(passed=True,posterior_checks=checks,solver_checks=solver_checks,
                native_M_x=cfg['M_x'],native_M_y=cfg['M_y'],native_p=cfg['p'],production_cases_promoted=0,confirmation_used=False,
                no_truth_outcomes_used_for_tuning=True))
        else:
            raise ValueError('Unregistered frozen-posterior work unit')
        guard()
        atomic_json(dict(**spec['meta'],configuration_digest=digest,wall_seconds=job['elapsed_before']+time.perf_counter()-started,
            CPU_seconds=time.process_time(),peak_RAM_bytes=monitor.peak_self_rss),root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category=getattr(error,'category','RESOURCE_STOP' if isinstance(error,ResourceStop) else '38K_IMPLEMENTATION_FAILURE'),
            reason=str(error),exception=type(error).__name__)
        if hasattr(error,'diagnostics'):
            failure['solver_diagnostics']=error.diagnostics
        atomic_json(failure,cache/'logs'/(name+'_failure.json')); print('DNTK_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True); raise
    finally:
        monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])
