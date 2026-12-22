"""Isolated one-E-step/one-readout jobs with immutable safe-boundary commits."""
from src.utils.pblk38_environment import configure
configure()
import json
import sys
import time
from pathlib import Path
import numpy as np
import psutil
from src.stats.pblk38_support import *
from src.ssm.dntk38_moments import smooth
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.pblk38_diagnostics import posterior_summary,replay_errors,readout
from src.stats.pblk38_interventions import intervention,edge_response
from src.utils.restart38_environment import verify_threads
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.opt38_io import flush_tree
from src.stats.intg38_worker import ResourceStop
configure()


def parameters(data,ind,regime):
    if regime not in REGIMES:
        raise ValueError('Unknown factorial regime')
    A=data['A'] if regime[0]=='T' else ind['A']
    theta=data['Theta_true'] if regime[1]=='T' else ind['Theta']
    B=data['B'] if regime[1]=='T' else ind['B']
    Q=data['Q'] if regime[2]=='T' else ind['Q']
    return dict(A=A,Theta=theta,B=B,Q=Q)


def inputs(root,digest,case):
    k=key(*case)
    data=unit(root,digest,'DATA_'+k)['data']; ind=unit(root,digest,'B_'+k)
    if not ind['row'].get('converged',False):
        raise ReplayFailure('Historical IND fit must be converged')
    return k,data,ind,unit(root,digest,'S_'+k)['support']['retained'],unit(root,digest,'HIST_'+k)


def posterior_job(root,digest,case,regime,cfg,guard,progress,phase='PHASE_A'):
    k,data,ind,retained,historical=inputs(root,digest,case); label=meta(case,regime,phase)
    name='POST_'+k+'_'+regime
    def calculate():
        param=parameters(data,ind,regime)
        progress(regime+' one frozen E-step')
        post=compressed(filesystem_path(root),digest,'LAT_'+k+'_'+regime,lambda:smooth(data['y'],data['u'],data['input_prehistory'],
            param['A'],param['Theta'],param['B'],param['Q'],data['C'],data['R'],cfg,guard))
        result=posterior_summary(post,data,retained,historical,cfg,label)
        result['parameters']={name:array_hash(v) for name,v in {**param,'C':data['C'],'R':data['R']}.items()}
        result['input_spectral_radius']=float(var_companion_spectral_radius(param['A']))
        if regime in ('TTT','III'):
            code='T' if regime=='TTT' else 'I'
            reference=old_posterior(k,code)
            previous=old('FIT_'+k+'_'+code)['fits']['PM_OLS']
            result['replay']=replay_errors(post['arrays'],reference['arrays'],previous,cfg)
        return result
    return unit(root,digest,name,calculate)


def readout_job(root,digest,case,regime,cfg,guard,progress,phase='PHASE_A'):
    k,data,ind,retained,historical=inputs(root,digest,case)
    return unit(root,digest,'READ_'+k+'_'+regime,lambda:readout(root,digest,k,regime,
        unit(root,digest,'POST_'+k+'_'+regime),unit(root,digest,'POST_'+k+'_TTT'),
        data,retained,historical,cfg,meta(case,regime,phase),guard,progress))


def intervention_job(root,digest,case,item,level,name,cfg,guard,progress):
    k,data,ind,retained,historical=inputs(root,digest,case); A=intervention(data,ind,item,level)
    reused=np.array_equal(A,ind['A'])
    if reused:
        post=unit(root,digest,'POST_'+k+'_III')
    else:
        progress(item['kind']+f' target{item["target"]} source{item["source"]} level{level:g}:one E-step')
        posterior=compressed(filesystem_path(root),digest,'LAT_'+name,lambda:smooth(data['y'],data['u'],data['input_prehistory'],
            A,ind['Theta'],ind['B'],ind['Q'],data['C'],data['R'],cfg,guard))
        post=dict(G=posterior['arrays']['G'],H=posterior['arrays']['H'],info=posterior['info'])
    row=edge_response(data,ind,item,level,A,post,cfg,reused)
    return dict(completed=True,row=row)


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    cfg,digest,spec,name=job['config'],job['digest'],job['spec'],job['name']; started=time.perf_counter(); pools=[]
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38L',sample=False,metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
    control=cache/'logs'/(name+'_control.json'); status=cache/'logs'/(name+'_progress.json')
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:
                raise ResourceStop('Coordinator PID changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if (root/'GRACEFUL_STOP.json').exists():
            raise ResourceStop('User requested graceful stop')
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:
            raise ResourceStop('38L work-unit lifetime wall limit')
    def progress(message):
        atomic_json(dict(iteration=message),status); guard()
    try:
        pools=verify_threads()
        for p,sha in {**cfg['implementation_hashes'],**cfg['dependency_hashes']}.items():
            if file_hash(p)!=sha:
                raise ImplementationFailure('Frozen 38L source/dependency changed: '+p)
        case=spec['case']
        if spec['kind']=='POSTERIOR':
            result=posterior_job(root,digest,case,spec['regime'],cfg,guard,progress)
        elif spec['kind']=='READOUT':
            result=readout_job(root,digest,case,spec['regime'],cfg,guard,progress)
        elif spec['kind']=='INTERVENTION':
            result=intervention_job(root,digest,case,spec['item'],spec['level'],name,cfg,guard,progress)
        elif spec['kind']=='QUALIFY':
            checks=[]
            for regime in ('TTT','III','ITT'):
                value=posterior_job(root,digest,case,regime,cfg,guard,progress,'QUALIFICATION')
                checks.append(dict(regime=regime,replay=value.get('replay'),N_eff=value['moment_summary']['N_eff']))
            base=readout_job(root,digest,case,'TTT',cfg,guard,progress,'QUALIFICATION')
            value=readout_job(root,digest,case,'ITT',cfg,guard,progress,'QUALIFICATION')
            k,data,ind,retained,historical=inputs(root,digest,case)
            active=data['mask'] & ~np.eye(cfg['M_x'],dtype=bool)
            i,j=next(zip(*np.where(active)))
            item=dict(meta(case,'III','QUALIFICATION'),kind='MISSED',target=int(i),source=int(j),matched_missed_source=int(j))
            response_checks=[]
            for level,suffix in ((0.,'ZERO'),(.5,'HALF')):
                name_check='CHECK_RESPONSE_'+suffix
                checked=unit(root,digest,name_check,lambda level=level,name_check=name_check:intervention_job(root,digest,case,item,level,name_check,cfg,guard,progress))
                response_checks.append(dict(level=level,reused_III=checked['row']['reused_III_posterior'],finite_output=bool(np.isfinite(checked['row']['R_out']))))
            result=dict(completed=True,passed=True,checks=checks,native_dimensions=[cfg['M_x'],cfg['M_y']],
                new_E_steps=4,production_cases_promoted=0,parameter_feedback=False,response_checks=response_checks,
                secondary_targets=len(value['secondary_selection']),complete_decomposition=sorted(value['decomposed'])==['D0','D1','D2','D3'])
        else:
            raise ValueError('Unrecognized38L work unit')
        guard(); unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category=getattr(error,'category','RESOURCE_STOP' if isinstance(error,ResourceStop) else '38L_IMPLEMENTATION_FAILURE'),
            reason=str(error),exception=type(error).__name__)
        if hasattr(error,'diagnostics'):
            failure['solver_diagnostics']=error.diagnostics
        atomic_json(failure,cache/'logs'/(name+'_failure.json')); print('PBLK_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True); raise
    finally:
        monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])
