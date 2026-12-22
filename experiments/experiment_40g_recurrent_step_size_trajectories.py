"""40G recurrent trajectories, step size and retrospective anchor selection."""
import argparse
from contextlib import redirect_stderr,redirect_stdout
import json
import sys
import traceback
from src.stats.step40g_data import ROOT,CACHE,BASE,TRAJECTORIES,configuration,configuration_digest,verify,initialize,cases,key,unit,trials
from src.stats.step40g_execution import Executor
from src.stats.step40g_workflow import choices,source_state
from src.stats.step40g_reporting import calibrate,save
from src.ssm.trajectory40_diagnostics import relative
from experiments.experiment_40f_conditional_nuisance_anchor_selection import Progress as ParentProgress,folders
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_json,atomic_csv


class Progress(ParentProgress):
    def render(self):
        import shutil
        import time
        from src.utils.research_progress import duration
        with self.lock:
            width=shutil.get_terminal_size(fallback=(135,24)).columns-1
            filled=int(14*min(1,self.done/max(1,self.total)))
            line=f'40G [{"#"*filled}{"-"*(14-filled)}] {self.done}/{self.total} {self.task}{self.resources} | {duration(time.monotonic()-self.started)}'
            self.stream.write('\r'+line[:width].ljust(min(width,max(self.width,len(line)))))
            self.stream.flush()
            self.width=min(width,len(line))


def production(cfg,digest,new,executor,bar,stage):
    costs=[];results=[];manifest=[]
    def work(kind,item):
        name=kind+'_'+key(item)
        bar.set(name,len(costs))
        result,cost=executor.run(name,dict(kind=kind,item=item,meta=dict(item,kind=kind,unit=name)))
        costs.append(cost)
        atomic_csv(costs,ROOT/'runtime_summary.csv')
        return result
    dev=cases(cfg['development_seeds'],'DEV')
    pilot_item=next(i for i in dev if i['rho']==.95 and i['start']==0)
    pilot=work('GENERATE',pilot_item)
    baseline=source_state(ROOT,digest,pilot_item,BASE,50)
    panel=[]
    for path in TRAJECTORIES:
        st=source_state(ROOT,digest,pilot_item,path,50)
        panel.append(dict(path=path,sweep=50,relative_A_to_baseline=relative(st['param']['A'],baseline['param']['A']),
            E_calls=st['calls'],displacement=st['displacement'],recurrent_seconds=st['wall'],
            accepted_step_sizes=sorted({source_state(ROOT,digest,pilot_item,path,r)['step']['accepted_eta']
                                         for r in range(1,51)}),
            independent_refits=len([v for v in pilot['pool'].values() if v['path']==path])))
    atomic_csv(panel,ROOT/'pilot_trajectory_summary.csv')
    atomic_json(dict(measured_generation_wall_seconds=costs[0]['wall_seconds'],
        projected_generation_hours_at_pilot_rate=36*costs[0]['wall_seconds']/3600,
        estimate_excludes='held-out scoring, fresh C baseline fitting and final reports',
        candidate_grid=list(cfg['anchor_sweeps']),trajectories=list(TRAJECTORIES)),ROOT/'pilot_resource_projection.json')
    if stage==2:
        return 'PILOT_COMPLETE'
    settings=None
    for scope,items in [('DEV',dev),('CONF',cases(new,'CONF'))]:
        generated=[pilot if item==pilot_item else work('GENERATE',item) for item in items]
        freeze=dict(configuration_digest=digest,saturation=settings,
                    choices={key(item):choices(g['pool'],settings) for item,g in zip(items,generated)})
        if unit(ROOT,digest,scope+'_FREEZE',lambda:freeze)!=freeze:
            raise ValueError(f'40G {scope} choices changed after freeze')
        atomic_json(freeze,ROOT/(scope.lower()+'_selection_freeze.json'))
        evaluated=[work('EVAL',item) for item in items]
        results.extend(evaluated)
        for item in items:
            if item['start']==0:
                for role in ('train','validation','test'):
                    manifest.extend(dict(r['manifest'],scope=scope) for r in trials(ROOT,cfg,digest,item,role))
        atomic_csv(manifest,ROOT/'dataset_manifest.csv')
        if scope=='DEV':
            calibrated=unit(ROOT,digest,'SATURATION_FREEZE',lambda:calibrate(cfg,generated,evaluated))
            settings=calibrated['settings']
            atomic_json(dict(calibrated,configuration_digest=digest),ROOT/'saturation_freeze.json')
            save(ROOT,digest,cfg,results,settings,False)
            if stage==3:
                return 'DEVELOPMENT_COMPLETE'
    save(ROOT,digest,cfg,results,settings,True)
    return 'COMPLETED'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(1,2,3,4),default=4,
                        help='1 preflight, 2 pilot, 3 development, 4 confirmation')
    parser.add_argument('--workers',type=int,choices=(1,),default=1)
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args()
    if args.request_stop:
        atomic_json(dict(reason='User requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        return
    folders(ROOT)
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs/execution.log').open('a',encoding='utf8') as log:
        (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
        digest=None
        try:
            print('40G verifying sources and completed 40F results',flush=True)
            cfg=configuration();verify(cfg);digest=configuration_digest(cfg)
            config=ROOT/'experiment_config.json'
            if config.exists() and json.loads(config.read_text())!=cfg:
                raise ValueError('40G frozen configuration changed')
            if (ROOT/'_COMPLETED.json').exists():
                print('40G already completed.')
                return
            atomic_json(cfg,config)
            fresh=initialize(ROOT,cfg,digest)
            draft=ROOT/'_checks'/digest[:12];folders(draft)
            signature=configuration_digest(dict(parent=digest,role='PREFLIGHT'))
            for name in ('STARTS','NETWORKS'):
                unit(draft,signature,name,lambda:unit(ROOT,digest,name))
            with redirect_stdout(log),redirect_stderr(log),Progress(draft,1,sys.__stderr__) as bar:
                executor=Executor(draft,draft/'_cache',cfg,signature,'40G_PREFLIGHT',1,bar)
                try:
                    result,_=executor.run('PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
                finally:
                    executor.close()
            atomic_json(dict(result,configuration_digest=digest),ROOT/'preflight_validation.json')
            print(f'40G PREFLIGHT READY | confirmation seeds {fresh["seeds"]}',flush=True)
            status='READY_TO_RUN'
            if args.through_stage>1:
                total={2:1,3:36,4:72}[args.through_stage]
                atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                with redirect_stdout(log),redirect_stderr(log),Progress(ROOT,total,sys.__stderr__) as bar:
                    executor=Executor(ROOT,CACHE,cfg,digest,'40G_TRAJECTORIES',1,bar)
                    try:
                        status=production(cfg,digest,fresh['seeds'],executor,bar,args.through_stage)
                    finally:
                        executor.close()
                verify(cfg)
                if status=='COMPLETED':
                    atomic_json(dict(configuration_digest=digest,execution_status=status),ROOT/'_COMPLETED.json')
            atomic_json(dict(execution_status=status,configuration_digest=digest),ROOT/'terminal_status.json')
        except BaseException as error:
            traceback.print_exc(file=log)
            status='GRACEFUL_STOPPED' if (ROOT/'GRACEFUL_STOP.json').exists() else getattr(error,'category','40G_IMPLEMENTATION_FAILURE')
            atomic_json(dict(execution_status=status,reason=str(error),configuration_digest=digest),ROOT/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
