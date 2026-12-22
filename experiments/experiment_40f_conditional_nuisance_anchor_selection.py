"""40F conditional-nuisance-refitted recurrent anchor selection."""
import argparse
from contextlib import redirect_stderr,redirect_stdout
import json
import sys
import traceback
from src.stats.anchor40f_data import ROOT,CACHE,cases,key,initialize,configuration,verify,configuration_digest,unit,trials
from src.stats.anchor40f_execution import Executor
from src.stats.anchor40f_reporting import save
from experiments.experiment_40e_observable_trajectory_stabilization import Progress as Progress40E
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_json,atomic_csv


class Progress(Progress40E):
    def __init__(self,root,total,stream):
        super().__init__(root,total,stream)
        self.task='40F initialization'

    def render(self):
        import shutil
        import time
        from src.utils.research_progress import duration
        with self.lock:
            width=shutil.get_terminal_size(fallback=(135,24)).columns-1
            filled=int(14*min(1,self.done/max(1,self.total)))
            line=f'40F [{"#"*filled}{"-"*(14-filled)}] {self.done}/{self.total} {self.task}{self.resources} | {duration(time.monotonic()-self.started)}'
            self.stream.write('\r'+line[:width].ljust(min(width,max(self.width,len(line)))))
            self.stream.flush()
            self.width=min(width,len(line))


def folders(root):
    for d in ('artifacts','checkpoints','logs','plots','resources','_cache/logs','_cache/resources'):
        (root/d).mkdir(parents=True,exist_ok=True)


def production(cfg,digest,new,executor,bar):
    selections=[];results=[];costs=[];manifest=[]
    fields=('C_VAL','FWL_VAL','FWL_REFIT_VAL')
    def work(kind,item):
        name=kind+'_'+key(item)
        bar.set(name,len(costs))
        result,cost=executor.run(name,dict(kind=kind,item=item,meta=dict(item,kind=kind,unit=name)))
        costs.append(cost)
        atomic_csv(costs,ROOT/'runtime_summary.csv')
        return result
    for scope,seeds in [('DEV',cfg['development_seeds']),('CONF',new)]:
        panel=cases(seeds,scope)
        selected=[(item,work('SELECT',item)) for item in panel]
        freeze=dict(configuration_digest=digest,rule=cfg['anchor_selection'],
                    choices={key(item):{k:r[k] for k in fields} for item,r in selected})
        if unit(ROOT,digest,scope+'_FREEZE',lambda:freeze)!=freeze:
            raise ValueError(f'40F {scope} choices changed after freeze')
        atomic_json(freeze,ROOT/(scope.lower()+'_selection_freeze.json'))
        selections.extend(selected)
        results.extend(work('EVAL',item) for item in panel)
        for item in panel:
            if item['start']==0:
                for role in ('train','validation','test'):
                    manifest.extend(dict(t['manifest'],scope=scope,lineage='40E' if scope=='DEV' else 'NEW_40F')
                                    for t in trials(ROOT,cfg,digest,item,role))
        atomic_csv(manifest,ROOT/'dataset_manifest.csv')
        if scope=='DEV':
            atomic_csv([r for x in results for r in x['anchors']],ROOT/'development_anchor_metrics.csv')
    bar.set('Writing evaluation tables and plots',len(costs))
    return save(ROOT,results,selections,cfg)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(1,2),default=2,help='1 preflight only, 2 full experiment')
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
            print('40F checking frozen sources and 40E archives',flush=True)
            cfg=configuration();verify(cfg);digest=configuration_digest(cfg)
            config_path=ROOT/'experiment_config.json'
            if config_path.exists() and json.loads(config_path.read_text())!=cfg:
                raise ValueError('40F frozen configuration changed')
            if (ROOT/'_COMPLETED.json').exists():
                print('40F already completed.')
                return
            atomic_json(cfg,config_path)
            fresh=initialize(ROOT,cfg,digest)
            draft=ROOT/'_checks'/digest[:12];folders(draft)
            pdigest=configuration_digest(dict(parent=digest,role='PREFLIGHT'))
            for name in ('STARTS','NETWORKS'):
                unit(draft,pdigest,name,lambda:unit(ROOT,digest,name))
            with redirect_stdout(log),redirect_stderr(log),Progress(draft,1,sys.__stderr__) as bar:
                executor=Executor(draft,draft/'_cache',cfg,pdigest,'40F_PREFLIGHT',1,bar)
                try:
                    result,_=executor.run('PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
                finally:
                    executor.close()
            atomic_json(dict(result,configuration_digest=digest),ROOT/'preflight_validation.json')
            print(f'40F PREFLIGHT READY | confirmation seeds {fresh["seeds"]}',flush=True)
            status='READY_TO_RUN'
            if args.through_stage==2:
                atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                with redirect_stdout(log),redirect_stderr(log),Progress(ROOT,72,sys.__stderr__) as bar:
                    executor=Executor(ROOT,CACHE,cfg,digest,'40F_ANCHOR_SELECTION',1,bar)
                    try:
                        decision=production(cfg,digest,fresh['seeds'],executor,bar)
                    finally:
                        executor.close()
                verify(cfg)
                status='COMPLETED'
                atomic_json(dict(configuration_digest=digest,decision=decision),ROOT/'_COMPLETED.json')
            atomic_json(dict(execution_status=status,configuration_digest=digest),ROOT/'terminal_status.json')
        except BaseException as error:
            traceback.print_exc(file=log)
            status='GRACEFUL_STOPPED' if (ROOT/'GRACEFUL_STOP.json').exists() else getattr(error,'category','40F_IMPLEMENTATION_FAILURE')
            atomic_json(dict(execution_status=status,reason=str(error),configuration_digest=digest),ROOT/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
