"""40E observable trajectory diagnostics and fixed-A stabilization."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import os
import sys
import traceback
from src.stats.trajectory40_data import ROOT,CACHE,DEV,configuration,verify_sources,snapshot,networks,historical,trials,configure
from src.stats.trajectory40_execution import Executor
from src.stats.trajectory40_fit import token
from src.stats.trajectory40_workflow import items
from src.stats.trajectory40_reporting import calibration, trajectory_tables, associations, decision, plots, final_report
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_csv,atomic_json,unit
from src.utils.scale84_progress import Scale84Progress


class Progress(Scale84Progress):
    def render(self):
        import shutil
        from src.utils.research_progress import duration
        import time
        with self.lock:
            width=shutil.get_terminal_size(fallback=(135,24)).columns-1
            filled=int(14*min(1,self.done/max(1,self.total)))
            line=f'40E [{"#"*filled}{"-"*(14-filled)}] {self.done}/{self.total} {self.task}{self.resources} | {duration(time.monotonic()-self.started)}'
            self.stream.write('\r'+line[:width].ljust(min(width,max(self.width,len(line)))))
            self.stream.flush()
            self.width=min(width,len(line))


def production(cfg,digest,executor,progress,pilot):
    fresh=unit(ROOT,digest,'NETWORKS')['seeds']
    dev=items(DEV,'DEV');confirm=items(fresh,'CONF')
    fits=[];runtime=[];done=0
    progress.total=2*(len(dev)+len(confirm))+18
    def work(kind,item):
        nonlocal done
        key=kind+'_'+token(item)
        progress.set(key,done)
        result,cost=executor.run(key,dict(kind=kind,item=item,meta=dict(unit=key,kind=kind,**item)))
        runtime.append(cost);done+=1
        atomic_csv(runtime,ROOT/'runtime_summary.csv')
        return result
    fits.extend(work('FIT',i) for i in dev)
    unit(ROOT,digest,'DEVELOPMENT_OBSERVABLE_FREEZE',lambda:{token(r['item']):r['rules'] for r in fits})
    dev_eval=[work('EVAL',i) for i in dev]
    dev_points=[r for value in dev_eval for r in value['points']]
    dev_regret=[r for value in dev_eval for r in value['regret']]
    def retrospective():
        tables=trajectory_tables(ROOT,digest,fits)
        a,b=associations(ROOT,tables,dev_points)
        atomic_csv(dev_points,ROOT/'development_recovery_trajectory.csv')
        return dict(scores=a,events=b)
    diagnosis=unit(ROOT,digest,'DEVELOPMENT_DIAGNOSIS',retrospective)
    freeze=unit(ROOT,digest,'SELECTOR_FREEZE',lambda:calibration(ROOT,cfg,digest,dev_eval))
    atomic_json(freeze,ROOT/'selector_freeze.json')
    new=[work('FIT',i) for i in confirm]
    fits.extend(new)
    choices={};refinement=[]
    for r in new:
        i=r['item']
        if i['arm']!='FWL':
            continue
        anchor=r['rules'][freeze['primary_selector']]['sweep']
        value=work('REFINE',dict(i,anchor=anchor))
        choices[token(i)]=dict(anchor=anchor,refinement=value['selected'])
        refinement.extend(dict(i,anchor=anchor,selected_row=row['sweep']==value['selected'],**row) for row in value['rows'])
    atomic_csv(refinement,ROOT/'frozen_A_refinement_metrics.csv')
    record=dict(choices=choices,configuration_digest=digest,primary_selector=freeze['primary_selector'],
        baselines={token(r['item']):r['baseline'] for r in new},
        candidate_choices={token(r['item']):r['rules'] for r in new})
    committed=unit(ROOT,digest,'CONFIRMATION_FREEZE',lambda:record)
    if committed!=record:
        raise ValueError('Confirmation choices differ from the existing freeze')
    atomic_json(committed,ROOT/'confirmation_freeze.json')
    conf_eval=[work('EVAL',i) for i in confirm]
    progress.set('Writing tables and plots',done)
    manifest=[]
    for scope,seeds,roles in [('DEV',DEV,('train','validation')),('CONF',fresh,('train','validation','test'))]:
        for seed in seeds:
            for rho in (0.,.95):
                for role in roles:
                    manifest.extend(dict(t['manifest'],scope=scope,origin='NEW_40E' if scope=='CONF' else 'ARCHIVED_40D')
                                    for t in trials(ROOT,cfg,digest,seed,rho,role))
    atomic_csv(manifest,ROOT/'dataset_manifest.csv')
    tables=trajectory_tables(ROOT,digest,fits)
    atomic_csv([r for value in conf_eval for r in value['points']],ROOT/'confirmation_recovery_trajectory.csv')
    scores,events=diagnosis['scores'],diagnosis['events']
    details,frame,regrets,diff=decision(ROOT,dev_eval,conf_eval,freeze,scores)
    plots(ROOT,tables,dev_points,dev_regret,frame,regrets,diff,scores,events,refinement,freeze)
    final_report(ROOT,details,freeze,pilot,frame)
    snapshot(cfg)
    return details


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(1,2),default=2,help='1 preflight only, 2 full workflow')
    parser.add_argument('--workers',type=int,choices=(1,),default=1)
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='User requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('40E stop requested. Repeat the original command to resume.')
        return
    for sub in ('artifacts','checkpoints','logs','plots','resources','_cache/logs','_cache/resources'):
        (ROOT/sub).mkdir(parents=True,exist_ok=True)
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs/execution.log').open('a',encoding='utf8') as log:
        (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
        status='PREFLIGHT';digest=None
        try:
            configure()
            cfg=configuration();verify_sources(cfg);snapshot(cfg)
            digest=configuration_digest(cfg)
            config_path=ROOT/'experiment_config.json'
            if config_path.exists() and json.loads(config_path.read_text())!=cfg:
                raise ValueError('40E configuration or source changed')
            if (ROOT/'_COMPLETED.json').exists():
                print('40E is already complete.')
                return
            atomic_json(cfg,config_path)
            starts=unit(ROOT,digest,'STARTS',lambda:historical('STARTS'))
            fresh=unit(ROOT,digest,'NETWORKS',lambda:networks(cfg))
            atomic_json(dict(seeds=fresh['seeds'],historical_inventory=fresh['audit']),ROOT/'network_seed_audit.json')
            platform_suffix='' if os.name=='nt' else '_linux'
            draft=ROOT/'_checks'/(digest[:12]+platform_suffix)
            pilot_digest=configuration_digest(dict(parent=digest,scope='PILOT'))
            for sub in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
                (draft/sub).mkdir(parents=True,exist_ok=True)
            unit(draft,pilot_digest,'STARTS',lambda:starts)
            unit(draft,pilot_digest,'NETWORKS',lambda:fresh)
            with redirect_stdout(log),redirect_stderr(log),Progress(ROOT,1,sys.__stderr__) as progress:
                progress.set('Representative C/FWL preflight')
                executor=Executor(draft,draft/'_cache',cfg,pilot_digest,'40E_PREFLIGHT',1,progress)
                try:
                    pilot,_=executor.run('PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
                finally:
                    executor.close()
                snapshot(cfg);verify_sources(cfg)
                atomic_json(dict(pilot,configuration_digest=digest,historical_inputs_unchanged=True,
                    isolated_output_root=str(ROOT)),ROOT/f'preflight_validation{platform_suffix}.json')
            status='READY_TO_RUN'
            print('40E OBSERVABLE TRAJECTORY STABILIZATION PREFLIGHT READY',flush=True)
            print(f"Projected serial fits and refinement (300/500 sweeps), hours: {pilot['projected_total_fit_hours']}",flush=True)
            if args.through_stage==2:
                status='RUNNING'
                atomic_json(dict(execution_status=status,configuration_digest=digest),ROOT/'terminal_status.json')
                with redirect_stdout(log),redirect_stderr(log),Progress(ROOT,1,sys.__stderr__) as progress:
                    executor=Executor(ROOT,CACHE,cfg,digest,'40E_TRAJECTORY',1,progress)
                    try:
                        details=production(cfg,digest,executor,progress,pilot)
                    finally:
                        executor.close()
                verify_sources(cfg)
                status='COMPLETED'
                atomic_json(dict(configuration_digest=digest,primary_decision=details['primary_decision']),ROOT/'_COMPLETED.json')
        except BaseException as error:
            traceback.print_exc(file=log)
            status='GRACEFUL_STOPPED' if (ROOT/'GRACEFUL_STOP.json').exists() else getattr(error,'category','40E_IMPLEMENTATION_FAILURE')
            atomic_json(dict(execution_status=status,reason=str(error),configuration_digest=digest),ROOT/'terminal_status.json')
            raise
        atomic_json(dict(execution_status=status,configuration_digest=digest),ROOT/'terminal_status.json')


if __name__=='__main__':
    main()
