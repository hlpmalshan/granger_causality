"""40H structured recurrent update control and controller qualification."""
import argparse
import copy
import json
import shutil
import sys
import time
from contextlib import redirect_stderr,redirect_stdout
import pandas as pd
from src.stats.structured40h_data import (ROOT,CACHE,NEW,FIXED,RESTRICTED,cases,key,configuration,
    configuration_digest,initialize,unit,atomic_json,trials)
import psutil
from src.stats.structured40h_work import select
from src.stats.structured40h_checks import METRICS
from src.stats.structured40h_execution import Executor,WorkFailure
from src.stats.structured40h_report import shortlist,learn,save
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv
from src.utils.research_progress import duration
from experiments.experiment_40f_conditional_nuisance_anchor_selection import Progress as ParentProgress,folders


class Progress(ParentProgress):
    def render(self):
        with self.lock:
            width=shutil.get_terminal_size(fallback=(145,24)).columns-1
            elapsed=time.monotonic()-self.started
            fill=int(14*min(1,self.done/max(1,self.total)))
            eta=duration(elapsed*(self.total-self.done)/self.done) if 0<self.done<self.total else 'estimating' if not self.done else '00:00'
            line=f'40H [{"#"*fill}{"-"*(14-fill)}] {self.done}/{self.total} {self.task} | {duration(elapsed)} | ETA {eta}'
            self.stream.write('\r'+line[:width].ljust(min(width,max(self.width,len(line)))))
            self.stream.flush();self.width=min(width,len(line))


def run(cfg,digest,new,args,bar):
    runtime=copy.deepcopy(cfg)
    physical=psutil.virtual_memory().total
    runtime['aggregate_RAM_limit_bytes']=min(cfg['aggregate_RAM_limit_bytes'],int(.70*physical),
        int(args.max_ram_gb*2**30) if args.max_ram_gb else physical)
    ex=Executor(ROOT,CACHE,runtime,digest,'40H',1,bar)
    ex.scientific_config=cfg
    ex.deadline=time.monotonic()+args.max_wall_hours*3600 if args.max_wall_hours else float('inf')
    dev=cases(cfg,cfg['development_seeds'],'DEV');conf=cases(cfg,new,'CONF')
    parent_cases=[v for v in dev if v['seed'] in cfg['development_seeds'][:2]]
    records=[]
    def task(kind,item=None,**extra):
        if time.monotonic()>=ex.deadline:
            raise WorkFailure('RESOURCE_STOP','Requested invocation wall budget reached')
        label=kind+('_'+key(item) if item else '')+extra.pop('suffix','')
        meta=dict(item or {},stage=kind,unit=label)
        saved,cost=ex.run(label,dict(kind=kind,item=item,meta=meta,**extra))
        records.append(cost);bar.set(label,len(records))
        return saved
    def stage(r):
        return unit(ROOT,digest,f'STAGE_{r}')
    def complete(r,value):
        unit(ROOT,digest,f'STAGE_{r}',lambda:value)
    begin=args.from_stage
    end=args.through_stage
    for r in range(begin):
        if not stage(r): raise ValueError(f'40H stage {r} must complete before stage {begin}')
    def diagnostics(items):
        return [unit(ROOT,digest,'DIAGNOSTICS_'+key(i)) for i in items]
    def results(items):
        return [unit(ROOT,digest,'SCORE_'+key(i)) for i in items]
    def score_stage(scope,items):
        # Budget limits defer the stage without changing the candidate grid.
        ceiling=(8 if scope=='DEV' else 18)*len(items)
        if args.max_refits is not None and args.max_refits<ceiling and not all(unit(ROOT,digest,'CAND_'+key(i)) for i in items):
            raise WorkFailure('RESOURCE_STOP',f'{scope} needs a budget of {ceiling} candidate refits before cache reuse')
        pool=[task('CAND',i)['pool'] for i in items]
        freeze=dict(configuration_digest=digest,choices={key(i):select(p) for i,p in zip(items,pool)})
        if unit(ROOT,digest,scope+'_SCORE_FREEZE',lambda:freeze)!=freeze:
            raise ValueError('Frozen 40H choices changed')
        atomic_json(freeze,ROOT/f'{scope.lower()}_observable_selection.json')
        for i in items: task('SCORE',i)
        manifest=[]
        for phase,panel in [('DEV',dev),('CONF',conf)]:
            if phase=='CONF' and scope!='CONF':continue
            for i in panel:
                if i['start']==0:
                    for role in ('train','validation','test'):
                        manifest.extend(dict(t['manifest'],scope=phase) for t in trials(ROOT,cfg,digest,i,role))
        atomic_csv(manifest,ROOT/'dataset_manifest.csv')
    try:
        if args.report_only:
            if not stage(0): raise ValueError('No qualified 40H results available')
        else:
            if args.smoke:
                atomic_json(task('SMOKE'),ROOT/'smoke_validation.json')
                return 'SMOKE_COMPLETE'
            if begin<=0<=end and not stage(0):
                p=task('PREFLIGHT')
                atomic_json(dict(p,configuration_digest=digest,aggregate_RAM_limit_bytes=runtime['aggregate_RAM_limit_bytes']),
                            ROOT/'preflight_validation.json')
                atomic_csv(p['scalar'],ROOT/'scalar_equivalence_summary.csv')
                atomic_csv(p['checks'],ROOT/'structured_update_unit_tests.csv')
                scalar,scores=p['scalar_sweep_seconds'],p['per_sweep_predictive_seconds']
                refit_seconds=p['nuisance_seconds']
                atomic_csv([dict(stage=r,estimated_hours=seconds/3600,excludes='reporting, archive I/O, resource stops') for r,seconds in [
                    (1,3600*(scalar+scores)),(2,96*refit_seconds),(3,540*scalar),
                    (4,12*((250+120)*(scalar+scores)+18*refit_seconds+300*scalar))]],ROOT/'resource_projection.csv')
                complete(0,dict(passed=True))
            if begin<=1<=end and not stage(1):
                for i in dev:
                    paths=task('SCREEN',i)['paths'];task('DIAGNOSTICS',i,arms=paths)
                rows=pd.DataFrame([r for v in diagnostics(dev) for r in v['trajectory']])
                freeze=shortlist(rows)
                unit(ROOT,digest,'DESIGN_FREEZE',lambda:freeze)
                atomic_json(freeze,ROOT/'development_shortlist.json')
                atomic_json(dict(configuration_digest=digest,anchors=freeze['anchors'],selection='development recovery ranking'),
                            ROOT/'development_anchor_freeze.json')
                complete(1,dict(cases=len(dev)))
            if begin<=2<=end and not stage(2):
                score_stage('DEV',dev);complete(2,dict(cases=len(dev)))
            if begin<=3<=end and not stage(3):
                for i in parent_cases:task('BRANCH',i)
                complete(3,dict(parent_cases=len(parent_cases)))
            if begin<=4<=end and not stage(4):
                design=unit(ROOT,digest,'DESIGN_FREEZE')
                frozen=dict(configuration_digest=digest,network_seeds=new,initialization_seeds=[0,101],
                    conditions=[0.,.95],trial_master_seed=cfg['trial_master_seed'],cases=conf,
                    anchors=design['anchors'],scalar_anchors=RESTRICTED,thresholds=cfg['decisions'],
                    spectral_margin=cfg['spectral_margin'],maximum_refits_per_case=18,
                    selection='Mean post-refinement validation, paired block one-SE, or minimum displacement; frozen before test')
                if unit(ROOT,digest,'CONFIRMATION_DESIGN',lambda:frozen)!=frozen:
                    raise ValueError('Confirmation design differs from frozen record')
                atomic_json(frozen,ROOT/'confirmation_freeze.json')
                for i in conf:task('SCREEN',i)
                score_stage('CONF',conf)
                for i in conf:task('DIAGNOSTICS',i,arms=FIXED+tuple(design['anchors']))
                complete(4,dict(cases=len(conf)))
            if begin<=5<=end and not stage(5):
                if not stage(3):raise ValueError('Stage 5 requires completed counterfactuals')
                complete(5,dict(rows=learn([unit(ROOT,digest,'BRANCH_'+key(i)) for i in parent_cases],diagnostics(dev))))
            if args.run_proximal_pilot and not stage('PM'):
                try:
                    qualification=task('METRIC_CHECK',parent_cases[-1])
                    rows=[]
                    for i in parent_cases:
                        paths=task('SCREEN',i,arms=tuple(METRICS),suffix='_PM')['paths']
                        v=task('DIAGNOSTICS',i,arms=tuple(METRICS),suffix='_PM')
                        rows.extend(v['trajectory'])
                    complete('PM',dict(qualification=qualification,rows=rows))
                except WorkFailure as error:
                    atomic_json(dict(status='DEFERRED',reason=str(error)),ROOT/'proximal_pilot_status.json')
            if args.run_nlgc_pilot and not stage(6):
                probes=[]
                for m in (20,40,84):
                    try:
                        probes.append(task('SCALE',dimension=m,suffix=f'_{m}'))
                    except WorkFailure as error:
                        probes.append(dict(sources=m,status='RESOURCE_OR_NUMERICAL_LIMIT',reason=str(error)));break
                complete(6,dict(probes=probes))
                atomic_json(dict(probes=probes,scope='Engineering VAR timing; no NLGC benchmark equivalence claimed'),ROOT/'nlgc_scale_decision.json')
                for n in ('component_runtime','memory_scaling','numerical_equivalence'):
                    atomic_csv(probes,ROOT/f'nlgc_{n}.csv')
        stages=[r for r in range(7) if stage(r)]
        if any(r>=1 for r in stages):
            tracks=[r for r in diagnostics(dev+conf) if r is not None]
            scored=[r for r in results(dev+conf) if r is not None]
            branches=[b for i in parent_cases if (b:=unit(ROOT,digest,'BRANCH_'+key(i))) is not None]
            save(ROOT,cfg,tracks,scored,branches,stages,(stage(5) or {}).get('rows'),
                 (stage('PM') or {}).get('rows'),(stage(6) or {}).get('probes'))
        if all(r in stages for r in range(6)):
            atomic_json(dict(configuration_digest=digest,mandatory_stages=stages),ROOT/'_COMPLETED.json')
            return 'COMPLETED'
        return f'STAGE_{max(stages)}_COMPLETE' if stages else 'PREPARED'
    finally:
        ex.close()
        all_cost=[]
        for p in (ROOT/'logs').glob('*_cost.json'):
            all_cost.append(json.loads(p.read_text()))
        if all_cost:atomic_csv(all_cost,ROOT/'runtime_summary.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=range(7),default=0)
    parser.add_argument('--from-stage',type=int,choices=range(7),default=0)
    parser.add_argument('--workers',type=int,choices=[1],default=1)
    for flag in ('resume','preflight-only','report-only','dry-run','run-proximal-pilot','run-nlgc-pilot','request-stop','smoke'):
        parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--max-wall-hours',type=float)
    parser.add_argument('--max-ram-gb',type=float)
    parser.add_argument('--max-refits',type=int)
    args=parser.parse_args()
    if args.preflight_only:args.from_stage=args.through_stage=0
    if args.from_stage>args.through_stage and not args.report_only:parser.error('--from-stage exceeds --through-stage')
    if any(x is not None and x<=0 for x in (args.max_wall_hours,args.max_ram_gb,args.max_refits)):parser.error('Limits must be positive')
    if args.request_stop:
        atomic_json(dict(reason='User requested graceful stop'),ROOT/'GRACEFUL_STOP.json');return
    print('40H verifying 40G compatibility and scientific configuration',flush=True)
    cfg=configuration();digest=configuration_digest(cfg)
    if args.dry_run:
        print(json.dumps(dict(configuration_digest=digest,development_cases=12,confirmation_cases=12,
            stages={'0':'preflight','1':'screening','2':'development refits','3':'counterfactuals',
                    '4':'confirmation','5':'offline learning','6':'optional scale engineering'},
            new_refit_ceiling=312),indent=2));return
    folders(ROOT)
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs/execution.log').open('a',encoding='utf8') as log:
        (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
        path=ROOT/'experiment_config.json'
        if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('40H frozen configuration changed')
        atomic_json(cfg,path)
        atomic_json(dict(configuration_digest=digest,files=cfg['own_hashes']),ROOT/'implementation_manifest.json')
        atomic_json(dict(configuration_digest=digest,source_digest=cfg['parent40g'],files=cfg['source40g']),ROOT/'source_compatibility_manifest.json')
        fresh=initialize(ROOT,cfg,digest)
        atomic_json(dict(seeds=fresh['seeds'],historical_used=fresh['historical_used']),ROOT/'seed_audit.json')
        try:
            atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
            with redirect_stdout(log),redirect_stderr(log),Progress(ROOT,1 if args.smoke else 125,sys.__stderr__) as bar:
                status=run(cfg,digest,fresh['seeds'],args,bar)
            atomic_json(dict(execution_status=status,configuration_digest=digest),ROOT/'terminal_status.json')
            print(f'40H {status}',flush=True)
        except KeyboardInterrupt:
            atomic_json(dict(execution_status='GRACEFUL_STOPPED',configuration_digest=digest),ROOT/'terminal_status.json')
            raise
        except Exception as e:
            atomic_json(dict(execution_status=getattr(e,'category','FAILED'),reason=str(e),configuration_digest=digest),
                        ROOT/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
