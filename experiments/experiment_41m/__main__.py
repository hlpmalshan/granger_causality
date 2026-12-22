"""Execute the gated 41M shared-evidence and local Full VB comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
from time import monotonic
from traceback import format_exc

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41l import __main__ as previous
from experiments.experiment_41m import reporting as report
from src.stats import shared_relevance41m as s
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41m_shared_structural_evidence')
STAGES=('validation','smoke','context','structure','downstream','confirmation','report')
SEEDS=(370200,370201,370202)
ID=['seed','rho','nuisance']


def configuration(out):
    config,items=previous.configuration(out)
    source=s.j.g.A.native(previous.ROOT)
    if out==source.resolve() or source.resolve() in out.parents:
        raise ValueError('41M requires a new results directory.')
    frozen=json.loads((source/'experiment_config.json').read_text())
    digest=s.j.g.A.configuration_digest(frozen)
    status=json.loads((source/'terminal_status.json').read_text())
    if config!=frozen or status!=dict(status='COMPLETED',stage='report',digest=digest):
        raise ValueError('The frozen 41L run must be complete and match its implementation.')
    files=('src/stats/shared_relevance41m.py','experiments/experiment_41m/__init__.py',
           'experiments/experiment_41m/__main__.py','experiments/experiment_41m/reporting.py')
    inputs=[source/n for n in ('experiment_config.json','decision_details.json','terminal_status.json')]
    inputs.extend(source/'artifacts'/(s.j.tag(item,'estimated')+'_P-INIT_EVIDENCE.sha256.json') for item in items)
    return dict(config,parent_l=digest,source_l=str(source),trial_seed=411350,confirmation_seeds=list(SEEDS),
                scenarios=list(s.SCENARIOS),pooled_design='S0 K2/K5 all; dynamic K5 pilot',
                code={**config['code'],**{p:s.j.g.A.file_hash(Path(p)) for p in files}},
                historical_hashes={**config['historical_hashes'],**{str(p):s.j.g.A.file_hash(p) for p in inputs}}),items


def local(config,item):
    archive=s.j.i41.required(Path(config['source_l']),config['parent_l'],
                              s.j.tag(item,'estimated')+'_P-INIT_EVIDENCE')
    mature=s.k.historical(config,item,'estimated','UNIFORM-600')['arrays']['a']
    return dict(MAG=archive['scores']['MAG'],UQ=archive['scores']['UQ-NORM'],
                **{'MATURE-MAG':np.linalg.norm(s.j.groups(mature),axis=-1)[s.OFF]})


def validate(root,config,items):
    checks,manifest=[],[]
    for item in items:
        data=s.j.h.bundle(config,item)
        scores=local(config,item)
        archived=s.k.saved_scores(config,item,'estimated')['MAG'][4][s.OFF]
        np.testing.assert_array_equal(scores['MAG'],archived)
        model,_,post=s.l.references(root,config,item,'estimated',data)
        _,a,cov=post['P-INIT']
        uq,_,_=s.l.uncertainty_norm(a,cov)
        np.testing.assert_allclose(uq[s.OFF],scores['UQ'],rtol=2e-8,atol=1e-8)
        for arch in ('BINARY','TAPER'):
            spec=previous.baseline(config,item,'estimated',f'MAG-{arch}-B20-L300')[1]
            np.testing.assert_array_equal(s.allocate(scores['MAG'],20,arch,'audit')['map'],spec['map'])
        hashes=[]
        for i,t in enumerate(data['trials']):
            record=t['manifest']
            for key in ('y','u','input_prehistory'):
                np.testing.assert_equal(s.j.array_hash(t['data'][key]),record[key+'_sha256'])
            hashes.append(record['y_sha256'])
            manifest.append(dict(record,role_41M='target' if i==0 else 'heldout' if i==6 else 'context',
                                 target_A_start_sha256=s.j.array_hash(data['param']['A']) if i==0 else None))
        assert len(set(hashes))==7
        checks.append(dict(item,status='PASS',check='Local MAG/UQ, 41K map equivalence, trial and initialization identities'))
    atomic_csv(manifest,root/'dataset_manifest.csv')
    atomic_csv(checks,root/'numerical_validation.csv')


def contexts(root,digest,config,items,workers,smoke=False):
    tasks=[(item,scenario) for item in items for scenario in (('S0',) if smoke else s.SCENARIOS)]
    entries=[]
    with ProcessPoolExecutor(max_workers=min(workers,len(tasks))) as executor:
        futures={executor.submit(s.context_unit,root,digest,config,item,scenario,smoke):(item,scenario)
                 for item,scenario in tasks}
        for future in as_completed(futures):
            item,scenario=futures[future]
            try:
                future.result()
                entries.append(dict(item,scenario=scenario,status='COMPLETED'))
            except Exception as exc:
                entries.append(dict(item,scenario=scenario,status='FAILED',error=repr(exc),traceback=format_exc()))
            atomic_csv(entries,root/'context'/'run_manifest.csv')
            print(f'41M context {len(entries)}/{len(tasks)} completed',flush=True)
    if any(r['status']=='FAILED' for r in entries):
        raise RuntimeError('A context fit failed. See context/run_manifest.csv.')


def audit(root,digest,config,items,smoke=False):
    audits,trials,dependencies,diagnostics,networks=[],[],[],[],[]
    scenarios=('S0',) if smoke else s.SCENARIOS
    for scenario in scenarios:
        records=[s.j.i41.required(root,digest,f'{s.j.g.label(item)}_{scenario}_EVIDENCE') for item in items]
        for i,(item,context) in enumerate(zip(items,records)):
            data=s.j.h.bundle(config,item)
            other=records[(i+2)%len(records)]
            start=monotonic()
            result=unit(root,digest,f'{s.j.g.label(item)}_{scenario}_STRUCTURE',
                        lambda:s.evaluate(data,item,local(config,item),context,other))
            audits.append(result)
            networks.extend(context['network'])
            for j,manifest in enumerate(context['trials']):
                trials.append(dict(item,scenario=scenario,**{a:b for a,b in manifest.items() if a not in item}))
                if j<len(context['early']):
                    early=context['early'][j]
                    dependencies.append(dict(item,scenario=scenario,trial=j+2,estimator='SEPARATE',target_used=False,
                                             heldout_used=False,training_y_sha256=manifest['y_sha256'],
                                             initializer_sha256=s.j.array_hash(early['param']['A']),
                                             B_sha256=s.j.array_hash(early['param']['Theta']),Q_sha256=s.j.array_hash(early['param']['Q'])))
                    diagnostics.append(dict(item,scenario=scenario,trial=j+2,method='SEPARATE',seconds=early['seconds']))
            for n,pooled in context['pooled'].items():
                dependencies.append(dict(item,scenario=scenario,estimator='POOLED',K_context=n,target_used=False,
                                         heldout_used=False,training_y_sha256='|'.join(t['y_sha256'] for t in context['trials'][:n]),
                                         initializer_sha256=s.j.array_hash(context['early'][0]['param']['A'])))
                diagnostics.append(dict(item,scenario=scenario,K_context=n,method='POOLED',seconds=pooled['seconds'],
                                        iteration=pooled['iteration'],termination=pooled['termination']))
            diagnostics.append(dict(item,scenario=scenario,method='FUSION_AND_ALLOCATION',seconds=monotonic()-start))
    for key,value in [('context_trial_manifest',trials),('context_data_dependency_manifest',dependencies),
                      ('context_estimation_diagnostics',diagnostics),('dynamic_scenario_manifest',networks),
                      ('generated_network_validation',networks)]:
        atomic_csv(value,root/f'{key}.csv')
    return report.structure(root,audits)


def decisions(root):
    return json.loads((root/'structural_selection.json').read_text())


def terminal_row(item,spec,case,name=None,**more):
    return dict(case['recovery'][0],**dict(item,nuisance='estimated',method=name or spec['method'],
                family=spec['family'],reference=spec['reference'],D=spec['D'],**more))


def saved(root,digest,job):
    return s.j.i41.required(root,digest,s.k.run_key(*job[:3])+'_DONE')


def downstream(root,digest,config,items,workers):
    selected=decisions(root)
    if not selected:
        atomic_json([],root/'confirmation_selection.json')
        return
    jobs,controls,reference,fixed,known=[],[],[],[],[]
    target_hashes=[]
    for item in items:
        data=s.j.h.bundle(config,item)
        target_hashes.append(dict(item,target_y_sha256=data['trials'][0]['manifest']['y_sha256'],
                                  target_A_sha256=s.j.array_hash(data['param']['A']),
                                  Q_sha256=s.j.array_hash(data['param']['Q']),B_sha256=s.j.array_hash(data['param']['Theta'])))
        _,_,contexts=s.l.references(root,config,item,'estimated',data)
        names=('UNIFORM-100','UNIFORM-300','UNIFORM-600','ORACLE-100-600','ORACLE-300-600',
               'MAG-BINARY-B20-L300','MAG-TAPER-B20-L300','MEAN-D6000','MAG-BINARY-B10-L300')
        references=[(name,*previous.baseline(config,item,'estimated',name)) for name in names]
        specs=[spec for _,_,spec in references]
        for label,case,spec in references:
            reference.append(terminal_row(item,spec,case,label,estimation_scope='target-only'))
        for choice in selected:
            name=choice['name']
            evidence=s.j.i41.required(root,digest,f'{s.j.g.label(item)}_{choice["scenario"]}_STRUCTURE')
            original=evidence['maps'][choice['scenario'],choice['K_context'],choice['method'],choice['architecture']]
            spec=dict(original,method=name,scenario=choice['scenario'])
            jobs.append((item,'estimated',spec,config['budget']))
            specs.append(spec)
            if choice['K_context'] in (2,5):
                dynamic=s.j.i41.required(root,digest,f'{s.j.g.label(item)}_S2-04_STRUCTURE')
                key=('S2-04',choice['K_context'],choice['method'],choice['architecture'])
                if key in dynamic['maps']:
                    drift=dict(dynamic['maps'][key],method=name+'-S2-04',scenario='S2-04')
                    jobs.append((item,'estimated',drift,config['budget']))
                    specs.append(drift)
            if 'UQ' in choice['method']:
                specs.append(s.allocate(local(config,item)['UQ'],20,choice['architecture'],'LOCAL-UQ-'+choice['architecture']))
        early=s.j.Fit(config,data,'estimated',specs[2])
        reference.append(terminal_row(item,specs[2],{'recovery':[dict(early.recovery(np.hstack(data['param']['A'])),
                      termination='ARCHIVED_INITIAL',iteration=0)]},'40H-sweep10',estimation_scope='target-only'))
        for n in (3,6):
            archive=s.j.i41.required(s.j.SOURCE,config['parent_i'],s.j.i41.key(item,'estimated',n,600)+'_DONE')
            reference.append(terminal_row(item,specs[2],archive,f'TARGET-PLUS-CONTEXT-K{n}',estimation_scope='pooled-coefficients'))
        def calculate():
            rows,ks=[],[]
            for spec in specs:
                model=s.j.Fit(config,data,'estimated',spec)
                meta=dict(item,nuisance='estimated',method=spec['method'],family=spec['family'],D=spec['D'],
                          reference=spec['reference'],termination='CONVERGED')
                for label,(moments,_,_) in contexts.items():
                    a,cov,_=s.j.vb.update(moments,model.b,model.q,model.prior)
                    rows.append(dict(meta,posterior=label,**model.recovery(a),
                                     posterior_trace=np.trace(cov,axis1=1,axis2=2).sum()))
                if item['seed']==370121:
                    a,_,_,n=s.j.g.known(model.trials,model.b,model.q,model.prior,5,20)
                    assert n==995
                    ks.append(dict(meta,transitions=n,**model.recovery(a)))
            return rows,ks
        a,b=unit(root,digest,s.j.tag(item,'estimated')+'_M_FIXED',calculate)
        fixed.extend(a)
        known.extend(b)
    atomic_csv(fixed,root/'fixed_posterior_recovery.csv')
    atomic_csv(target_hashes,root/'target_inputs_verification.csv')
    atomic_json(previous.prior.freeze_tasks(jobs),root/'target_task_manifest.json')
    previous.prior.dispatch(root,digest,config,'downstream/local',jobs,workers)
    adaptive=[]
    for job in jobs:
        item,_,spec,_=job
        data=s.j.h.bundle(config,item)
        fit=s.j.Fit(config,data,'estimated',spec)
        end=saved(root,digest,job)
        if item['seed']==370121:
            stats=end['window_moments']
            assert stats['N_eff']==995
            a,_,_=s.j.vb.update({'stats':stats},fit.b,fit.q,fit.prior)
            known.append(dict(item,nuisance='estimated',method=spec['method'],transitions=995,
                              inference='Latent common-window update',**fit.recovery(a)))
        scenario=spec['scenario']
        past=s.j.i41.required(root,digest,f'{s.j.g.label(item)}_{scenario}_EVIDENCE')['mask']
        truth=data['truth']['mask']&s.OFF
        estimate=end['arrays']['a']
        gc=end['arrays']['GC']
        arr=s.j.vb.unpack(estimate,5)
        for label,mask in (('persistent',truth&past),('emerging',truth&~past),('obsolete',past&~truth)):
            if mask.any():
                adaptive.append(dict(item,method=spec['method'],scenario=scenario,group=label,count=int(mask.sum()),
                                     A_RMSE=np.sqrt(np.mean((arr[:,mask]-data['truth']['A'][:,mask])**2)),
                                     coefficient_energy=np.sum(arr[:,mask]**2),relief=np.sum(600-spec['map'][mask]),
                                     GC_RMSE=np.sqrt(np.mean((gc[:,mask]-data['true_gc'][:,mask])**2)) if gc is not None else np.nan,
                                     GC_energy=np.sum(gc[:,mask]**2) if gc is not None else np.nan))
    atomic_csv(known,root/'known_state_comparison.csv')
    atomic_csv(adaptive,root/'adaptive_recovery_summary.csv')
    terminal=reference+[terminal_row(item,spec,saved(root,digest,job),estimation_scope='shared-prior-local')
                        for job in jobs for item,_,spec,_ in [job]]
    eligible,_=report.recovery_gate(pd.DataFrame(terminal),selected,matched=False)
    for job in jobs:
        item,nuisance,spec,budget=job
        if spec['method'] not in eligible:
            continue
        shuffled=list(s.j.controls_for(spec,[411370,item['seed'],round(item['rho']*100)],1))[1]
        row=spec['map'].copy()
        for i,mask in enumerate(s.OFF):
            row[i,mask]=row[i,mask].mean()
        controls.extend((item,nuisance,s.k.registered_spec(name,array,family,300,budget=20,reference=spec['method']),budget)
                        for name,array,family in ((shuffled['method'],shuffled['map'],'shuffle'),
                                                  ('ROW-MEAN-'+spec['method'],row,'row_mean')))
    previous.prior.dispatch(root,digest,config,'downstream/controls',controls,workers)
    terminal.extend(terminal_row(item,spec,saved(root,digest,job),estimation_scope='target-only-control')
                    for job in controls for item,_,spec,_ in [job])
    report.recovery(root,pd.DataFrame(terminal),fixed,selected,jobs+controls,
                    lambda job:saved(root,digest,job))


def confirm(root,digest,config,archived,workers):
    if not (root/'confirmation_selection.json').exists():
        return
    chosen=json.loads((root/'confirmation_selection.json').read_text())
    if not chosen:
        return
    history=previous.prior.parent.h40.legacy.network_inventory()
    used={seed for name,seeds in history.items() if name!=root.name for seed in seeds}
    if used.intersection(SEEDS):
        raise ValueError('Registered confirmation seeds overlap historical results.')
    items=[dict(seed=seed,rho=rho,kind='new',stage='confirmation') for seed in SEEDS for rho in (0.,.95)]
    jobs,records=[],{}
    for item in items:
        key=s.j.g.label(item)
        def generate():
            data=previous.prior.parent.data_for_confirmation(root,digest,config,archived,item)
            for i in range(1,6):
                t=s.j.g.sim_trial(data['truth'],config['initializer'],item,i+1,411377)
                o=s.j.g.A.observed_inputs(t['data'])
                t.update(observed=o,phi=s.j.g.A.features(o))
                t['manifest']['y_sha256']=s.j.array_hash(o['y'])
                data['trials'][i]=t
            return data
        unit(root,digest,key+'_DATA',generate)
        for choice in chosen:
            scenario=choice['scenario']
            records[key,scenario]=unit(root,digest,f'{key}_{scenario}_CONFIRM_EVIDENCE',
                       lambda:s.context_job(root,digest,config,item,scenario,prospective=True))
    for item in items:
        data=s.j.load_data(root,digest,config,item)
        initial=s.j.Fit(config,data,'estimated',s.k.registered_spec('UNIFORM-600',s.j.uniform(20,600),'uniform',300)).initial()
        uq,_,_=s.l.uncertainty_norm(initial['a'],initial['cov'])
        loc=dict(MAG=np.linalg.norm(s.j.groups(initial['a']),axis=-1)[s.OFF],UQ=uq[s.OFF])
        specs=[s.k.registered_spec(f'UNIFORM-{c}',s.j.uniform(20,c),'uniform',300) for c in (300,600)]
        for choice in chosen:
            scenario=choice['scenario']
            ctx=records[s.j.g.label(item),scenario]
            scores,_=s.evidence(loc,ctx,choice['K_context'],ctx,item,scenario)
            if choice['method'] in scores:
                specs.append(s.allocate(scores[choice['method']],20,choice['architecture'],choice['name']))
            specs.append(s.allocate(loc['MAG'],20,choice['architecture'],f'MAG-{choice["architecture"]}-B20-L300'))
        jobs.extend((item,'estimated',spec,config['budget']) for spec in {x['method']:x for x in specs}.values())
    previous.prior.dispatch(root,digest,config,'confirmation/fits',jobs,workers)
    table=pd.DataFrame([terminal_row(item,spec,saved(root,digest,job)) for job in jobs for item,_,spec,_ in [job]])
    atomic_csv(table,root/'confirmation_results.csv')
    _,criteria=report.recovery_gate(table,chosen,matched=False)
    atomic_csv(criteria,root/'confirmation_gate_results.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--through-stage',choices=STAGES,default='report')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive.')
    config,items=configuration(args.results_dir.resolve())
    digest=s.j.g.A.configuration_digest(config)
    root=s.j.g.A.native(args.results_dir)
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,psutil.cpu_count(logical=False) or 1,max(1,int(psutil.virtual_memory().available/2**30-1.5)))
    stages=STAGES[:STAGES.index(args.through_stage)+1]
    if args.through_stage!='smoke':
        stages=tuple(x for x in stages if x!='smoke')
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())!=config:
                parser.error('Resume requires --resume and the frozen 41M configuration.')
        else:
            atomic_json(config,manifest)
        atomic_json(config['code'],root/'implementation_manifest.json')
        atomic_json(config['historical_hashes'],root/'historical_input_hashes.json')
        atomic_json(dict(workers=workers,inner_threads=1,available_disk_GiB=shutil.disk_usage(root).free/2**30,
                         context_jobs=30,individual_initializations=150,pooled_fits=20,max_local_recipes=2),root/'resource_plan.json')
        try:
            for stage in stages:
                marker=root/stage/'_COMPLETED.json'
                if marker.exists():
                    if json.loads(marker.read_text())['digest']!=digest:
                        raise ValueError(f'Stage digest mismatch for {stage}.')
                    continue
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                began=monotonic()
                if stage=='validation':
                    validate(root,config,items)
                elif stage=='smoke':
                    work=root/'smoke'/'work'
                    contexts(work,digest,config,items[:1],workers,smoke=True)
                    audit(work,digest,config,items[:1],smoke=True)
                    report.finish(work)
                elif stage=='context':
                    contexts(root,digest,config,items,workers)
                elif stage=='structure':
                    audit(root,digest,config,items)
                elif stage=='downstream':
                    downstream(root,digest,config,items,workers)
                elif stage=='confirmation':
                    confirm(root,digest,config,items,workers)
                elif stage=='report':
                    report.finish(root)
                    manifests=[pd.read_csv(p).assign(execution_stage=p.parent.name) for p in root.rglob('run_manifest.csv')
                               if p.parent!=root and root/'smoke' not in p.parents]
                    atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
                    current={name:s.j.g.A.file_hash(Path(name)) for name in config['historical_hashes']}
                    atomic_json(dict(unchanged=current==config['historical_hashes'],checked=len(current)),
                                root/'historical_noninterference.json')
                    if current!=config['historical_hashes']:
                        raise ValueError('Historical inputs changed.')
                atomic_json(dict(digest=digest,seconds=monotonic()-began),marker)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as exc:
            atomic_json(dict(status='FAILED',stage=stage,error=repr(exc),traceback=format_exc(),digest=digest),
                        root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
