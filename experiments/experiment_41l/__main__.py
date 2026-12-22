"""Run the 41L complementary relevance and false-negative rescue experiment."""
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

from experiments.experiment_41k import __main__ as prior
from experiments.experiment_41l import reporting
from src.stats import relevance41l as s
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41l_complementary_edge_relevance')
STAGES=('validation','smoke','evidence','rescue','fixed','full-vb','controls','confirmation','report')
NEW_SEEDS=(370197,370198,370199)
REFERENCES=('UNIFORM-100','UNIFORM-300','UNIFORM-600','ORACLE-300-600','ORACLE-100-600',
            'MAG-BINARY-B10-L300','MAG-TAPER-B10-L300','MAG-BINARY-B20-L300','MAG-TAPER-B20-L300',
            'MEAN-D6000','MAG-300-600','PATH-300-600','REPRO-300-600')


def configuration(root):
    parent_root=s.j.g.A.native(prior.ROOT)
    ancestors=(parent_root,s.k.SOURCE,s.j.SOURCE,s.j.h.SOURCE,s.j.i41.ARCHIVE,s.j.g.A.ROOT,prior.parent.h40.ROOT)
    if any(root==p.resolve() or p.resolve() in root.parents for p in ancestors):
        raise ValueError('41L results require a new directory outside the archives.')
    config,items=prior.configuration(parent_root.resolve().parent/'unused_41l')
    old=json.loads((parent_root/'experiment_config.json').read_text())
    if config!=old:
        raise ValueError('41K configuration or implementation differs from its saved run.')
    parent_digest=s.j.g.A.configuration_digest(old)
    status=json.loads((parent_root/'terminal_status.json').read_text())
    if (status['status'],status['stage'],status['digest'])!=('COMPLETED','report',parent_digest):
        raise ValueError('41L requires the completed 41K report.')
    files=('src/stats/relevance41l.py','experiments/experiment_41l/__init__.py',
           'experiments/experiment_41l/__main__.py','experiments/experiment_41l/reporting.py',
           'src/stats/greedy41.py','src/stats/sparse41_geometry.py','src/stats/anchored41.py',
           'src/varx/dntk38_solvers.py','src/varx/dntk38_profile.py')
    paths=[parent_root/name for name in ('experiment_config.json','terminal_status.json','dataset_manifest.csv',
                                        'precision_budget_manifest.csv','decision_details.json','support_tolerance_summary.csv')]
    paths.append(s.j.g.A.native('results/experiment_38k_frozen_posterior_dantzig/experiment_config.json'))
    for item in items:
        for nuisance in ('estimated','true'):
            tag=s.j.tag(item,nuisance)
            paths.append(s.k.SOURCE/'artifacts'/(tag+'_ANALYTIC.sha256.json'))
            if nuisance=='estimated':
                paths.append(parent_root/'artifacts'/(tag+'_PLAN.sha256.json'))
    config=dict(old,parent_k=parent_digest,parent_root=str(parent_root),confirmation_seeds=list(NEW_SEEDS),trial_seed=411120,
                code={**old['code'],**{p:s.j.g.A.file_hash(Path(p)) for p in files}},
                historical_hashes={**old['historical_hashes'],**{str(p):s.j.g.A.file_hash(p) for p in paths}})
    return config,items


def cohort(items):
    return [(item,nuisance) for item in items for nuisance in
            (('estimated','true') if item['seed']==370121 else ('estimated',))]


def saved_plan(config,item):
    return s.j.i41.required(Path(config['parent_root']),config['parent_k'],s.j.tag(item,'estimated')+'_PLAN')


def baseline(config,item,nuisance,name):
    if name.startswith(('UNIFORM','ORACLE')) or name in ('MAG-300-600','PATH-300-600','REPRO-300-600'):
        case=s.k.historical(config,item,nuisance,name)
        return case,case['spec']
    plan=saved_plan(config,item)
    spec=next(p for p in plan['maps'] if p['method']==name)
    key=s.k.run_key(item,nuisance,spec)
    return s.j.i41.required(Path(config['parent_root']),config['parent_k'],key+'_DONE'),spec


def validate(root,config,items):
    validated,manifest=[],[]
    for item,nuisance in cohort(items):
        data=s.j.h.bundle(config,item)
        model,refs,post=s.references(root,config,item,nuisance,data)
        for trial in (data['trials'][0],data['trials'][6]):
            for key in ('y','u','x','input_prehistory'):
                np.testing.assert_equal(s.j.array_hash(trial['data'][key]),trial['manifest'][key+'_sha256'])
            if nuisance=='estimated':
                manifest.append(dict(item,**{key:value for key,value in trial['manifest'].items() if key not in item}))
        raw=np.linalg.norm(s.j.groups(post['P-INIT'][1]),axis=-1)[s.k.off_diagonal(20)]
        np.testing.assert_array_equal(s.order(raw),s.order(refs['MAG']))
        for i in range(20):
            for l in range(20):
                np.testing.assert_array_equal(model.prior[i,l::20],1. if i==l else 600.)
        plan=saved_plan(config,item) if nuisance=='estimated' else None
        for b in (10,20,40):
            for arch in ('BINARY','TAPER'):
                current=s.precision_map(refs['MAG'],[],[],b,arch)
                if plan is not None:
                    spec=next(x for x in plan['maps'] if x['method']==f'MAG-{arch}-B{b}-L300')
                    np.testing.assert_array_equal(current,spec['map'])
                np.testing.assert_allclose((600.-current[s.k.off_diagonal(20)]).sum(),b*300.,atol=1e-7,rtol=0)
        validated.append(dict(item,nuisance=nuisance,status='PASS',
                              check='Data identities, P-INIT reproduction, directed lag indices and frozen MAG maps'))
    atomic_csv(validated,root/'numerical_validation.csv')
    atomic_csv(manifest,root/'dataset_manifest.csv')


def evidence(root,digest,config,cases,workers,init_only=False):
    run=[]
    with ProcessPoolExecutor(max_workers=min(workers,len(cases))) as executor:
        jobs={executor.submit(s.evidence_job,root,digest,config,item,nuisance,None,init_only):(item,nuisance)
              for item,nuisance in cases}
        for future in as_completed(jobs):
            item,nuisance=jobs[future]
            result=future.result()
            run.extend(dict(item,nuisance=nuisance,posterior=name,evidence_seconds=row['seconds'],status='COMPLETED')
                       for name,row in result.items())
            atomic_csv(run,root/'evidence'/'run_manifest.csv')
            print(f'41L evidence {len(run)}/{len(cases)*(1 if init_only else 2)} posteriors',flush=True)


def rescue(root,digest,config,cases,smoke=False):
    audits=[]
    for item,nuisance in cases:
        data=s.j.h.bundle(config,item)
        for posterior in ('P-INIT',) if smoke else ('P-INIT','P-U600'):
            prefix=s.j.tag(item,nuisance)+'_'+posterior
            record=s.j.i41.required(root,digest,prefix+'_EVIDENCE')
            began=monotonic()
            audit=unit(root,digest,prefix+'_RESCUE',lambda:s.structural_audit(data,item,nuisance,posterior,record))
            audits.append(audit)
            print(f'41L support audit {len(audits)}/{len(cases)*(1 if smoke else 2)} | {monotonic()-began:.1f}s',flush=True)
    atomic_csv([dict(audit['timing'],status='COMPLETED') for audit in audits],root/'rescue'/'run_manifest.csv')
    return reporting.write_structure(root,audits)


def selected_specs(root,digest,items,selected):
    result=[]
    for selection in selected:
        label,arch=selection['recipe'],selection['architecture']
        other=dict(selection,name=f'RESCUE-{arch}-{label}',reference=f'MAG-{arch}-B20-L300')
        for item in items:
            prefix=s.j.tag(item,'estimated')+'_P-INIT'
            saved=s.j.i41.required(root,digest,prefix+'_RESCUE')['matrices'][('P-INIT',20,label,arch)]
            spec=s.k.registered_spec(other['name'],saved['map'],'budgeted',300,budget=20,reference=other['reference'])
            result.append((item,other,spec,saved))
    return result


def downstream_fixed(root,digest,config,items,jobs):
    recovery,edges,elapsed=[],[],[]
    for item in items:
        data=s.j.h.bundle(config,item)
        model,refs,post=s.references(root,config,item,'estimated',data)
        matching=[job for job in jobs if job[0]==item]
        specs=[baseline(config,item,'estimated',name)[1] for name in REFERENCES]
        specs.extend(job[2] for job in matching)
        def calculate():
            rows,details=[],[]
            began=monotonic()
            for spec in specs:
                fit=s.j.Fit(config,data,'estimated',spec)
                role={}
                selected=next((job[3] for job in matching if job[2]['method']==spec['method']),None)
                if selected is not None:
                    role.update({int(g):'rescued' for g in selected['added']})
                    role.update({int(g):'removed' for g in selected['removed']})
                for posterior,(moments,_,_) in post.items():
                    a,cov,_=s.j.vb.update(moments,fit.b,fit.q,fit.prior)
                    meta=dict(item,nuisance='estimated',posterior=posterior,method=spec['method'],family=spec['family'],
                              D=spec['D'],reference=spec['reference'],termination='CONVERGED')
                    rows.append(dict(meta,**fit.recovery(a),posterior_trace=np.trace(cov,axis1=1,axis2=2).sum()))
                    if role:
                        detail=coefficient_rows(data,a,0,role)
                        details.extend(dict(meta,**row) for row in detail)
            return dict(rows=rows,edges=details,seconds=monotonic()-began)
        saved=unit(root,digest,s.j.tag(item,'estimated')+'_FIXED',calculate)
        recovery.extend(saved['rows'])
        edges.extend(saved['edges'])
        elapsed.append(dict(item,nuisance='estimated',fixed_posterior_seconds=saved['seconds'],status='COMPLETED'))
    atomic_csv(elapsed,root/'fixed'/'run_manifest.csv')
    return recovery,edges


def coefficient_rows(data,a,sweep,roles):
    off=s.k.off_diagonal(20)
    edges=np.argwhere(off)
    estimates=s.j.groups(a)[off]
    truth=data['truth']['A'].transpose(1,2,0)[off]
    active=data['truth']['mask'][off]
    rows=[]
    for index,role in roles.items():
        target,source=edges[index]
        rows.append(dict(iteration=sweep,role=role,target=target,source=source,active=active[index],
                         group_norm=np.linalg.norm(estimates[index]),true_norm=np.linalg.norm(truth[index]),
                         error_RMSE=np.linalg.norm(estimates[index]-truth[index])/np.sqrt(5),
                         **{f'lag_{i+1}':x for i,x in enumerate(estimates[index])}))
    return rows


class TrajectoryFit(s.j.Fit):
    def initial(self):
        state=super().initial()
        state['rows'][0]['a_snapshot']=state['a']
        return state

    def step(self,state,sweep,full=False):
        new=super().step(state,sweep,full)
        if full or new['converged']:
            new['rows'][0]['a_snapshot']=new['a']
        return new


def full_job(root,digest,config,item,spec,edit):
    s.j.g.A.verify_threads()
    data=s.j.load_data(root,digest,config,item)
    key=s.k.run_key(item,'estimated',spec)
    def calculate():
        model=TrajectoryFit(config,data,'estimated',spec)
        state,rows,seconds=s.k.rolling_fit(root,digest,model,key,config['budget'],lambda _:None,config['block'])
        old=set(s.order(s.k.saved_scores(config,item,'estimated')['MAG'][4][s.k.off_diagonal(20)])[:20])
        removed,added=set(edit['removed']),set(edit['added'])
        roles={i:'rescued' if i in added else 'removed' if i in removed else 'retained' if i in old else 'never'
               for i in range(380)}
        track=[]
        for row in rows:
            a=row.pop('a_snapshot',None)
            if a is None:
                continue
            edge=coefficient_rows(data,a,row['iteration'],roles)
            track.extend(x for x in edge if x['role'] in ('rescued','removed'))
            for group in ('rescued','removed','retained','never'):
                values=[x for x in edge if x['role']==group]
                track.append(dict(iteration=row['iteration'],role=group+'_summary',count=len(values),
                                  group_norm=np.mean([x['group_norm'] for x in values]),
                                  error_RMSE=np.mean([x['error_RMSE'] for x in values])))
        out=s.j.finish(model,item,state,rows,seconds)
        out['edge_trace']=track
        return out
    result=unit(root,digest,key+'_DONE',calculate)
    return dict(result['runtime'][0],artifact=key+'_DONE',status='COMPLETED')


def optimize(root,digest,config,jobs,workers):
    unique={}
    for item,_,spec,edit in jobs:
        unique.setdefault(s.k.run_key(item,'estimated',spec),(item,spec,edit))
    rows=[]
    with ProcessPoolExecutor(max_workers=min(workers,len(unique))) as executor:
        futures={executor.submit(full_job,root,digest,config,*task):key for key,task in unique.items()}
        for future in as_completed(futures):
            key=futures[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                rows.append(dict(artifact=key+'_DONE',status='FAILED',error=repr(exc),traceback=format_exc()))
            atomic_csv(rows,root/'full-vb'/'run_manifest.csv')
            print(f'41L Full VB {len(rows)}/{len(unique)} completed',flush=True)
    if any(row['status']=='FAILED' for row in rows):
        raise RuntimeError('A 41L Full VB work unit failed. See full-vb/run_manifest.csv.')


def case_list(root,digest,config,items,jobs,controls=()):
    cases=[]
    for item in items:
        meta=dict(item,nuisance='estimated')
        for name in REFERENCES:
            result,spec=baseline(config,item,'estimated',name)
            cases.append((meta,result,spec))
    for item,_,spec,_ in [*jobs,*controls]:
        result=s.j.i41.required(root,digest,s.k.run_key(item,'estimated',spec)+'_DONE')
        cases.append((dict(item,nuisance='estimated'),result,spec))
    return cases


def fit_controls(root,digest,config,items,jobs,workers,selection):
    cases=case_list(root,digest,config,items,jobs)
    table=pd.DataFrame([dict(case['recovery'][0],**meta,**s.k.spec_metadata(spec)) for meta,case,spec in cases])
    preliminary,_=reporting.choose_downstream(table,selection,require_controls=False)
    passing={row['name'] for row in preliminary}
    controls=[]
    for item,label,spec,edit in jobs:
        if label['name'] not in passing:
            continue
        shuffle=list(s.j.controls_for(spec,[411103,item['seed'],round(item['rho']*100)],1))[1]
        shuffled=s.k.registered_spec(shuffle['method'],shuffle['map'],'shuffle',300,budget=20,
                                     reference=label['name'],shuffle_seed=shuffle['shuffle_seed'])
        row=spec['map'].copy()
        for i,valid in enumerate(s.k.off_diagonal(20)):
            row[i,valid]=row[i,valid].mean()
        row_mean=s.k.registered_spec('ROW-MEAN-'+label['name'],row,'row_mean',300,budget=20,reference=label['name'])
        controls.extend((item,'estimated',spec,config['budget']) for spec in (shuffled,row_mean))
    frozen=unit(root,digest,'DOWNSTREAM_CONTROL_MAPS',lambda:controls)
    prior.dispatch(root,digest,config,'controls',frozen,workers)
    return case_list(root,digest,config,items,jobs,frozen)


def confirmation(root,digest,config,archived,selected,workers):
    known={seed for name,group in prior.parent.h40.legacy.network_inventory().items()
           if name!=root.name for seed in group}
    if set(NEW_SEEDS)&known:
        raise ValueError('A registered confirmation seed is already in historical use.')
    items=[dict(seed=seed,rho=rho,stage='confirmation',kind='new') for seed in NEW_SEEDS for rho in (0.,.95)]
    uniforms,hashes=[],{}
    for item in items:
        data=unit(root,digest,s.j.g.label(item)+'_DATA',
                  lambda:prior.parent.data_for_confirmation(root,digest,config,archived,item))
        identity=s.j.array_hash(data['truth']['A'])
        if hashes.setdefault(item['seed'],identity)!=identity:
            raise ValueError('Matched confirmation A differs across rho.')
        uniforms.extend((item,'estimated',s.k.registered_spec(f'UNIFORM-{cross}',s.j.uniform(20,cross),'uniform',300),
                         config['budget']) for cross in (300,600))
    if len(set(hashes.values()))!=3:
        raise ValueError('Confirmation A hashes overlap.')
    needs_path=any(row['evidence'] in ('PATH','CONSENSUS') for row in selected)
    needs_repro=any(row['evidence'] in ('REPRO','CONSENSUS') for row in selected)
    if needs_path:
        uniforms.extend((item,'estimated',s.k.registered_spec('UNIFORM-100',s.j.uniform(20,100),'uniform',100),
                         config['budget']) for item in items)
    prior.dispatch(root,digest,config,'confirmation/uniform',uniforms,workers)
    jobs,unavailable=[],[]
    for item in items:
        data=s.j.load_data(root,digest,config,item)
        out={spec['method']:s.j.i41.required(root,digest,s.k.run_key(item,n,spec)+'_DONE')
             for i,n,spec,_ in uniforms if i==item}
        if any(case['recovery'][0]['termination']!='CONVERGED' for case in out.values()):
            unavailable.append(dict(item,reason='A required uniform reference did not converge.'))
            continue
        path={cross:out[f'UNIFORM-{cross}']['arrays']['a'] for cross in s.j.UNIFORMS} if needs_path else None
        blocks=None
        if needs_repro:
            means=[]
            for job in prior.parent.block_tasks(item,'estimated',alternate=False):
                key=s.j.task_name(job)
                block=unit(root,digest,key+'_DONE',lambda:s.j.fit_block(root,digest,config,job,data,key,lambda _:None))
                if block['runtime'][0]['termination']=='CONVERGED':
                    means.append(block['a'])
            blocks=means if len(means)==2 else None
        refs,_=s.j.relevance(np.hstack(data['param']['A']),path,blocks)
        refs={name:rows[4][s.k.off_diagonal(20)] for name,rows in refs.items() if name in s.REFERENCE}
        scores=s.evidence_job(root,digest,config,item,'estimated',(refs,out['UNIFORM-600']),True)['P-INIT']['scores']
        candidates={recipe:(r,removed,pool) for recipe,_,r,_,removed,pool in s.rescue_candidates(scores,20,(2,4,6))}
        for row in selected:
            arch=row['architecture']
            specs=[s.k.registered_spec(row['reference'],s.precision_map(scores['MAG'],[],[],20,arch),'budgeted',300,budget=20)]
            if row['recipe'] in candidates:
                r,removed,pool=candidates[row['recipe']]
                if len(pool)>=r:
                    pm=s.precision_map(scores['MAG'],removed,pool[:r],20,arch)
                    specs.append(s.k.registered_spec(row['name'],pm,'budgeted',300,budget=20,reference=row['reference']))
            if len(specs)==1:
                unavailable.append(dict(item,method=row['name'],reason='The frozen recipe lacked enough valid candidates.'))
            jobs.extend((item,'estimated',spec,config['budget']) for spec in specs)
    prior.dispatch(root,digest,config,'confirmation/rescue',jobs,workers)
    terminal=[]
    for item,nuisance,spec,_ in {(i['seed'],i['rho'],spec['method']):(i,n,spec,b) for i,n,spec,b in [*uniforms,*jobs]}.values():
        saved=s.j.i41.required(root,digest,s.k.run_key(item,nuisance,spec)+'_DONE')
        terminal.append(dict(saved['recovery'][0],**s.k.spec_metadata(spec)))
    frame=pd.DataFrame(terminal)
    atomic_csv(frame,root/'confirmation_results.csv')
    atomic_csv(unavailable,root/'confirmation_unavailable.csv')
    _,gates=reporting.choose_downstream(frame,selected,require_controls=False)
    atomic_csv(gates,root/'confirmation_gate_results.csv')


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
    cases=cohort(items)
    phases=STAGES[:STAGES.index(args.through_stage)+1]
    if args.through_stage!='smoke':
        phases=tuple(stage for stage in phases if stage!='smoke')
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())!=config:
                parser.error('Resume requires --resume and the frozen 41L configuration.')
        else:
            atomic_json(config,manifest)
        atomic_json(config['code'],root/'implementation_manifest.json')
        atomic_json(config['historical_hashes'],root/'historical_input_hashes.json')
        atomic_json(dict(workers=workers,threads=1,available_disk_GiB=shutil.disk_usage(root).free/2**30,
                         maximum_selected_recipes=2),root/'resource_plan.json')
        try:
            for stage in phases:
                marker=root/stage/'_COMPLETED.json'
                if marker.exists():
                    if json.loads(marker.read_text())['digest']!=digest:
                        raise ValueError(f'Frozen stage digest changed for {stage}.')
                    continue
                began=monotonic()
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                if stage=='validation':
                    validate(root,config,items)
                elif stage=='smoke':
                    smoke=root/'smoke'/'work'
                    evidence(smoke,digest,config,cases[:1],workers,init_only=True)
                    rescue(smoke,digest,config,cases[:1],smoke=True)
                    reporting.finish(smoke)
                elif stage=='evidence':
                    evidence(root,digest,config,cases,workers)
                elif stage=='rescue':
                    rescue(root,digest,config,cases)
                elif stage=='report':
                    reporting.finish(root)
                    parts=[pd.read_csv(p).assign(execution_stage=p.parent.name) for p in root.rglob('run_manifest.csv')
                           if p.parent!=root and root/'smoke' not in p.parents]
                    atomic_csv(pd.concat(parts,ignore_index=True) if parts else [],root/'run_manifest.csv')
                    if not (root/'runtime_convergence.csv').exists():
                        atomic_csv(pd.concat(parts,ignore_index=True) if parts else [],root/'runtime_convergence.csv')
                    after={name:s.j.g.A.file_hash(Path(name)) for name in config['historical_hashes']}
                    atomic_json(dict(unchanged=after==config['historical_hashes'],checked=len(after)),
                                root/'historical_noninterference.json')
                    if after!=config['historical_hashes']:
                        raise ValueError('A historical input changed during 41L.')
                else:
                    selected=json.loads((root/'structural_selection.json').read_text())
                    if selected:
                        jobs=selected_specs(root,digest,items,selected)
                        selection=list({row['name']:row for _,row,_,_ in jobs}.values())
                        if stage=='fixed':
                            downstream_fixed(root,digest,config,items,jobs)
                        elif stage=='full-vb':
                            optimize(root,digest,config,jobs,workers)
                        elif stage=='controls':
                            all_cases=fit_controls(root,digest,config,items,jobs,workers,selection)
                            fixed,edge=downstream_fixed(root,digest,config,items,jobs)
                            reporting.export_downstream(root,all_cases,fixed,selection,edge)
                        elif stage=='confirmation':
                            finalists=json.loads((root/'confirmation_selection.json').read_text())
                            if finalists:
                                confirmation(root,digest,config,items,finalists,workers)
                atomic_json(dict(digest=digest,seconds=monotonic()-began),marker)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as exc:
            atomic_json(dict(status='FAILED',stage=stage,digest=digest,error=repr(exc),traceback=format_exc()),
                        root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
