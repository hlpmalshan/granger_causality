"""Frozen-posterior structural pooling and matched target-local validation."""
import argparse
import json
from pathlib import Path
from threading import Timer
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41o import audit, downstream, reporting, structure
from experiments.experiment_41o.__main__ import dispatch
from experiments.experiment_41o_reduced import ORIGINAL, ROOT as PARENT, SCENARIOS, STOPS, historical
from scipy.stats import spearmanr
from experiments.experiment_41e.__main__ import plot
from src.stats import frozen_relevance41p as f
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

s=f.o
ROOT=Path('results/experiment_41p_recursive_frozen_information')
METHODS=('FROZEN-EWMA-050','FROZEN-EWMA-080')
MATCH=dict(zip(METHODS,('RANK-EWMA-050','RANK-EWMA-080')))
BASE=('UNIFORM-600','LOCAL-MAG',*MATCH.values(),'POOL-EWMA-080')
LIMITS=dict(GC_AUPRC_gain=.02,GC_AUPRC_loss=.02,error_relative_loss=.05,overhead=.10)


def setup(root):
    parent,pdigest=historical(PARENT)
    if json.loads((PARENT/'terminal_status.json').read_text())!=dict(status='COMPLETED',stage='validate',digest=pdigest):
        raise ValueError('Completed reduced 41O is required')
    config,items=audit.configure(root.resolve())
    if any(parent[k]!=config[k] for k in ('initializer','budget','block','n_frequencies','parent_n','code')):
        raise ValueError('The frozen 41O solver or observations differ')
    files=[*Path('experiments/experiment_41p').glob('*.py'),Path('src/stats/frozen_relevance41p.py')]
    config.pop('confirmation_seeds',None)
    history={str(path):s.g.A.file_hash(path) for path in
             [PARENT/'experiment_config.json',PARENT/'terminal_status.json',
              *sorted((PARENT/'artifacts').glob('*.sha256.json'))]}
    return dict(config,parent_o=pdigest,criteria=LIMITS,wall_hours=24,
                code_41p={str(p):s.g.A.file_hash(p) for p in files},archived_41o=history),items


def pooled_reference(config,item,scenario):
    label=f'{s.g.label(item)}_{scenario}_REDUCED'
    return unit(PARENT,config['parent_o'],label)


def assert_close(a,b,name,rows,tol=1e-11):
    residual=audit.residual(a,b)
    if not np.isfinite(residual) or residual>tol:
        raise ArithmeticError(f'{name}: residual {residual} exceeds {tol}')
    rows.append(dict(check=name,residual=residual,tolerance=tol,status='PASS'))


def stream_job(root,digest,config,item,scenario,benchmark=False):
    label,stream,probes=structure.source(root,digest,config,item,scenario)
    memory=f.Memory()
    anchor=probes[0]['param']
    archive=pooled_reference(config,item,scenario)
    original_digest=historical(ORIGINAL)[1] if archive else None
    previous={}
    rows={key:[] for key in ('structure','weights','geometry','timing','validation','information','pooled','fidelity','cancellation')}
    maps={}
    batch=[]
    sample=benchmark or (item['seed']==370121 and scenario=='N2-08')
    for i in range(6 if benchmark else 11):
        if (root/'_PAUSE_REQUESTED').exists():
            raise InterruptedError('41P checkpoint deadline')
        stop=(i+1)*1000
        trial=s.n.window(stream,i*1000,stop)
        param=probes[i]['param']
        obs=trial['observed']
        identity=s.g.A.configuration_digest(dict(arrays=[s.j.array_hash(v) for v in
                       (obs['y'],trial['phi'],obs['C'],obs['R'],param['A'],param['Theta'],param['Q'])]))
        diagnostic=sample and not benchmark and stop==11000
        key=f'INFO_{identity[:28]}'+('_FIDELITY' if diagnostic else '')
        cached=unit(root,digest,key)
        started=perf_counter()
        result=cached if cached is not None else unit(root,digest,key,lambda:f.extract(trial,param,diagnostic))
        extraction=perf_counter()-started if cached is None else 0.
        info=result['stats']
        meta=dict(item,scenario=scenario,window_end=stop,target_y_sha256=s.j.array_hash(obs['y']))
        rows['information'].append(dict(meta,artifact=key,reused=cached is not None,N_eff=info['N_eff'],
                                       original_extraction_seconds=result['seconds']))
        if benchmark:
            batch.append(info)
        began=perf_counter()
        states=memory.push(info)
        rec_seconds=perf_counter()-began
        timings=dict(meta,local_initialization_seconds=probes[i]['seconds'],extraction_seconds=extraction,
                     recursive_seconds=rec_seconds,memory_bytes=memory.nbytes(),peak_RSS=getattr(
                         psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss))
        rows['timing'].append(timings)
        if stop not in STOPS:
            continue
        weights=structure.recipes(i+1,stream['blend'][999:stop:1000])
        scores=s.rank_baselines([p['MAG'] for p in probes[:i+1]])
        truth,classes=structure.truth_classes(stream,stop)
        scores['ORACLE-TARGET-B20']=truth.astype(float)
        timings.update(solve_seconds=0.,relevance_seconds=0.,map_seconds=0.)
        for method,data in states.items():
            w=weights[method.replace('FROZEN','POOL')]
            if benchmark:
                explicit={k:sum(a*b[k] for a,b in zip(w,batch)) for k in (*f.KEYS,'N_eff')}
                for field in explicit:
                    assert_close(data[field],explicit[field],f'{method} recursive vs batch {field}',rows['validation'])
                assert_close(f.solve(data,anchor)[0],f.solve(explicit,anchor)[0],
                             f'{method} conditional coefficient',rows['validation'])
            gram=data['S_XX']
            assert_close(gram,gram.T,f'{method} symmetric Gram',rows['validation'])
            began=perf_counter()
            mean,cov,_=f.solve(data,anchor)
            timings['solve_seconds']+=perf_counter()-began
            began=perf_counter()
            scores[method]=f.relevance(mean)
            timings['relevance_seconds']+=perf_counter()-began
            geom=s.geometry(gram,np.diag(anchor['Q']),f.PRIOR)
            group,_=s.m.l.geom.block_pairs(gram,s.m.l.greedy.columns(5,20),s.m.l.greedy.TOL)
            geom['group_mutual_coherence']=float(np.nanmax(group))
            geom['eigenvalues']=geom['eigenvalues'].tolist()
            rows['geometry'].append(dict(meta,method=method,K_eff=w.sum()**2/(w@w),**geom))
            rows['weights'].extend(dict(meta,method=method,source_window=(j+1)*1000,weight=v)
                                   for j,v in enumerate(w))
            legacy=method.replace('FROZEN','POOL')
            if archive and (stop,legacy) in archive['maps']:
                ref=archive['maps'][stop,legacy]['map']
                old=next(r for r in archive['metrics'] if r['window_end']==stop and r['method']==legacy)
                stored=next(r for r in archive['inventory'] if r['window_end']==stop and r['method']==legacy)
                arc_path,arc_digest=(ORIGINAL,original_digest) if stored['reused_original'] else (PARENT,config['parent_o'])
                old_magnitude=s.j.i41.required(arc_path,arc_digest,stored['artifact'])['MAG']
                chosen=s.m.allocate(scores[method],20,'BINARY',method)['map']==300
                benchmark_mask=ref==300
                selected=chosen[s.OFF]
                historical_mask=benchmark_mask[s.OFF]
                rows['pooled'].append(dict(meta,method=method,reference=legacy,status='ASSESSED',
                     rank_spearman=spearmanr(scores[method],old_magnitude).statistic,
                     reference_converged=stored['converged'],
                     top20_overlap=int((chosen&benchmark_mask).sum()),AUPRC_difference=s.m.l.precision_recall(truth,scores[method])[0]-old['AUPRC'],
                     **{name+'_difference':int((mask&selected).sum()-(mask&historical_mask).sum())
                        for name,mask in classes.items()}))
            else:
                rows['pooled'].append(dict(meta,method=method,reference=legacy,status='UNASSESSED'))
            values=np.stack([s.j.groups(np.hstack(p['param']['A']))[s.OFF] for p in probes[:i+1]])
            weighted=np.einsum('w,wgc->gc',w/5,values)
            magnitude=(w/5)@np.linalg.norm(values,axis=2)
            keep=classes['persistent']
            rows['cancellation'].append(dict(meta,method=method,scope='persistent',
                mean_directional_cancellation=np.mean((1-np.linalg.norm(weighted,axis=1)/np.maximum(magnitude,1e-30))[keep]),
                mean_local_magnitude=magnitude[keep].mean(),
                mean_frozen_magnitude=np.linalg.norm(s.j.groups(mean),axis=-1)[s.OFF][keep].mean()))
        if diagnostic:
            x=stream['x']
            indices=np.arange(i*1000,stop-1)[:,None]-np.arange(5)[None]
            X=x[indices].reshape(-1,100)
            oracle=dict(S_XX=X.T@X,S_Xx=X.T@x[i*1000+1:stop],S_XU=X.T@trial['phi'][1:],N_eff=len(X))
            for name,data in [('means-only',result['mean_only']),('complete',info),('oracle',oracle)]:
                score=f.relevance(f.solve(data,param)[0])
                rows['fidelity'].append(dict(meta,method=name,AUPRC=s.m.l.precision_recall(truth,score)[0]))
        if benchmark:
            zero=f.combine(info,info,5.,0.)
            one,cov,_=f.solve(zero,anchor)
            mean,scaled,_=s.vb.update(dict(stats=info),anchor['Theta'].reshape(20,-1),np.diag(anchor['Q']),f.PRIOR/5)
            assert_close(one,mean,'zero-memory scaled prior mean',rows['validation'])
            assert_close(cov,scaled/5,'zero-memory scaled covariance',rows['validation'])
            old=f.relevance(one)
            changed=dict(stream,y=stream['y'].copy())
            changed['y'][stop:]+=100
            perturbed=s.n.window(changed,i*1000,stop)
            assert_close(perturbed['observed']['y'],obs['y'],'future perturbation target data',rows['validation'],0.)
            assert_close(perturbed['phi'],trial['phi'],'future perturbation regressors',rows['validation'],0.)
            assert_close(s.m.allocate(old,20,'BINARY','audit')['map'],
                         s.m.allocate(f.relevance(f.solve(zero,anchor)[0]),20,'BINARY','audit')['map'],
                         'future perturbation map',rows['validation'],0.)
        specs,records,_,cost=structure.structural_scores(meta,scores,truth,classes,previous)
        if archive:
            for name in ('LOCAL-MAG','RANK-FIXED-K5','RANK-ROLLING-K5','RANK-EWMA-050','RANK-EWMA-080'):
                assert_close(specs[name]['map'],archive['maps'][stop,name]['map'],
                             f'{label} {stop} archived {name} precision map',rows['validation'],0.)
        timings['map_seconds']=sum(r['precision_map_seconds'] for r in cost)
        maps.update({(stop,name):spec for name,spec in specs.items()})
        rows['structure'].extend(records)
    return dict(rows=rows,maps=maps)


def run_stream(root,digest,config,item,scenario):
    key=f'{s.g.label(item)}_{scenario}_FROZEN'
    unit(root,digest,key,lambda:stream_job(root,digest,config,item,scenario))
    return key


def run_group(root,digest,config,item):
    return [run_stream(root,digest,config,item,scenario) for scenario in SCENARIOS]


def structural_reports(root,records,replication=False):
    folder=root/'replication' if replication else root
    names=dict(structure='structural_recovery_results',weights='temporal_weight_manifest',
               geometry='information_geometry_diagnostics',timing='computational_complexity',
               validation='numerical_validation',information='posterior_information_manifest',
               pooled='pooled_approximation_comparison',fidelity='fixed_posterior_fidelity_diagnostics',
               cancellation='coefficient_cancellation_diagnostics')
    for key,name in names.items():
        atomic_csv([r for entry in records for r in entry['rows'][key]],folder/f'{name}.csv')
    frame=pd.read_csv(folder/'structural_recovery_results.csv')
    if replication:
        atomic_csv(frame,root/'replication_results.csv')
        return
    budget=['D','protected_count','precision_sha256']
    atomic_csv(frame[[*reporting.KEY,'method',*budget]],root/'precision_budget_manifest.csv')
    atomic_csv(frame[[*reporting.KEY,'method',*[k for k in frame if k.startswith(('persistent','emerging','obsolete','inactive'))]]],
               root/'edge_class_recovery.csv')
    atomic_csv([dict(status='UNASSESSED',reason='Only selected checkpoints were scored; exact first detection is unresolved')],
               root/'structural_adaptation_delay.csv')
    for rho,subset in frame.groupby('rho'):
        for scenario in SCENARIOS:
            plot(root,f'structure_{rho}_{scenario}',subset[subset.scenario==scenario],'method',
                 ['AUPRC','TP','persistent','emerging','obsolete'],'window_end')


def downstream_plan(root,digest,config,items,records,methods=(*BASE,*METHODS)):
    jobs,entries={},[]
    for item,scenario,result in records:
        parent=pooled_reference(config,item,scenario)
        for stop in (6000,11000):
            stream,data=downstream.load_target(root,digest,config,item,scenario,stop)
            param=data['param']
            trial=data['trials'][0]
            expected=dict(target_y_sha256=trial['manifest']['y_sha256'],target_samples=len(trial['phi']),
                          initial_A_sha256=s.j.array_hash(param['A']),
                          B_sha256=s.j.array_hash(param['Theta'].reshape(20,-1)),Q_sha256=s.j.array_hash(np.diag(param['Q'])))
            for method in methods:
                if method=='UNIFORM-600':
                    spec=s.j.specification(method,s.j.uniform(20,600),'uniform')
                elif method=='POOL-EWMA-080':
                    if not parent:
                        continue
                    spec=parent['maps'][stop,method]
                else:
                    spec=result['maps'][stop,method]
                key=f'{s.g.label(item)}_{scenario}_{stop:05d}_{spec["precision_sha256"][:20]}_FIT'
                cached=unit(PARENT,config['parent_o'],key)
                if cached is not None and (cached['checks']!=expected or
                        cached['recovery'][0]['precision_sha256']!=spec['precision_sha256']):
                    raise ValueError(f'41O cache identity mismatch for {key}')
                present=cached is not None
                if not present and method!='POOL-EWMA-080':
                    jobs.setdefault(key,(root,digest,config,item,scenario,stop,spec,False))
                entries.append(dict(item,scenario=scenario,window_end=stop,method=method,artifact=key,
                                    reused_41o=present,skip=not present and method=='POOL-EWMA-080',
                                    precision_sha256=spec['precision_sha256']))
    return jobs,entries


def recover_reports(root,digest,config,entries,folder=None):
    folder=folder or root
    tables={key:[] for key in ('recovery','trajectory','classes','runtime')}
    manifest=[]
    for entry in entries:
        reused=entry['reused_41o']
        source,token=(PARENT,config['parent_o']) if reused else (root,digest)
        record=unit(source,token,entry['artifact']) if not entry['skip'] else None
        manifest.append(dict(entry,status='COMPLETE' if record else 'UNASSESSED'))
        if record:
            for field in tables:
                tables[field].extend(dict(row,**entry,**record['checks']) for row in record[field])
    atomic_csv(manifest,folder/'cache_reuse_manifest.csv')
    for key,name in [('recovery','downstream_parameter_recovery'),('trajectory','downstream_sweep_trajectories'),
                     ('classes','downstream_edge_class_recovery'),('runtime','downstream_runtime')]:
        atomic_csv(tables[key],folder/f'{name}.csv')
    atomic_csv([row for row in tables['recovery'] if row['reused_41o']],folder/'baseline_reproduction.csv')
    data=pd.DataFrame(tables['recovery'])
    if data.empty:
        return pd.DataFrame()
    for field in reporting.RECOVERY_METRICS:
        if field not in data:
            data[field]=np.nan
    data['converged']=data.termination.eq('CONVERGED')
    gc=[field for field in data if 'GC' in field]
    atomic_csv(data[[*reporting.KEY,'method','converged','termination',*gc]],folder/'downstream_gc_recovery.csv')
    pairs=[]
    for method in METHODS:
        for baseline in dict.fromkeys((MATCH[method],'RANK-EWMA-080','POOL-EWMA-080')):
            pairs.append(reporting.paired(data,method,baseline,reporting.RECOVERY_METRICS,'converged'))
    paired=pd.concat(pairs,ignore_index=True)
    atomic_csv(paired,folder/'paired_method_comparisons.csv')
    if folder==root:
        trajectories=pd.DataFrame(tables['trajectory'])
        for rho,subset in trajectories.groupby('rho'):
            plot(root,f'full_vb_{rho}',subset,'method',['A_AUPRC','GC_AUPRC','GC_NRMSE','RelErr_A',
                 'active_A_RMSE','inactive_A_RMSE'],'iteration')
    return paired


def scientific_report(root,paired,overhead,status):
    clean=paired[paired.converged & paired.stable] if len(paired) else paired
    structural=pd.read_csv(root/'structural_recovery_results.csv')
    structural_pairs=pd.concat([reporting.paired(structural,name,baseline,['AUPRC','emerging','obsolete','persistent'])
                                for name,baseline in MATCH.items()])
    atomic_csv(structural_pairs,root/'paired_structural.csv')
    if len(clean):
        for rho,group in clean.groupby('rho'):
            plot(root,f'paired_GC_{rho}',group,'method',['GC_AUPRC','GC_NRMSE_relative','inactive_GC_energy_relative'])
    details=[]
    for name,baseline in MATCH.items():
        for rho in (0.,.95):
            local=clean[(clean.method==name)&(clean.comparator==baseline)&(clean.rho==rho)] if len(clean) else clean
            rank=structural_pairs[(structural_pairs.method==name)&(structural_pairs.rho==rho)]
            row=dict(method=name,rho=rho,paired_converged=len(local),structural_AP_delta=rank.AUPRC.median(),
                     emerging_delta=rank.emerging.median(),obsolete_delta=rank.obsolete.median(),
                     persistent_delta=rank.persistent.median())
            if len(local):
                for metric in ('GC_AUPRC','GC_NRMSE_relative','RelErr_A_relative','inactive_GC_energy','Q_relative_error'):
                    row[metric+'_median']=local[metric].median()
                    row[metric+'_IQR']=local[metric].quantile(.75)-local[metric].quantile(.25)
                row['fraction_GC_AUPRC_improved']=local.GC_AUPRC.gt(0).mean()
            details.append(row)
    atomic_csv(details,root/'paired_effect_summary.csv')
    selected=None
    for name in METHODS:
        targets=clean[(clean.method==name)&(clean.comparator=='RANK-EWMA-080')] if len(clean) else clean
        if (len(targets)==12 and targets.GC_AUPRC.median()>=.02 and targets.GC_NRMSE_relative.median()<=.05
                and targets.RelErr_A_relative.median()<=.05 and targets[targets.rho==.95].GC_AUPRC.median()>=-.02
                and overhead<=.10):
            gain=targets.GC_AUPRC.median()
            if selected is None or gain>selected[0]:
                selected=(gain,name)
    result=dict(status=status,engineering_gate=overhead<=.10,incremental_fraction=overhead,
                candidate=selected[1] if selected else None,paired_effects=details,
                independent_confirmation='DEFERRED')
    atomic_json(result,root/'decision_details.json')
    runtime=pd.read_csv(root/'computational_complexity.csv')
    terminal=pd.read_csv(root/'downstream_parameter_recovery.csv')
    if 'method' in terminal:
        merged=terminal.query("termination=='CONVERGED'").merge(structural[[*reporting.KEY,'method','AUPRC']],
                     on=[*reporting.KEY,'method'],how='left',suffixes=('','_structural'))
        merged=merged.merge(runtime,on=reporting.KEY,how='left',suffixes=('','_cost'))
        components=['extraction_seconds','recursive_seconds','solve_seconds','relevance_seconds','map_seconds']
        merged['incremental_seconds']=merged[components].fillna(0).sum(axis=1)
        merged.loc[~merged.method.str.startswith('FROZEN'),'incremental_seconds']=np.nan
        merged['end_to_end_structural_seconds']=merged.incremental_seconds+merged.local_initialization_seconds
        atomic_csv(merged,root/'accuracy_runtime_pareto.csv')
        plot(root,'accuracy_runtime',merged.dropna(subset=['incremental_seconds']),'method',
             ['GC_AUPRC','GC_NRMSE'],'incremental_seconds')
    plot(root,'memory_and_runtime',runtime,'rho',['memory_bytes','extraction_seconds','recursive_seconds'],'window_end')
    lines=['# Experiment 41P',f'Status **{status}**. Candidate for review **{result["candidate"] or "none"}**.',
           f'Timing benchmark incremental overhead {overhead:.2%} of archived measured local Full VB.',
           'Paired summaries report structural protection, converged GC ranking, quantitative GC error, A error and unchanged nuisance error. '
           'Archive comparisons are diagnostic. Windows within the same network are dependent.',
           'The main method freezes local posterior moments and uses shared first-context B and diagonal Q. '
           'The conditional covariance is used for structure estimation and carries no calibrated uncertainty claim.',
           'Unassessed work includes independent confirmation and any downstream replication not explicitly requested.',
           '',pd.DataFrame(details).to_string(index=False)]
    (root/'scientific_report.md').write_text('\n\n'.join(lines),encoding='utf8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--through-stage',choices=('benchmark','structure','pilot','replication'),default='replication')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use at least one worker')
    root=s.g.A.native(args.results_dir)
    if any(root.resolve()==parent.resolve() or parent.resolve() in root.resolve().parents
           for parent in (PARENT,Path('results/experiment_41o_recency_weighted_pooled_inference'),
                          Path('results/experiment_41n_change_aware_structural_transfer'))):
        parser.error('Use a separate 41P results directory')
    config,items=setup(root)
    digest=s.g.A.configuration_digest(config)
    pilot=[i for i in items if i['seed']==370121]
    workers=min(args.workers,psutil.cpu_count(logical=False) or 1,
                max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.5)))
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())!=config):
            parser.error('Use --resume with the frozen 41P configuration')
        atomic_json(config,manifest)
        atomic_json(config['code_41p'],root/'implementation_manifest.json')
        (root/'_PAUSE_REQUESTED').unlink(missing_ok=True)
        timer=Timer(24*3600,lambda:atomic_json(dict(reason='24-hour wall budget'),root/'_PAUSE_REQUESTED'))
        timer.daemon=True
        timer.start()
        stage='benchmark'
        entries=[]
        try:
            atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
            sample=unit(root,digest,'BENCHMARK',lambda:stream_job(root,digest,config,pilot[0],'N2-04',True))
            atomic_csv(sample['rows']['validation'],root/'benchmark_validation.csv')
            atomic_csv(sample['rows']['timing'],root/'benchmark_timing.csv')
            measured=pd.read_csv(PARENT/'rank'/'downstream_runtime.csv').seconds.median()
            last=sample['rows']['timing'][-1]
            incremental=last['extraction_seconds']+sum(last.get(key,0.) for key in
                       ('recursive_seconds','solve_seconds','relevance_seconds','map_seconds'))
            overhead=incremental/measured
            plan=dict(workers=workers,max_new_pilot_fits=24,median_full_vb_seconds=measured,
                      incremental_seconds=incremental,incremental_fraction=overhead,
                      complete_target_seconds=incremental+last['local_initialization_seconds'],
                      estimated_pilot_fit_hours=24*measured/workers/3600)
            atomic_json(plan,root/'computational_resource_plan.json')
            (root/'methodology.md').write_text(
                '# 41P methodology\n\nOne archived local 40H initializer per window, then one plug-in smoother to reconstruct '
                'complete expected moments. The structural solve uses mass five, the 41O prior and shared first-history '
                'B and Q. Rank and information weights match. EWMA consumes the current window; fixed and rolling use history only. '
                'The update state is bounded (five rolling inputs, fixed sum and two EWMA sums). The offline archive reader loads one '
                'chronological stream; the algorithm can consume windows incrementally. Local-nuisance reweighting is deferred. '
                'The oracle fidelity diagnostic uses true states exclusively for evaluation.\n',encoding='utf8')
            if args.through_stage!='benchmark':
                stage='structure'
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                records=run_panel(root,digest,config,pilot,stage,workers)
                structural_reports(root,[r for _,_,r in records])
                validation=pd.concat([pd.DataFrame(sample['rows']['validation']),pd.read_csv(root/'numerical_validation.csv')],
                                     ignore_index=True)
                atomic_csv(validation,root/'numerical_validation.csv')
                if args.through_stage!='structure':
                    stage='pilot'
                    atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                    jobs,entries=downstream_plan(root,digest,config,pilot,records)
                    atomic_csv(entries,root/'fit_manifest.csv')
                    atomic_json(dict(plan,new_or_resumable_unique_fits=len(jobs)),root/'computational_resource_plan.json')
                    if jobs:
                        dispatch(root,stage,downstream.fit,jobs,workers)
                    outcome=scientific_report(root,recover_reports(root,digest,config,entries),overhead,'PILOT_COMPLETE')
                    if args.through_stage=='replication' and overhead<=.10:
                        stage='replication'
                        atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                        other=[i for i in items if i['seed']!=370121]
                        replication=run_panel(root,digest,config,other,stage,workers)
                        structural_reports(root,[r for _,_,r in replication],True)
                        candidate=outcome['candidate']
                        status='DEFERRED_NO_QUALIFIED_CANDIDATE'
                        if candidate and not (root/'_PAUSE_REQUESTED').exists():
                            methods=tuple(dict.fromkeys((candidate,'RANK-EWMA-080',MATCH[candidate])))
                            more,rep_entries=downstream_plan(root,digest,config,other,replication,methods)
                            if more:
                                dispatch(root,'replication_downstream',downstream.fit,more,workers)
                            recover_reports(root,digest,config,rep_entries,root/'replication')
                            status='COMPLETE'
                        atomic_json(dict(structural='COMPLETE',downstream=status,candidate=candidate),root/'replication_status.json')
            after={name:s.g.A.file_hash(Path(name)) for name in config['archived_41o']}
            atomic_json(dict(unchanged=after==config['archived_41o'],files=len(after)),root/'historical_noninterference.json')
            if after!=config['archived_41o']:
                raise ValueError('41O archive changed during 41P')
            manifests=[pd.read_csv(p).assign(stage=p.parent.name) for p in root.glob('*/run_manifest.csv')]
            if manifests:
                atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
            atomic_json(dict(status='COMPLETED',stage=stage,digest=digest),root/'terminal_status.json')
        except BaseException as exc:
            atomic_json(dict(status='STOPPED',stage=stage,error=repr(exc),digest=digest),root/'terminal_status.json')
            if entries:
                scientific_report(root,recover_reports(root,digest,config,entries),overhead,'PARTIAL')
            raise
        finally:
            timer.cancel()


def run_panel(root,digest,config,items,stage,workers):
    # Package __main__ is not reconstructed as the main module by Windows spawn.
    from experiments.experiment_41p.__main__ import run_group as worker

    tasks={s.g.label(item):(root,digest,config,item) for item in items}
    paths=dispatch(root,stage,worker,tasks,workers)
    return [(args[3],scenario,s.j.i41.required(root,digest,path))
            for key,args in tasks.items() for scenario,path in zip(SCENARIOS,paths[key])]


if __name__=='__main__':
    main()
