"""Fit a balanced independent panel and calibrate protected score-fusion risk."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41x import __main__ as previous
from experiments.experiment_41y import panel, reporting as output, study as y
from src.stats import fusion_risk41y as risk
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41y_cross_network_bias_aware_fusion')
REPLICATION_FIX_SOURCE='a097c648d608a25a8f695212899cdac18065dea353405cd04742a6bb101a550e'
STAGES=('smoke','baseline','replication','calibration','validation','confirmation','posterior-response')
REQUIRED=('reference_reproduction','cross_network_oracle_results','cross_network_reference_results','combined_fusion_results',
 'calibration_training_results','calibration_validation_results','risk_prediction_diagnostics','fusion_feature_ablation',
 'fusion_weight_diagnostics','uncertainty_gating_results','conditional_bias_variance','conditional_GC','support_conditioned_recovery',
 'spectral_component_oracle_results','spectral_sensitivity_diagnostics','frequency_resolved_gc_errors','spectral_risk_ablation',
 'dynamic_tracking_results','temporal_pooling_results','practical_recovery','practical_paired_effects','network_level_summary',
 'independent_confirmation','posterior_response_results')


def setup(root):
    if previous.ROOT.resolve() in (root.resolve(),*root.resolve().parents):
        raise ValueError('41Y requires a separate results directory')
    config,cohort=previous.setup(root)
    _,ref=y.x.v.historical(previous.ROOT)
    frozen=json.loads((previous.ROOT/'terminal_status.json').read_text())
    if frozen['status']!='COMPLETED' or frozen['digest']!=ref or frozen['stage']!='posterior-response':
        raise ValueError('A completed 41X diagnostic archive is required')
    old=[previous.ROOT/f for f in ('experiment_config.json','terminal_status.json','decision_summary.json',
                                    'reference_reproduction.csv','selective_oracle_results.csv')]
    old.extend(previous.ROOT/'artifacts'/f'{y.qrun.token(m)}_subspace.sha256.json' for m,_ in cohort)
    code=[*Path('experiments/experiment_41y').glob('*.py'),Path('src/stats/fusion_risk41y.py')]
    hash_file=y.r.s.g.A.file_hash
    identity={key:list(value) for key,value in panel.PARTITIONS.items()}
    flat=[seed for seeds in identity.values() for seed in seeds]
    if len(set(flat))!=len(flat) or 370121 in flat:
        raise ValueError('Invalid independent network partition')
    return dict(config,ref_x=ref,partition_41y=identity,windows_41y={k:list(v) for k,v in panel.WINDOWS.items()},
                implementation_41y={str(p):hash_file(p) for p in code},history_41y={str(p):hash_file(p) for p in old},
                draws_41y=32,thresholds_41y=dict(conditional=.90,inactive=1.05,high_frequency=1.05),
                protocol_41y='network-balanced-v1'),cohort


def conditional_target(meta):
    return (meta['scenario'],meta['window_end']) in (('N0',6000),('N2-08',11000))


def replication_fix_receipt(saved, current):
    """Describe the sole approved compatibility change for existing 41Y fits."""
    digest=y.r.s.g.A.configuration_digest
    source=digest(saved)
    if source!=REPLICATION_FIX_SOURCE:
        raise ValueError('The saved configuration is outside the verified 41Y repair')
    if {key for key in saved.keys()|current.keys() if saved.get(key)!=current.get(key)}!={'implementation_41y'}:
        raise ValueError('The 41Y repair requires unchanged numerical settings and historical inputs')
    previous_code=saved['implementation_41y']
    current_code=current['implementation_41y']
    changed={key for key in previous_code.keys()|current_code.keys() if previous_code.get(key)!=current_code.get(key)}
    if changed!={'experiments\\experiment_41y\\__main__.py','experiments\\experiment_41y\\study.py'}:
        raise ValueError('Unexpected 41Y source changes')
    return dict(checkpoint_digest=source,active_configuration_digest=digest(current),
                repair='INITIALIZE_NOMINAL_SUMMARY_BEFORE_TRACKING',verified_stage='replication')


def model_panel(models,names,nominal=False):
    answer={name:(models[key],kind,guard) for name,(key,kind,guard) in y.LEARNED.items() if name in names}
    if nominal:
        answer.update({name:(model,'SCORE-FUSE-FIXED',False) for name,model in models.items() if name.startswith('ablation_')})
    return answer


def worker(root,digest,config,group,phase,models=None,nomination=None):
    result=[]
    for meta in group:
        token=y.qrun.token(meta)
        if phase=='baseline':
            record=panel.prepare(root,digest,config,meta)
            result.append(dict(meta,termination=record['termination'],**{
                key:v for key,v in record['manifest'].items() if key not in meta},
                fit_seconds=record.get('fit_seconds',record.get('runtime')),moment_seconds=record.get('moment_seconds')))
            continue
        bundle=y.r.s.j.i41.required(root,digest,token+'_summary')
        if phase=='response':
            prior=unit(root,digest,token+'_confirmation_evaluation')
            result.extend(y.response(root,digest,config,bundle,prior['nominal']['arrays'],nomination))
            continue
        cases=panel.conditional(root,digest,config,bundle,32) if conditional_target(meta) else []
        if phase=='calibration':
            if cases:
                def labels():
                    spectral=y.spectral(root,digest,config,bundle)
                    return [row for case in cases for row in y.correction_targets(bundle,case,spectral)]
                result.extend(unit(root,digest,token+'_training_rows',labels))
            continue
        def evaluate():
            refs=['BASE',*y.REF,*y.COMBINED]
            spectral=None if phase=='replication' else y.spectral(root,digest,config,bundle)
            methods=list(y.LEARNED) if phase=='validation' else ([nomination] if nomination in y.LEARNED else [])
            learned=model_panel(models or {},methods,nominal=phase=='validation')
            nominal=y.evaluate(config,bundle,bundle,[*refs,*learned],learned,spectral)
            actual={name:model for name,model in learned.items() if name in methods}
            records=[]; held=[]
            oracle=y.oracle_weights(bundle,cases) if cases and phase=='replication' else None
            for case in cases:
                i=case['draw']
                records.append(unit(root,digest,f'{token}_{phase}_draw{i:02d}',lambda:y.evaluate(
                    config,bundle,case,[*refs[1:],*actual],actual,spectral)))
                if oracle is not None and i>=16:
                    reference=[y.x.POST,y.x.GLS,'FUSE-FIXED-41W','FUSE-JOINT-PSD-0.20']
                    held.append(unit(root,digest,f'{token}_oracle_{i:02d}',lambda:y.evaluate(
                        config,bundle,case,[*reference,*y.x.ORACLES],oracle=oracle)))
            component=[]; sensitivity=[]
            if spectral is not None:
                component=y.component_oracles(config,bundle,nominal['arrays']['PROJECTED-SUPPORT-GATED'])
                sensitivity=[dict(meta,target=i,source=j,step=value['step'],derivative_check=value['check_error'],
                    **dict(zip(y.SPEC_COLUMNS,value['norm']))) for (i,j),value in spectral['edges'].items()]
            return dict(nominal=nominal,conditional=records,oracle=held,component=component,sensitivity=sensitivity,
                        targets=len(cases),peak_RSS=y.x.memory_use())
        value=unit(root,digest,f'{token}_{phase}_evaluation',evaluate)
        result.append(value)
    return result


def dispatch(root,digest,config,tasks,phase,workers,models=None,nomination=None):
    from experiments.experiment_41y.__main__ import worker as run
    groups={}
    for meta in tasks:
        group=(meta['seed'],meta['rho'],meta['scenario'])
        groups.setdefault(group,[]).append(meta)
    if phase=='baseline':
        for meta in tasks:
            seed=meta['seed']
            if seed not in panel.ARCHIVED:
                unit(root,digest,f'NETWORK_{seed}',lambda:panel.n.archive_model(config,meta,True))
    workers=min(workers,len(groups))
    start=monotonic(); records=[]; manifest=[]; tty=sys.stderr.isatty()
    done_count=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(run,root,digest,config,rows,phase,models,nomination):name for name,rows in groups.items()}
        try:
            while pending:
                ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in ready:
                    key=pending.pop(future)
                    try:
                        records.extend(future.result())
                    except Exception as exc:
                        manifest.append(dict(seed=key[0],rho=key[1],scenario=key[2],status='FAILED',error=repr(exc)))
                        atomic_csv(manifest,root/'progress'/f'{phase}_manifest.csv')
                        raise
                    manifest.append(dict(seed=key[0],rho=key[1],scenario=key[2],status='COMPLETED'))
                    done_count+=len(groups[key])
                if ready:
                    atomic_csv(manifest,root/'progress'/f'{phase}_manifest.csv')
                if ready or tty:
                    filled=20*done_count//len(tasks)
                    elapsed=monotonic()-start
                    eta=f'{elapsed*(len(tasks)-done_count)/max(done_count,1)/60:.1f} min' if done_count else 'pending'
                    line=f'41Y {phase} [{"#"*filled}{"-"*(20-filled)}] {done_count}/{len(tasks)} | workers {min(workers,len(pending))}/{workers} | ETA {eta}'
                    print(('\r' if tty else '')+line.ljust(112),end='' if tty else '\n',file=sys.stderr,flush=True)
        except BaseException:
            atomic_json(dict(phase=phase),root/'_PAUSE_REQUESTED')
            for f in pending:
                f.cancel()
            raise
    if tty:
        print(file=sys.stderr)
    return records


def smoke(root,digest,config,cohort):
    checks=[]
    for meta,entry in (pair for pair in cohort if pair[0]['scenario']=='N0' and pair[0]['window_end']==6000):
        c=y.x.v.context(root,digest,config,meta,entry)
        prior=y.r.s.j.i41.required(previous.ROOT,config['ref_x'],y.qrun.token(meta)+'_subspace')
        prep,mem,confidence,_=y.x.inputs(c,config)
        w=y.w
        post,obs=(prep['reps'][i] for i in ('POST-EXPECTED','GLS-NC'))
        projected=y.x.projects(c,post,obs,prep['post_res'],prep['obs_res'],mem,confidence)
        rows=dict(projected=projected,post=post,obs=obs,mem=mem)
        for name in y.REF:
            expected=prior['arrays'][name]
            actual=y.archive_style(c,dict(gls=prep['gls']),rows,name)[0]
            values=[]
            y.x.s.check(values,name+' 41X coefficient replay',actual,expected,atol=2e-9,rtol=1e-8)
            checks.extend(dict(meta,**q) for q in values)
        for name in y.COMBINED:
            a,edge,_,_,radius=y.combined(c,projected,name)
            np.testing.assert_array_equal(a[:,~c['protected']],c['A'][:,~c['protected']])
            assert radius<y.d.q.RADIUS and len(edge)==20
            checks.append(dict(meta,check=name+' preserves support and stability',status='PASS'))
    # Independent archive audit exercises rank EWMA replay against 41N maps.
    sample=panel.jobs('TRAIN')[0]
    manifest=panel.prepare(root,digest,config,sample,False)
    checks.append(dict(sample,check='Independent 41N data and Rank-EWMA-080 map compatibility',status='PASS'))
    features=[{field:float(i+j%5) for j,field in enumerate(risk.FEATURES)} for i in range(12)]
    networks=np.repeat(panel.PARTITIONS['TRAIN'],4)
    m=-np.full(12,.25); v=np.ones(12)
    model,cv=risk.train(features,m,v,networks,risk.FULL,'linear')
    np.testing.assert_allclose(risk.predict(model,features)['weights'],.25,atol=1e-12)
    assert len({r['held_network'] for r in cv})==3 and all('truth' not in key for key in model['columns'])
    checks.append(dict(check='Grouped scalar risk, fold isolation and observable inference',status='PASS'))
    return checks,manifest


def datasets(records):
    tables={key:pd.DataFrame([row for result in records for row in result['nominal'][key]])
            for key in ('recovery','edges','support','frequency')}
    for key in ('component','sensitivity'):
        tables[key]=pd.DataFrame([row for result in records for row in result[key]])
    draws=[entry for result in records for entry in result['conditional']]
    if draws:
        bias,gc,edges=output.xr.conditional(draws)
        partition=tables['recovery'][['seed','partition']].drop_duplicates()
        tables.update(bias=bias.merge(partition,on='seed',validate='many_to_one'),gc=gc,conditional_edges=edges)
    else:
        tables.update(bias=pd.DataFrame(),gc=pd.DataFrame(),conditional_edges=pd.DataFrame())
    held=[entry for result in records for entry in result['oracle']]
    tables['oracle']=output.oracle(output.xr.conditional(held)[0]) if held else pd.DataFrame()
    return tables


def winner(checks):
    methods={}
    for row in checks:
        methods.setdefault(row['method'],[]).append(row)
    eligible={name:rows for name,rows in methods.items() if len(rows)==2 and all(row['status']=='PASS' for row in rows)}
    return min(eligible,key=lambda name:(max(row['conditional_ratio'] for row in eligible[name]),name)) if eligible else None


def aggregate(root,tables):
    def emit(name,frame):
        if len(frame):
            atomic_csv(frame,root/(name+'.csv'))
    cols=set().union(*(table.keys() for table in tables.values()))
    data={key:pd.concat([t[key] for t in tables.values() if key in t],ignore_index=True) for key in cols}
    recovery=data['recovery']; edges=data['edges']; bias=data['bias']; gc=data['gc']
    pairs=pd.concat([output.paired(part) for _,part in recovery.groupby('partition')],ignore_index=True)
    models=recovery.method.isin(y.LEARNED)
    emit('cross_network_reference_results',recovery.loc[recovery.method.isin(['BASE',*y.REF])])
    emit('combined_fusion_results',recovery.loc[recovery.method.isin(y.COMBINED)])
    emit('cross_network_oracle_results',data['oracle'])
    emit('conditional_bias_variance',bias)
    emit('conditional_GC',gc)
    emit('support_conditioned_recovery',data['support'])
    emit('frequency_resolved_gc_errors',data['frequency'])
    emit('fusion_weight_diagnostics',edges[[*output.KEY,'partition','method','target','source','alpha','eligible','active']])
    emit('spectral_component_oracle_results',data['component'])
    emit('spectral_sensitivity_diagnostics',data['sensitivity'])
    emit('calibration_validation_results',recovery.loc[models&recovery.partition.eq('VALIDATION')])
    emit('fusion_feature_ablation',recovery.loc[recovery.method.str.startswith('ablation_')])
    emit('spectral_risk_ablation',recovery.loc[recovery.method.isin(['PROJECTED-BIAS-AWARE','PROJECTED-INACTIVE-RISK',
                             'PROJECTED-SPECTRAL-RISK','PROJECTED-COEFFICIENT-SPECTRAL'])])
    emit('temporal_pooling_results',recovery.loc[recovery.method.isin((*y.COMBINED,*y.x.TEMP))])
    emit('dynamic_tracking_results',recovery.loc[recovery.scenario.ne('N0')])
    emit('practical_recovery',recovery)
    emit('practical_paired_effects',pairs)
    cols=['GC_NRMSE_change','GC_AUPRC_change','GC_RMSE_high_change','RelErr_A_change','protected_amplitude_RMSE_change']
    emit('network_level_summary',pairs.groupby(['partition','seed','rho','method','baseline'],as_index=False)[cols].median())
    raw=data['conditional_edges']
    if 'predicted_reduction' in raw:
        candidates=raw.loc[raw.predicted_reduction.notna()].copy()
        ref=raw.loc[raw.method.eq(y.x.POST),[*output.xr.EDGE,'draw','accepted_delta']].rename(columns={'accepted_delta':'POST_delta'})
        match=candidates.merge(ref,on=[*output.xr.EDGE,'draw'],validate='many_to_one')
        match['observed_reduction']=(match.POST_delta-match.oracle_accepted)**2-(match.accepted_delta-match.oracle_accepted)**2
        emit('risk_prediction_diagnostics',match[[*output.xr.EDGE,'draw','method','partition','active','predicted_reduction','observed_reduction']])
        match['outside']=match.out_of_domain.astype(bool)
        match['zero_weight']=match.alpha.eq(0.)
        emit('uncertainty_gating_results',match.groupby(['partition','seed','rho','method'],as_index=False)[
            ['outside','zero_weight','predicted_reduction','observed_reduction']].mean())
    return recovery,bias,data['oracle'],data['component'],data['sensitivity'],data['frequency'],pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='posterior-response')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use a positive worker count')
    root=y.r.s.g.A.native(args.results_dir)
    config,cohort=setup(root)
    digest=y.r.s.g.A.configuration_digest(config)
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,3,psutil.cpu_count(logical=False) or 1,max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.8)))
    start=perf_counter()
    with exclusive_run(root/'_RUNNING.lock'):
        cfg=root/'experiment_config.json'
        saved_config=json.loads(cfg.read_text()) if cfg.exists() else config
        if cfg.exists() and not args.resume:
            parser.error('Use --resume with the frozen 41Y configuration')
        if saved_config!=config:
            receipt_path=root/'replication_fix_receipt.json'
            try:
                receipt=replication_fix_receipt(saved_config,config)
                if json.loads(receipt_path.read_text())!=receipt:
                    raise ValueError('The verified repair receipt does not match the active code')
                digest=receipt['checkpoint_digest']
            except (OSError,ValueError) as error:
                parser.error(f'Cannot resume the frozen 41Y run. {error}')
        requested=args.through_stage
        status_file=root/'terminal_status.json'
        if status_file.exists() and args.resume:
            last=json.loads(status_file.read_text())
            if last['status']=='COMPLETED':
                requested=max(requested,last['requested_stage'],key=STAGES.index)
        desired=STAGES.index(requested)
        (root/'_PAUSE_REQUESTED').unlink(missing_ok=True)
        atomic_json(saved_config,cfg)
        all_jobs={role:panel.jobs(role) for role in panel.PARTITIONS}
        atomic_json(dict(historical_development=[370121],partitions=config['partition_41y'],
                         confirmation_access='AFTER_FROZEN_VALIDATION_PASS'),root/'network_partition_manifest.json')
        atomic_json(dict(jobs=all_jobs,conditional_targets=[m for jobs in all_jobs.values() for m in jobs if conditional_target(m)]),
                    root/'experiment_manifest.json')
        atomic_json(dict(groups=risk.GROUPS,columns=risk.FEATURES,entry_point='experiments.experiment_41y.study.learned_update',
                         scope='OBSERVABLE_SINGLE_STREAM',unavailable=['historical_rollback','repeated_noise_uncertainty']),root/'feature_manifest.json')
        atomic_json(dict(version=1,ridge=[1.,10.],group_split='LEAVE_ONE_TRAIN_NETWORK_OUT',spectral_weight=.25,
                         inactive_weight=.25,weight_bounds=[0.,1.],gamma=[1.,.5,.25,.125],models=list(y.LEARNED),
                         thresholds=config['thresholds_41y']),root/'calibration_config.json')
        reference_seconds=float(pd.read_csv(y.qrun.SOURCE_P/'downstream_runtime.csv').seconds.median())
        resources=dict(workers=workers,planned_networks={p:len(a) for p,a in panel.PARTITIONS.items()},
            baseline_fits={p:len(q) for p,q in all_jobs.items()},historical_fit_seconds_median=reference_seconds,
            estimated_total_baseline_wall_seconds=60*reference_seconds/workers,conditional_targets=24,
            noise_draws_per_target=32,new_batched_smoother_passes_max=24,registered_learned_policies=len(y.LEARNED),
            derivative_frequency_evaluations_per_target=42,maximum_spectral_derivative_GC_evaluations=1764,
            maximum_response_smoother_calls=56)
        atomic_json(resources,root/'runtime_summary.json')
        y.qrun.save_text(root/'methodology.md',"""# 41Y pilot methodology

The independent pilot fixes three training networks, one validation network and two confirmation networks. 370121 remains the historical development reference. The 370122 and 370123 training streams reuse 41N context probes and replay their registered Rank-EWMA-080 maps. Other seeds use the historical independent VARX generator, shared C and R, and the same ten-step context initializer. The final baseline uses the existing 1,500-sweep Full VB implementation and the same convergence requirement as 41X. Independent confirmation fits begin after the validation policy is frozen.

Each network uses both stimulus AR(1) persistence conditions and five disjoint target windows per condition. N0 supplies the same stationary coefficient regime used before the N2 rewiring at sample 5000. N2-04 is read at 6000 and 8000, and N2-08 at 6000 and 11000. The existing abrupt scenario places the transition at the boundary between windows. The early target begins at that boundary. Temporal delay and alarms use the 1000-sample resolution of the frozen historical blocks, expressed in the final target coordinates and labeled as retrospective diagnostics.

The controller shares posterior-defined SELF nuisance geometry and bounded rays with 41X. Estimates of signed posterior risk and the nonnegative disagreement energy come from paired training labels. Predictors use single-stream block statistics, projected scores, support history, geometry and current observability. Ridge tuning groups entire networks. Conditional oracle training uses draws 0–15 and held evaluation uses 16–31. Calibration uses the full training draws. Validation and confirmation use independent network-specific matched 32-draw schedules. The spectral surrogate uses central differences of the project's actual spectral GC statistic, with the first ray checked at half the step. High-band risk is scaled using TRAIN-only curvature. Stability is enforced by the established admissible-update guard. The small pilot compares ridge, logistic gating and piecewise conditional-risk policies. A neural predictor and recurrent feedback are deferred.

Validation requires at least 10% lower accepted conditional MSE in both stimulus conditions, the established coefficient and GC safeguards, and no deterioration of GC ranking or material high-frequency or inactive GC deterioration in N2-08. The chosen policy and training normalization are frozen before either confirmation network is fitted. Independent confirmation requires both networks to meet the gates. The final one-step response uses the two original anchors and the equal-norm posterior control.
""")
        stage='smoke'; decision=dict(stages={name:'NOT_REQUESTED' for name in STAGES},classification='PILOT_NOT_RUN')
        def status(state,**extra):
            atomic_json(dict(status=state,stage=stage,digest=digest,**extra),status_file)
        def run(phase,tasks,models=None,selection=None):
            nonlocal stage
            stage=phase
            status('RUNNING')
            return dispatch(root,digest,config,tasks,phase,workers,models,selection)
        baselines=[]; all_tables={}
        response=pd.DataFrame()
        recovery,bias,oracle,components,sensitivity,frequency,paired=(pd.DataFrame() for _ in range(7))
        try:
            status('RUNNING')
            check,example=unit(root,digest,'SMOKE',lambda:smoke(root,digest,config,cohort))
            atomic_csv(check,root/'reference_reproduction.csv')
            atomic_json(dict(smoke=example,baseline_fits=baselines),root/'data_generation_manifest.json')
            decision['stages']['smoke']='COMPLETED'
            if desired>=1:
                print(f"41Y baseline estimate across all partitions {resources['estimated_total_baseline_wall_seconds']/3600:.1f} h with {workers} workers",flush=True)
                baselines.extend(run('baseline',all_jobs['TRAIN']))
                ready=all(row['termination']=='CONVERGED' for row in baselines)
                decision['stages']['baseline']='TRAIN_COMPLETED' if ready else 'UNEVALUATED_TRAIN_BASELINE_NONCONVERGENCE'
                atomic_json(dict(smoke=example,baseline_fits=baselines),root/'data_generation_manifest.json')
                independent={seed:{row['network_sha256'] for row in baselines if row['seed']==seed} for seed in panel.PARTITIONS['TRAIN']}
                if any(len(ids)!=1 for ids in independent.values()) or len({next(iter(ids)) for ids in independent.values()})!=3:
                    raise ValueError('Network identity differs within or overlaps across training partitions')
                if desired>=2 and ready:
                    records=run('replication',all_jobs['TRAIN'])
                    all_tables['TRAIN']=datasets(records)
                    aggregate(root,all_tables)
                    decision['stages']['replication']='COMPLETED'
                    potential=output.has_potential(all_tables['TRAIN']['oracle'],panel.PARTITIONS['TRAIN'])
                    decision['oracle_potential_train']=potential
                    decision['classification']='ORACLE_POTENTIAL_REPLICATED_CALIBRATION_PENDING' if potential else 'CROSS-NETWORK-ORACLE-POTENTIAL-NOT-CONFIRMED'
                    if desired>=3 and potential:
                        started=perf_counter()
                        labels=pd.DataFrame(run('calibration',all_jobs['TRAIN']))
                        if set(labels.seed)!=set(panel.PARTITIONS['TRAIN']):
                            raise ValueError('Calibration rows came from an unexpected network partition')
                        models,cv,details=unit(root,digest,'TRAINED_MODELS',lambda:y.calibration(labels))
                        atomic_json(dict(models=models,details=details),root/'trained_models.json')
                        atomic_csv(cv,root/'calibration_training_results.csv')
                        resources['calibration_elapsed_seconds']=perf_counter()-started
                        decision['stages']['calibration']='COMPLETED'
                        decision['classification']='CALIBRATION_COMPLETED_VALIDATION_PENDING'
                        if desired>=4:
                            val=run('baseline',all_jobs['VALIDATION']); baselines.extend(val)
                            atomic_json(dict(smoke=example,baseline_fits=baselines),root/'data_generation_manifest.json')
                            val_ids={row['network_sha256'] for row in val}
                            train_ids={value for ids in independent.values() for value in ids}
                            if len(val_ids)!=1 or val_ids&train_ids:
                                raise ValueError('Validation network identity overlaps training')
                            if all(row['termination']=='CONVERGED' for row in val):
                                records=run('validation',all_jobs['VALIDATION'],models)
                                t=all_tables['VALIDATION']=datasets(records)
                                aggregate(root,all_tables)
                                policies=[*y.LEARNED,*y.COMBINED,'SCORE-FUSE-SUPPORT-GATED','PROJECTED-41W-CHANGE-AWARE']
                                checks=output.checks(t['bias'],t['gc'],t['recovery'],policies,reference_seconds)
                                selected=winner(checks)
                                decision.update(validation=checks,nomination=selected)
                                decision['stages']['validation']='COMPLETED'
                                decision['classification']='ORACLE-POTENTIAL-WITH-WEAK-RISK-PREDICTABILITY' if selected is None else 'VALIDATION_PASSED_CONFIRMATION_PENDING'
                                atomic_csv([dict(seed=q['seed'],rho=q['rho'],method=q['method'],status=q['status'],
                                             conditional_ratio=q['conditional_ratio'],**q['checks']) for q in checks],root/'validation_gates.csv')
                                if desired>=5 and selected:
                                    freeze=dict(candidate=selected,models=models,train=list(panel.PARTITIONS['TRAIN']),
                                        validation=list(panel.PARTITIONS['VALIDATION']),confirmation=list(panel.PARTITIONS['CONFIRMATION']),
                                        pooling='41W_CAUSAL_IN_CURRENT_SUBSPACE',acceptance='41X',thresholds=config['thresholds_41y'])
                                    stored=unit(root,digest,'CONFIRMATION_FREEZE',lambda:freeze)
                                    if stored!=freeze:
                                        raise ValueError('Previously frozen confirmation policy differs')
                                    atomic_json(freeze,root/'confirmation_frozen_policy.json')
                                    conf=run('baseline',all_jobs['CONFIRMATION']); baselines.extend(conf)
                                    atomic_json(dict(smoke=example,baseline_fits=baselines),root/'data_generation_manifest.json')
                                    conf_ids={row['network_sha256'] for row in conf}
                                    if len(conf_ids)!=2 or conf_ids&(train_ids|val_ids):
                                        raise ValueError('Confirmation network overlaps the development partitions')
                                    if all(row['termination']=='CONVERGED' for row in conf):
                                        data=run('confirmation',all_jobs['CONFIRMATION'],models,selected)
                                        t=all_tables['CONFIRMATION']=datasets(data)
                                        aggregate(root,all_tables)
                                        result=output.checks(t['bias'],t['gc'],t['recovery'],[selected],reference_seconds)
                                        confirmed=len(result)==4 and all(row['status']=='PASS' for row in result)
                                        decision['confirmation']=result
                                        decision['stages']['confirmation']='COMPLETED'
                                        decision['classification']=('INDEPENDENTLY-CONFIRMED-PRACTICAL-IMPROVEMENT' if confirmed else
                                                                    'VALIDATION-IMPROVEMENT-WITHOUT-GENERALIZATION')
                                        atomic_csv([dict(seed=q['seed'],rho=q['rho'],method=q['method'],status=q['status'],
                                             conditional_ratio=q['conditional_ratio'],**q['checks']) for q in result],root/'independent_confirmation.csv')
                                        if desired>=6 and confirmed:
                                            subset=[m for m in all_jobs['CONFIRMATION'] if conditional_target(m)]
                                            response=pd.DataFrame(run('response',subset,models,selected))
                                            atomic_csv(response,root/'posterior_response_results.csv')
                                            decision['stages']['posterior-response']='COMPLETED'
                                            valid=response.query("status=='VALID' and anchor=='updated'")
                                            table=valid.groupby(['seed','rho','method']).absolute_score_error.median().unstack()
                                            if len(table)==4 and (table['RESPONSE-BIAS-AWARE-41Y']<table['RESPONSE-EQUAL-NORM']).all():
                                                decision['classification']='INDEPENDENTLY-CONFIRMED-POSITIVE-POSTERIOR-RESPONSE'
                                        elif desired>=6:
                                            decision['stages']['posterior-response']='DEFERRED_BY_CONFIRMATION_GATE'
                                    else:
                                        decision['stages']['confirmation']='UNEVALUATED_BASELINE_NONCONVERGENCE'
                                elif desired>=5:
                                    decision['stages']['confirmation']='DEFERRED_BY_VALIDATION_GATE'
                                    decision['stages']['posterior-response']='DEFERRED_BY_VALIDATION_GATE'
                            else:
                                decision['stages']['validation']='UNEVALUATED_BASELINE_NONCONVERGENCE'
                    elif desired>=3:
                        decision['stages']['calibration']='DEFERRED_BY_ORACLE_REPLICATION_GATE'
                elif desired>=2:
                    decision['stages']['replication']='UNEVALUATED_BASELINE_NONCONVERGENCE'
            if all_tables:
                recovery,bias,oracle,components,sensitivity,frequency,paired=aggregate(root,all_tables)
                output.figures(root,recovery,bias,oracle,components,sensitivity,frequency,response,paired)
            file_stage={'independent_confirmation':'confirmation','posterior_response_results':'posterior-response',
                        'calibration_training_results':'calibration','calibration_validation_results':'validation'}
            for filename in REQUIRED:
                artifact=root/(filename+'.csv')
                current=decision['stages'].get(file_stage.get(filename),'DEFERRED_OR_NOT_REQUESTED')
                if not artifact.exists():
                    atomic_csv([dict(status=current)],artifact)
            atomic_json(dict(smoke=example,baseline_fits=baselines),root/'data_generation_manifest.json')
            resources.update(baseline_fits_completed=len(baselines),elapsed_seconds=perf_counter()-start,
                             peak_reporting_process_bytes=y.x.memory_use())
            for name in ('history_41y','archive_41x','signatures_41v'):
                if not all(y.r.s.g.A.file_hash(Path(path))==expect for path,expect in config[name].items()):
                    raise ValueError('A historical input changed during 41Y')
            atomic_json(resources,root/'runtime_summary.json')
            atomic_json(decision,root/'decision_summary.json')
            output.report(root,decision,resources,oracle,paired,components)
            status('COMPLETED',requested_stage=requested)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


if __name__=='__main__':
    main()
