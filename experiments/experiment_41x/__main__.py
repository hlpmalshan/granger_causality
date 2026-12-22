"""Checkpointed protected-subspace fusion and gated posterior feedback."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import sys
from time import monotonic
from traceback import format_exc

import pandas as pd
import psutil

from experiments.experiment_41x import reporting as out, study as x
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41x_bias_aware_subspace_fusion')
STAGES=('smoke','subspace','oracle','conditional-noise','posterior-response','feedback','confirmation')
REQUIRED=('reference_reproduction','support_conditioned_recovery','selective_oracle_results','projected_score_diagnostics',
          'projected_curvature_diagnostics','nuisance_leakage_diagnostics','score_curvature_ablation','fusion_weight_diagnostics',
          'bias_aware_calibration_results','fusion_feature_ablation','temporal_pooling_results','temporal_change_tracking',
          'conditional_bias_variance','conditional_GC','practical_recovery','practical_paired_effects',
          'posterior_response_results','feedback_trajectories','independent_confirmation')
KEY=x.u.KEY


def setup(root):
    config,cohort=x.v.setup(root)
    roots=(x.u.ROOT,x.v.ROOT,x.WROOT)
    paths=[]
    for parent in roots:
        if parent.resolve() in (root.resolve(),*root.resolve().parents):
            raise ValueError('41X requires an isolated results directory')
        _,digest=x.v.historical(parent)
        stage=json.loads((parent/'terminal_status.json').read_text())
        if stage['status']!='COMPLETED' or stage['digest']!=digest:
            raise ValueError(f'Completed matching archive required: {parent}')
        decision_file='practical_gate_decision.json' if parent==x.u.ROOT else 'decision_summary.json'
        paths.extend(parent/name for name in ('experiment_config.json','terminal_status.json',decision_file))
    _,ref=x.v.historical(x.WROOT)
    manifest=pd.read_csv(x.WROOT/'artifact_reuse_manifest.csv') if (x.WROOT/'artifact_reuse_manifest.csv').exists() else None
    if manifest is not None and len(manifest)!=12:
        raise ValueError('41W cohort does not match the registered 12 targets')
    for meta,_ in cohort:
        token=x.qrun.token(meta)
        paths.extend(x.WROOT/'artifacts'/f'{token}{suffix}.sha256.json' for suffix in ('_A','_BCD','_temporal'))
        if (meta['scenario'],meta['window_end']) in (('N0',6000),('N2-08',11000)):
            paths.append(x.WROOT/'artifacts'/f'{token}_noise_moments.sha256.json')
            paths.extend(x.WROOT/'artifacts'/f'{token}_DRAW{i:02d}.sha256.json' for i in range(32))
    code=[*Path('experiments/experiment_41x').glob('*.py'),Path('src/stats/subspace_fusion41x.py')]
    prior=x.r.s.g.A.file_hash
    config.update(ref_w=ref,archive_41x={str(path):prior(path) for path in paths},
                  implementation_41x={str(path):prior(path) for path in code},grid_41x=list(x.GRID),
                  thresholds_41x=dict(conditional=.90,inactive=1.05,response=.98,updates=3,training_draws=16))
    return config,cohort


def task(root,digest,config,meta,entry,stage,nomination):
    c=x.v.context(root,digest,config,meta,entry)
    token=x.qrun.token(meta)
    if stage=='subspace':
        return unit(root,digest,token+'_subspace',lambda:x.nominal(c,config))
    if stage in ('oracle','conditional-noise'):
        return unit(root,digest,token+'_'+stage,lambda:x.conditional_case(root,digest,c,config,stage=='oracle'))
    if stage=='posterior-response':
        A=x.r.s.j.i41.required(root,digest,token+'_subspace')['arrays']
        return unit(root,digest,f'{token}_{nomination}_response',lambda:x.one_step(root,digest,c,config,nomination,A))
    if stage=='feedback':
        return unit(root,digest,f'{token}_{nomination}_feedback',lambda:x.feedback(root,digest,c,config,nomination))
    raise ValueError(stage)


def panel(root,digest,config,cohort,stage,workers,nomination=None):
    from experiments.experiment_41x.__main__ import task as worker

    total=len(cohort)
    workers=min(workers,total)
    tty=sys.stderr.isatty()
    started=monotonic()
    results={}
    manifest=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        active={pool.submit(worker,root,digest,config,m,e,stage,nomination):x.qrun.token(m) for m,e in cohort}
        try:
            while active:
                done,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    key=active.pop(future)
                    try:
                        results[key]=future.result()
                        manifest.append(dict(target=key,status='COMPLETED'))
                    except Exception:
                        manifest.append(dict(target=key,status='FAILED',error=format_exc()))
                        atomic_csv(manifest,root/stage/'run_manifest.csv')
                        raise
                if done:
                    atomic_csv(manifest,root/stage/'run_manifest.csv')
                if done or tty:
                    completed=len(results)
                    filled=20*completed//total
                    eta=f'{(monotonic()-started)*(total-completed)/completed/60:.1f} min' if completed else 'pending'
                    info=(f'41X {stage} [{"#"*filled}{"-"*(20-filled)}] {completed}/{total} '
                          f'| workers {min(workers,len(active))}/{workers} | ETA {eta}')
                    print(('\r' if tty else '')+info.ljust(112),end='' if tty else '\n',file=sys.stderr,flush=True)
        except BaseException:
            for f in active:
                f.cancel()
            raise
    if tty:
        print(file=sys.stderr)
    return [results[x.qrun.token(m)] for m,_ in cohort]


def methodology(root):
    x.qrun.save_text(root/'methodology.md',"""# 41X frozen design

The 41U exact posterior expected residualization and 41W archived 995-transition joint scatter are read with checksums. The two rho settings are AR(1) input persistence values. They share the original measurement noise model. The 41V frozen-parameter RTS machinery supplies one-step posterior recomputation. No baseline VB is refitted.

Every row uses a posterior SELF nuisance Schur solve to define a common design for observation and posterior scores. Updates act along the original protected rays. The existing 5% trace anchor, bounded amplitude solve and stability backtracking retain their historical values. Reduced PSD fusion projects a common joint scatter of projected lags and the residual at the original anchor after posterior-diagonal standardization, then floors projected curvature at 5% of posterior curvature in generalized eigenvalues. The curvature ablations use the same floor. These are hybrid estimating equations. Profile leakage is recorded separately.

The risk-minimizing oracle uses the unconstrained common-curvature correction endpoints on draws 0–15, with clipped scalar weights. Actual coupled and bounded updates are evaluated only on draws 16–31. The fixed active-only oracle uses weight 0.20 on true-active protected edges. The score-space oracle uses the diagnostic correction-space estimated weights in a coupled score update. Truth is excluded from practical feature construction and step selection.

Practical support weighting uses past observed Rank-EWMA-080 selection frequency, magnitude relative to a block estimand and score sign agreement. Reliability combines paired variance of disagreement, historical direction persistence, curvature and pooled/local agreement. A nonzero reliability weight can be chosen when a variance-only rule is zero. Bias-aware supervised calibration requires multiple independent compatible fitted networks. The compatible archive holds one network, so the supervised estimator and its calibration error are deferred. Confidence and uncertainty bins are diagnostic only.

Projection commutes with linear scatter averaging when the current design and anchor are held fixed. All historical windows are reprojected in the current row's coordinate system. Fixed EWMA uses retention 0.80. Adaptive EWMA discounts according to consecutive projected score contrasts, normalized by the two score magnitudes, and a running past-median threshold. Historical contrast labels are retrospective diagnostics in the target coordinates. The uncertainty variant further discounts disagreement with the current window. The 41W pre-projection covariance-change detector is carried as a comparator. Dependent lag rows require a different observation model from independent Wishart scatter. [Covariance smoothing paper](https://cansl.isr.umd.edu/simonlab/pubs/AbeysekaraEtAlACSSC2024.pdf#page=3)

The 41W gate uses common matched accepted-delta errors, averaged per edge then across the condition, and retains all leakage, stability and recovery thresholds. The conditional stage opens when a held-draw oracle improves in both conditions or a registered practical method improves protected amplitude in both archived conditions. When no practical candidate qualifies, the one-step posterior response is restricted to the two early N0 targets, with the fixed 0.20 score policy predeclared. The full panel opens only after conditional qualification. Recurrent feedback additionally requires 2% better normalized fixed-anchor score error, improvement in at least four of six targets per condition, improvement over the equal-norm control and at most 5% inactive GC increase. It uses three accepted rounds at most, a cumulative amplitude box, stabilization checks, likelihood and observation-score consistency, and rollback. Held likelihood uses the separate simulated observation trial from the historical target loader, with fitting confined to the archived target trial.
""")


def reference_reproduction(root,archive):
    value=pd.read_csv(x.WROOT/'conditional_bias_variance.csv')
    expected=value.loc[value.stage.eq('accepted_delta')&value.method.isin(x.REF.values())].copy()
    labels={source:name for name,source in x.REF.items()}
    expected['method']=expected.method.map(labels)
    sources=archive.loc[archive.stage.eq('accepted_delta')&archive.method.isin(labels.values())]
    # Archive evidence on the held draw half is evaluated separately. The exact
    # all-draw reproduction uses the original 41W draw-level records when present.
    if sources.draws.eq(32).all() and len(sources):
        fields=['correction_MSE','amplitude_MSE']
        ids=[*out.EDGE,'method']
        matched=sources.merge(expected,on=ids,validate='one_to_one',suffixes=('','_41W'))
        if len(matched)!=len(expected) or len(matched)!=len(sources):
            raise ValueError('Conditional reference archive has different matched edge coverage')
        checks=[]
        for field in fields:
            x.s.check(checks,'41W conditional '+field,matched[field],matched[field+'_41W'],atol=1e-10)
        frame=pd.read_csv(root/'reference_reproduction.csv')
        atomic_csv(pd.concat([frame,pd.DataFrame(checks)],ignore_index=True),root/'reference_reproduction.csv')


def change_evaluation(root,config,cohort,frame):
    import numpy as np

    labels=[]
    for meta,_ in cohort:
        item=x.qrun.item_for(meta)
        name=f'{x.r.s.g.label(item)}_{meta["scenario"]}_STREAM'
        stream=x.w.structure.archive_unit(config,name)
        starts=np.arange(1000,meta['window_end']+1,1000)
        blend=stream['blend'][starts-1]
        changed=np.linalg.norm(stream['base']-stream['post'],axis=(0,2))>1e-12
        for end,amount in zip(starts[1:],np.diff(blend)):
            labels.extend(dict(meta,target=target,history_end=int(end),transition=float(amount),
                               simulated_change=bool(flag and abs(amount)>.05)) for target,flag in enumerate(changed))
    tracked=frame.merge(pd.DataFrame(labels),on=[*KEY,'target','history_end'],validate='one_to_one')
    tracked['false_alarm']=tracked.alarm&~tracked.simulated_change
    tracked['missed_change']=~tracked.alarm&tracked.simulated_change
    rows=[]
    for keys,block in tracked.groupby([*KEY,'target']):
        events=block.loc[block.simulated_change,'history_end']
        detected=block.loc[block.alarm,'history_end']
        first=events.min() if len(events) else np.nan
        after=detected.loc[detected>=first]
        rows.append(dict(zip([*KEY,'target'],keys),first_simulated_change=first,
                         first_alarm_delay_samples=after.min()-first if len(after) else np.nan,
                         false_alarms=int(block.false_alarm.sum()),missed_change_blocks=int(block.missed_change.sum()),
                         scope='RETROSPECTIVE_TARGET_COORDINATES'))
    atomic_csv(rows,root/'temporal_change_summary.csv')
    return tracked


def classification(decision,oracle,eligible,practical,response,feedback):
    if not feedback.empty:
        stage='POSITIVE-POSTERIOR-RESPONSE'
    elif decision['response_gate'] and all(x['passes'] for x in decision['response_gate']):
        stage='POSITIVE-POSTERIOR-RESPONSE'
    elif practical:
        stage='PRACTICAL-IMPROVEMENT-WITHOUT-POSTERIOR-RESPONSE'
    elif any(name.startswith('PROJECTED-EWMA') or name in x.TEMP[1:] for name in eligible):
        stage='TEMPORAL-FUSION-IMPROVEMENT'
    elif eligible:
        stage='SUBSPACE-FUSION-IMPROVEMENT'
    elif decision['stages']['E']!='COMPLETED':
        stage='ARCHIVED_DIAGNOSTICS_INCOMPLETE'
    else:
        stage='ORACLE-POTENTIAL-BUT-INSUFFICIENT-OBSERVABLE-INFORMATION' if oracle else 'NO-SELECTIVE-FUSION-POTENTIAL'
    return stage


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='feedback')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use a positive worker count')
    root=x.r.s.g.A.native(args.results_dir)
    config,cohort=setup(root)
    digest=x.r.s.g.A.configuration_digest(config)
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,3,psutil.cpu_count(logical=False) or 1,max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.8)))
    with exclusive_run(root/'_RUNNING.lock'):
        path=root/'experiment_config.json'
        if path.exists() and (not args.resume or json.loads(path.read_text())!=config):
            parser.error('Use --resume with the frozen 41X configuration')
        requested=args.through_stage
        saved_status=root/'terminal_status.json'
        if args.resume and saved_status.exists():
            previous=json.loads(saved_status.read_text())
            if previous.get('status')=='COMPLETED':
                requested=max(requested,previous['requested_stage'],key=STAGES.index)
        desired=STAGES.index(requested)
        atomic_json(config,path)
        methodology(root)
        subset=[(m,e) for m,e in cohort if (m['scenario'],m['window_end']) in (('N0',6000),('N2-08',11000))]
        smoke=[(m,e) for m,e in subset if m['scenario']=='N0']
        stages={letter:'NOT_REQUESTED' for letter in 'ABCDEFG'}
        decision=dict(stages=stages,feasibility=[],response_gate=[],practical=[],
                      calibration='DEFERRED_SINGLE_COMPATIBLE_FITTED_NETWORK',confirmation='NOT_REQUESTED')
        runtime=dict(workers=workers,archived_targets=12,conditional_targets=4,draws_per_target=32,
                     candidate_policies=len(x.POLICIES),initial_smoother_calls=0,mechanistic_smoother_calls=12,
                     full_response_smoother_calls=72,feedback_smoother_calls_upper_bound=120)
        stage='subspace'
        metrics,scores,oracle,bias,response,feedback=(pd.DataFrame() for _ in range(6))
        atomic_json(dict(targets=[m for m,_ in cohort],conditional=[m for m,_ in subset],mechanistic=[m for m,_ in smoke],
                         policies=list(x.POLICIES),reference=x.REF,scope='ONE_ARCHIVED_NETWORK'),root/'experiment_manifest.json')
        def status(state,**extra):
            atomic_json(dict(status=state,stage=stage,digest=digest,**extra),saved_status)
        def emit(name,frame):
            atomic_csv(frame,root/(name+'.csv'))
        try:
            status('RUNNING')
            records=panel(root,digest,config,smoke if desired==0 else cohort,stage,workers)
            tables={key:pd.DataFrame([row for rec in records for row in rec['rows'][key]]) for key in records[0]['rows']}
            stages.update({k:'SMOKE_PASSED' if desired==0 else 'COMPLETED' for k in 'ABCD'})
            metrics,scores,edges,geom,change=(tables[k] for k in ('metrics','score','edges','curvature','change'))
            for key,name in [('reproduction','reference_reproduction'),('support','support_conditioned_recovery'),
                             ('score','projected_score_diagnostics'),('curvature','projected_curvature_diagnostics'),
                             ('edges','fusion_weight_diagnostics'),('frequency','frequency_resolved_gc_errors')]:
                emit(name,tables[key])
            emit('nuisance_leakage_diagnostics',geom[[*KEY,'method','target','nuisance_leakage','posterior_leakage','eligible']])
            emit('score_curvature_ablation',metrics[metrics.method.str.startswith(x.KINDS)])
            emit('temporal_pooling_results',metrics.loc[metrics.method.isin(x.TEMP)].merge(
                geom.loc[geom.method.isin(x.TEMP)].groupby([*KEY,'method'],as_index=False).effective_transitions.mean(),
                on=[*KEY,'method'],validate='one_to_one'))
            emit('fusion_feature_ablation',edges.loc[edges.method.isin(x.ADAPT)].assign(
                confidence_bin=lambda a:pd.cut(a.selection_frequency,[-.01,.33,.67,1.01]),
                disagreement_bin=lambda a:pd.cut(a.disagreement_snr,[-.01,.5,2.,float('inf')]),
                score_squared_error=lambda a:(a.score-a.oracle_score)**2,nonzero_weight=lambda a:a.alpha.gt(0)))
            change=change_evaluation(root,config,smoke if desired==0 else cohort,change)
            emit('temporal_change_tracking',change)
            baseline_seconds=pd.read_csv(x.qrun.SOURCE_P/'downstream_runtime.csv').seconds.median()
            emit('bias_aware_calibration_results',[dict(status=decision['calibration'],independent_fitted_networks=1,
                illustrative_three_networks_baseline_seconds=float(12*baseline_seconds/workers))])
            runtime['subspace_target_seconds_median']=float(pd.Series([z['seconds'] for z in records]).median())
            runtime['peak_worker_bytes']=max(z['peak_RSS'] for z in records)
            runtime['conditional_seconds_estimate']=runtime['subspace_target_seconds_median']*128/workers
            atomic_json(runtime,root/'runtime_summary.json')
            potential=False
            eligible=[]
            if desired>=2:
                stage='oracle'
                status('RUNNING')
                oracle_runs=panel(root,digest,config,subset,stage,workers)
                hold,oracle_gc,_=out.conditional(oracle_runs)
                oracle=out.oracle_table(hold)
                emit('selective_oracle_results',oracle)
                emit('selective_oracle_GC',oracle_gc)
                potential=bool(oracle.loc[oracle.oracle].groupby('method').POST_ratio.max().lt(1.).any())
                stages['A']='COMPLETED_WITH_HELD_DRAW_ORACLE'
                runtime['oracle_worker_seconds']=sum(z['seconds'] for z in oracle_runs)
                runtime['peak_worker_bytes']=max(runtime['peak_worker_bytes'],*(z['peak_RSS'] for z in oracle_runs))
            if desired>=3:
                common=metrics.set_index([*KEY,'method']).protected_amplitude_RMSE.unstack()
                nominal_gain=bool(common[list(x.POLICIES)].sub(common[x.POST],axis=0).groupby('rho').median().max().lt(0).any())
                if potential or nominal_gain:
                    stage='conditional-noise'
                    status('RUNNING')
                    print(f"41X upper planning estimate for conditional evaluation {runtime['conditional_seconds_estimate']/60:.1f} min",flush=True)
                    runs=panel(root,digest,config,subset,stage,workers)
                    bias,gc,draw=out.conditional(runs)
                    emit('conditional_bias_variance',bias)
                    emit('conditional_GC',gc)
                    emit('conditional_draws',draw)
                    rollup=bias.assign(category=bias.active.map({0.:'false-protected',1.:'protected-active'})).groupby(
                        ['rho','method','stage','category'],as_index=False)[['score_bias_squared','score_variance',
                        'correction_bias_squared','correction_variance','correction_MSE','amplitude_MSE','sign_agreement']].mean()
                    emit('conditional_support_conditioned',rollup)
                    reference_reproduction(root,bias)
                    decision['feasibility']=out.gates(bias,gc,metrics,scores)
                    eligible=[row['method'] for row in decision['feasibility'] if row['passes']]
                    stages['E']='COMPLETED'
                    runtime['conditional_worker_seconds']=sum(z['seconds'] for z in runs)
                    runtime['peak_worker_bytes']=max(runtime['peak_worker_bytes'],*(z['peak_RSS'] for z in runs))
                else:
                    stages['E']='DEFERRED_BY_SELECTIVE_POTENTIAL'
            decision['practical']=out.practical(root,metrics,eligible)
            practical=[row['method'] for row in decision['practical'] if row['passes']]
            if desired>=4:
                stage='posterior-response'
                status('RUNNING')
                nomination=(practical or eligible or [x.MECHANISTIC])[0]
                decision['nomination']=nomination
                scope=cohort if eligible else smoke
                records_f=panel(root,digest,config,scope,stage,workers,nomination)
                response=pd.DataFrame([q for z in records_f for q in z['rows']])
                response['scope']='FULL_ARCHIVED_PANEL' if eligible else 'MECHANISTIC_ONLY'
                emit('posterior_response_results',response)
                stages['F']='COMPLETED_FULL_PANEL' if eligible else 'COMPLETED_MECHANISTIC_ONLY'
                runtime['response_smoother_calls']=sum(z['smoother_calls'] for z in records_f)
                runtime['response_worker_seconds']=sum(z['seconds'] for z in records_f)
                if eligible:
                    decision['response_gate']=out.response_gate(response)
                if desired>=5:
                    if eligible and all(z['passes'] for z in decision['response_gate']):
                        stage='feedback'
                        status('RUNNING')
                        result=panel(root,digest,config,cohort,stage,workers,nomination)
                        feedback=pd.DataFrame([row for z in result for row in z['rows']])
                        emit('feedback_trajectories',feedback)
                        stages['G']='COMPLETED'
                        runtime['feedback_smoother_calls']=sum(z['smoother_calls'] for z in result)
                        runtime['feedback_worker_seconds']=sum(z['seconds'] for z in result)
                    else:
                        stages['G']='DEFERRED_BY_CONDITIONAL_GATE' if not eligible else 'DEFERRED_BY_RESPONSE_GATE'
            if desired>=6:
                decision['confirmation']='DEFERRED_NO_COMPATIBLE_BASELINE_FITS' if practical else 'DEFERRED_BY_PRACTICAL_GATE'
                if practical:
                    runtime['independent_baseline_panel_seconds_estimate']=float(
                        8*pd.read_csv(x.qrun.SOURCE_P/'downstream_runtime.csv').seconds.median()/workers)
                    decision['frozen_confirmation_policy']=practical[0]
            emit('independent_confirmation',[dict(status=decision['confirmation'])])
            for filename,code in [('selective_oracle_results','A'),('conditional_bias_variance','E'),('conditional_GC','E'),
                                  ('posterior_response_results','F'),('feedback_trajectories','G')]:
                if not (root/(filename+'.csv')).exists():
                    emit(filename,[dict(status=stages[code] if code!='A' else 'NOT_REQUESTED')])
            decision['classification']=classification(decision,potential,eligible,practical,response,feedback)
            decision['reason']=(f'{len(eligible)} of {len(x.POLICIES)} registered practical policies cleared the complete conditional gate.'
                                if stages['E']=='COMPLETED' else 'The available output covers the requested archived diagnostics.')
            decision['recommendation']=('Retain Rank-EWMA-080 as the deployed model. Preserve the matched subspace and equal-norm controls '
                 'for future tests. Use only independent fitted networks for supervised risk calibration or confirmation.')
            if desired>0:
                out.figures(root,metrics,edges,bias,oracle,response,feedback,change,geom)
            for name in ('archive_41x','signatures_41v'):
                if not all(x.r.s.g.A.file_hash(Path(p))==value for p,value in config[name].items()):
                    raise ValueError('A historical input changed during 41X')
            runtime['historical_inputs_verified']=len(config['archive_41x'])+len(config['signatures_41v'])
            atomic_json(runtime,root/'runtime_summary.json')
            atomic_json(decision,root/'decision_summary.json')
            out.report(root,decision,metrics,scores,oracle,bias,response,runtime)
            missing=[name for name in REQUIRED if not (root/(name+'.csv')).exists()]
            if missing:
                raise ValueError(f'Missing required output files: {missing}')
            status('COMPLETED',requested_stage=requested)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


if __name__=='__main__':
    main()
