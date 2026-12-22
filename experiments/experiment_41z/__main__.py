"""Reuse 41Y fits for staged transition, support, and directional diagnostics."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41y import __main__ as parent, reporting as yr
from experiments.experiment_41z import study as z
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41z_transition_aware_structural_spectral_refinement')
STAGES=('smoke','transition','oracle','support','direction','integrated','confirmation')
KEY=yr.KEY
REQUIRED=('reference_reproduction','transition_calibration_results','transition_risk_prediction_diagnostics',
 'transition_conditioned_bias_variance','temporal_compatibility_diagnostics','updated_spectral_oracle_results',
 'support_candidate_rankings','candidate_group_score_diagnostics','candidate_group_identifiability',
 'support_oracle_replacement_results','support_replacement_results','support_turnover_diagnostics','support_demotion_ablation',
 'incoming_group_estimation','directional_basis_diagnostics','directional_bias_variance','radial_directional_recovery',
 'directional_refinement_ablation','spectral_sensitivity_diagnostics','spectral_risk_ablation',
 'conditional_fixed_subspace_results','conditional_matched_revised_subspace','common_parameter_recovery',
 'support_conditioned_recovery','frequency_resolved_gc_errors','dynamic_tracking_results','integrated_estimator_ablation',
 'practical_recovery','practical_paired_effects','validation_gates','network_level_summary','independent_confirmation')


def setup(root):
    config,_=parent.setup(root)
    Y=z.YROOT
    if Y.resolve() in (root.resolve(),*root.resolve().parents):
        raise ValueError('41Z requires an isolated results directory')
    saved,ref=z.x.v.historical(Y)
    state=json.loads((Y/'terminal_status.json').read_text())
    if state['status']!='COMPLETED' or state['digest']!=ref or state['stage']!='validation':
        raise ValueError('Completed 41Y validation with a matching archive is required')
    if saved!=config:
        if json.loads((Y/'replication_fix_receipt.json').read_text())!=parent.replication_fix_receipt(saved,config):
            raise ValueError('41Y repaired source does not match the compatible checkpoint configuration')
    part=json.loads((Y/'network_partition_manifest.json').read_text())
    if part['partitions']!=config['partition_41y']:
        raise ValueError('41Y partition identity mismatch')
    evidence=json.loads((Y/'data_generation_manifest.json').read_text())['baseline_fits']
    targets={z.qrun.token(row):row for row in evidence}
    dev=z.panel.jobs('TRAIN')+z.panel.jobs('VALIDATION')
    if len(targets)!=40 or any(targets[z.qrun.token(m)]['termination']!='CONVERGED' for m in dev):
        raise ValueError('The registered 40 converged development checkpoints are required')
    if any(row['partition']=='CONFIRMATION' for row in evidence):
        raise ValueError('The registered confirmation partition must remain untouched')
    paths=[Y/name for name in ('experiment_config.json','terminal_status.json','decision_summary.json','trained_models.json',
        'network_partition_manifest.json','data_generation_manifest.json','replication_fix_receipt.json')]
    for meta in dev:
        token=z.qrun.token(meta)
        paths.append(Y/'artifacts'/f'{token}_summary.sha256.json')
        for suffix in ('_noise_32','_spectral','_training_rows','_validation_evaluation','_replication_evaluation'):
            path=Y/'artifacts'/f'{token}{suffix}.sha256.json'
            if path.exists():
                paths.append(path)
        for draw in range(32):
            path=Y/'artifacts'/f'{token}_projected_{draw:02d}.sha256.json'
            if path.exists():
                paths.append(path)
    files=[*Path('experiments/experiment_41z').glob('*.py'),Path('src/stats/adaptive_subspace41z.py')]
    hash_file=z.r.s.g.A.file_hash
    return dict(config,ref_y=ref,inputs_41z={str(p):hash_file(p) for p in paths},
                implementation_41z={str(p):hash_file(p) for p in files},draws_41z=32,
                thresholds_41z=dict(legacy_ratio=.90,revised_ratio=.90,budget=20,orthogonal_bound=.20)),dev


def worker(root,digest,config,meta,stage,argument):
    token=z.qrun.token(meta)
    if stage=='replay':
        return unit(root,digest,token+'_replay',lambda:z.replay(root,config,meta,argument))
    if stage=='confirm-fit':
        b=z.panel.prepare(root,digest,config,meta)
        return dict(meta,termination=b['termination'],**{key:value for key,value in b['manifest'].items() if key not in meta})
    bundle=z.read(root,config,meta,'_summary')
    if stage=='training':
        archive=z.YROOT/'artifacts'/f'{token}_training_rows.pkl'
        if archive.exists():
            return z.read(root,config,meta,'_training_rows')
        def labels():
            spectral=z.sensitivity(root,digest,config,bundle)
            return [row for case in z.cases(root,digest,config,bundle) for row in z.y.correction_targets(bundle,case,spectral)]
        return unit(root,digest,token+'_transition_training',labels)
    if stage=='transition':
        old,trained=argument
        def evaluate():
            spectral=z.sensitivity(root,digest,config,bundle)
            nominal=z.transition(root,digest,config,bundle,bundle,old,trained,spectral=spectral)
            conditional=[]
            if z.conditional_target(meta):
                for case in z.cases(root,digest,config,bundle):
                    draw=case['draw']
                    conditional.append(unit(root,digest,f'{token}_transition_draw{draw:02d}',lambda:z.transition(
                        root,digest,config,bundle,case,old,trained,spectral=spectral)))
            return dict(nominal=nominal,conditional=conditional)
        return unit(root,digest,token+'_transition',evaluate)
    if stage=='oracle':
        names=argument
        def compare():
            arrays=z.r.s.j.i41.required(root,digest,token+'_transition')['nominal']['arrays']
            return [row for name in names for row in z.oracle(config,bundle,arrays[name],name)]
        return unit(root,digest,token+'_oracles',compare)
    if stage in ('support','direction','integrated','spectral-training','confirm-structure'):
        methods,floor,calibrated=argument
        def experiment():
            source=unit(root,digest,token+'_transition')
            arrays=source['nominal']['arrays'] if source is not None else {}
            weights={(row['target'],row['source']):row['alpha'] for row in source['nominal']['edges']
                     if row['method']=='TRANSITION-RISK-RELIABILITY'} if source is not None else {}
            refs=unit(root,digest,token+'_spectral_training_reference',lambda:z.y.evaluate(
                config,bundle,bundle,[z.x.POST])) if not arrays else None
            nominal,designs=z.structural(config,bundle,methods,floor,arrays if arrays else refs['arrays'],
                                              expanded=stage=='spectral-training',spectral_model=calibrated,radial_weights=weights)
            matched=[]; direction=[]
            if meta['partition']!='TRAIN' and z.conditional_target(meta) and stage!='spectral-training':
                plans={name:design for name,design in designs.items() if name in (*z.INTEGRATED,'SUPPORT-ONLY',
                       'DIRECTION-ONLY','RADIAL-DIRECTION-1','RADIAL-DIRECTION-2','SPECTRAL-DIRECTION')}
                if plans:
                    target={name:z.refine(bundle,bundle,plan,floor,latent=True)[0] for name,plan in plans.items()}
                    for case in z.cases(root,digest,config,bundle):
                        i=case['draw']
                        stat=unit(root,digest,f'{token}_{stage}_revised_{i:02d}',lambda:z.revised_case(
                            config,bundle,case,plans,floor,target))
                        matched.extend(stat[0]); direction.extend(stat[1])
            return dict(nominal=nominal,matched=matched,direction=direction)
        return unit(root,digest,token+'_'+stage,experiment)
    raise ValueError(stage)


def work_group(root,digest,config,group,stage,argument):
    return [worker(root,digest,config,meta,stage,argument) for meta in group]


def dispatch(root,digest,config,tasks,stage,argument,workers):
    from experiments.experiment_41z.__main__ import work_group

    groups={}
    for meta in tasks:
        key=(meta['seed'],meta['rho'],meta['scenario'])
        groups.setdefault(key,[]).append(meta)
    if stage=='confirm-fit':
        for m in tasks:
            unit(root,digest,f'NETWORK_{m["seed"]}',lambda:z.panel.n.archive_model(config,m,True))
    capacity=min(workers,len(groups))
    rows=[]; manifest=[]; done=0; start=monotonic(); tty=sys.stderr.isatty()
    with ProcessPoolExecutor(max_workers=capacity) as pool:
        pending={pool.submit(work_group,root,digest,config,m,stage,argument):key for key,m in groups.items()}
        try:
            while pending:
                ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in ready:
                    key=pending.pop(future)
                    try:
                        rows.extend(future.result())
                    except Exception as exc:
                        manifest.append(dict(seed=key[0],rho=key[1],scenario=key[2],status='FAILED',error=repr(exc)))
                        atomic_csv(manifest,root/'progress'/f'{stage}.csv')
                        raise
                    manifest.append(dict(seed=key[0],rho=key[1],scenario=key[2],status='COMPLETE'))
                    done+=len(groups[key])
                if ready:
                    atomic_csv(manifest,root/'progress'/f'{stage}.csv')
                if ready or tty:
                    filled=20*done//len(tasks)
                    eta=f'{(monotonic()-start)*(len(tasks)-done)/done/60:.1f} min' if done else 'pending'
                    line=(f'41Z {stage} [{"#"*filled}{"-"*(20-filled)}] {done}/{len(tasks)} '
                          f'| workers {min(capacity,len(pending))}/{capacity} | ETA {eta}')
                    print(('\r' if tty else '')+line.ljust(110),end='' if tty else '\n',file=sys.stderr,flush=True)
        except BaseException:
            atomic_json(dict(stage=stage),root/'_PAUSE_REQUESTED')
            for future in pending:
                future.cancel()
            raise
    if tty:
        print(file=sys.stderr)
    return rows


def smoke(root,digest,config,dev,models):
    meta=next(m for m in dev if m['partition']=='VALIDATION' and m['rho']==0. and m['scenario']=='N2-08' and m['window_end']==6000)
    checks=z.replay(root,config,meta,models)
    b=z.read(root,config,meta,'_summary'); c=b['c']
    evidence,_,_=z.group_plan(b,b)
    floor=.10*np.median(np.linalg.norm(c['A'],axis=0)[c['protected']])
    for name in ('RADIAL-ONLY','DIRECTION-ONLY','RADIAL-DIRECTION-2','SUPPORT-ONLY'):
        p=z.plan(b,evidence,name,floor)
        for axis in p['axes'].values():
            np.testing.assert_allclose(axis.T@axis,np.eye(axis.shape[1]),atol=1e-12)
        A,gamma,_=z.refine(b,b,p,floor)
        assert z.d.q.var_companion_spectral_radius(A)<z.d.q.RADIUS and p['support'].sum()==20
        immutable=p['support'].copy()
        for _,old in p['swaps']:
            immutable[old]=True
        np.testing.assert_array_equal(A[:,~immutable],c['A'][:,~immutable])
        if name=='DIRECTION-ONLY':
            np.testing.assert_allclose(np.linalg.norm(A,axis=0),np.linalg.norm(c['A'],axis=0),atol=1e-12)
        checks.append(dict(meta,check=f'{name} basis, budget, frozen groups and stability',status='PASS'))
    plan=z.plan(b,evidence,'RADIAL-ONLY',floor)
    trial=z.refine(b,b,plan,floor,posterior_only=True)[0]
    expected=z.w.correct(c,b['post'])[0]
    np.testing.assert_allclose(trial,expected,rtol=1e-9,atol=1e-10)
    checks.append(dict(meta,check='Zero observation and orthogonal contributions reproduce posterior-only',status='PASS'))
    # Namespace isolation keeps the two-draw preflight out of the 32-draw cache.
    pilot=z.panel.conditional(root/'preflight',digest,config,b,2)
    assert [row['draw'] for row in pilot]==[0,1] and len({row['hash'] for row in pilot})==2
    checks.append(dict(meta,check='Immediate post-change two-draw pilot',status='PASS'))
    return checks


def frame(records):
    return pd.DataFrame(records)


def emit(root,name,values):
    if len(values):
        atomic_csv(values,root/(name+'.csv'))


def transition_tables(root,data,reference_seconds):
    recovery=frame([row for rec in data for row in rec['nominal']['recovery']])
    edges=frame([row for rec in data for row in rec['nominal']['edges']])
    frequency=frame([row for rec in data for row in rec['nominal']['frequency']])
    bias,gc,draws=yr.xr.conditional([case for rec in data for case in rec['conditional']])
    legacy=bias.scenario.eq('N0')|((bias.scenario=='N2-08')&(bias.window_end==11000))
    indices=gc.scenario.eq('N0')|((gc.scenario=='N2-08')&(gc.window_end==11000))
    checks=yr.checks(bias.loc[legacy],gc.loc[indices],recovery,list(z.TRANSITION),reference_seconds)
    # Preserve the 41Y denominator, and read the extra matched transition cases separately.
    emit(root,'conditional_fixed_subspace_results',bias.assign(legacy=legacy))
    emit(root,'transition_conditioned_bias_variance',bias)
    emit(root,'transition_calibration_results',recovery)
    emit(root,'temporal_compatibility_diagnostics',edges[[*KEY,'method','target','source','compatibility','alpha']].dropna())
    learned=draws.loc[draws.predicted_reduction.notna()].copy()
    reference=draws.loc[draws.method.eq(z.x.POST),[*yr.xr.EDGE,'draw','accepted_delta']].rename(columns={'accepted_delta':'post_delta'})
    paired=learned.merge(reference,on=[*yr.xr.EDGE,'draw'],validate='many_to_one')
    paired['observed_reduction']=(paired.post_delta-paired.oracle_accepted)**2-(paired.accepted_delta-paired.oracle_accepted)**2
    emit(root,'transition_risk_prediction_diagnostics',paired[[*yr.xr.EDGE,'method','draw','phase','alpha',
        'predicted_reduction','observed_reduction','out_of_domain']])
    support=frame([row for rec in data for row in rec['nominal']['support']])
    return recovery,frequency,support,checks,bias


def read_structure(root,records,stage):
    fields=records[0]['nominal']
    tables={key:frame([row for rec in records for row in rec['nominal'][key]]) for key in fields}
    metrics=tables['recovery']
    if stage in ('support','direction'):
        emit(root,'support_candidate_rankings',tables['ranking'])
        emit(root,'candidate_group_score_diagnostics',tables['evidence'])
        emit(root,'candidate_group_identifiability',tables['evidence'][[*KEY,'target','source','condition','minimum','rank','coherence']])
        ranks=tables['ranking']
        if not ranks.empty:
            recall=[]
            for k in (3,5,10,20):
                hits=ranks.assign(hit=ranks.missed_active&ranks['rank'].le(k)).groupby([*KEY,'method'],as_index=False)[['hit','missed_active']].sum()
                recall.append(hits.assign(k=k,recall=hits.hit/hits.missed_active.replace(0,np.nan)))
            emit(root,'support_candidate_recall',pd.concat(recall,ignore_index=True))
    if stage=='support':
        emit(root,'support_oracle_replacement_results',tables['oracles'])
        emit(root,'support_replacement_results',metrics)
        emit(root,'support_turnover_diagnostics',tables['actions'])
        emit(root,'support_demotion_ablation',metrics.loc[metrics.method.isin(('SUPPORT-ONLY','SUPPORT-SHRINK','SUPPORT-HARD'))])
        emit(root,'incoming_group_estimation',tables['incoming'])
        emit(root,'support_spectral_sensitivity',tables['spectral'])
    if stage=='direction':
        emit(root,'directional_basis_diagnostics',tables['axes'])
        emit(root,'radial_directional_recovery',metrics)
        emit(root,'directional_refinement_ablation',metrics)
        support_path=root/'support_spectral_sensitivity.csv'
        support_sensitivity=pd.read_csv(support_path) if support_path.exists() else pd.DataFrame()
        emit(root,'spectral_sensitivity_diagnostics',pd.concat([support_sensitivity,tables['spectral']],ignore_index=True))
    if stage=='integrated':
        emit(root,'integrated_estimator_ablation',metrics)
        emit(root,'spectral_risk_ablation',metrics.loc[metrics.method.isin(('FULL-ADAPTIVE-SUBSPACE','FULL-ADAPTIVE-SPECTRAL'))])
    matched=frame([row for rec in records for row in rec['matched']])
    orthogonal=frame([row for rec in records for row in rec['direction']])
    return metrics,tables['frequency'],matched,orthogonal


def revised_gates(recovery,matched,reference_seconds):
    if matched.empty:
        return []
    pairs=recovery.loc[recovery.method!='BASE'].merge(recovery.loc[recovery.method.eq('BASE')],on=KEY,
                                                         suffixes=('','_base'),validate='many_to_one')
    rows=[]
    for (seed,name,rho),m in matched.groupby(['seed','method','rho']):
        fused=m.loc[m.arm.eq('FUSED')].set_index(KEY+['draw'])
        ctrl=m.loc[m.arm.eq('MATCHED_POST')].set_index(KEY+['draw']).reindex(fused.index)
        v=pairs.query('seed==@seed and rho==@rho and method==@name')
        # Match legacy registered targets for the primary feasibility check.
        ix=fused.index.get_level_values('scenario')=='N0'
        ix|=(fused.index.get_level_values('scenario')=='N2-08')&(fused.index.get_level_values('window_end')==11000)
        F,P=fused.loc[ix],ctrl.loc[ix]
        ratio=F.MSE.mean()/max(P.MSE.mean(),1e-30)
        full=len(v)==5 and len(F)==64 and P.MSE.notna().all()
        def change(field,b=None):
            dataset=v if b is None else b
            return dataset[field]-dataset[field+'_base']
        def relative(field,b=None):
            dataset=v if b is None else b
            return change(field,dataset)/dataset[field+'_base'].abs().clip(lower=1e-30)
        n2=v.loc[v.scenario.eq('N2-08')]
        tests=dict(complete=bool(full),conditional_ratio=bool(ratio<=.90),
            conditional_common=bool(F.common_A_MSE.mean()<=P.common_A_MSE.mean()),
            conditional_amplitude=bool(F.amplitude_RMSE.mean()<=P.amplitude_RMSE.mean()),
            conditional_inactive_A=bool((F.inactive_A_RMSE/P.inactive_A_RMSE.clip(lower=1e-30)).median()<=1.05),
            conditional_inactive_GC=bool((F.inactive_direct_GC_SSE/P.inactive_direct_GC_SSE.clip(lower=1e-30)).median()<=1.05),
            conditional_coverage=bool(F.coverage.mean()>=80/6),
            stability=bool(F.spectral_radius.lt(z.d.q.RADIUS).all() and v.spectral_radius.lt(z.d.q.RADIUS).all()),
            GC=bool(relative('GC_NRMSE').median()<=-.05),AP=bool(change('GC_AUPRC').median()>=0),
            A=bool(relative('RelErr_A').median()<=0),active=bool(relative('active_A_RMSE').median()<=.02),
            protected=bool(relative('protected_amplitude_RMSE').median()<=-.10),amplitude=bool(relative('amplitude_RMSE').median()<=-.05),
            inactive=bool(relative('inactive_direct_GC_SSE').median()<=.05),
            bands=bool(all(relative(field).median()<=.05 for field in ('GC_RMSE_mid','GC_RMSE_high'))),
            consistency=bool(change('GC_NRMSE').lt(0).mean()>=2/3),dynamic=bool(change('GC_NRMSE',v.loc[v.scenario.ne('N0')]).median()<0),
            n2_08=bool(change('GC_AUPRC',n2).median()>=0 and relative('GC_RMSE_high',n2).median()<=.05 and
                       relative('inactive_direct_GC_SSE',n2).median()<=.05),runtime=bool(v.seconds.median()<=.10*reference_seconds))
        rows.append(dict(seed=int(seed),rho=float(rho),method=name,conditional_ratio=float(ratio),checks=tests,
                         scope='MATCHED_REVISED_SUBSPACE',status='PASS' if all(tests.values()) else ('FAIL' if full else 'UNEVALUATED')))
    return rows


def docs(root):
    z.qrun.save_text(root/'methodology.md',"""# 41Z frozen pilot

40 converged 41Y development fits keep their original support and nuisance parameters. Conditional calibration adds immediate N2-04 and N2-08 windows at 6000 to the stationary and later windows. The legacy gate still uses only N0/6000 and N2-08/11000. Training, validation and confirmation remain grouped by network. Observable local/pooled contrasts control the mixed policy. The no-correction baseline and local-only policy supply fallback comparisons.

41J–41L motivated complementarity checks under a fixed budget. 41M–41P motivate causal historical pooling with local coefficients. 41Z ranks residualized full lag groups directly using the archived scatters. The current anchor includes all estimated groups, including unprotected groups. Common posterior geometry conditions on the self group and other protected lag groups. The global 20-slot budget is preserved. Practical proposals use small pools, one swap, paired evidence, conditioning and temporal compatibility. Default soft demotion retains the old coefficient. Shrink and hard demotion are diagnostic. On a rejected unstable proposal the current coefficient and support are retained. Oracle pair search is bounded to the three strongest missed groups and three weakest falsely protected groups, followed by structural two/four-swap controls. Oracle labels are evaluation-only.

Directional bases use the SVD of projected group updates in the radial null space. The joint solve retains the 5% trace anchor and uses five times that anchor on orthogonal coordinates. Its box lies within a 0.20-radius trust ball based on the training-only amplitude floor. Direction-only refinements normalize accepted groups to the original norm. Full-group refinement is diagnostic. A separate ridge model relates train-only high-band harm to actual GC directional derivatives along observable joint actions. The half-step guard is frozen in the nominal design for the matched revised-subspace audit.

Revised-subspace comparisons reuse the same support, directions, demotion, anchor and safeguards for fused, posterior-only and ideal latent updates. Their conditional correction MSE has its own denominator. Full-coordinate off-diagonal A errors use a common target and initial A across methods. The inactive direct GC SSE sums squared estimated-minus-true GC differences over truly inactive off-diagonal A groups, retaining indirect and Q effects in the spectral statistic. Oracle substitutions test these effects separately. Archived target windows are sparse, so structural carryover and adaptation-delay claims are deferred.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='confirmation')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use a positive worker count')
    root=z.r.s.g.A.native(args.results_dir)
    config,dev=setup(root)
    digest=z.r.s.g.A.configuration_digest(config)
    config['run_digest']=digest
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,3,psutil.cpu_count(logical=False) or 1,max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.8)))
    train=[m for m in dev if m['partition']=='TRAIN']
    validation=[m for m in dev if m['partition']=='VALIDATION']
    old=json.loads((z.YROOT/'trained_models.json').read_text())['models']
    reference_seconds=float(pd.read_csv(z.qrun.SOURCE_P/'downstream_runtime.csv').seconds.median())
    started=perf_counter()
    with exclusive_run(root/'_RUNNING.lock'):
        cfg=root/'experiment_config.json'
        frozen={k:v for k,v in config.items() if k!='run_digest'}
        if cfg.exists() and (not args.resume or json.loads(cfg.read_text())!=frozen):
            parser.error('Use --resume with the frozen 41Z configuration')
        requested=args.through_stage
        status_file=root/'terminal_status.json'
        if args.resume and status_file.exists():
            prior=json.loads(status_file.read_text())
            if prior['status']=='COMPLETED':
                requested=max(requested,prior['requested_stage'],key=STAGES.index)
        desired=STAGES.index(requested)
        (root/'_PAUSE_REQUESTED').unlink(missing_ok=True)
        atomic_json(frozen,cfg)
        docs(root)
        atomic_json(dict(dev=dev,source='41Y',sequential='DEFERRED_SPARSE_WINDOWS'),root/'experiment_manifest.json')
        atomic_json(config['partition_41y'],root/'network_partition_manifest.json')
        target=[m for m in train if z.conditional_target(m)]
        atomic_json(dict(training=target,additional=[m for m in target if m['window_end']==6000 and m['scenario']!='N0'],
                         validation=[m for m in validation if z.conditional_target(m)],draws=32),root/'transition_calibration_manifest.json')
        atomic_json(dict(features=z.risk.GROUPS,scope='OBSERVABLE_SINGLE_STREAM',inference='experiments.experiment_41y.study.learned_update'),root/'feature_manifest.json')
        atomic_json(dict(budget=20,incoming_pool=[3,5],maximum_practical_swaps=1,demotion=['soft','shrink','hard']),root/'support_policy_config.json')
        atomic_json(dict(orthogonal_dimensions=[1,2],full_group_diagnostic=4,trust=.20,trace_anchor=.05,
                         orthogonal_anchor_multiplier=5.),root/'directional_policy_config.json')
        runtime=dict(workers=workers,existing_fits=40,additional_training_targets=12,
                     additional_validation_targets=4,conditional_draws=32,transition_policies=len(z.TRANSITION),
                     maximum_additional_batched_smoothers=16,conditional_draw_methods=len(z.REFERENCES)+len(z.TRANSITION)+2,
                     transition_GC_evaluations_upper=8*32*(len(z.REFERENCES)+len(z.TRANSITION)+2),
                     transition_wall_seconds_rough=8*32*(len(z.REFERENCES)+len(z.TRANSITION)+2)*.15/workers,
                     confirmation_baseline_seconds_if_open=20*reference_seconds/workers)
        atomic_json(runtime,root/'runtime_summary.json')
        stages={name:'NOT_REQUESTED' for name in STAGES}
        decision=dict(stages=stages,classification='PILOT_NOT_RUN',sequential='DEFERRED_SPARSE_WINDOWS',
                      calibration_scope='NETWORK_GROUPED_TRAIN_ONLY')
        stage='smoke'
        def status(state,**extra):
            atomic_json(dict(stage=stage,status=state,digest=digest,**extra),status_file)
        def run(phase,tasks,argument):
            nonlocal stage
            stage=phase
            status('RUNNING')
            return dispatch(root,digest,config,tasks,phase,argument,workers)
        all_recovery=[]; all_frequency=[]; all_matched=[]; all_orth=[]; gate_rows=[]
        bias=pd.DataFrame(); calibrated=None
        try:
            status('RUNNING')
            verified=unit(root,digest,'SMOKE',lambda:smoke(root,digest,config,dev,old))
            emit(root,'reference_reproduction',verified)
            stages['smoke']='COMPLETED'
            if desired>=1:
                replay=[row for ret in run('replay',dev,old) for row in ret]
                emit(root,'reference_reproduction',[*verified,*replay])
                print(f"41Z transition validation rough estimate {runtime['transition_wall_seconds_rough']/60:.1f} min at {workers} workers",flush=True)
                labels=frame([row for ret in run('training',target,None) for row in ret])
                if set(labels.seed)!=set(z.panel.PARTITIONS['TRAIN']):
                    raise ValueError('Transition model training partition mismatch')
                trained,cv,details=unit(root,digest,'TRANSITION_MODELS',lambda:z.y.calibration(labels))
                atomic_json(dict(models=trained,details=details),root/'trained_transition_models.json')
                emit(root,'transition_training_CV',cv)
                validation_data=run('transition',validation,(old,trained))
                recovery,frequency,support,checks,bias=transition_tables(root,validation_data,reference_seconds)
                emit(root,'support_conditioned_recovery',support)
                all_recovery.append(recovery); all_frequency.append(frequency)
                gate_rows.extend(dict(row,scope='LEGACY_FIXED_SUBSPACE') for row in checks)
                transition_choice=parent.winner(checks)
                decision['transition_nomination']=transition_choice
                decision['classification']='TRANSITION-CALIBRATION-RESOLVES-BOTTLENECK' if transition_choice else 'TRANSITION_PILOT_NO_COMPLETE_GATE_PASS'
                stages['transition']='COMPLETED'
                if desired>=2:
                    refs=['PROJECTED-BIAS-AWARE-RELIABILITY','PROJECTED-COEFFICIENT-SPECTRAL']
                    if transition_choice:
                        refs.append(transition_choice)
                    oracle=frame([row for ret in run('oracle',validation,refs) for row in ret])
                    emit(root,'updated_spectral_oracle_results',oracle)
                    plot(root,'spectral_oracle',oracle,'method',['GC_NRMSE','GC_RMSE_high','inactive_direct_GC_SSE'])
                    stages['oracle']='COMPLETED'
                if desired>=3:
                    amplitudes=[]
                    for meta in train:
                        c=z.read(root,config,meta,'_summary')['c']
                        amplitudes.extend(np.linalg.norm(c['A'],axis=0)[c['protected']])
                    floor=.10*np.median(amplitudes)
                    atomic_json(dict(floor=float(floor),source='TRAIN_ONLY'),root/'frozen_amplitude_floor.json')
                    training_small=[m for m in train if m['window_end']==6000 and m['scenario']=='N2-08']
                    training_runs=run('spectral-training',training_small,(('SUPPORT-ONLY','RADIAL-DIRECTION-1'),floor,None))
                    calibration_rows=[row for ret in training_runs for row in ret['nominal']['risk']]
                    calibrated=z.spectral_risk(calibration_rows)
                    atomic_json(dict(coefficients=calibrated,source='TRAIN_ONLY',fallback='HALF_STEP'),root/'spectral_action_model.json')
                    for phase,methods in [('support',z.SUPPORT),('direction',tuple(z.DIRECTIONS)),('integrated',z.INTEGRATED)]:
                        if desired<STAGES.index(phase):
                            continue
                        if phase=='integrated':
                            trial=frame([row for ret in training_runs for row in ret['nominal']['recovery']])
                            P=trial.loc[trial.method.eq('BASE')].set_index(KEY).GC_NRMSE
                            effects=trial.loc[trial.method.isin(('SUPPORT-ONLY','RADIAL-DIRECTION-1'))].set_index(KEY)
                            mixed=(effects.GC_NRMSE-P.reindex(effects.index)).groupby(['rho',effects.method]).median()
                            if not mixed.lt(0).groupby('method').all().any():
                                stages[phase]='DEFERRED_BY_COMPONENT_PILOT'
                                continue
                        values=run(phase,validation,(methods,floor,calibrated))
                        rec,freq,matched,orth=read_structure(root,values,phase)
                        all_recovery.append(rec); all_frequency.append(freq)
                        all_matched.append(matched); all_orth.append(orth)
                        result=revised_gates(rec,matched,reference_seconds)
                        gate_rows.extend(result)
                        stages[phase]='COMPLETED'
                structural_choice=parent.winner([g for g in gate_rows if g['scope']=='MATCHED_REVISED_SUBSPACE'])
                decision['revised_nomination']=structural_choice
                if structural_choice and not transition_choice:
                    decision['classification']='SPECTRAL-IMPROVEMENT-WITHOUT-COMPLETE-FEASIBILITY' if desired<6 else 'REVISED_VALIDATION_PASSED_CONFIRMATION_PENDING'
                selected=transition_choice or structural_choice
                if desired>=6 and selected:
                    frozen_policy=dict(candidate=selected,transition_models=trained,spectral_action=calibrated,
                        floor=float(floor),thresholds=config['thresholds_41z'],partitions=config['partition_41y'],
                        support='20_SLOTS_MAX_ONE_SWAP',trust=.20,orthogonal_anchor_multiplier=5.)
                    saved=unit(root,digest,'CONFIRMATION_FREEZE',lambda:frozen_policy)
                    if saved!=frozen_policy:
                        raise ValueError('Confirmation freeze differs from the prior policy')
                    atomic_json(saved,root/'confirmation_frozen_policy.json')
                    tasks=z.panel.jobs('CONFIRMATION')
                    fitted=run('confirm-fit',tasks,None)
                    emit(root,'confirmation_fit_manifest',fitted)
                    hashes={m['network_sha256'] for m in fitted}
                    prior=json.loads((z.YROOT/'data_generation_manifest.json').read_text())['baseline_fits']
                    if len(hashes)!=2 or hashes&{m['network_sha256'] for m in prior}:
                        raise ValueError('Independent network identities overlap')
                    if all(row['termination']=='CONVERGED' for row in fitted):
                        t=run('transition',tasks,(old,trained))
                        rec=frame([row for item in t for row in item['nominal']['recovery']])
                        if selected==transition_choice:
                            b,gc,_=yr.xr.conditional([case for ret in t for case in ret['conditional']])
                            legacy=lambda a:a.scenario.eq('N0')|((a.scenario=='N2-08')&(a.window_end==11000))
                            confirm=yr.checks(b.loc[legacy(b)],gc.loc[legacy(gc)],rec,[selected],reference_seconds)
                        else:
                            values=run('confirm-structure',tasks,((selected,),floor,calibrated))
                            rec,_,matched,_=read_structure(root,values,'confirm-structure')
                            confirm=revised_gates(rec,matched,reference_seconds)
                        emit(root,'independent_confirmation',[dict(row,**row['checks']) for row in confirm])
                        stages['confirmation']='COMPLETED'
                        decision['classification']=('INDEPENDENTLY-CONFIRMED-ADAPTIVE-STRUCTURAL-SPECTRAL-IMPROVEMENT'
                            if len(confirm)==4 and all(row['status']=='PASS' for row in confirm) else
                               'VALIDATION-IMPROVEMENT-WITHOUT-INDEPENDENT-GENERALIZATION')
                    else:
                        stages['confirmation']='UNEVALUATED_BASELINE_NONCONVERGENCE'
                elif desired>=6:
                    stages['confirmation']='DEFERRED_BY_VALIDATION_GATE'
            publish(root,all_recovery,all_frequency,all_matched,all_orth,gate_rows,decision)
            for filename in REQUIRED:
                if not (root/(filename+'.csv')).exists():
                    atomic_csv([dict(status=stages['confirmation'] if filename=='independent_confirmation' else
                                     'DEFERRED_OR_NOT_REQUESTED')],root/(filename+'.csv'))
            if not all(z.r.s.g.A.file_hash(Path(p))==value for p,value in config['inputs_41z'].items()):
                raise ValueError('A historical input changed during 41Z')
            runtime.update(elapsed_seconds=perf_counter()-started,peak_reporting_bytes=z.x.memory_use())
            atomic_json(runtime,root/'runtime_summary.json')
            atomic_json(decision,root/'decision_summary.json')
            report(root,decision,runtime,gate_rows)
            status('COMPLETED',requested_stage=requested)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


def publish(root,recovery,frequency,conditional,orthogonal,gates,decision):
    if gates:
        emit(root,'validation_gates',[dict(row,**row['checks']) for row in gates])
    if recovery:
        data=pd.concat([part.assign(analysis_stage=i) for i,part in enumerate(recovery)],ignore_index=True)
        emit(root,'practical_recovery',data)
        emit(root,'common_parameter_recovery',data)
        emit(root,'dynamic_tracking_results',data.loc[data.scenario.ne('N0')].assign(
            epoch=lambda a:np.where(a.window_end.eq(6000),'EARLY_POST','LATER_POST'),sequential=False))
        pairs=[]
        fields=['GC_NRMSE','GC_AUPRC','GC_RMSE_high','RelErr_A','inactive_direct_GC_SSE','protected_amplitude_RMSE']
        for _,part in data.groupby('analysis_stage'):
            base=part.loc[part.method.eq('BASE'),[*KEY,*fields]]
            pairs.append(part.merge(base,on=KEY,suffixes=('','_base'),validate='many_to_one').assign(
                **{field+'_change':lambda df,field=field:df[field]-df[field+'_base'] for field in fields}))
        comparisons=pd.concat(pairs,ignore_index=True)
        emit(root,'practical_paired_effects',comparisons)
        emit(root,'network_level_summary',comparisons.groupby(['analysis_stage','partition','seed','rho','method'],as_index=False)[
            [name+'_change' for name in fields]].median())
        plot(root,'practical_recovery',data,'method',['GC_NRMSE','GC_RMSE_high','protected_amplitude_RMSE'])
        plot(root,'N2_08_early_and_later',data.loc[data.scenario.eq('N2-08')],'method',
             ['GC_NRMSE','GC_RMSE_high','inactive_direct_GC_SSE'],'window_end')
        if 'seconds' in data:
            plot(root,'runtime_quality',data.dropna(subset=['seconds']),'method',['GC_NRMSE'],'seconds')
    if frequency:
        f=pd.concat(frequency,ignore_index=True)
        emit(root,'frequency_resolved_gc_errors',f)
        if not f.empty:
            plot(root,'frequency_resolved_GC',f.loc[f.method.isin(['BASE',z.x.POST,*z.TRANSITION,*z.INTEGRATED])],
                 'method',['GC_RMSE'],'omega')
    if conditional:
        matched=pd.concat(conditional,ignore_index=True)
        emit(root,'conditional_matched_revised_subspace',matched)
        if not matched.empty:
            plot(root,'matched_revised_conditional',matched,'method',['MSE','common_A_MSE'])
    if orthogonal:
        angles=pd.concat(orthogonal,ignore_index=True)
        if not angles.empty:
            keys=[*KEY,'method','arm','target','source','direction']
            moments=angles.assign(squares=angles.orthogonal_error**2).groupby(keys,as_index=False)[['squares','orthogonal_error']].mean()
            moments['bias_squared']=moments.orthogonal_error**2
            moments['variance']=(moments.squares-moments.bias_squared).clip(lower=0)
            emit(root,'directional_bias_variance',moments)
            plot(root,'directional_bias_variance',moments,'method',['bias_squared','variance','squares'])
    recall=root/'support_candidate_recall.csv'
    if recall.exists():
        plot(root,'candidate_recall',pd.read_csv(recall),'method',['recall'],'k')
    directions=root/'directional_basis_diagnostics.csv'
    if directions.exists():
        values=pd.read_csv(directions)
        if 'method' in values:
            plot(root,'directional_coordinates',values,'method',['angular_change','coefficient_RMSE','orthogonal_movement'])


def report(root,decision,resources,gates):
    lines=['# Experiment 41Z',f'**{decision["classification"]}**',
           'Rho controls stimulus AR(1) persistence. The 40 historical fitted checkpoints remain unchanged.',
           '## Stage outcomes','```json\n'+json.dumps(decision,indent=2)+'\n```']
    if gates:
        table=frame(gates)
        lines+=['## Validation feasibility','```text\n'+table.groupby(['scope','rho','status']).size().to_string()+'\n```',
                'Legacy ratios use the original protected amplitude coordinates. Revised-subspace ratios use a matched posterior-only control and an ideal latent joint update in the same design.']
        failed={}
        for row in gates:
            for key,passed in row['checks'].items():
                if not passed:
                    ident=(row['scope'],row['rho'],key)
                    failed[ident]=failed.get(ident,0)+1
        if failed:
            failures=frame([dict(scope=k[0],rho=k[1],criterion=k[2],failures=v) for k,v in failed.items()])
            lines+=['```text\n'+failures.sort_values('failures',ascending=False).to_string(index=False)+'\n```']
    oracles=root/'updated_spectral_oracle_results.csv'
    if oracles.exists():
        frame_oracle=pd.read_csv(oracles)
        if 'reference' in frame_oracle:
            q=frame_oracle.groupby(['reference','method'])[['GC_NRMSE','GC_RMSE_high','inactive_direct_GC_SSE']].median()
            lines+=['## Structural and spectral substitutions','```text\n'+q.round(6).to_string()+'\n```',
                    'The all-cross, self-dynamics and true-Q substitutions isolate conditional contributions to inactive GC error. Each intervention preserves the rest of its reference model.']
    lines+=['## Recommendation',('Retain the frozen development selection and report the untouched-network result.'
                if decision['stages']['confirmation']=='COMPLETED' else
                'Retain Rank-EWMA-080 until a policy clears the independent gate. Use the completed transition, support and direction comparisons to prioritize the next estimator change.'),
             '## Compute','```json\n'+json.dumps(resources,indent=2)+'\n```']
    z.qrun.save_text(root/'experiment_41z_report.md','\n\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
