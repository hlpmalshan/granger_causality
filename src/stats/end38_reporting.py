"""Stationarity-gated endpoint comparisons; no profile-geometry calculations."""
import json
from pathlib import Path
from src.stats.end38_support import unit,key,atomic_csv,atomic_json
from src.stats.end38_jobs import summary
from src.utils.gp_nonvar_model_checkpoint import load_model


def decide(rows,status):
    both=len(rows)==2 and all(r.get('stationary') and r.get('status')=='REFERENCE_STATIONARY' for r in rows)
    delta=None;verdict='UNASSESSED';diagnosis='UNASSESSED';next_step='COMPLETE_38S_ENDPOINT_STATIONARITY'
    if status=='CHECKPOINT_VALIDATION_FAILURE' or any(r.get('status')=='CHECKPOINT_VALIDATION_FAILURE' for r in rows):
        both=False;diagnosis='CHECKPOINT_VALIDATION_FAILURE';next_step='REPAIR_CHECKPOINT_VALIDATION'
    elif status=='NUMERICAL_FAILURE' or any(r.get('status')=='NUMERICAL_FAILURE' for r in rows):
        both=False;diagnosis='NUMERICAL_FAILURE';next_step='REPAIR_NUMERICAL_FAILURE_WITHOUT_CHANGING_MODEL'
    elif both:
        ordered={r['alpha']:r for r in rows};delta=ordered[1.]['final_loglik']-ordered[0.]['final_loglik']
        verdict='TRUTH_FAVORED' if delta>2 else ('ATTENUATION_FAVORED' if delta < -2 else 'ENDPOINTS_EQUIVALENT')
        diagnosis={'TRUTH_FAVORED':'ALIGNED_STATIONARY_LIKELIHOOD_FAVORS_TRUTH',
            'ATTENUATION_FAVORED':'ALIGNED_STATIONARY_LIKELIHOOD_FAVORS_ATTENUATION',
            'ENDPOINTS_EQUIVALENT':'ALIGNED_STATIONARY_ENDPOINTS_EQUIVALENT'}[verdict]
        next_step='RESUME_38R_ALIGNED_PROFILE_INFORMATION_GEOMETRY'
    elif status in ('ACCELERATED_ALPHA0_STATIONARITY_FAILURE','ACCELERATED_ALPHA1_STATIONARITY_FAILURE'):
        diagnosis=status
        next_step='REVIEW_BOUNDED_ENDPOINT_FAILURE_NO_AUTOMATIC_EXTENSION'
    return dict(both_stationary=both,Delta_loglik=delta,decision=verdict,PRIMARY_DIAGNOSIS=diagnosis,NEXT_EXPERIMENT=next_step,
        execution_status=status,complete=status in ('COMPLETED','ACCELERATED_ALPHA0_STATIONARITY_FAILURE','ACCELERATED_ALPHA1_STATIONARITY_FAILURE','CHECKPOINT_VALIDATION_FAILURE','NUMERICAL_FAILURE'),
        endpoint_tolerance=2.,formal_hypothesis_test=False,profile_geometry_performed=False,basin_study_performed=False)


def gather(root,digest):
    rows=[];traces={0:[],1:[]};root=Path(root)
    for alpha in (0.,1.):
        seed=unit(root,digest,'SEED_'+key(alpha));value=unit(root,digest,key(alpha));state=None
        checkpoint_error=None
        if value:state=value['state'];row=value['summary']
        else:
            pointer=root/'checkpoints'/key(alpha)/'state.pkl'
            if pointer.with_suffix('.pkl.model.json').exists():
                try:state=load_model(pointer,digest)
                except (ValueError,OSError) as error:checkpoint_error=str(error)
            if state is not None and seed:row=summary(seed,state)
            else:
                p=seed['provenance'] if seed else {}
                row=dict(alpha=alpha,start_label='S2_TRUTH',source_experiment='38S' if alpha==0 else '38P',
                    source_iteration_or_counter=p.get('source_iteration_or_counter'),initial_loglik=seed['observed_loglik'] if seed else None,
                    final_loglik=None,likelihood_gain=None,stationary=False,status='NOT_RUN',finished=False,
                    charged_evaluations=0,ordinary_evaluations=0,Anderson_proposals=0,Anderson_charged_evaluations=0,Anderson_accepted=0,Anderson_rejected=0,verification_streak=0)
                for k in ('fixed_point_residual','A_change','B_change','Q_change','relative_loglik_change','spectral_radius','Q_min','tested_edge_constraint_error'):row[k]=None
                for k in ('local_likelihood_contraction_rate','local_residual_contraction_rate','projected_ordinary_sweeps','EXTREME_LOCAL_SLOWDOWN'):row[k]=None
        if checkpoint_error:row.update(status='CHECKPOINT_VALIDATION_FAILURE',finished=True,reason=checkpoint_error)
        rows.append(row)
        if state:traces[int(alpha)]=[dict(alpha=alpha,**r) for r in state.history_]
    return rows,traces


def diagnostic_row(row):
    result=dict(row,evaluation_counter=row.get('ordinary_evaluation_counter'),mode=row.get('mode_before'),
        ordinary_candidate_loglik=row.get('ordinary_loglik'),accelerated_candidate_loglik=row.get('accelerated_loglik'),
        accelerated_proposed=row.get('accelerated_proposal',False),accelerated_accepted=row.get('accelerated_accepted',False),
        current_loglik=row.get('observed_loglik'),diagnostic_label='DESCRIPTIVE_LOCAL_PROJECTION_ONLY')
    for field in ('fixed_point_residual','A_change','B_change','Q_change','relative_loglik_change'):
        result['ordinary_'+field]=row.get(field)
    for field in ('old_loglik','rejection_reason','local_likelihood_contraction_rate','local_residual_contraction_rate',
                  'projected_ordinary_sweeps','verification_streak','tested_edge_constraint_error','spectral_radius','Q_min','stationary'):
        result.setdefault(field,None)
    return result


def charged_trace(rows):
    result=[]
    for row in rows:
        base=diagnostic_row(row);ordinary=dict(base,evaluation_type='ORDINARY_MAP',is_ordinary_diagnostic=True)
        if row.get('anderson_evaluation_counter') is not None:
            ordinary.update(accelerated_proposed=False,accelerated_accepted=False,accelerated_candidate_loglik=None,
                rejection_reason=None,current_loglik=row.get('ordinary_loglik'))
            for field in ('spectral_radius','Q_min','tested_edge_constraint_error'):
                ordinary[field]=row.get('ordinary_'+field)
            result.append(ordinary)
            result.append(dict(base,evaluation_counter=row['anderson_evaluation_counter'],evaluation_type='ANDERSON_LIKELIHOOD',is_ordinary_diagnostic=False))
        else:result.append(ordinary)
    return result


def save(root,cfg,digest,status,reason=None):
    root=Path(root);rows,traces=gather(root,digest)
    validation=root/'checkpoint_validation.csv'
    if not validation.exists():atomic_csv([dict(status='NOT_RUN',passed=False)],validation)
    if status=='CHECKPOINT_VALIDATION_FAILURE':
        import pandas as pd
        failures=pd.read_csv(validation).to_dict('records')
        failed={r.get('alpha') for r in failures if r.get('status')=='CHECKPOINT_VALIDATION_FAILURE'}
        manifest=root/'work_manifest.json'
        if not failed and manifest.exists():failed={json.loads(manifest.read_text())[-1]['item']['alpha']}
        for row in rows:
            if row['alpha'] in failed:row.update(status='CHECKPOINT_VALIDATION_FAILURE',stationary=False,finished=True)
    d=decide(rows,status);d['reason']=reason
    diagnostics=[diagnostic_row(r) for group in traces.values() for r in group]
    verification=[r for r in diagnostics if r.get('is_verification_sweep') or r.get('verification_trigger')]
    rate_fields=('alpha','evaluation_counter','ordinary_relative_loglik_change','ordinary_fixed_point_residual',
        'local_likelihood_contraction_rate','local_residual_contraction_rate','projected_ordinary_sweeps',
        'projected_ordinary_sweeps_raw_formula','EXTREME_LOCAL_SLOWDOWN','diagnostic_label')
    rates=[{k:r.get(k) for k in rate_fields} for r in diagnostics]
    for row in rows:
        window=traces[int(row['alpha'])];valid=[r for r in window if r.get('EXTREME_LOCAL_SLOWDOWN') is not None]
        row['ever_EXTREME_LOCAL_SLOWDOWN']=any(r['EXTREME_LOCAL_SLOWDOWN'] for r in valid) if valid else None
        before=[]
        for r in window:
            before.append(r)
            if r.get('accelerated_proposal'):break
        valid_before=[r for r in before if r.get('projected_ordinary_sweeps') is not None]
        row['pre_acceleration_projected_ordinary_sweeps']=valid_before[0]['projected_ordinary_sweeps'] if valid_before else None
    clocks=[dict(work_unit=p.name[:-11],**json.loads(p.read_text())) for p in (root/'logs').glob('*_clock.json')]
    for file,data in [('alpha0_accelerated_trace',charged_trace(traces[0])),('alpha1_accelerated_trace',charged_trace(traces[1])),
        ('ordinary_diagnostic_trace',diagnostics),('local_convergence_rate',rates),
        ('verification_trace',verification),('stationary_endpoint_summary',rows),('endpoint_likelihood_comparison',[d]),
        ('decision_summary',[d]),('runtime_summary',clocks)]:atomic_csv(data,root/(file+'.csv'))
    atomic_json(d,root/'decision_details.json');report(root,d,rows)
    return d


def report(root,d,rows):
    pair={r['alpha']:r for r in rows};a,b=pair[0.],pair[1.]
    import pandas as pd
    validation=pd.read_csv(Path(root)/'checkpoint_validation.csv').to_dict('records')
    replay=lambda alpha:json.dumps([r for r in validation if r.get('alpha')==alpha],default=str)
    proposals=lambda r:f"Proposed={r['Anderson_proposals']}; accepted={r['Anderson_accepted']}; rejected={r['Anderson_rejected']}; model evaluations={r['Anderson_charged_evaluations']}"
    answers=[replay(0.),replay(1.),'Yes: the exact same REF_IND initial distribution and NO_JITTER evaluator are used for both endpoints.',
        str(a['charged_evaluations']),proposals(a),str(a['stationary'])+'; dedicated verification streak='+str(a['verification_streak']),str(a['final_loglik']),
        str(b['charged_evaluations']),proposals(b),str(b['stationary'])+'; dedicated verification streak='+str(b['verification_streak']),str(b['final_loglik']),
        json.dumps([{k:r.get(k) for k in ('alpha','local_likelihood_contraction_rate','local_residual_contraction_rate')} for r in rows])+'. Rates summarize ordinary-map diagnostics at possibly accelerated current states; they are not eigenvalue estimates.',
        json.dumps([{k:r.get(k) for k in ('alpha','EXTREME_LOCAL_SLOWDOWN','ever_EXTREME_LOCAL_SLOWDOWN')} for r in rows]),
        json.dumps([{k:r.get(k) for k in ('alpha','pre_acceleration_projected_ordinary_sweeps')} for r in rows])+'. Alpha0 is seeded by the last 20 verified historical ordinary diagnostics. Alpha1 may lack a valid pre-acceleration window. DESCRIPTIVE_LOCAL_PROJECTION_ONLY; no effect on stopping or budgets.',
        str(d['Delta_loglik']),d['decision']+'. Descriptive likelihood decision, not a formal significance test.',
        str(d['both_stationary'])+'. Only two verified REFERENCE_STATIONARY endpoints support comparison; no identification, optimization-primary or likelihood-misalignment conclusion is made.',
        d['NEXT_EXPERIMENT']+'. No profile geometry, basin study, or automatic continuation is launched.']
    text='# Experiment 38S accelerated endpoint stationarity rerun\n\nExecution status: '+d['execution_status']+'\n\n'+'\n\n'.join(f'{i}. {a}' for i,a in enumerate(answers,1))
    temporary=Path(root)/'scientific_report.md.pending';temporary.write_text(text,encoding='utf8');temporary.replace(Path(root)/'scientific_report.md')


def console(root,d):
    import pandas as pd
    print('EXPERIMENT 38S ACCELERATED RERUN COMPLETE' if d['complete'] else 'EXPERIMENT 38S ACCELERATED RERUN: '+d['execution_status'])
    print('CHECKPOINT REPLAY\n'+pd.read_csv(Path(root)/'checkpoint_validation.csv').to_string(index=False))
    for row in pd.read_csv(Path(root)/'stationary_endpoint_summary.csv').to_dict('records'):
        print('ALPHA = '+str(row['alpha']))
        for k,v in row.items():print(k+': '+str(v))
    print('ENDPOINT COMPARISON')
    for k in ('both_stationary','Delta_loglik','decision','PRIMARY_DIAGNOSIS','NEXT_EXPERIMENT'):print(k+': '+str(d[k]))
