"""Strict-only endpoint reporting for the single frozen median missed edge."""
import json
from pathlib import Path
import numpy as np
from src.stats.long38_support import panel,name,unit,MAJOR
from src.stats.long38_metrics import augment,contraction,trajectory_status,endpoint,decision
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.qshrink38_io import atomic_json,atomic_csv


def gather(root,digest,cfg):
    histories=[];majors=[];finals=[];gaps=[]
    for item in panel():
        value=unit(root,digest,'CONT_'+name(item))
        state=value['state'] if value else load_model(Path(root)/'checkpoints'/('CONT_'+name(item))/'model.pkl',digest)
        seed=unit(root,digest,'SEED_'+name(item))['state']
        if state is None:
            last=augment(seed.diagnostic_history[-1],seed.diagnostic_history)
            last['stability_adjustment_used']=seed.history_[-1]['unconstrained_Mstep_spectral_radius']>=.995
            rows=[last];summaries=[];strict=False;status='PENDING';ll=seed.observed_loglik;end=300
            diagnostic_history=seed.diagnostic_history
        else:
            rows=state.long_history;summaries=state.major_summaries;strict=state.converged
            status=trajectory_status(state);ll=state.observed_loglik;end=len(state.history_)
            diagnostic_history=state.long_diagnostics
        histories.extend(dict(item,**r,iteration300_loglik=seed.observed_loglik) for r in rows)
        majors.extend(dict(item,**r) for r in summaries)
        last=rows[-1]
        finals.append(dict(item,start_iteration=300,final_iteration=end,trajectory_status=status,
            strict_convergence=strict,observed_loglik=ll,R_loglik_20=last['R_loglik_20'],R_loglik_50=last['R_loglik_50'],
            A_change=last['A_change'],B_change=last['B_change'],Q_change=last['Q_change'],
            dominant_moving_block=last['dominant_moving_block'],diagnostic_plateau=last['diagnostic_likelihood_plateau'],
            spectral_radius=last['spectral_radius'],**contraction(diagnostic_history,cfg['contraction_window'])))
    for alpha in (0.,1.):
        a={r['iteration']:r for r in histories if r['alpha']==alpha and r['start_label']=='S0_IND'}
        b={r['iteration']:r for r in histories if r['alpha']==alpha and r['start_label']=='S2_TRUTH'}
        for iteration in sorted(set(a)&set(b)):
            gaps.append(dict(alpha=alpha,iteration=iteration,delta_start=b[iteration]['observed_loglik']-a[iteration]['observed_loglik'],
                             loglik_S0=a[iteration]['observed_loglik'],loglik_S2=b[iteration]['observed_loglik']))
    return histories,majors,finals,gaps


def save(root,cfg,digest,status,reason=None,plots=True):
    root=Path(root);histories,majors,finals,gaps=gather(root,digest,cfg)
    ends=[endpoint(a,finals) for a in (0.,1.)]
    result=decision(ends,finals,status=='COMPLETED');result.update(execution_status=status,reason=reason)
    for file,rows in [('continuation_history',histories),('major_checkpoint_summary',majors),
        ('blockwise_parameter_movement',histories),('likelihood_contraction_summary',majors),('start_gap_trajectory',gaps),
        ('trajectory_final_status',finals),('endpoint_reliability',ends),('endpoint_profile_summary',ends),
        ('profile_likelihood_comparison',[dict(delta_L3=result['delta_L3'],decision=result['primary_contrast'],reliable=result['both_endpoints_reliable'])]),
        ('decision_summary',[result])]:atomic_csv(rows,root/(file+'.csv'))
    costs=[dict(work_unit=p.name[:-11],**json.loads(p.read_text())) for p in (root/'logs').glob('*_clock.json')]
    atomic_csv(costs,root/'runtime_summary.csv');atomic_json(result,root/'decision_details.json')
    report(root,result,histories,finals,ends)
    if plots:
        from src.stats.long38_figures import render
        render(root,histories,majors,finals,gaps,ends,result)
    return result


def report(root,result,history,finals,endpoints):
    validation=json.loads((root/'checkpoint_manifest.json').read_text())
    monotonic=all(r['delta_loglik']>=-1e-8*max(1,abs(r['previous_observed_loglik'])) for r in history)
    label=lambda r:f"alpha={r['alpha']:g}/{r['start_label']}"
    completed={label(r):r['final_iteration'] if r['strict_convergence'] else r['trajectory_status'] for r in finals}
    end={r['alpha']:r for r in endpoints};contrast=result['primary_contrast'];truth=contrast=='TRUTH_FAVORED_AFTER_FULL_L3_PROFILING'
    atten=contrast=='ATTENUATION_FAVORED_AFTER_FULL_L3_PROFILING';equivalent=contrast=='ENDPOINTS_LIKELIHOOD_EQUIVALENT'
    complete=json.loads((root/'historical_complete_data_evidence.json').read_text())
    answers=[
        f"All four iteration-300 checkpoints passed: {validation['all_four_passed']}. Exact identities, arrays, optimizer state and histories were checked; recomputed likelihood errors must be <=1e-8.",
        f'Nondecreasing within the original numerical allowance: {monotonic}. Per-step raw decreases remain visible; the acceptance allowance is 1e-8*max(1,abs(old likelihood)).',
        f'Strict convergence/final status by trajectory: {completed}.',
        str({label(r):r['trajectory_status'] for r in finals if r['final_iteration']==1600 and not r['strict_convergence']}),
        'See likelihood_contraction_summary.csv: final-50 positive increment log-linear slope and median adjacent positive ratios. Insufficient positive samples remain unavailable.',
        'Compare the actual strict convergence iterations above with 1000–1600. Projections are descriptive; no cap is extended.',
        str({label(r):r['dominant_moving_block'] for r in finals})+'. These are normalized physical A/B/Q movements inherited from 38N.',
        str(end[0.]['endpoint_status'])+'; strict-start gap='+str(end[0.]['delta_start'])+'. The time history uses only common actual iterations, never extrapolated converged values.',
        str(end[1.]['endpoint_status'])+'; strict-start gap='+str(end[1.]['delta_start'])+'.',
        str(any(r['endpoint_status']=='RELIABLE_DISTINCT_CONVERGED_BASINS' for r in endpoints))+'. Distinct strict basins remain reliable under the specified best-of-two frozen-start definition, not a global optimum claim.',
        str(end[0.]['best_validated_profile_likelihood'])+'; winning start='+str(end[0.]['winning_start'])+'.',
        str(end[1.]['best_validated_profile_likelihood'])+'; winning start='+str(end[1.]['winning_start'])+'.',
        str(result['delta_L3'])+'. Calculated only when both endpoints have two strictly converged starts.',
        str(truth)+'. A supported result means this selected missed edge has a higher observed-likelihood truth-like solution under the tested nuisance profile; it does not establish global identifiability.',
        str(atten)+'. A supported result concerns this finite-sample realization; it is not proof of structural non-identifiability.',
        str(equivalent)+'. The inclusive equivalence interval is [-2,2] log-likelihood units.',
        str(result['both_endpoints_reliable'])+'. One converged start or a diagnostic plateau alone is insufficient.',
        '38L historical suppression is interpreted through the validated endpoint contrast only. No historical conclusion or output is overwritten.',
        result['primary_diagnosis']+'. 38M/38N supplied the frozen edge and exact states; ordinary L3 EM is continued without a changed update map.',
        str(truth)+'. If supported, validate other missed edges before attributing the broader estimator failure to optimization or fixed points.',
        str(atten)+f'. Saved complete-data evidence: alpha_hat={complete["alpha_hat_refined"]}, truth_loss={complete["truth_loss"]}; no complete-data fit was rerun. Replication is required.',
        result['computational_status']+'. No scientific contrast is inferred from unconverged 1600 values.',
        str(truth or atten)+'. Only as the recommended next experiment; no extra edges are run in 38O.',
        str(equivalent)+'. Only a future median-edge intermediate-alpha experiment; no additional alpha values are run here.',
        str(result['NEXT_EXPERIMENT']=='FULL_MAP_L3_ACCELERATION_DIAGNOSTIC')+'. If warranted, investigate the full L3 map in a separate experiment; no alpha-only SQUAREM recommendation.',
        result['NEXT_EXPERIMENT']+'.'
    ]
    lines=['# Experiment 38O — median missed-edge ordinary L3 EM','',
           'Execution status: '+result['execution_status']+'. One edge (0→15), two endpoints, two frozen starts.',
           'Historical 38M and 38N are read-only. A likelihood plateau never replaces ORIGINAL_STRICT_CONVERGENCE.','']
    lines.extend(f'{i}. {text}\n' for i,text in enumerate(answers,1))
    temporary=root/'scientific_report.md.pending';temporary.write_text('\n'.join(lines),encoding='utf8');temporary.replace(root/'scientific_report.md')


def console(root,result):
    import pandas as pd
    print('EXPERIMENT 38O COMPLETE' if result['complete'] else 'EXPERIMENT 38O: '+result['execution_status'])
    print('EDGE: network_seed=370102, replicate=1, rho_u=0, target=15, source=0')
    for title,file in [('CHECKPOINT VALIDATION','checkpoint_validation.csv'),('TRAJECTORY STATUS','trajectory_final_status.csv'),
                       ('START AGREEMENT / PROFILE LIKELIHOODS','endpoint_reliability.csv'),('PRIMARY CONTRAST','profile_likelihood_comparison.csv')]:
        print(title+'\n'+pd.read_csv(Path(root)/file).to_string(index=False))
    for k in ('primary_diagnosis','mechanistic_consequence','NEXT_EXPERIMENT'):print(k.upper()+': '+result[k])
