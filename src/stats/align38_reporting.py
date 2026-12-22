"""38Q prescribed endpoint gates, with separate structural/material diagnoses."""
import json
from pathlib import Path
import numpy as np
from src.stats.align38_support import cases,key,unit,atomic_json,atomic_csv


def classification(delta):
    if delta is None or not np.isfinite(delta):return 'UNAVAILABLE'
    return 'TRUTH_FAVORED' if delta>2 else ('ATTENUATION_FAVORED' if delta < -2 else 'ENDPOINTS_EQUIVALENT')


def comparison(rows,scope):
    selected={(r['alpha'],r['initial_reference'],r['jitter']):r for r in rows if r['scope']==scope}
    def difference(reference,jitter):
        a,b=selected.get((0.,reference,jitter)),selected.get((1.,reference,jitter))
        return b['observed_loglik']-a['observed_loglik'] if a and b and a['available'] and b['available'] else None
    hist=difference('FULL','HISTORICAL_JITTER');nojit=difference('FULL','NO_JITTER');ind=difference('REF_IND','NO_JITTER');truth=difference('REF_TRUE','NO_JITTER')
    available=all(v is not None for v in (hist,nojit,ind,truth))
    sensitive=classification(ind)!=classification(truth) if ind is not None and truth is not None else None
    di=nojit-ind if nojit is not None and ind is not None else None;dt=nojit-truth if nojit is not None and truth is not None else None
    dj=hist-nojit if hist is not None and nojit is not None else None
    material=bool((not sensitive and classification(hist)!=classification(ind)) or abs(di)>2 or abs(dt)>2) if available else None
    jm=bool(abs(dj)>2 or classification(hist)!=classification(nojit)) if dj is not None else None
    return dict(scope=scope,Delta_hist=hist,class_hist=classification(hist),Delta_nojitter_full=nojit,class_nojitter=classification(nojit),
        Delta_fix_IND=ind,class_fix_IND=classification(ind),Delta_fix_TRUE=truth,class_fix_TRUE=classification(truth),
        Delta_fix_IND_historical_jitter=difference('REF_IND','HISTORICAL_JITTER'),Delta_fix_TRUE_historical_jitter=difference('REF_TRUE','HISTORICAL_JITTER'),
        Delta_init_IND=di,Delta_init_TRUE=dt,Delta_jitter=dj,reference_sensitive=sensitive,
        OBJECTIVE_MISMATCH_DECISION_MATERIAL=material,JITTER_DECISION_MATERIAL=jm,all_conventions_available=available,
        comparison_type='SAVED_NUISANCE_STATES_NOT_CONVERGED_PROFILES')


def decide(audit,score_passed,invalid,endpoint,complete):
    structural=bool(score_passed and not audit['initial_term_in_Mstep'] and (audit['initial_depends_on_Theta_B'] or audit['initial_depends_on_Q'] or audit['initial_depends_on_A']))
    label='INCONCLUSIVE';next_step='COMPLETE_38Q_OBJECTIVE_AUDIT'
    if complete:
        if invalid or not score_passed and not audit['objectives_already_aligned']:
            label='ALIGNMENT_AUDIT_NUMERICALLY_INVALID';next_step='REPAIR_SCORE_OR_AUXILIARY_VALIDATION'
        elif audit['objectives_already_aligned']:label='OBJECTIVES_ALREADY_ALIGNED';next_step='ALIGNED_PROFILE_INFORMATION_GEOMETRY'
        elif endpoint['reference_sensitive']:
            label='FIXED_INITIAL_REFERENCE_SENSITIVE';next_step='INITIAL_STATE_MODEL_SENSITIVITY'
        elif endpoint['JITTER_DECISION_MATERIAL']:
            label='JITTER_DECISION_MATERIAL';next_step='LIKELIHOOD_NUMERICAL_CONVENTION_AUDIT'
        elif endpoint['OBJECTIVE_MISMATCH_DECISION_MATERIAL']:
            label='OBJECTIVE_MISMATCH_DECISION_MATERIAL';next_step='ALIGNED_L3_TWO_ENDPOINT_RETEST'
        elif endpoint['all_conventions_available'] and structural:
            label='OBJECTIVE_MISMATCH_PRESENT_BUT_EDGE_DECISION_IMMATERIAL';next_step='ALIGNED_PROFILE_INFORMATION_GEOMETRY'
        else:next_step='RESOLVE_UNAVAILABLE_LIKELIHOOD_CONVENTIONS'
    return dict(primary_diagnosis=label,NEXT_EXPERIMENT=next_step,STRUCTURAL_OBJECTIVE_MISMATCH=structural if score_passed else None,
        OBJECTIVE_MISMATCH_DECISION_MATERIAL=endpoint['OBJECTIVE_MISMATCH_DECISION_MATERIAL'] if score_passed else None,
        JITTER_DECISION_MATERIAL=endpoint['JITTER_DECISION_MATERIAL'] if score_passed else None,
        score_decomposition_validated=score_passed,complete=complete,converged_profile_claimed=False)


def save(root,cfg,digest,status,reason=None):
    root=Path(root);scores=[];checks=[];initial=[];msteps=[];likelihoods=[];smoke=[]
    for item in cases():
        s=unit(root,digest,'SCORE_'+key(item))
        if s:scores+=s['rows'];checks+=s['validation'];initial.append(s['initial_score'])
        m=unit(root,digest,'MSTEP_'+key(item))
        if m:msteps.append(m['row'])
        l=unit(root,digest,'CONVENTIONS_'+key(item))
        if l:likelihoods+=l['rows']
        sm=unit(root,digest,'ALIGNED_'+key(item))
        if sm:smoke+=sm['rows']
    endpoints=[comparison(likelihoods,scope) for scope in ('38P_FINAL','38O_1600')]
    audit=json.loads((root/'implementation_audit.json').read_text());complete=status in ('COMPLETED','SCORE_DECOMPOSITION_INVALID','OBJECTIVES_ALREADY_ALIGNED')
    score_passed=len(checks)==22 and all(r['passed'] for r in checks)
    invalid=any(not r['transition_FOC_passed'] and not r['stability_or_damping_required'] and not r['Q_floor_active'] for r in msteps) or any(not r['monotone'] for r in smoke)
    invalid=invalid or any(not r['available'] and r['jitter']=='HISTORICAL_JITTER' for r in likelihoods)
    d=decide(audit,score_passed,invalid,endpoints[0],complete);d.update(execution_status=status,reason=reason)
    d['robustness_endpoint_class_agrees']=endpoints[0]['class_hist']==endpoints[1]['class_hist'] if endpoints[1]['all_conventions_available'] else None
    d['max_score_relative_error']=max((r['relative_score_error'] for r in scores if r['valid']),default=None)
    for file,rows in [('score_decomposition',scores),('score_validation',checks),('historical_mstep_optimality',msteps),
        ('initial_score_summary',initial),('likelihood_convention_summary',likelihoods),('endpoint_alignment_summary',endpoints),
        ('jitter_audit',[{k:r[k] for k in ('scope','Delta_hist','Delta_nojitter_full','Delta_jitter','JITTER_DECISION_MATERIAL')} for r in endpoints]),
        ('fixed_initial_reference_audit',[{k:r[k] for k in ('scope','Delta_fix_IND','Delta_fix_TRUE','class_fix_IND','class_fix_TRUE','reference_sensitive')} for r in endpoints]),
        ('aligned_map_smoke_test',smoke or [dict(status='NOT_REQUESTED' if not cfg['include_aligned_smoke'] else 'NOT_RUN')]),('decision_summary',[d])]:
        atomic_csv(rows,root/(file+'.csv'))
    atomic_json(d,root/'decision_details.json');report(root,audit,d,endpoints,msteps,initial)
    return d


def report(root,audit,d,endpoints,msteps,initial):
    primary=endpoints[0];dump=lambda x:json.dumps(x,default=str)
    answers=[
        'Yes: the observation-t0 augmented-state distribution depends on optimized parameters.',
        'Theta/B enters its first-block mean; diagonal Q enters its first-block covariance; A does not enter it.',
        'No. The historical M-step maximizes the transition-only auxiliary over t=1..999.',
        str(d['score_decomposition_validated'])+'; maximum normalized discrepancy='+str(d['max_score_relative_error'])+'. A failed gate prohibits objective-alignment interpretation.',
        dump([{k:r[k] for k in ('alpha','transition_normal_equation_residual','Q_residual','transition_FOC_passed','stability_or_damping_required')} for r in msteps]),
        dump(initial),dump([{k:r[k] for k in ('alpha','omitted_A_norm','omitted_B_Theta_norm','omitted_Q_norm','dominant_omitted_block')} for r in msteps]),
        str(primary['Delta_hist'])+'; '+primary['class_hist']+'. Saved nuisance states, not converged profile optima.',
        'REF_IND='+str(primary['Delta_fix_IND'])+'; REF_TRUE='+str(primary['Delta_fix_TRUE'])+'. Both use NO_JITTER for consistent initial-contribution comparisons.',
        dump({k:primary[k] for k in ('class_hist','class_fix_IND','class_fix_TRUE','reference_sensitive')}),
        str(primary['Delta_jitter']),str(d['JITTER_DECISION_MATERIAL']),str(d['STRUCTURAL_OBJECTIVE_MISMATCH']),
        str(d['OBJECTIVE_MISMATCH_DECISION_MATERIAL'])+'. Primary diagnosis: '+d['primary_diagnosis'],
        'Formal exact-EM/profile claims require aligned objectives. An immaterial result would limit the mismatch explanation for this selected edge only; nonstationary saved states do not establish a converged profile. 38O robustness: '+dump(endpoints[1]),
        d['NEXT_EXPERIMENT']+'. No subsequent experiment is launched.'
    ]
    text='# Experiment 38Q objective-alignment audit\n\nExecution status: '+d['execution_status']+'\n\n'+'\n\n'.join(f'{i}. {a}' for i,a in enumerate(answers,1))
    temporary=root/'scientific_report.md.pending';temporary.write_text(text,encoding='utf8');temporary.replace(root/'scientific_report.md')


def console(root,d):
    import pandas as pd
    print('EXPERIMENT 38Q COMPLETE' if d['complete'] else 'EXPERIMENT 38Q: '+d['execution_status'])
    audit=json.loads((Path(root)/'implementation_audit.json').read_text())
    print('IMPLEMENTATION')
    for k in ('initial_depends_on_A','initial_depends_on_Theta_B','initial_depends_on_Q','initial_term_in_Mstep','historical_jitter_present'):print(k+': '+str(audit[k]))
    print('SCORE VALIDATION: '+str(d['score_decomposition_validated'])+'; max relative error='+str(d['max_score_relative_error']))
    for title,file in [('HISTORICAL M-STEP','historical_mstep_optimality'),('ENDPOINT / INITIAL / JITTER EFFECTS','endpoint_alignment_summary')]:
        print(title+'\n'+pd.read_csv(Path(root)/(file+'.csv')).to_string(index=False))
    for k in ('primary_diagnosis','STRUCTURAL_OBJECTIVE_MISMATCH','OBJECTIVE_MISMATCH_DECISION_MATERIAL','NEXT_EXPERIMENT'):print(k+': '+str(d[k]))
