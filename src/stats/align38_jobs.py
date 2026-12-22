"""Bounded objective audit jobs; no fitting loop except optional20-sweep check."""
import numpy as np
from pathlib import Path
from src.stats.align38_support import unit,key
from src.utils.geom38_cache import Memo
from src.ssm.geom38_map import Layout,valid
from src.ssm.plik38_likelihood import innovations
from src.ssm.plik38_profile import propose,packed,residual_energy
from src.ssm.align38_model import evaluate,historical_posterior,auxiliary_change,scores,score_directions


def audit_scores(root,digest,cfg,item,guard=None,progress=None,preflight=False):
    value=unit(root,digest,'STATE_'+key(item));param=value['param'];data=unit(root,digest,'DATA')['data'];layout=Layout(param,15,0)
    x=layout.pack(param);memo=Memo(Path(root)/'_work'/key(item),digest,'frozen_saved_state',guard)
    post=memo.get('POST',[x],lambda:historical_posterior(data,param,guard))
    if abs(post['observed_loglik']-value['observed_loglik'])>1e-8:raise ValueError('Smoother likelihood does not reproduce saved state')
    analytic=scores(param,post,layout);rows=[];checks=[]
    panel=score_directions(layout,param,cfg['direction_seed'],cfg['random_directions'])
    if preflight:panel=panel[:1]
    fixed=param['A'][:,15,0]
    for label,v in panel:
        if progress:progress(key(item)+' score '+label)
        estimates=[];indices=[]
        for eps in cfg['score_steps']:
            ps=[layout.unpack(x+sign*eps*v,param) for sign in (-1,1)]
            validity=[valid(p,layout,fixed)[0] for p in ps]
            if not all(validity):
                rows.append(dict(item,direction=label,epsilon=eps,valid=False,reason='PERTURBATION_INVALID'));continue
            ll=[memo.get('LOBS',[layout.pack(p)],lambda p=p:innovations(data,p,guard=guard)) for p in ps]
            aux=[auxiliary_change(p,param,post) for p in ps];obs=(ll[1]-ll[0])/(2*eps)
            terms={k:(aux[1][k]-aux[0][k])/(2*eps) for k in ('init','trans','full')}
            error=abs(obs-terms['full'])/(1+abs(obs)+abs(terms['full']))
            analytic_error=max(abs(terms[k]-v@analytic[k])/(1+abs(terms[k])+abs(v@analytic[k])) for k in terms)
            analytic_required=eps in cfg['analytic_validation_steps']
            initial_A=abs(terms['init'])<=cfg['initial_A_score_tolerance'] if label in ('target_A','other_A') else True
            row=dict(item,direction=label,epsilon=eps,valid=True,direction_physical_norm=float(np.linalg.norm(v)),
                maximum_relative_Q_perturbation=float(eps*np.max(abs(v[layout.groups['Q']]/np.diag(param['Q'])))),
                D_observed=obs,D_Q_init=terms['init'],D_Q_trans=terms['trans'],D_Q_full=terms['full'],
                analytic_Q_init=float(v@analytic['init']),analytic_Q_trans=float(v@analytic['trans']),analytic_Q_full=float(v@analytic['full']),
                relative_score_error=error,analytic_auxiliary_error=analytic_error,analytic_validation_required=analytic_required,initial_A_negligible=initial_A,
                tolerance_passed=bool(error<=cfg['score_tolerance'] and (not analytic_required or analytic_error<=cfg['analytic_auxiliary_tolerance']) and initial_A))
            indices.append(len(rows));rows.append(row);estimates.append(obs)
        stable=len(estimates)==len(cfg['score_steps']) and abs(estimates[-1]-estimates[-2])/(1+abs(estimates[-1])+abs(estimates[-2]))<=cfg['fd_stability_tolerance']
        passed=stable and all(rows[i]['tolerance_passed'] for i in indices)
        checks.append(dict(item,direction=label,valid_steps=len(indices),stable_FD_regime=bool(stable),passed=bool(passed),
            max_relative_error=max((rows[i]['relative_score_error'] for i in indices),default=None)))
    summary={k:float(np.linalg.norm(analytic['init'][mask])) for k,mask in layout.groups.items()}
    return dict(completed=True,item=item,rows=rows,validation=checks,passed=all(r['passed'] for r in checks),
        initial_score=dict(item,A_norm=float(np.linalg.norm(analytic['init'][layout.groups['target_A']|layout.groups['other_A']])),
            B_Theta_norm=float(np.linalg.norm(analytic['init'][layout.groups['target_B']|layout.groups['other_B']])),Q_norm=summary['Q'],
            total_norm=float(np.linalg.norm(analytic['init'])),**summary),post=post)


def mstep_audit(root,digest,cfg,item,guard=None,progress=None):
    value=unit(root,digest,'STATE_'+key(item));param=value['param'];layout=Layout(param,15,0)
    post=unit(root,digest,'SCORE_'+key(item))['post'];candidate=propose(post,param,15,0,param['A'][:,15,0],3)
    beta=packed(candidate);residual=post['H'].T-beta@post['G'];free=residual[layout.mask]
    equation=np.linalg.norm(free)/(1+np.linalg.norm(post['H'].T[layout.mask])+np.linalg.norm((beta@post['G'])[layout.mask]))
    energy=residual_energy(post,beta);q=np.diag(candidate['Q']);qres=np.linalg.norm(q-energy)/(1+np.linalg.norm(q)+np.linalg.norm(energy))
    okay,meta=valid(candidate,layout,param['A'][:,15,0]);floor=bool(np.any(q<=1e-8));gradient=scores(candidate,post,layout)
    initial=gradient['init'];a=layout.groups['target_A']|layout.groups['other_A'];b=layout.groups['target_B']|layout.groups['other_B']
    blocks=dict(A=float(np.linalg.norm(initial[a])),B_Theta=float(np.linalg.norm(initial[b])),Q=float(np.linalg.norm(initial[layout.groups['Q']])))
    data=unit(root,digest,'DATA')['data']
    candidate_ll=innovations(data,candidate,guard=guard) if okay else None
    damping_required=not okay or candidate_ll<value['observed_loglik']-1e-8*max(1,abs(value['observed_loglik']))
    return dict(completed=True,item=item,row=dict(item,transition_normal_equation_residual=float(equation),Q_residual=float(qres),
        transition_FOC_passed=bool(max(equation,qres)<=cfg['transition_FOC_tolerance']),Q_floor_active=floor,
        stability_or_damping_required=bool(damping_required),candidate_evaluated='RAW_FROZEN_POSTERIOR_MSTEP_NO_REOPTIMIZATION',
        omitted_initial_score_norm=float(np.linalg.norm(initial)),full_auxiliary_score_norm=float(np.linalg.norm(gradient['full'])),
        omitted_A_norm=blocks['A'],omitted_B_Theta_norm=blocks['B_Theta'],omitted_Q_norm=blocks['Q'],dominant_omitted_block=max(blocks,key=blocks.get),**meta))


def conventions(root,digest,cfg,item,guard=None,progress=None):
    state=unit(root,digest,'STATE_'+key(item));data=unit(root,digest,'DATA')['data'];references=unit(root,digest,'FIXED_REFERENCES')
    memo=Memo(Path(root)/'_work'/key(item),digest,'likelihood_conventions',guard);rows=[]
    for reference in ('FULL','REF_IND','REF_TRUE'):
        for jitter in (True,False):
            mode='HISTORICAL_JITTER' if jitter else 'NO_JITTER'
            if progress:progress(key(item)+' '+reference+' '+mode)
            def calculate():
                try:
                    ll=evaluate(data,state['param'],None if reference=='FULL' else references[reference],jitter,guard=guard)
                    if reference=='FULL' and jitter and abs(ll-state['observed_loglik'])>cfg['state_likelihood_tolerance']:
                        raise ValueError('Audit historical likelihood does not reproduce saved state')
                    return dict(available=True,observed_loglik=ll,status='AVAILABLE')
                except (np.linalg.LinAlgError,FloatingPointError) as error:
                    return dict(available=False,observed_loglik=None,status='NO_JITTER_NOT_NUMERICALLY_AVAILABLE' if not jitter else 'NUMERICAL_FAILURE',reason=str(error))
            record=memo.get(reference+'_'+mode,[],calculate);rows.append(dict(item,initial_reference=reference,jitter=mode,stationary=state['stationary'],**record))
    return dict(completed=True,item=item,rows=rows)


def smoke_aligned(root,digest,cfg,item,guard=None,progress=None):
    state=unit(root,digest,'STATE_'+key(item));param=state['param'];data=unit(root,digest,'DATA')['data']
    initial=unit(root,digest,'FIXED_REFERENCES')['REF_IND'];layout=Layout(param,15,0);fixed=param['A'][:,15,0];rows=[]
    for iteration in range(1,21):
        if guard:guard()
        if progress:progress(f'{key(item)} fixed-initial smoke {iteration}/20')
        def calculate():
            post=evaluate(data,param,initial,False,True,guard);ll=post['observed_loglik'];proposal=propose(post,param,15,0,fixed,3)
            for power in range(13):
                gamma=2.**-power;trial={k:param[k]+gamma*(proposal[k]-param[k]) for k in param}
                trial['A'][:,15,0]=fixed;okay,metadata=valid(trial,layout,fixed)
                if not okay:continue
                trial_ll=evaluate(data,trial,initial,False,guard=guard)
                if trial_ll>=ll-1e-8*max(1,abs(ll)):
                    return dict(param=trial,row=dict(item,iteration=iteration,previous_loglik=ll,observed_loglik=trial_ll,gamma=gamma,
                        monotone=True,initial_reference='REF_IND',jitter='NO_JITTER',**metadata))
            return dict(param=param,row=dict(item,iteration=iteration,monotone=False,status='ALIGNED_SMOKE_FAILED'))
        value=unit(root,digest,f'SMOKE_{key(item)}_{iteration:02d}',calculate);param=value['param'];rows.append(value['row'])
        if not value['row']['monotone']:break
    return dict(completed=True,item=item,rows=rows,passed=len(rows)==20 and all(r['monotone'] for r in rows))
