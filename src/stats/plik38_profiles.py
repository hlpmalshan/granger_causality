"""Resumable per-start profiles, frozen interpolation and independent L0 replay."""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.plik38_support import *
from src.stats.plik38_data import slice_data
from src.stats.plik38_geometry import summarize,GRID
from src.ssm.plik38_likelihood import innovations,features,expectation,B
from src.ssm.plik38_profile import optimize,complete_profile,nuisance_vector,diagonal
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.trfb38_basis import trf_drive
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius


def context(root,digest,item,T,scope):
    k=key(*case(item))
    if scope=='PRIMARY':
        return unit(root,digest,'DATA_'+k)['data'],unit(root,digest,'IND_'+k)
    return slice_data(unit(root,digest,'COMMON_'+k),T),unit(root,digest,'BASE_'+k+f'_T{T}')


def fixed_edge(data,ind,item,alpha):
    i,j=int(item['target']),int(item['source'])
    return ind['A'][:,i,j]+alpha*(data['A'][:,i,j]-ind['A'][:,i,j])


def point_row(result,item,data,ind,T,level,alpha,start,scope):
    p=result['param']; i,j=int(item['target']),int(item['source']); edge=p['A'][:,i,j]
    constraint=float(np.max(abs(edge-fixed_edge(data,ind,item,alpha))))
    if constraint>=1e-12:
        raise ImplementationFailure('Fixed tested edge lost during profiling')
    movement={name:p[name]-ind[name] for name in ('A','Theta','Q')}
    other=movement['A'][:,i].copy(); other[:,j]=0
    mask=np.ones(p['A'].shape,bool)
    if level<3:
        mask[:]=False; mask[:,i]=True
    mask[:,i,j]=False
    blocks=dict(A=p['A'][mask],B=B(p).ravel() if level>=3 else B(p)[:,i].ravel())
    if level>=2:
        blocks['Q']=np.diag(p['Q']) if level==3 else np.array([p['Q'][i,i]])
    return dict(metadata(item,T,scope),profile_level=LEVELS[level],alpha=float(alpha),edge_norm=float(np.linalg.norm(edge)),
        edge_norm_ratio_to_truth=float(np.linalg.norm(edge)/np.linalg.norm(data['A'][:,i,j])),start_label=start,
        converged=bool(result['converged']),n_iterations=result['n_iterations'],observed_loglik=result['observed_loglik'],
        observed_loglik_per_sample=result['observed_loglik']/T,spectral_radius=result['spectral_radius'],
        target_Q=float(p['Q'][i,i]),tested_edge_constraint_error=constraint,profile_status=result['profile_status'],
        nuisance_vector=result.get('nuisance_vector',nuisance_vector(p,i,j,min(level,3))),
        nuisance_blocks=blocks,
        other_target_A_change_norm=float(np.linalg.norm(other)),target_B_change_norm=float(np.linalg.norm(B(p)[:,i]-B(ind)[:,i])),
        target_Q_change=float(p['Q'][i,i]-ind['Q'][i,i]),global_A_change_norm=float(np.linalg.norm(movement['A'])),
        global_B_change_norm=float(np.linalg.norm(B(p)-B(ind))),global_Q_change_norm=float(np.linalg.norm(movement['Q'])),
        complete_data_N_eff=result.get('complete_data_N_eff'),stability_constraint_enforced=level!=4,
        likelihood_kind='CONDITIONAL_COMPLETE_TRANSITION' if level==4 else 'OBSERVED_KALMAN_INNOVATIONS')


def l0_replay(root,digest,item,cfg,guard):
    data,base=context(root,digest,item,1000,'PRIMARY'); ind=base['param']; phi=features(data); i,j=int(item['target']),int(item['source'])
    checks=[]
    for alpha in (0.,1.):
        param=copy.deepcopy(ind); param['A'][:,i,j]=fixed_edge(data,ind,item,alpha)
        current=innovations(data,param,phi,guard)
        reference=drive_smoother(data['y'],trf_drive(param['Theta'],phi),param['A'],data['C'],param['Q'],data['R'],guard=guard)['log_likelihood']
        error=abs(current-reference); saved=None
        file=LROOT/('missed_edge_response.csv' if item['edge_kind']=='MISSED' else 'retained_edge_response.csv')
        rows=pd.read_csv(file)
        for name in ID:
            rows=rows[rows[name]==item[name]]
        available=(item['edge_kind']=='MISSED' or alpha==0)
        if available:
            level=alpha if item['edge_kind']=='MISSED' else 1.
            saved=float(rows[rows.level==level].observed_loglik.iloc[0]); error=max(error,abs(current-saved))
        if error>=cfg['replay_absolute_tolerance']:
            raise ReplayFailure(f'L0 replay disagreement:{error:g},edge{edge_key(item)},alpha{alpha}')
        checks.append(dict(alpha=alpha,absolute_error=float(error),saved_38L_endpoint_available=available,
            reference='saved38L plus original engine' if available else 'original38L engine; retained truth interpolation absent from saved knockdown path'))
    return dict(completed=True,checks=checks,passed=True,meta=metadata(item))


def run_profile(root,digest,item,T,level,scope,cfg,guard=None,progress=None):
    data,base=context(root,digest,item,T,scope); ind=base['param']; i,j=int(item['target']),int(item['source'])
    token=edge_key(item)+f'_T{T}_{scope}'; points=[]; all_results={}; result_names={}; skipped=[]
    if not base['converged']:
        return dict(completed=True,item=item,T=T,scope=scope,level=level,points=[],summary=summarize([]),
            status='T_SPECIFIC_IND_NOT_CONVERGED',results={})
    if level in (2,3) and not diagonal(ind['Q']):
        return dict(completed=True,item=item,T=T,scope=scope,level=level,points=[],summary=summarize([]),
            status='Q_STRUCTURE_REQUIRES_REDERIVATION',results={})
    def at(alpha,label,initial=None,source_identity=None):
        name=f'FIT_{token}_L{level}_a{round(alpha*1000):04d}_{label}'
        fixed=fixed_edge(data,ind,item,alpha)
        def calculate():
            if progress:
                progress(f'L{level} {item["edge_kind"]} i{i}j{j} alpha{alpha:g} {label}')
            param=copy.deepcopy(ind if initial is None else initial); param['A'][:,i,j]=fixed
            if level==4:
                result=complete_profile(data,i,j,fixed)
            elif level==0:
                value=innovations(data,param,guard=guard)
                result=dict(completed=True,converged=True,param=param,history=[],n_iterations=0,observed_loglik=value,
                    spectral_radius=float(var_companion_spectral_radius(param['A'])),profile_status='FIXED_NUISANCE_EVALUATED')
                # Saved38L points are the primary L0 values wherever paths match.
                if scope=='PRIMARY' and (item['edge_kind']=='MISSED' and alpha<=1 or item['edge_kind']=='RETAINED' and alpha==0):
                    table=pd.read_csv(LROOT/('missed_edge_response.csv' if item['edge_kind']=='MISSED' else 'retained_edge_response.csv'))
                    for keyname in ID:
                        table=table[table[keyname]==item[keyname]]
                    level38L=alpha if item['edge_kind']=='MISSED' else 1.
                    result['observed_loglik']=float(table[table.level==level38L].observed_loglik.iloc[0]); result['profile_status']='REUSED_38L_FIXED_NUISANCE'
                if result['spectral_radius']>=.995:
                    result.update(converged=False,profile_status='FIXED_POINT_OUTSIDE_STABLE_PARAMETER_SPACE')
            else:
                identity=dict(input_SHA256={k:array_hash(v) for k,v in param.items()},fixed=fixed.tolist(),alpha=alpha,level=level,
                    T=T,source=source_identity,iteration_cap=cfg['profile_max_iterations'])
                result=optimize(data,param,i,j,fixed,level,cfg,Path(root)/'checkpoints'/name/'model.pkl',digest,identity,guard,progress)
            row=point_row(result,item,data,ind,T,level,alpha,label,scope)
            return dict(completed=True,result=result,row=row)
        saved=unit(root,digest,name,calculate); points.append(saved['row']); all_results[(alpha,label)]=saved; result_names[(alpha,label)]=name
        return saved
    def best(alpha):
        candidates=[v for (a,label),v in all_results.items() if a==alpha and v['row']['converged']]
        return min(candidates,key=lambda v:(-v['row']['observed_loglik'],v['row']['start_label'])) if candidates else None
    if level in (0,4):
        for alpha in GRID:
            at(alpha,'EXACT' if level==4 else 'FIXED')
    elif level in (1,2):
        prior=unit(root,digest,'PROFILE_'+token+'_L1') if level==2 else None
        for alpha in GRID:
            initial=None
            if prior:
                reference=prior['results'].get((alpha,'ROW_IND'))
                initial=unit(root,digest,reference)['result']['param'] if reference else None
            at(alpha,'ROW_IND' if level==1 else 'ROW_L1',initial,'L1 same-alpha best accepted' if initial else 'IND')
    else:
        truth=dict(A=data['A'],Theta=data['Theta_true'],Q=data['Q'])
        for alpha in GRID:
            at(alpha,'S0_IND'); at(alpha,'S2_TRUTH',truth,'synthetic truth-near')
        for labels,ordered in [('S1_FORWARD',GRID),('S1_REVERSE',tuple(reversed(GRID)))]:
            skipped.append(dict(alpha=ordered[0],start_label=labels,reason='NO_NEIGHBOR_AT_SWEEP_ENDPOINT'))
            for neighbor,alpha in zip(ordered,ordered[1:]):
                anchor=best(neighbor)
                if anchor is not None:
                    at(alpha,labels,anchor['result']['param'],dict(neighbor=neighbor,start=anchor['row']['start_label']))
                else:
                    skipped.append(dict(alpha=alpha,start_label=labels,reason='NO_CONVERGED_NEIGHBOR'))
        provisional=summarize(points)
        if provisional['reliable'] and cfg['local_refinement']:
            center=provisional['alpha_hat_grid']
            for alpha in (center-.125,center+.125):
                if not 0<=alpha<=1.25:
                    continue
                at(alpha,'S0_IND'); at(alpha,'S2_TRUTH',truth,'synthetic truth-near')
                for label,neighbors in [('S1_FORWARD',[a for a in GRID if a<alpha]),('S1_REVERSE',[a for a in GRID if a>alpha])]:
                    if not neighbors:
                        continue
                    neighbor=max(neighbors) if label=='S1_FORWARD' else min(neighbors); anchor=best(neighbor)
                    if anchor is not None:
                        at(alpha,label,anchor['result']['param'],dict(neighbor=neighbor,start=anchor['row']['start_label']))
                    else:
                        skipped.append(dict(alpha=alpha,start_label=label,reason='NO_CONVERGED_NEIGHBOR'))
    summary=summarize(points,level==4)
    compact=[{k:v for k,v in row.items() if k not in ('nuisance_vector','nuisance_blocks')} for row in points]
    return dict(completed=True,item=item,T=T,scope=scope,level=level,points=compact,summary=summary,results=result_names,skipped_starts=skipped,
        local_profile_label='BEST_MULTISTART_LOCAL_PROFILE' if level==3 else 'LOCAL_PROFILE_LIKELIHOOD' if level in (1,2) else 'EXACT' if level==4 else 'FIXED')
