"""Evaluation only: true A and latent states never enter the estimator API."""
import itertools
import numpy as np
from src.stats.gp_ard_diagnostics import production_spectra
from src.stats.gp_moment_meg_metrics import point_ranking
from src.ssm.trfb38_basis import reconstruct_B,gaussian_basis
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius


def top_k(scores,k):
    m=len(scores);off=~np.eye(m,dtype=bool);indices=np.flatnonzero(off)
    chosen=indices[np.argsort(-scores.ravel()[indices],kind='stable')[:k]]
    result=np.zeros(m*m,bool);result[chosen]=True
    ranks=np.full(m*m,np.nan);ranks[indices[np.argsort(-scores.ravel()[indices],kind='stable')]]=np.arange(1,len(indices)+1)
    return result.reshape(m,m),ranks.reshape(m,m)


def reference(data,anchor,cfg):
    m=len(data['Q']);off=~np.eye(m,dtype=bool);truth=data['mask']&off;k=int(truth.sum())
    baseline,_=top_k(np.linalg.norm(anchor['A'],axis=0),k)
    omega=np.linspace(0,np.pi,cfg['n_frequencies'])
    return dict(K=k,truth_mask=truth,missed_mask=truth&~baseline,omega=omega,
        spectra=production_spectra(data['A'],data['Q'],omega),representative_edges=[(15,0)]+[tuple(map(int,v)) for v in np.argwhere(truth) if tuple(v)!=(15,0)][:3])


def evaluate(value,data,ref,meta):
    param=value['param'];A,Q,theta=param['A'],param['Q'],param['Theta'];B=reconstruct_B(theta,gaussian_basis())
    m=len(Q);off=~np.eye(m,dtype=bool);active=ref['truth_mask'];zero=off&~active
    scores=np.linalg.norm(A,axis=0);selected,ranks=top_k(scores,ref['K']);labels=active[off]
    ranking=point_ranking(labels,scores[off],{},'lag_vector_norm')
    spectra=production_spectra(A,Q,ref['omega']);gc_scores=np.trapezoid(spectra,ref['omega'],axis=0)
    gc=point_ranking(labels,gc_scores[off],{},'integrated_production_transfer_GC')
    relative=lambda x,y:float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30))
    error=A-data['A'];latent=value['posterior']['state_mean'];truth=data['x'];centered=truth-truth.mean(axis=0)
    wave=np.exp(-1j*np.outer(ref['omega'],np.arange(len(B))))
    transfer=np.einsum('fl,liu->fiu',wave,B);true_transfer=np.einsum('fl,liu->fiu',wave,data['B'])
    histories=value['history'];rejections=sum(not r['accepted'] for r in value['updates'])
    row=dict(meta,**value['summary'],RelErr_A=relative(A,data['A']),active_A_RMSE=float(np.sqrt(np.mean(error[:,active]**2))),
        inactive_A_RMSE=float(np.sqrt(np.mean(error[:,zero]**2))),A_AUPRC=ranking['AUPRC'],A_AUROC=ranking['ROC_AUC'],
        fixed_K=ref['K'],fixed_K_recall=float((selected&active).sum()/max(active.sum(),1)),Top_K_recovery=int((selected&active).sum()),
        missed_edge_median_rank=float(np.median(ranks[ref['missed_mask']])) if ref['missed_mask'].any() else None,
        state_NMSE=float(np.sum((latent-truth)**2)/max(np.sum(centered**2),1e-30)),
        observed_loglik=value['posterior']['observed_loglik'],GC_AUPRC=gc['AUPRC'],GC_AUROC=gc['ROC_AUC'],
        GC_NRMSE=relative(spectra[:,off],ref['spectra'][:,off]),
        GC_active_NRMSE=float(np.mean([relative(spectra[:,i,j],ref['spectra'][:,i,j]) for i,j in np.argwhere(active)])),
        B_relative_error=relative(B,data['B']),TRF_transfer_NRMSE=relative(transfer,true_transfer),Q_relative_error=relative(Q,data['Q']),
        spectral_radius=float(var_companion_spectral_radius(A)),stability_rejections=rejections)
    return dict(completed=True,row=row,spectra=spectra,top_K_support=selected,A_scores=scores,GC_scores=gc_scores,
        history=histories,updates=value['updates'],param=param)


def sensitivity(results):
    rows=[]
    for stage in ('I','II'):
        for arm in ('A','B','C','D'):
            values=sorted([v for v in results if v['row']['stage']==stage and v['row']['arm']==arm],key=lambda v:v['row']['start'])
            for left,right in itertools.combinations(values,2):
                a,b=left['param']['A'],right['param']['A'];s,t=left['top_K_support'],right['top_K_support']
                rows.append(dict(stage=stage,arm=arm,start_r=left['row']['start'],start_s=right['row']['start'],
                    pair_converged=left['row']['converged'] and right['row']['converged'],
                    D_A=float(np.linalg.norm(a-b)/(1+np.linalg.norm(a))),
                    D_A_reverse=float(np.linalg.norm(a-b)/(1+np.linalg.norm(b))),
                    absolute_loglik_difference=abs(left['row']['observed_loglik']-right['row']['observed_loglik']),
                    support_Jaccard_distance=float(1-(s&t).sum()/max((s|t).sum(),1)),
                    GC_dispersion=float(np.linalg.norm(left['spectra']-right['spectra'])/(1+np.linalg.norm(left['spectra'])))))
    return rows


def comparisons(results,pairs,cfg,finished):
    rows=[]
    for stage,arms in [('I',('A','B','C','D')),('II',('A','D'))]:
        for arm in arms:
            group=[v['row'] for v in results if v['row']['stage']==stage and v['row']['arm']==arm]
            pair=[v for v in pairs if v['stage']==stage and v['arm']==arm]
            summary=dict(stage=stage,arm=arm,n_runs=len(group),all_converged=len(group)==3 and all(v['converged'] for v in group),
                all_stable=len(group)==3 and all(v['spectral_radius']<.995 for v in group))
            for metric in ('RelErr_A','A_AUPRC','GC_AUPRC','GC_NRMSE','state_NMSE','observed_loglik','B_relative_error','Q_relative_error'):
                summary['median_'+metric]=float(np.median([v[metric] for v in group])) if group else None
            summary['median_D_A']=float(np.median([v['D_A'] for v in pair])) if len(pair)==3 else None
            summary['loglik_standard_deviation']=float(np.std([v['observed_loglik'] for v in group])) if len(group)==3 else None
            rows.append(summary)
    decisions=[]
    for stage in ('I','II'):
        a,d=[next(r for r in rows if r['stage']==stage and r['arm']==arm) for arm in ('A','D')]
        valid=finished and a['all_converged'] and d['all_converged'] and a['all_stable'] and d['all_stable']
        gates={}
        if valid:
            gates=dict(A_error_lower=d['median_RelErr_A']<a['median_RelErr_A'],A_AUPRC_higher=d['median_A_AUPRC']>a['median_A_AUPRC'],
                GC_AUPRC_higher=d['median_GC_AUPRC']>a['median_GC_AUPRC'],initialization_dispersion_lower=d['median_D_A']<a['median_D_A'],
                latent_NMSE_preserved=d['median_state_NMSE']<=(1+cfg['latent_NMSE_tolerance'])*a['median_state_NMSE'])
        decisions.append(dict(stage=stage,assessment_valid=valid,status=('METHOD_PROMISING' if all(gates.values()) else 'CRITERIA_NOT_MET') if valid else 'UNASSESSED',**gates))
    overall='METHOD_PROMISING' if all(r['status']=='METHOD_PROMISING' for r in decisions) else ('UNASSESSED' if not all(r['assessment_valid'] for r in decisions) else 'CRITERIA_NOT_MET')
    return rows,dict(primary_diagnosis=overall,stage_decisions=decisions,production_finished=finished,
        success_not_defined_by_likelihood=True,one_dataset_three_initializations=True)
