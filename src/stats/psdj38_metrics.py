"""38J extends historical raw-norm metrics without changing their definitions."""
import numpy as np
from src.stats.ncyw38_metrics import rankings,support_metrics,missed_metrics,recovery
from src.stats.psdj38_support import ALIASES,HARD
from src.stats.gp_moment_meg_metrics import point_ranking


def coefficient_diagnostics(A):
    off=~np.eye(A.shape[1],dtype=bool); a=abs(A).ravel(); norms=np.linalg.norm(A,axis=0)[off]
    return dict(A_abs_max=float(np.max(a)),A_abs_q99=float(np.quantile(a,.99)),A_abs_q95=float(np.quantile(a,.95)),
        offdiag_group_norm_max=float(np.max(norms)),offdiag_group_norm_q99=float(np.quantile(norms,.99)),
        offdiag_group_norm_q95=float(np.quantile(norms,.95)),offdiag_group_norm_median=float(np.median(norms)))


def edge_table(fits,data,retained,old_edges,meta):
    ranks={m:rankings(f['A'],retained,True) for m,f in fits.items()}
    ranks[HARD]['selected']=np.array(retained,copy=True)
    # Truth and historical missed-edge identity are copied from exact 38I data.
    rows=[]
    for old in old_edges:
        i,j=int(old['target']),int(old['source']); truth=data['A'][:,i,j]
        if bool(old['true_active'])!=bool(data['mask'][i,j]) or bool(old['selected_38f'])!=bool(retained[i,j]):
            raise ValueError('Historical missed-active population changed')
        row=dict(meta,target=i,source=j,true_active=bool(old['true_active']),selected_38f=bool(retained[i,j]),
            true_group_norm=float(np.linalg.norm(truth)),true_integrated_GC=old['true_integrated_GC'],K_i=int(ranks[HARD]['budgets'][i]))
        for lag,v in enumerate(truth,1):
            row[f'true_A_lag{lag}']=float(v)
        for method,f in fits.items():
            alias=ALIASES[method]; r=ranks[method]; estimate=f['A'][:,i,j]
            row.update({alias+'_group_norm':float(r['norms'][i,j]),alias+'_rank':float(r['rank'][i,j]),
                alias+'_error':float(np.linalg.norm(estimate-truth)),
                'selected_'+alias+'_fixedK':bool(r['selected'][i,j]) if r['selected'] is not None else np.nan,
                alias+'_escape2':bool(r['escape2'][i,j]) if r['escape2'] is not None else np.nan})
            for lag,v in enumerate(estimate,1):
                row[alias+f'_A_lag{lag}']=float(v)
        rows.append(row)
    supports=[]
    for method,r in ranks.items():
        supports.append(dict(meta,method=method,**support_metrics(r['selected'],data['mask'],retained)))
    return dict(edges=rows,support=supports,rankings=ranks)


def summarize_edges(edges,alias):
    row=missed_metrics(edges,alias); missed=[e for e in edges if e['true_active'] and not e['selected_38f']]
    valid=all(np.isfinite(e.get(alias+'_rank',np.nan)) for e in edges)
    captured=sum(bool(e[alias+'_escape2']) for e in missed) if valid else 0
    escaped=[e for e in edges if e.get(alias+'_escape2') is True] if valid else []
    row.update(ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=captured/len(missed) if missed and valid else np.nan,
        ESCAPE2_ACTIVE_COUNT=sum(e['true_active'] for e in escaped),ESCAPE2_NULL_COUNT=sum(not e['true_active'] for e in escaped),
        n_missed_captured=captured,escape_valid=valid)
    return row


def a_metrics(A,data,retained):
    off=~np.eye(len(retained),dtype=bool); active=data['mask']&off; error=A-data['A']; norm=np.linalg.norm(A,axis=0)
    row={}
    for label,mask in (('active',active),('zero',off&~active)):
        row['A_'+label+'_RMSE']=float(np.sqrt(np.mean(error[:,mask]**2))) if mask.any() else np.nan
    row['A_norm_AUPRC']=point_ranking(active[off],norm[off],{},'raw unprojected lag norm')['AUPRC'] if np.isfinite(norm).all() else np.nan
    rank=rankings(A,retained); missed=active&~retained
    row.update(MISSED_ACTIVE_RMSE=float(np.sqrt(np.mean(np.sum(error[:,missed]**2,axis=0)))) if missed.any() else np.nan,
        MISSED_ACTIVE_RANK_MEDIAN=float(np.median(rank['rank'][missed])) if missed.any() else np.nan,
        MISSED_ACTIVE_TOPK_FRACTION=float(np.mean(rank['selected'][missed])) if missed.any() and rank['selected'] is not None else np.nan)
    return row
