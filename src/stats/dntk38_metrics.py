"""38K parameter/edge evaluation; fixed-K audits and actual support stay separate."""
import numpy as np
from src.stats.ncyw38_metrics import rankings,recovery
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.dntk38_support import ORACLE,IND,HARD


def ordered_ranks(scores,sources):
    if not np.isfinite(scores).all():
        return np.full(len(scores),np.nan)
    order=sorted(range(len(sources)),key=lambda k:(-scores[k],int(sources[k])))
    rank=np.empty(len(scores),int); rank[order]=np.arange(1,len(order)+1)
    return rank


def edges_for_fit(fit,data,retained,old_edges,meta,method,path_scores=None,actual_support=None):
    A=fit['A']; m=len(retained); off=~np.eye(m,dtype=bool); rank=rankings(A,retained,True)
    if actual_support is None:
        actual_support=retained.copy() if method==HARD else rank['selected'].copy()
    if method==HARD:
        rank['selected']=retained.copy()
    if path_scores is None:
        path_scores=np.full((m,m),np.nan)
    path_rank=np.full((m,m),np.nan); path_selected=np.zeros((m,m),bool)
    for i in range(m):
        sources=np.array([j for j in range(m) if j!=i]); r=ordered_ranks(path_scores[i,sources],sources)
        path_rank[i,sources]=r; path_selected[i,sources]=r<=rank['budgets'][i]
    records=[]
    for old in old_edges:
        i,j=old['target'],old['source']; truth=data['A'][:,i,j]; estimate=A[:,i,j]
        record=dict(meta,method=method,target=i,source=j,true_active=bool(data['mask'][i,j]),
            historically_missed_38F=bool(old['true_active'] and not old['selected_38f']),historical_38F_support=bool(retained[i,j]),
            true_group_norm=float(np.linalg.norm(truth)),true_integrated_GC=old['true_integrated_GC'],
            IND_group_norm=old['IND_group_norm'],historical_IND_group_norm=old['IND_group_norm'],
            historical_38F_group_norm=old['38F_group_norm'],estimated_group_norm=float(np.linalg.norm(estimate)),
            lag_vector_RMSE=float(np.linalg.norm(estimate-truth)),lag_vector_coefficient_RMSE=float(np.sqrt(np.mean((estimate-truth)**2))),
            relative_error=float(np.linalg.norm(estimate-truth)/np.linalg.norm(truth)) if np.linalg.norm(truth)>0 else np.nan,
            norm_ratio=float(np.linalg.norm(estimate)/np.linalg.norm(truth)) if np.linalg.norm(truth)>0 else np.nan,
            coefficient_rank=int(rank['rank'][i,j]),path_entry_score=float(path_scores[i,j]),path_entry_rank=float(path_rank[i,j]),
            selected_MATCHED_K=bool(actual_support[i,j]),selected_fixedK=bool(rank['selected'][i,j]),
            selected_path_fixedK=bool(path_selected[i,j]),escape2=bool(rank['escape2'][i,j]),K_38F=int(rank['budgets'][i]))
        for lag,(a,b) in enumerate(zip(truth,estimate),1):
            record[f'true_A_lag{lag}']=float(a); record[f'estimated_A_lag{lag}']=float(b)
        records.append(record)
    return records


def aggregate_edges(records):
    active=[r for r in records if r['true_active']]; missed=[r for r in records if r['historically_missed_38F']]
    fixed=[r for r in records if r['selected_fixedK']]; actual=[r for r in records if r['selected_MATCHED_K']]
    tp=sum(r['true_active'] for r in fixed); atp=sum(r['true_active'] for r in actual)
    captured=sum(r['escape2'] for r in missed); escape=[r for r in records if r['escape2']]
    precision=atp/len(actual) if actual else 0.; recall=atp/len(active) if active else np.nan
    networks=[]
    for n in sorted({r['network_seed'] for r in records}):
        rows=[r for r in records if r['network_seed']==n]; nactive=sum(r['true_active'] for r in rows)
        networks.append(sum(r['true_active'] and r['selected_fixedK'] for r in rows)/nactive if nactive else np.nan)
    values=dict(active_total=len(active),fixedK_TP=tp,fixedK_support_size=len(fixed),fixedK_pooled_recall=tp/len(active) if active else np.nan,
        fixedK_precision=tp/len(fixed) if fixed else np.nan,fixedK_min_network_recall=min(networks) if networks else np.nan,
        support_size=len(actual),TP=atp,FP=len(actual)-atp,FN=len(active)-atp,recall=recall,precision=precision,
        F1=2*precision*recall/(precision+recall) if precision+recall>0 else 0.,n_missed=len(missed),
        MISSED_ACTIVE_RMSE=float(np.sqrt(np.mean([r['lag_vector_RMSE']**2 for r in missed]))) if missed else np.nan,
        MISSED_ACTIVE_RANK_MEAN=float(np.mean([r['coefficient_rank'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_RANK_MEDIAN=float(np.median([r['coefficient_rank'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_TOPK_FRACTION=float(np.mean([r['selected_fixedK'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_MATCHED_K_FRACTION=float(np.mean([r['selected_MATCHED_K'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_PATH_TOPK_FRACTION=float(np.mean([r['selected_path_fixedK'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_PATH_RANK_MEDIAN=float(np.median([r['path_entry_rank'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_NORM_RATIO=float(np.mean([r['norm_ratio'] for r in missed])) if missed else np.nan,
        ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=captured/len(missed) if missed else np.nan,n_missed_captured=captured,
        ESCAPE2_ACTIVE_COUNT=sum(r['true_active'] for r in escape),ESCAPE2_NULL_COUNT=sum(not r['true_active'] for r in escape))
    scores=np.array([r['path_entry_score'] for r in records])
    if len(scores) and np.isfinite(scores).all():
        metric=point_ranking([r['true_active'] for r in records],scores,{},'truth-free adaptive path entry')
        values.update(path_AUPRC=metric['AUPRC'],path_AUROC=metric['ROC_AUC'])
    else:
        values.update(path_AUPRC=np.nan,path_AUROC=np.nan)
    return values
