"""Truth-free equal-rank fusion at exactly the original per-target support size."""
import numpy as np
from src.ssm.hybrid_gp_refit import array_hash


def ranks(values):
    values=np.asarray(values); m=len(values); rank=np.zeros((m,m),int)
    for i in range(m):
        order=sorted((j for j in range(m) if j!=i),key=lambda j:(not np.isfinite(values[i,j]),-values[i,j] if np.isfinite(values[i,j]) else 0.,j))
        rank[i,order]=np.arange(1,m)
    normalized=1-(rank-1)/(m-2)
    np.fill_diagonal(normalized,np.nan)
    return rank,normalized


def fuse(alpha,A,old_support,scores,hfd):
    m=len(alpha); off=~np.eye(m,dtype=bool)
    if not np.isfinite(scores['scores']['ALPHA'][off]).all() or not np.isfinite(scores['scores']['MOMENT'][off]).all():
        raise ValueError('Historical alpha/moment scores are not finite')
    raw=dict(ALPHA=scores['scores']['ALPHA'],MOMENT=scores['scores']['MOMENT'],HFD=np.asarray(hfd))
    ranking={}; transformed={}
    for name,values in raw.items():
        ranking[name],transformed[name]=ranks(values)
    for name in ('ALPHA','MOMENT'):
        if not np.array_equal(ranking[name],scores['ranks'][name]):
            raise AssertionError('38G changed historical score ranking')
    fused=(transformed['ALPHA']+transformed['MOMENT']+transformed['HFD'])/3
    fused_rank,_=ranks(fused)
    retained=np.eye(m,dtype=bool); sources=[]
    budgets=(old_support['retained']&off).sum(axis=1)
    for i,k in enumerate(budgets):
        chosen=sorted((j for j in range(m) if j!=i),key=lambda j:(-fused[i,j],j))[:k]
        retained[i,chosen]=True; row=np.array([i,*sorted(chosen)],int); row.setflags(write=False); sources.append(row)
    if not np.array_equal((retained&off).sum(axis=1),budgets):
        raise AssertionError('Three-score cardinality changed')
    initial=np.asarray(A).copy(); initial[:,~retained]=0.
    initial_alpha=np.full_like(alpha,np.nan); chosen=retained&off; initial_alpha[chosen]=alpha[chosen]
    support=dict(sources=tuple(sources),retained=retained,initial_A=initial,initial_alpha=initial_alpha,
        initial_A_SHA256=array_hash(initial),initial_alpha_SHA256=array_hash(initial_alpha),support_sizes=budgets.tolist(),
        truth_used_in_selection=False,rule_id='THREE_SCORE_EQUAL_RANK_FIXED_38F_CARDINALITY')
    return dict(support=support,raw_scores=raw,ranks=ranking,normalized=transformed,fused=fused,fused_rank=fused_rank)


def support_comparison(old,new,truth,energy):
    truth=np.asarray(truth,bool); off=~np.eye(len(truth),dtype=bool)
    old=np.asarray(old,bool)&off; new=np.asarray(new,bool)&off
    rescued=~old&new; demoted=old&~new; missed=~old&truth
    null=off&~truth; q95=float(np.quantile(energy[null],.95)); tail=null&(energy>=q95)
    total=int(truth.sum()); selected=int(old.sum())
    rows=[]
    for label,chosen in (('TWO_SCORE_38F_SUPPORT',old),('THREE_SCORE_FUSED_SUPPORT',new)):
        active=int((chosen&truth).sum())
        rows.append(dict(support_method=label,active_retained=active,active_total=total,selected_offdiag=int(chosen.sum()),
            support_active_recall=active/max(total,1),support_precision=active/max(int(chosen.sum()),1),
            support_false_negative_count=total-active,support_false_positive_count=int((chosen&null).sum()),cardinality_unchanged=bool(np.array_equal(old.sum(axis=1),new.sum(axis=1)))))
    transitions=np.full(truth.shape,'SELF',dtype=object)
    for i,j in zip(*np.where(off)):
        action='KEEP' if old[i,j] and new[i,j] else 'RESCUE' if new[i,j] else 'DEMOTE' if old[i,j] else 'EXCLUDE'
        transitions[i,j]=action+('_ACTIVE' if truth[i,j] else '_NULL')
    rescue_count=int((rescued&truth).sum()); demoted_count=int((demoted&truth).sum()); missed_count=int(missed.sum())
    summary=dict(n_rescued_active=rescue_count,n_demoted_active=demoted_count,n_missed_active_38f=missed_count,
        HFD_MISSED_ACTIVE_RESCUE_RATE=rescue_count/missed_count if missed_count else np.nan,
        n_demoted=int(demoted.sum()),n_demoted_null=int((demoted&null).sum()),
        demoted_null_fraction=float((demoted&null).sum()/demoted.sum()) if demoted.any() else np.nan,
        FP95_demotion_rate=float((tail&~new).sum()/tail.sum()) if tail.any() else np.nan,
        FP95_null_count=int(tail.sum()),FP95_null_demoted_count=int((tail&~new).sum()),FP95_threshold=q95,
        FP_GC_ENERGY_DEMOTED=float(energy[demoted&null].sum()/energy[null].sum()) if energy[null].sum()>0 else np.nan)
    for label in ('KEEP_ACTIVE','KEEP_NULL','RESCUE_ACTIVE','RESCUE_NULL','DEMOTE_ACTIVE','DEMOTE_NULL','EXCLUDE_ACTIVE','EXCLUDE_NULL'):
        summary[label]=int((transitions==label).sum())
        summary[label+'_38f_GC_energy']=float(energy[transitions==label].sum())
    return dict(rows=rows,transition_summary=summary,transitions=transitions,fp95=tail)
