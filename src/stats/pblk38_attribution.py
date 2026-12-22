"""Exact three-block attribution, signed orthogonal effects, fixed diagnosis."""
import itertools
import math
import numpy as np

BLOCKS='ABQ'
EDGE_METRICS=('A_norm_AUPRC','fixedK_pooled_recall','MISSED_ACTIVE_TOPK_FRACTION',
    'MISSED_ACTIVE_RANK_MEDIAN','MISSED_ACTIVE_NORM_RATIO','GC_AONLY_AUPRC')
METRICS=EDGE_METRICS+('A_active_RMSE','state_NRMSE')
LOWER={'MISSED_ACTIVE_RANK_MEDIAN','A_active_RMSE','state_NRMSE'}
INTERACTIONS=('AB','AQ','BQ','ABQ')


def regime(subset):
    return ''.join('I' if b in subset else 'T' for b in BLOCKS)


def attribution(values,metric):
    truth,ind=values['TTT'],values['III']; sign=1. if metric in LOWER else -1.
    total=sign*(ind-truth); epsilon=1e-12*max(1.,abs(truth),abs(ind))
    valid=bool(np.isfinite(list(values.values())).all() and abs(total)>epsilon)
    losses={k:sign*(v-truth) for k,v in values.items()}
    phi={}
    for block in BLOCKS:
        others=[b for b in BLOCKS if b!=block]; contributions=[]
        for size in range(3):
            weight=math.factorial(size)*math.factorial(2-size)/6
            for subset in itertools.combinations(others,size):
                contributions.append(weight*(losses[regime(set(subset)|{block})]-losses[regime(subset)]))
        phi[block]=float(sum(contributions))
    efficiency=abs(sum(phi.values())-total)
    if np.isfinite(efficiency) and efficiency>1e-10*max(1.,abs(total)):
        raise AssertionError('Exact Shapley efficiency failed')
    effects={}
    for label in ('A','B','Q',*INTERACTIONS):
        raw=sum(np.prod([1 if r[BLOCKS.index(b)]=='I' else -1 for b in label])*v for r,v in values.items())/4
        effects[label]=dict(effect=float(raw),coefficient=float(raw/2),loss_effect=float(sign*raw),
            absolute_fraction=abs(float(raw))/abs(total) if valid else np.nan)
    return dict(total_degradation=float(total),normalization_valid=valid,positive_degradation=bool(valid and total>0),
        status='POSITIVE_DEGRADATION' if valid and total>0 else 'REVERSED_DEGRADATION' if valid else 'NEGLIGIBLE_OR_UNAVAILABLE',
        losses=losses,degradation={r:loss/total if valid else np.nan for r,loss in losses.items()},
        recovery={r:1-loss/total if valid else np.nan for r,loss in losses.items()},phi=phi,
        shares={b:phi[b]/total if valid else np.nan for b in BLOCKS},effects=effects,efficiency_error=float(efficiency))


def phase_a_decision(results,complete=True):
    empty=dict(primary_diagnosis='INCONCLUSIVE',dominant_block=None,PHASE_B_OPENED=False,
        **{x+'_INTERACTION_MATERIAL':False for x in INTERACTIONS})
    if not complete:
        return empty
    usable={m:results[m] for m in EDGE_METRICS if m in results and results[m]['positive_degradation']}
    if not usable:
        return dict(empty,primary_diagnosis='NO_PARAMETER_BLOCK_EXPLAINS_DEGRADATION')
    dominant=[]; substantial=[]
    for block in BLOCKS:
        rows=list(usable.values()); shares=[r['shares'][block] for r in rows]
        margins=[float(np.median([r['shares'][block]-r['shares'][other] for r in rows])) for other in BLOCKS if other!=block]
        if sum(s>=.50 for s in shares)>=4 and min(margins)>=.15:
            dominant.append(block)
        if sum(s>=.20 for s in shares)>=3:
            substantial.append(block)
    flags={label+'_INTERACTION_MATERIAL':sum(r['effects'][label]['absolute_fraction']>=.25 for r in usable.values())>=3 for label in INTERACTIONS}
    strong=[label for label in INTERACTIONS if sum(r['effects'][label]['absolute_fraction']>=.50 for r in usable.values())>=3]
    labels=dict(A='A_POSTERIOR_FEEDBACK_DOMINANT',B='B_STIMULUS_ATTRIBUTION_DOMINANT',Q='Q_POSTERIOR_UNCERTAINTY_DOMINANT')
    primary=labels[dominant[0]] if len(dominant)==1 else (
        strong[0]+'_INTERACTION_DOMINANT' if len(strong)==1 else 'INCONCLUSIVE' if len(strong)>1 or len(dominant)>1 else
        'MIXED_PARAMETER_FEEDBACK' if len(substantial)>=2 else 'INCONCLUSIVE')
    return dict(primary_diagnosis=primary,dominant_block=dominant[0] if len(dominant)==1 else None,
        substantial_blocks=substantial,usable_edge_metrics=len(usable),**flags,
        PHASE_B_OPENED=bool('A' in dominant or flags['AB_INTERACTION_MATERIAL'] or flags['AQ_INTERACTION_MATERIAL']))


def moment_decision(decomposition,baseline):
    """Apply approved TRUE-like/IND-like rules metric by metric, no scalar score."""
    good={}; poor={}; assessed=0
    for label in ('D1','D2','D3'):
        good[label]=poor[label]=0
        for metric in EDGE_METRICS:
            base=baseline.get(metric)
            if base is None or not base['positive_degradation']:
                continue
            if label=='D1':
                assessed+=1
            value=decomposition[label].get(metric,np.nan)
            loss=(value-baseline[metric]['truth_value']) if metric in LOWER else (baseline[metric]['truth_value']-value)
            d=loss/base['total_degradation']
            good[label]+=bool(d<=.25); poor[label]+=bool(d>=.75)
    if assessed<4:
        return 'INCONCLUSIVE'
    if poor['D1']>=4 and good['D2']>=4:
        return 'POSTERIOR_CROSS_MOMENT_DEGRADATION_DOMINANT'
    if good['D1']>=4 and poor['D2']>=4:
        return 'POSTERIOR_GRAM_DEGRADATION_DOMINANT'
    if poor['D1']>=4 and poor['D2']>=4:
        return 'POSTERIOR_GRAM_AND_CROSS_BOTH_DEGRADE'
    if good['D1']>=4 and good['D2']>=4 and poor['D3']>=4:
        return 'POSTERIOR_MOMENT_INTERACTION_DOMINANT'
    if good['D3']>=4:
        return 'POSTERIOR_MOMENTS_NOT_PRIMARY_CAUSE'
    return 'INCONCLUSIVE'
