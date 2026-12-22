"""Deterministic complete-link clustering and independently reported topology gates."""
from itertools import combinations
from src.stats.bas38_metrics import distances


def compare(a,b,cfg):
    forward=distances(a['param'],b['param']);backward=distances(b['param'],a['param'])
    d={k:max(forward[k],backward[k]) for k in forward};delta=b['summary']['observed_loglik']-a['summary']['observed_loglik']
    same=abs(delta)<=cfg['same_solution_loglik'] and d['D_theta']<=cfg['same_solution_distance']
    status='SAME_STATIONARY_SOLUTION' if same else 'LIKELIHOOD_DISTINCT_SOLUTIONS' if abs(delta)>cfg['material_basin_gap'] else (
        'LIKELIHOOD_NEAR_BUT_PARAMETER_DISTINCT' if d['D_theta']>cfg['same_solution_distance'] else 'SAME_SOLUTION_RULE_NOT_MET')
    return dict(signed_loglik_difference=delta,absolute_loglik_difference=abs(delta),**d,same_solution=same,comparison=status,
        materially_distinct_likelihood_basins=abs(delta)>cfg['material_basin_gap'],
        likelihood_equivalent_parameter_distinct=abs(delta)<=cfg['material_basin_gap'] and d['D_theta']>cfg['same_solution_distance'])


def cluster(solutions,cfg):
    catalog=[];pairs=[];assignments=[];clusters=[];mapping={}
    alphas=sorted({v['summary']['alpha'] for v in solutions.values()})
    for alpha in alphas:
        keys=sorted([k for k,v in solutions.items() if v['summary']['alpha']==alpha],key=lambda k:(-solutions[k]['summary']['observed_loglik'],k))
        cache={}
        for a,b in combinations(keys,2):
            row=compare(solutions[a],solutions[b],cfg);cache[frozenset((a,b))]=row
            pairs.append(dict(alpha=alpha,solution_a=a,solution_b=b,**row))
        groups=[]
        for key in keys:
            group=next((g for g in groups if all(cache[frozenset((key,member))]['same_solution'] for member in g)),None)
            if group is None:group=[];groups.append(group)
            group.append(key)
        for index,group in enumerate(groups,1):
            identity=f'a{round(alpha*100000):06d}_C{index:02d}';values=[solutions[k]['summary']['observed_loglik'] for k in group]
            cluster_row=dict(alpha=alpha,cluster_id=identity,likelihood_max=max(values),likelihood_min=min(values),
                member_sources=sorted({solutions[k]['summary']['branch'] for k in group}),members=group,
                highest_likelihood_cluster=index==1)
            for block in ('D_A','D_B','D_Q'):
                cluster_row['maximum_within_'+block]=max((cache[frozenset((a,b))][block] for a,b in combinations(group,2)),default=0.)
            clusters.append(cluster_row)
            for key in group:
                mapping[key]=identity;v=solutions[key];row=dict(solution_id=key,cluster_id=identity,alpha=alpha,
                    source=v['summary']['branch'],phase=v['item'].get('phase','REFERENCE'),
                    observed_loglik=v['summary']['observed_loglik'],verification_streak=v['summary'].get('verification_streak',5))
                assignments.append(row);catalog.append(dict(row,stationary=True,highest_likelihood_cluster=index==1))
    return catalog,pairs,assignments,clusters,mapping


def topology(solutions,cfg,branches,status):
    catalog,pairs,assignments,clusters,mapping=cluster(solutions,cfg)
    cluster_pairs=[]
    for a,b in combinations(clusters,2):
        if a['alpha']==b['alpha']:
            check=compare(solutions[a['members'][0]],solutions[b['members'][0]],cfg)
            cluster_pairs.append(dict(alpha=a['alpha'],cluster_a=a['cluster_id'],cluster_b=b['cluster_id'],**check,
                MATERIALLY_DISTINCT_LIKELIHOOD_BASINS=check['materially_distinct_likelihood_basins'],
                LIKELIHOOD_EQUIVALENT_PARAMETER_DISTINCT_STATIONARY_SOLUTIONS=check['likelihood_equivalent_parameter_distinct']))
    def select(branch,phase=None):
        return {v['summary']['alpha']:(key,v) for key,v in solutions.items() if v['summary']['branch']==branch
            and (phase is None or v['item'].get('phase')==phase)}
    forward,back=select('HIGH_FORWARD'),select('HIGH_BACKWARD');overlap=[]
    for alpha in sorted(set(forward)&set(back)):
        a,av=forward[alpha];b,bv=back[alpha];check=compare(av,bv,cfg)
        label={'LIKELIHOOD_DISTINCT_SOLUTIONS':'LIKELIHOOD_DISTINCT_HIGH_BRANCH_SOLUTIONS',
            'LIKELIHOOD_NEAR_BUT_PARAMETER_DISTINCT':'LIKELIHOOD_NEAR_BUT_PARAMETER_DISTINCT_HIGH_SOLUTIONS'}.get(check['comparison'],check['comparison'])
        overlap.append(dict(alpha=alpha,forward_id=a,backward_id=b,**check,high_overlap_class=label))
    connected=bool(overlap and 0. in forward and 1. in back and all(r['same_solution'] for r in overlap))
    hysteresis=any(not r['same_solution'] for r in overlap)
    lower=max(forward,default=None);upper=min(back,default=None)
    interval=[lower,upper] if lower is not None and upper is not None and lower<upper else None
    f=branches.get('HIGH_FORWARD',{});b=branches.get('HIGH_BACKWARD',{});ff=f.get('failed_interval');bf=b.get('failed_interval')
    gap=False
    if interval and ff and bf and f.get('minimum_step_attempted',1)<=cfg['minimum_global_step']+1e-12 and b.get('minimum_step_attempted',1)<=cfg['minimum_global_step']+1e-12:
        fa=sorted((ff['last_stationary_alpha'],ff['blocked_target']));ba=sorted((bf['last_stationary_alpha'],bf['blocked_target']))
        gap=max(fa[0],ba[0])<=min(fa[1],ba[1])+1e-12 and all(x.get('failure_status')=='BUDGET_EXHAUSTED_NOT_STATIONARY' for x in (ff,bf))
    direct=select('DIRECT_S0_BRANCH');distinct_direct=[];merged_direct=[]
    for alpha,(key,value) in direct.items():
        others=[k for k,v in solutions.items() if v['summary']['alpha']==alpha and v['summary']['branch'] not in ('DIRECT_S0_BRANCH','DIRECT_IMPORTED')]
        if others:
            if all(mapping[key]!=mapping[k] for k in others):distinct_direct.append(alpha)
            else:merged_direct.append(alpha)
    persistent=1. in distinct_direct and any(a<1 for a in distinct_direct)
    closures=[];local_failures=[];jumps=[];known_checks=[];local_points={};h1=solutions.get('REF_H1')
    for branch,targets in cfg['local_targets'].items():
        outward=select(branch,'OUT');returned=select(branch,'RETURN')
        local_points[branch]=sorted(outward)
        for alpha in sorted(set(outward)&set(returned)):
            a,av=outward[alpha];c,cv=returned[alpha];closures.append(dict(branch=branch,alpha=alpha,kind='ROUND_TRIP',**compare(av,cv,cfg)))
        if 1. in returned and h1:
            key,value=returned[1.];row=dict(branch=branch,alpha=1.,kind='IMPORTED_H1',**compare(h1,value,cfg))
            row['same_cluster_as_H1']=mapping[key]==mapping['REF_H1'];closures.append(row)
        required=set(targets)|{1.}
        valid=required.issubset(outward) and set(targets[:-1]).union({1.}).issubset(returned)
        if not valid:local_failures.append(branch)
        for key,value in solutions.items():
            if value['summary']['branch']!=branch:continue
            alpha=value['summary']['alpha']
            known=[k for k,v in solutions.items() if v['summary']['alpha']==alpha and v['summary']['branch'] in ('LOW_38T','DIRECT_IMPORTED','DIRECT_S0_BRANCH')]
            for other in known:
                match=mapping[key]==mapping[other]
                known_checks.append(dict(solution_id=key,known_lower_id=other,alpha=alpha,jump_to_known_lower_cluster=match))
                if match:jumps.append(key)
    mismatch=any(not r['same_solution'] or r.get('same_cluster_as_H1') is False for r in closures)
    safe=not local_failures and len(closures)>=8 and not mismatch and not jumps
    counts={str(a):sum(c['alpha']==a for c in clusters) for a in sorted({c['alpha'] for c in clusters})}
    additional=any(n>1 for n in counts.values())
    diagnosis='UNASSESSED';next_experiment='COMPLETE_EXPERIMENT_39A'
    if status in ('REFERENCE_CHECKPOINT_VALIDATION_FAILURE','MODEL_CONFIGURATION_MISMATCH'):diagnosis=status
    elif status=='COMPLETED':
        if connected and safe:diagnosis='HIGH_BRANCH_CONTINUOUS_WITH_ADDITIONAL_BASINS' if additional else 'HIGH_BRANCH_CONTINUOUS_SINGLE_MAPPED_FAMILY'
        elif hysteresis:diagnosis='HIGH_BRANCH_HYSTERESIS_MULTIPLE_HIGH_SOLUTIONS'
        elif gap:diagnosis='HIGH_BRANCH_GAP_OR_FOLD_SUSPECTED'
        elif persistent:diagnosis='ADDITIONAL_STATIONARY_BRANCHES_CONFIRMED'
        else:diagnosis='MULTIBASIN_MAPPING_INCONCLUSIVE'
        if safe:next_experiment='EXPERIMENT_39B_HIGH_BASIN_PROFILE_INFORMATION_GEOMETRY'
        elif mismatch or jumps:next_experiment='EXPERIMENT_39B_LOCAL_MULTIBASIN_PROFILE_DIAGNOSTIC'
        else:next_experiment='EXPERIMENT_39B_PSEUDO_ARCLENGTH_HIGH_BRANCH_CONTINUATION'
    local_closed={branch:branch not in local_failures and all(r['same_solution'] and r.get('same_cluster_as_H1',True)
        for r in closures if r['branch']==branch) for branch in cfg['local_targets']}
    d=dict(primary_diagnosis=diagnosis,NEXT_EXPERIMENT=next_experiment,execution_status=status,complete=status=='COMPLETED',
        HIGH_BRANCH_CONNECTED=connected,FORWARD_HIGH_COMPLETE=f.get('complete',False),BACKWARD_HIGH_COMPLETE=b.get('complete',False),
        DIRECT_S0_BRANCH_PERSISTENT=persistent,direct_separate_alphas=sorted(distinct_direct),direct_merged_alphas=sorted(merged_direct),
        number_of_clusters_by_alpha=counts,HIGH_BRANCH_HYSTERESIS=hysteresis,HIGH_BRANCH_GAP_OR_FOLD_SUSPECTED=gap,
        narrowest_unresolved_interval=interval,SAFE_FOR_HIGH_BASIN_PROFILE=safe,local_failure_paths=local_failures,
        local_solution_disagreement=mismatch,local_known_lower_jump_ids=sorted(set(jumps)),local_stationary_alphas=local_points,local_closure_passed=local_closed,
        local_known_lower_scope='Same-alpha known clusters only; unmapped local lower basins remain unassessed',
        weak_identification='UNASSESSED_NO_PROFILE_CURVATURE',optimization_primary='UNASSESSED')
    return dict(decision=d,catalog=catalog,pairs=pairs,assignments=assignments,clusters=clusters,cluster_pairs=cluster_pairs,overlap=overlap,closures=closures,known_checks=known_checks)
