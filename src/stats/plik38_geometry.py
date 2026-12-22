"""Descriptive sampled likelihood geometry; never tests or confidence intervals."""
import numpy as np

GRID=(0.,.25,.5,.75,1.,1.25)


def classify(alpha,truth_loss,width,prefix='PROFILE'):
    if width>=.75:
        return prefix+'_WEAKLY_IDENTIFIED'
    if alpha>=.75 and truth_loss<=2:
        return prefix+'_TRUTH_SUPPORTED'
    if alpha<=.25 and truth_loss>2 and width<.75:
        return prefix+'_ATTENUATION_SUPPORTED'
    return prefix+'_INTERMEDIATE'


def summarize(points,complete=False):
    valid=[r for r in points if r.get('converged',False) and np.isfinite(r.get('observed_loglik',np.nan))]
    indexed={}
    for r in valid:
        key=r['alpha']
        if key not in indexed or (-r['observed_loglik'],r['start_label'])<(-indexed[key]['observed_loglik'],indexed[key]['start_label']):
            indexed[key]=r
    reliable=all(a in indexed for a in GRID)
    unavailable=dict(reliable=False,profile_classification='PROFILE_OPTIMIZATION_FAILURE',alpha_hat_grid=np.nan,
        alpha_hat_refined=np.nan,max_loglik=np.nan,truth_loss=np.nan,IND_loss=np.nan,truth_loss_per_sample=np.nan,
        IND_loss_per_sample=np.nan,likelihood_alignment=np.nan,profile_curvature=np.nan,profile_curvature_per_sample=np.nan,
        W0p5=np.nan,W2=np.nan,best_start=None,start_likelihood_range=np.nan,local_basin_dependent=False)
    unavailable.update(n_local_starts=len(points),n_converged_starts=len(valid),best_start_label=None,
        near_optimal_width_dloglik_0p5=np.nan,near_optimal_width_dloglik_2=np.nan,profile_monotone_IND_to_truth=None)
    if not reliable:
        return unavailable
    ordered=sorted(indexed); best=min(indexed.values(),key=lambda r:(-r['observed_loglik'],r['alpha'],r['start_label']))
    coarse=min((indexed[a] for a in GRID),key=lambda r:(-r['observed_loglik'],r['alpha'],r['start_label']))
    maximum=best['observed_loglik']; losses={a:maximum-r['observed_loglik'] for a,r in indexed.items()}
    def width(limit):
        included=[a for a,d in losses.items() if d<=limit]
        return max(included)-min(included)
    curvature=np.nan; center=best['alpha']; position=ordered.index(center)
    if 0<position<len(ordered)-1:
        left,right=ordered[position-1],ordered[position+1]; h1,h2=center-left,right-center
        curvature=-2*((indexed[right]['observed_loglik']-maximum)/h2-(maximum-indexed[left]['observed_loglik'])/h1)/(h1+h2)
    ranges=[]; basin=False
    for a in ordered:
        starts=[r for r in valid if r['alpha']==a]; ranges.append(max(r['observed_loglik'] for r in starts)-min(r['observed_loglik'] for r in starts))
        for one in starts:
            for other in starts:
                if 'nuisance_blocks' in one and 'nuisance_blocks' in other:
                    difference=max(np.linalg.norm(v-other['nuisance_blocks'][b])/(1+np.linalg.norm(v)) for b,v in one['nuisance_blocks'].items())
                else:
                    difference=np.linalg.norm(np.asarray(one.get('nuisance_vector',[]))-np.asarray(other.get('nuisance_vector',[])))/(1+np.linalg.norm(one.get('nuisance_vector',[])))
                if abs(one['observed_loglik']-other['observed_loglik'])>2 and difference>=.05:
                    basin=True
    T=best['T']; truth_loss=losses[1.]; ind_loss=losses[0.]
    return dict(reliable=True,alpha_hat_grid=coarse['alpha'],alpha_hat_refined=center,max_loglik=maximum,
        truth_loss=truth_loss,IND_loss=ind_loss,truth_loss_per_sample=truth_loss/T,IND_loss_per_sample=ind_loss/T,
        likelihood_alignment=indexed[1.]['observed_loglik']-indexed[0.]['observed_loglik'],
        W0p5=width(.5),W2=width(2),near_optimal_width_dloglik_0p5=width(.5),near_optimal_width_dloglik_2=width(2),
        profile_curvature=curvature,profile_curvature_per_sample=curvature/T,
        profile_monotone_IND_to_truth=all(indexed[b]['observed_loglik']>=indexed[a]['observed_loglik']-1e-8*max(1,abs(indexed[a]['observed_loglik'])) for a,b in zip(GRID[:4],GRID[1:5])),
        profile_classification=classify(center,truth_loss,width(2),'COMPLETE' if complete else 'PROFILE'),
        n_local_starts=len(points),n_converged_starts=len(valid),best_start=best['start_label'],best_start_label=best['start_label'],
        start_likelihood_range=max(ranges),local_basin_dependent=basin)


def mechanism(observed,complete):
    if not observed.get('reliable') or not complete.get('reliable'):
        return 'PROFILE_OPTIMIZATION_FAILURE'
    if observed['local_basin_dependent']:
        return 'LOCAL_BASIN_DEPENDENT'
    c,o=complete['profile_classification'],observed['profile_classification']
    if c=='COMPLETE_ATTENUATION_SUPPORTED':
        return 'COMPLETE_DATA_PREFERS_ATTENUATION'
    if c=='COMPLETE_WEAKLY_IDENTIFIED':
        return 'COMPLETE_DATA_ALSO_WEAK'
    if c=='COMPLETE_TRUTH_SUPPORTED':
        return dict(PROFILE_TRUTH_SUPPORTED='OBSERVED_PROFILE_SUPPORTS_TRUE_EDGE',
            PROFILE_WEAKLY_IDENTIFIED='OBSERVED_PROFILE_FLAT_BUT_COMPLETE_SUPPORTS_TRUTH',
            PROFILE_ATTENUATION_SUPPORTED='OBSERVED_PROFILE_PREFERS_ATTENUATION_COMPLETE_SUPPORTS_TRUTH').get(o,'INCONCLUSIVE')
    return 'INCONCLUSIVE'


def pipeline(rows,complete):
    if not complete or not rows:
        return 'INCONCLUSIVE'
    n=len(rows); counts={key:sum(r['mechanism']==key for r in rows) for key in {r['mechanism'] for r in rows}}
    if counts.get('PROFILE_OPTIMIZATION_FAILURE',0)>=n/2:
        return 'PROFILE_OPTIMIZATION_UNRELIABLE'
    for label,diagnosis in [('OBSERVED_PROFILE_SUPPORTS_TRUE_EDGE','OPTIMIZATION_OR_FIXED_POINT_LIMITATION'),
        ('OBSERVED_PROFILE_FLAT_BUT_COMPLETE_SUPPORTS_TRUTH','WEAK_OBSERVED_EDGE_IDENTIFIABILITY'),
        ('OBSERVED_PROFILE_PREFERS_ATTENUATION_COMPLETE_SUPPORTS_TRUTH','OBSERVED_LIKELIHOOD_MISALIGNED_WITH_TRUE_EDGE')]:
        if counts.get(label,0)>n/2:
            return diagnosis
    if counts.get('COMPLETE_DATA_ALSO_WEAK',0)+counts.get('COMPLETE_DATA_PREFERS_ATTENUATION',0)>n/2:
        return 'FINITE_SAMPLE_COMPLETE_DATA_LIMITATION'
    return 'MIXED_EDGE_IDENTIFIABILITY'
