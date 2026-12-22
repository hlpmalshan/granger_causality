"""Frozen dynamic qualification and geometry/oracle diagnostic definitions."""
import numpy as np
from scipy.stats import spearmanr
from src.stats.edge_uq_reporting import correlation
from src.ssm.ssm_varx_p_simulator import build_var_companion_matrix,build_companion_observation_matrix
from src.ssm.meg_observation_geometry import whiten
from src.stats.oracle_boundary_support import GATES


def recovery(estimate,truth):
    per=np.array([correlation(estimate[:,j],truth[:,j]) for j in range(truth.shape[1])])
    squared=(estimate-truth)**2
    denom=float(np.sum((truth-truth.mean(axis=0))**2))
    return {'global_correlation':correlation(estimate,truth),'median_source_correlation':float(np.median(per)),
        'q10_source_correlation':float(np.quantile(per,.1)),'minimum_source_correlation':float(per.min()),
        'state_MSE':float(squared.mean()),'normalized_state_MSE':float(squared.sum()/denom)},per,squared.mean(axis=0)


def passes(row):
    return bool(all(np.isfinite(row[key]) and row[key]>=cutoff for key,cutoff in GATES.items()))


def robust_gate(rows):
    if len(rows)!=9 or len({(r['network'],r['replicate']) for r in rows})!=9:
        raise ValueError('Robust qualification requires exactly three networks x three replicates')
    networks=sorted({r['network'] for r in rows})
    if len(networks)!=3 or any(sorted(r['replicate'] for r in rows if r['network']==n)!=[0,1,2] for n in networks):
        raise ValueError('Robust qualification requires all 3 observation replicates for each network')
    mean={key:float(np.mean([r[key] for r in rows])) for key in GATES}
    counts={str(n):sum(passes(r) for r in rows if r['network']==n) for n in networks}
    return {'qualified':bool(passes(mean) and all(count>=2 for count in counts.values())),
        'pooled_mean':mean,'qualified_replicates_by_network':counts,'thresholds':GATES,'datasets':9}


def coarse_gate(rows):
    if len(rows)!=3 or len({r['network'] for r in rows})!=3:
        raise ValueError('Coarse qualification requires three independent networks')
    return bool(all(passes(row) for row in rows))


def evaluate(data,result,geometry,meta,monitor):
    with monitor.stage('ORACLE_EVALUATION'):
        filtered,fc,fmse=recovery(result['filtered_mean'],data['x'])
        smoothed,sc,smse=recovery(result['smoothed_mean'],data['x'])
        filtered={**meta,**filtered,'estimate':'FILTERED'}
        smoothed={**meta,**smoothed,'estimate':'SMOOTHED','qualified':passes(smoothed)}
        signal=np.var(data['x'],axis=0,ddof=0)
        posterior=np.diagonal(result['smoothed_covariance'],axis1=1,axis2=2).mean(axis=0)
        filtering=np.diagonal(result['filtered_covariance'],axis1=1,axis2=2).mean(axis=0)
        U=float(posterior.sum()/signal.sum())
        uncertainty={**meta,'posterior_mean_trace':float(posterior.sum()),'empirical_signal_variance':float(signal.sum()),
            'posterior_variance_fraction':U,'realized_MSE':smoothed['state_MSE'],'expected_MSE':float(posterior.mean()),
            'realized_to_expected_MSE_ratio':float(smse.mean()/posterior.mean()),
            'delta_correlation':smoothed['global_correlation']-filtered['global_correlation'],
            'delta_NMSE':filtered['normalized_state_MSE']-smoothed['normalized_state_MSE']}
    with monitor.stage('SOURCE_LEVEL_DIAGNOSTICS'):
        source=[{**meta,'source_index':j,'source_observability':float(geometry['observability'][j]),
            'whitened_source_gain':float(np.sqrt(geometry['observability'][j])),
            'filtered_correlation':float(fc[j]),'smoothed_correlation':float(sc[j]),
            'filtered_MSE':float(fmse[j]),'smoothed_MSE':float(smse[j]),'posterior_variance':float(posterior[j]),
            'filtered_posterior_variance':float(filtering[j]),'true_signal_variance':float(signal[j]),
            'posterior_variance_fraction':float(posterior[j]/signal[j]),
            'weak_subspace_loading':float(geometry['weak_loading'][j]),
            'max_abs_source_coherence':float(geometry['per_source_max_coherence'][j])} for j in range(len(signal))]
    return {'filtered':filtered,'smoothed':smoothed,'source':source,'uncertainty':uncertainty}


def gramian_metrics(W,config):
    W=(W+W.T)/2
    eigen=np.linalg.eigvalsh(W)
    largest=float(eigen[-1])
    cutoff=config['eigenvalue_relative_cutoff']*largest
    positive=eigen[eigen>cutoff]
    probability=positive/positive.sum()
    trace=float(np.trace(W))
    epsilon=max(config['logdet_min_ridge'],config['logdet_relative_ridge']*trace/len(W))
    sign,logdet=np.linalg.slogdet(W+epsilon*np.eye(len(W)))
    if sign<=0:
        raise np.linalg.LinAlgError('Nonpositive regularized observability Gramian determinant')
    return {'rank':int(len(positive)),'largest_eigenvalue':largest,'smallest_positive_eigenvalue':float(positive[0]),
        'condition_number_positive_spectrum':float(largest/positive[0]),'entropy_effective_rank':float(np.exp(-np.sum(probability*np.log(probability)))),
        'stable_rank':trace/largest,'trace':trace,'regularized_logdet':float(logdet),'epsilon':epsilon,'eigenvalue_cutoff':cutoff}


def gramians(A,C,R,config,monitor,guard=None):
    with monitor.stage('COMPANION_BUILD'):
        F=build_var_companion_matrix(A)
        H=whiten(build_companion_observation_matrix(C,len(A)),R)
    rows=[]
    W=np.zeros((len(F),len(F)))
    horizon_set=set(config['gramian_horizons'])
    with monitor.stage('OBSERVABILITY_GRAMIAN'):
        for tau in range(max(horizon_set)):
            if guard:
                guard()
            W+=H.T@H
            if tau+1 in horizon_set:
                row={'horizon':tau+1,**gramian_metrics(W,config)}
                if not rows:
                    reference=row.copy()
                row.update(entropy_gain=row['entropy_effective_rank']/reference['entropy_effective_rank'],
                    stable_rank_gain=row['stable_rank']/reference['stable_rank'])
                rows.append(row)
            if tau+1<max(horizon_set):
                H=H@F
    return rows


def association(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    valid=np.isfinite(x)&np.isfinite(y)
    if valid.sum()<3 or np.ptp(x[valid])==0 or np.ptp(y[valid])==0:
        return {'Spearman_rho':'NOT_AVAILABLE','n':int(valid.sum())}
    return {'Spearman_rho':float(spearmanr(x[valid],y[valid]).statistic),'n':int(valid.sum())}
