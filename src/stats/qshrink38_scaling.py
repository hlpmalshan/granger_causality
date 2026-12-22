"""Independent 200-replicate covariance ladder and frozen 37I proxy inputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.utils.qshrink38_io import atomic_csv,atomic_json,unit
from src.stats.qshrink38_support import GEOMETRY_ROOT,STAGES
from src.stats.gp_moment_meg_support import unit as read_unit,file_hash
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.edge_uq_reporting import correlation


def covariance_ladder(root,digest,config,selected,progress,guard=lambda:None):
    settings=config['scale']; methods=['Q_RAW','Q_RBLW','Q_OAS']
    if selected and selected.startswith('Q_FIX_'):
        methods.append(selected)
    all_rows=[]
    for d in settings['dimensions']:
        for n in settings['samples']:
            for scenario_index,scenario in enumerate(settings['scenarios']):
                name=f'covariance_{d}_{n}_{scenario}'
                saved=unit(root,digest,name)
                if saved is None:
                    rows=[]
                    values=np.linspace(-1,1,d)
                    q=.5*(1+(0.,.4,.8)[scenario_index]*values)
                    q=q[np.random.default_rng(settings['permutation_seed']+100*d+scenario_index).permutation(d)]
                    checkpoint=Path(root)/'checkpoints'/(name+'.json')
                    if checkpoint.exists():
                        record=json.loads(checkpoint.read_text())
                        if record['configuration_digest']!=digest or record['methods']!=methods:
                            raise ValueError('Covariance Monte Carlo checkpoint differs from the frozen configuration')
                        rows=record['rows']
                    completed={r['MC_replicate'] for r in rows}
                    for rep in range(settings['replicates']):
                        if rep in completed:
                            continue
                        guard()
                        progress.set(f'covariance scale d={d} n={n} {scenario} MC {rep+1}/200')
                        seed=settings['base_seed']+100000*d+100*n+10*scenario_index+rep*10000000
                        X=np.random.default_rng(seed).normal(size=(n,d))*np.sqrt(q)
                        S=X.T@X/n
                        for method in methods:
                            update=diagonal_shrinkage(S,n,method)
                            estimate=np.diag(update['Q']); difference=estimate-q
                            rows.append(dict(d=d,n=n,scenario=scenario,MC_replicate=rep,seed=seed,q_method=method,
                                Q_relative_error=float(np.linalg.norm(difference)/np.linalg.norm(q)),
                                Q_diag_RMSE=float(np.sqrt(np.mean(difference**2))),trace_error=float(estimate.sum()-q.sum()),
                                trace_preservation_error=float(update['trace_Q']-update['trace_Sw']),Q_diag_correlation=correlation(estimate,q),
                                estimated_spread=float(estimate.std(ddof=0)),
                                spread_ratio=float(estimate.std(ddof=0)/q.std(ddof=0)) if scenario!='S0' else None,
                                lambda_value=update['lambda_value']))
                        if (rep+1)%10==0 or rep+1==settings['replicates']:
                            atomic_json(dict(configuration_digest=digest,methods=methods,rows=rows),checkpoint)
                    saved=unit(root,digest,name,lambda:rows)
                all_rows.extend(saved)
    frame=pd.DataFrame(all_rows); summary=[]
    for (d,n,scenario,method),group in frame.groupby(['d','n','scenario','q_method']):
        summary.append(dict(d=int(d),n=int(n),scenario=scenario,q_method=method,replicates=len(group),
            median_Q_error=float(group.Q_relative_error.median()),mean_Q_RMSE=float(group.Q_diag_RMSE.mean()),
            median_Q_RMSE=float(group.Q_diag_RMSE.median()),mean_trace_error=float(group.trace_error.mean()),
            trace_RMSE=float(np.sqrt(np.mean(group.trace_error**2))),
            median_Q_diag_correlation=float(group.Q_diag_correlation.median()) if scenario!='S0' else None,
            maximum_abs_trace_preservation_error=float(group.trace_preservation_error.abs().max()),
            median_spread_ratio=float(group.spread_ratio.median()) if scenario!='S0' else None,
            median_estimated_spread=float(group.estimated_spread.median()),
            mean_lambda=float(group.lambda_value.mean()),median_lambda=float(group.lambda_value.median()),
            q10_lambda=float(group.lambda_value.quantile(.1)),q90_lambda=float(group.lambda_value.quantile(.9)),
            fraction_lambda_eq_1=float((group.lambda_value==1.).mean())))
    regrets=[]; decisions=[]
    for method in methods[1:]:
        comparisons=[]
        for row in (r for r in summary if r['q_method']==method):
            raw=next(r for r in summary if r['q_method']=='Q_RAW' and (r['d'],r['n'],r['scenario'])==(row['d'],row['n'],row['scenario']))
            regret=row['median_Q_error']/max(raw['median_Q_error'],1e-30)
            overshrink=bool(row['scenario']=='S2' and row['median_spread_ratio']<.75 and row['median_Q_RMSE']>raw['median_Q_RMSE'])
            saturation=bool(row['scenario']=='S2' and row['fraction_lambda_eq_1']>.90)
            comparison={**row,'median_error_ratio_to_RAW':regret,'IDENTITY_TARGET_OVERSHRINKS_HETEROGENEITY':overshrink,
                'S2_lambda_saturation_warning':saturation}
            comparisons.append(comparison); regrets.append(comparison)
        fraction=float(np.mean([r['median_error_ratio_to_RAW']<=1.05 for r in comparisons]))
        s2=[r for r in comparisons if r['scenario']=='S2']
        checks=dict(comparable_in_at_least_two_thirds=fraction>=2/3,
            all_S2_errors_within_10pct=all(r['median_error_ratio_to_RAW']<=1.10 for r in s2),
            no_S2_overshrink=not any(r['IDENTITY_TARGET_OVERSHRINKS_HETEROGENEITY'] for r in s2),
            no_pathological_S2_saturation=not any(r['S2_lambda_saturation_warning'] for r in s2))
        decisions.append(dict(q_method=method,scale_robust=bool(all(checks.values())),checks=checks,
            comparable_fraction=fraction,worst_case_regret=max(r['median_error_ratio_to_RAW'] for r in comparisons)))
    for name,rows in (('covariance_scale_monte_carlo',all_rows),('covariance_scale_summary',summary),
        ('lambda_scaling_summary',summary),('heterogeneity_preservation',regrets),('scale_regret_summary',regrets)):
        atomic_csv(rows,Path(root)/(name+'.csv'))
    atomic_json(decisions,Path(root)/STAGES[6]/'scale_decisions.json')
    return decisions


def proxy_inventory():
    cfg=json.loads((GEOMETRY_ROOT/'experiment_config.json').read_text())
    available=sorted(int(p.stem.rsplit('_',1)[1]) for p in (GEOMETRY_ROOT/'artifacts').glob('geometry_CURRENT_SELECTOR_336_*.pkl'))
    result=[]
    for requested,cap in zip((20,40,60,84),(400,200,50,10)):
        actual=min(available,key=lambda m:(abs(m-requested),m))
        observations=sorted((GEOMETRY_ROOT/'artifacts').glob(f'oracle_CURRENT_SELECTOR_336_{actual}_*_0_observations.pkl'))
        if not observations:
            raise ValueError('No frozen 37I observations at Mx='+str(actual))
        path=observations[0]
        result.append(dict(requested_Mx=requested,M_x=actual,maximum=cap,observations=str(path),name=path.stem,
            geometry=str(GEOMETRY_ROOT/'artifacts'/f'geometry_CURRENT_SELECTOR_336_{actual}.pkl'),
            observations_SHA256=file_hash(path),geometry_SHA256=file_hash(GEOMETRY_ROOT/'artifacts'/f'geometry_CURRENT_SELECTOR_336_{actual}.pkl'),
            parent_configuration_digest=configuration_digest(cfg)))
    return result


def load_proxy(record):
    if file_hash(record['observations'])!=record['observations_SHA256'] or file_hash(record['geometry'])!=record['geometry_SHA256']:
        raise ValueError('Frozen 37I proxy input changed')
    data=read_unit(GEOMETRY_ROOT,record['parent_configuration_digest'],record['name'])
    geometry=read_unit(GEOMETRY_ROOT,record['parent_configuration_digest'],Path(record['geometry']).stem)
    if not np.array_equal(data['C'],geometry['C']) or not np.array_equal(data['R'],geometry['R']):
        raise ValueError('Frozen proxy observations and 37I geometry disagree')
    return data


def proxy_memory_admissible(m,T=1000):
    # Conservative upper bound: predicted/filter/scratch covariance buffers,
    # plus process/import/A-row storage. No large allocation is attempted here.
    forecast=3*T*(5*m)**2*8+512*1024**2
    memory=psutil.virtual_memory()
    safe=forecast<=.70*memory.total and forecast+512*1024**2<=memory.available
    return bool(safe),dict(forecast_RAM_bytes=forecast,available_RAM_bytes=memory.available,physical_RAM_bytes=memory.total)
