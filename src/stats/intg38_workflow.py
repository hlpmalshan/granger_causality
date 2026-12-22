"""Immutable historical references and exactly 18 new cold-start GP fits."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import numpy as np
from src.stats.intg38_support import cases,key,data,core,read_parent,baseline_checkpoint,checkpoint_record,CROOT,DROOT,M0,M1
from src.stats.intg38_metrics import score_core,point_diagnostics
from src.stats.intg38_coverage import coverage
from src.utils.qshrink38_io import unit,atomic_csv,atomic_json
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.gp_moment_meg_support import file_hash


def metadata(n,rep,rho,method):
    audit=data(n,rep,rho)['audit']
    return dict(network_seed=n,network=n,replicate=rep,rho_u=rho,method=method,stage='ENDPOINT',
        data_seed=n,**{k:audit[k] for k in ('input_seed','process_seed','observation_seed')})


def job(n,rep,rho):
    return 'GP_'+key(n,rep,rho),dict(data_name='DATA_'+key(n,rep,rho),method=M1,q_method='Q_FIX_010',
        meta=metadata(n,rep,rho,M1))


def compare_model(model,expected):
    actual=dict(A=np.asarray(model.A_mean_matrices_),B=np.asarray(model.B_matrices),Theta=model.Theta_,
                Q=model.Q,alpha=model.alpha_mean_,smoothed_mean=model.smoothed_state_mean_)
    for k,v in actual.items():
        np.testing.assert_array_equal(v,expected[k],err_msg='Native covariance endpoint differs from historical core: '+k)
    if model.n_iter_!=expected['row']['n_iter']:
        raise AssertionError('Historical model/core iteration mismatch')
    if not model.independent or not np.array_equal(model.kernel,np.eye(5)):
        raise AssertionError('Baseline is not historical independent-lag prior')


def baseline(n,rep,rho,root,config):
    saved=core(n,rep,rho); dataset=data(n,rep,rho)['data']; path=baseline_checkpoint(n,rep,rho)
    record=checkpoint_record(path); model=load_model(path,record['configuration_digest'])
    compare_model(model,saved)
    meta=metadata(n,rep,rho,M0); row=score_core(saved,dataset,meta,config)
    diagnostics,coefficients,groups=coverage(saved['A'],model.A_row_covariances_,dataset)
    row.update(diagnostics,reused=True,runtime_seconds=0.,completed=True,Q_floor_count=row['floor_events'])
    # Preserve native historical checkpoints. Enrich only available saved models;
    # do not invent missing states or rerun their smoother.
    trajectory={r['iteration']:dict(r) for r in saved['checkpoint_metrics']}
    for i,r in trajectory.items():
        r.update(A_active_RMSE=r['active_RMSE'],A_self_RMSE=r['self_A_RMSE'],A_cross_RMSE=r['offdiag_A_RMSE'])
        r['trajectory_source']='historical metric checkpoint; unavailable extra quantities remain NA'
    snapshots=json.loads((root/'stage_0_inventory'/'baseline_snapshots.json').read_text())[key(n,rep,rho)]
    for iteration,source in snapshots.items():
        snapshot=load_model(source,record['configuration_digest']); i=int(iteration)
        if snapshot.n_iter_!=i or len(snapshot.history_)!=i:
            raise ValueError('Native trajectory snapshot iteration mismatch')
        if i and snapshot.history_[-1]!=saved['history'][i-1]:
            raise ValueError('Native trajectory snapshot history differs from endpoint')
        state=getattr(snapshot,'smoothed_state_mean_',None)
        diagnostic=point_diagnostics(snapshot.A_mean_matrices_,snapshot.B_matrices,snapshot.Q,dataset,state)
        trajectory.setdefault(i,dict(iteration=i))
        trajectory[i].update(diagnostic,trajectory_source='hash-pinned native model; no E-step')
        if i:
            trajectory[i].update(snapshot.history_[-1])
        else:
            trajectory[i]['observed_log_likelihood']=snapshot.qshrink_initial_likelihood_
    return dict(row=row,coverage=coefficients,group_coverage=groups,checkpoint_metrics=list(trajectory.values()),
        native_A_row_covariances=np.asarray(model.A_row_covariances_),
        history=saved['history'],meta=meta,completed=True,reuse_path=str(path),reuse_state_SHA256=record['state_SHA256'])


def prepare(root,config,digest,progress):
    manifest=[]
    for n,rep,rho in cases():
        loaded=data(n,rep,rho); dataset=loaded['data']; audit=loaded['audit']; k=key(n,rep,rho)
        if audit['rho_u']!=rho or dataset['A'].shape!=(5,20,20) or dataset['y'].shape!=(1000,40):
            raise ValueError('38E historical dataset endpoint mismatch')
        for name,sha in audit['frozen_array_SHA256'].items():
            if array_hash(np.asarray(dataset[name]))!=sha:
                raise ValueError('Historical scientific array hash mismatch: '+name)
        unit(root,digest,'DATA_'+k,lambda loaded=loaded:loaded)
        manifest.append(dict(**metadata(n,rep,rho,M0),dataset_id=k,
            **{name+'_SHA256':array_hash(np.asarray(dataset[name])) for name in ('A','B','Theta_true','C','Q','R','u','x','y','input_prehistory')},
            historical_artifact_SHA256=file_hash(CROOT/'artifacts'/('DATA_'+k+'.pkl'))))
        progress.set('reusing baseline and diagnostic ceilings '+k)
        unit(root,digest,'IND_'+k,lambda n=n,rep=rep,rho=rho:baseline(n,rep,rho,root,config))
        for label in ('TRUE_STATE_ORACLE','TP_POSTERIOR_MOMENTS'):
            def reference(label=label,n=n,rep=rep,rho=rho):
                parent=core(n,rep,rho,'ORACLE') if label=='TRUE_STATE_ORACLE' else read_parent(DROOT,'M_'+key(n,rep,rho)+'_TP')
                value=parent if label=='TRUE_STATE_ORACLE' else parent['core']
                row=score_core(value,dataset,metadata(n,rep,rho,label),config)
                if label=='TP_POSTERIOR_MOMENTS':
                    row.update(state_MSE=parent['row']['state_MSE'],state_NRMSE=parent['row']['state_error_NRMSE'],
                        state_global_corr=parent['row']['state_corr'],state_source_corr_median=parent['row']['state_source_corr_median'])
                row.update(reused=True,runtime_seconds=0.,completed=True,reference_only=True)
                return dict(row=row,completed=True,meta=metadata(n,rep,rho,label))
            unit(root,digest,('ORACLE_' if label=='TRUE_STATE_ORACLE' else 'TP_')+k,reference)
    atomic_csv(manifest,root/'dataset_manifest.csv')


def run(root,config,digest,executor,progress,after_each=None):
    pending=[]; count=0
    for n,rep,rho in cases():
        name,spec=job(n,rep,rho); existing=unit(root,digest,name)
        if existing is not None:
            if not existing['completed']:
                raise ValueError('Partial smoke artifact cannot be reused as a completed production fit')
            count+=1
        else:
            pending.append((name,spec))
    progress.done=count
    with ThreadPoolExecutor(max_workers=executor.workers) as pool:
        futures={pool.submit(executor.run,name,spec):name for name,spec in pending}
        try:
            for future in as_completed(futures):
                value,_=future.result()
                if not value['completed']:
                    raise ValueError('Production worker ended before convergence/iteration cap')
                count+=1; progress.done=count
                if after_each:
                    after_each()
        except BaseException as error:
            executor.request_stop(str(error),getattr(error,'category','WORKER_FAILURE'))
            for future in futures:
                future.cancel()
            raise
