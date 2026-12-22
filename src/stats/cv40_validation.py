"""Bounded 40B preflight with exact 40A endpoint and one-step replay."""
import copy
import json
import numpy as np
from src.stats.cv40_support import P40, INPUTS, name, unit, atomic_json, atomic_csv
from src.stats.cv40_jobs import replay, run_optimizer, checkpoint, initial_param, fit, _group_proximal_gradient_core
from src.stats.cv40_execution import Executor
from src.ssm.pm40_initialization import initializations
from src.ssm.pm40_iteration import iterate
from src.ssm.pm40_moments import smooth
from src.ssm.trfb38_basis import gaussian_basis, trf_features
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.cv40_environment import ROOT
from pathlib import Path

def native(root,cfg,digest,guard=None,progress=None):
    observed=unit(root,digest,'OBSERVED')
    saved=unit(root,digest,'MODEL_IDENTITY')
    basis=gaussian_basis()
    phi=trf_features(np.vstack((observed['input_prehistory'],observed['u'])),basis)[-len(observed['u']):]
    np.testing.assert_array_equal(basis,saved['basis'])
    np.testing.assert_array_equal(phi,saved['input_features'])
    for field in ('C','R'):
        assert array_hash(observed[field])==saved['record'][field+'_SHA256']
    data=unit(root,digest,'DATA')['data']
    for field, expected in saved['record']['dataset_arrays'].items():
        assert array_hash(data[field])==expected
    for field in observed:
        np.testing.assert_array_equal(observed[field], data[field])
    for left,right in zip(initializations()[0],unit(root,digest,'STARTS')['starts'],strict=True):
        for field in left:
            np.testing.assert_array_equal(left[field],right[field])
    rows=[]
    for arm in 'AC':
        for start in range(3):
            if progress:
                progress(f'40B replay I/{arm}/start{start}')
            item=dict(stage='I',arm=arm,start=start)
            value,row=replay(root,digest,cfg,item,guard)
            unit(root,digest,name(item)+'_IMPORTED',lambda: (value,row))
            if value is not None:
                numeric=copy.deepcopy(cfg['numerical'])
                numeric['maximum_sweeps']['I']=1
                first=run_optimizer(root,digest,item,numeric,checkpoint(root,'STEP_'+name(item)),guard=guard)
                if first.history_!=value.history_[:1] or first.updates!=value.updates[:1]:
                    raise ValueError(f'40A one-step replay differs: {name(item)}')
                row['first_step_exact']=True
            rows.append(row)
    numeric=copy.deepcopy(cfg['numerical'])
    numeric['maximum_sweeps']['II']=1
    for arm in 'AC':
        item=dict(stage='II',arm=arm,start=0)
        probe=fit(root,digest,dict(cfg,numerical=numeric),item,guard,progress)
        assert probe['final']['row']['smoother_calls']==3 and len(probe['nuisance'])==1
        assert probe['nuisance'][0]['after_rows']==1
        assert [r['sweep'] for r in probe['trajectory']]==[0,1]
        assert np.isfinite(probe['final']['row']['penalized_objective'])
    item=dict(stage='II',arm='C',start=0)
    initial=initial_param(root,digest,item)
    numeric['maximum_sweeps']['II']=5
    initial_post=smooth(observed,initial,guard)
    state=iterate(observed,initial,item,numeric,checkpoint(root,'STRICT_GATE'),digest,
        lambda param,moments,target,arm,guard:(param['A'].copy(),[]),
        lambda *_:initial_post,lambda moments,param:(param,{}),guard=guard)
    assert state.sweep==3 and state.converged and [r['consecutive'] for r in state.history_]==[1,2,3]
    cache=getattr(_group_proximal_gradient_core,'_cache',None)
    if cache is not None and not Path(cache.cache_path).resolve().is_relative_to((ROOT/'_cache/numba').resolve()):
        raise ValueError('40B Numba cache is outside the dedicated output root')
    return dict(passed=True,production_started=False,data_C_R_TRF_exact=True,starts_exact=True,
        replay=rows,stage_II_nuisance_schedules_equal=True,strict_three_sweep_gate=True,
        historical_group_ridge_and_proximal_solver_reused=True,trajectory_metrics_are_read_only=True)

def validate(root,cfg,digest,progress):
    marker=root/'preflight_validation.json'
    if marker.exists():
        record=json.loads(marker.read_text())
        if record['configuration_digest']!=digest or not record['passed']:
            raise ValueError('Preflight identity mismatch')
        return
    draft=root/'_checks'/digest[:12]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    pilot=configuration_digest(dict(parent=digest,purpose='40B_REPLAY_AND_ONE_STEP'))
    for key in INPUTS:
        unit(draft,pilot,key,lambda: unit(root,digest,key))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:
        record,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:
        executor.close()
    for row in record['replay']:
        key=name(row)+'_IMPORTED'
        unit(root,digest,key,lambda: unit(draft,pilot,key))
    atomic_csv(record['replay'],root/'checkpoint_replay.csv')
    atomic_json(dict(record,configuration_digest=digest,historical_outputs_checked_by_driver=True),marker)
