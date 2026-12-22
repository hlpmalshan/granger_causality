"""Bounded 40A preflight: controlled tests plus native one-sweep probes."""
import copy
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.stats.pm40_support import unit,atomic_json,verify_parents,BROOT,TROOT
from src.stats.topo39_imports import model_identity
from src.stats.pm40_execution import Executor
from src.stats.pm40_jobs import fit
from src.ssm.pm40_group import candidate
from src.ssm.pm40_initialization import for_stage
from src.ssm.pm40_moments import smooth,recurrent_statistics
from src.ssm.bq38_moments import centered_statistics
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.pm40_environment import configure,ROOT
configure()


def native(root,cfg,digest,guard=None,progress=None):
    bundle=unit(root,digest,'DATA');observed=unit(root,digest,'OBSERVED');model=unit(root,digest,'MODEL_IDENTITY')
    initial=unit(BROOT,cfg['B_digest'],'FIXED_INITIAL');parent=json.loads((TROOT/'experiment_config.json').read_text())
    record,basis,phi=model_identity(bundle,initial,parent)
    if record!=model['record']:raise ValueError('40A dataset identity differs from 39B')
    np.testing.assert_array_equal(basis,model['basis']);np.testing.assert_array_equal(phi,model['input_features'])
    if set(observed)!={'y','u','C','R','input_prehistory'}:raise ValueError('Oracle parameter leaked into estimator input')
    starts=unit(root,digest,'STARTS')['starts'];oracle=unit(root,digest,'ORACLE_NUISANCE')
    param=for_stage(starts,'I',0,oracle);post=smooth(observed,param,guard)
    G,H=recurrent_statistics(post['moments'],param['Theta'])
    old=centered_statistics(post['moments'],param['Theta'].reshape(20,4))
    np.testing.assert_array_equal(G,old['S_zz']);np.testing.assert_array_equal(H,old['S_zx'].T)
    if post['moments']['N_eff']!=999:raise ValueError('Production moment window changed')
    a,meta_a=candidate(param,post['moments'],None,'A',cfg['numerical'],guard)
    b,meta_b=candidate(param,post['moments'],None,'B',cfg['numerical'],guard)
    np.testing.assert_array_equal(a,b)
    c,meta_c=candidate(param,post['moments'],None,'C',cfg['numerical'],guard)
    if max(r['normalized_row_movement'] for r in meta_c)>.05:raise ValueError('Native row trust bound failed')
    pilot=copy.deepcopy(cfg);pilot['numerical']['maximum_sweeps']={'I':1,'II':1}
    d=fit(root,digest,pilot,dict(stage='I',arm='D',start=0),guard,progress)
    if d['row']['smoother_calls']!=21 or len(d['updates'])!=20:raise ValueError('Native D did not refresh after each accepted row')
    if [r['target'] for r in d['updates']]!=list(range(20)):raise ValueError('Cyclic row order changed')
    for r in d['updates']:
        if not r['accepted'] or r['posterior_call_after']!=r['posterior_call_before']+1:raise ValueError('Missing native row posterior refresh')
    if d['nuisance_trace']:raise ValueError('Stage I changed nuisance parameters')
    np.testing.assert_array_equal(d['param']['Theta'],param['Theta']);np.testing.assert_array_equal(d['param']['Q'],param['Q'])
    realistic=fit(root,digest,pilot,dict(stage='II',arm='A',start=0),guard,progress)
    if len(realistic['nuisance_trace'])!=1 or realistic['row']['smoother_calls']!=3:raise ValueError('Native realistic nuisance schedule failed')
    if not np.isfinite(realistic['row']['GC_AUPRC']):raise ValueError('Production GC evaluation failed')
    import threadpoolctl
    if Path(threadpoolctl.__file__).resolve().parent!=(ROOT/'_dependencies').resolve():raise ValueError('Dependency cache not isolated')
    from src.ssm.em_varx_p_known_c_group_lasso_posterior_moments import _group_proximal_gradient_core
    cache=getattr(_group_proximal_gradient_core,'_cache',None)
    if cache is not None:
        cache_path=Path(cache.cache_path).resolve()
        if not cache_path.is_relative_to((ROOT/'_cache/numba').resolve()):raise ValueError('Group solver compilation cache not isolated')
    return dict(completed=True,passed=True,same_dataset_C_R_TRF_as_39B=True,moment_window=999,
        posterior_statistics_match_existing=True,baseline_slow_candidates_bitwise_equal=True,
        native_C_maximum_row_movement=max(r['normalized_row_movement'] for r in meta_c),
        native_D_smoother_calls=d['row']['smoother_calls'],native_D_rows=20,native_D_nuisance_unchanged=True,
        native_stage_II_smoother_calls=realistic['row']['smoother_calls'],native_stage_II_Q_min=float(np.diag(realistic['param']['Q']).min()),
        true_A_excluded_from_estimator=True,group_solver_cache_isolated=True,production_started=False)


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12];marker=draft/'passed.json'
    if marker.exists():return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    progress.set('testing historical objective, proximal transform, row refresh and resume')
    output=io.StringIO();tests=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.TestLoader().discover('tests',pattern='test_pm40_*.py'))
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful() or tests.testsRun==0:raise ValueError('40A controlled tests failed: '+str(draft/'tests.log'))
    configure();pilot=configuration_digest(dict(parent=digest,purpose='native_one_sweep_probes_no_production'))
    for key in ('DATA','OBSERVED','MODEL_IDENTITY','STARTS','ORACLE_NUISANCE','EVALUATION_REFERENCE'):
        unit(draft,pilot,key,lambda key=key:unit(root,digest,key))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:value,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:executor.close()
    progress.set('verifying historical output hashes');verify_parents(root)
    record=dict(value,controlled_tests=tests.testsRun,proximal_gradient_and_objective_verified=True,zero_proximal_historical_equivalence=True,
        trust_doubling_verified=True,stability_backtracking_verified=True,identical_controlled_starts=True,
        per_row_resume_verified=True,nuisance_not_updated_inside_D_sweep=True,historical_outputs_unchanged=True,
        outputs_isolated=True,workers=1,inner_threads=1,configuration_digest=digest)
    atomic_json(record,root/'preflight_validation.json');atomic_json(record,marker);return record
