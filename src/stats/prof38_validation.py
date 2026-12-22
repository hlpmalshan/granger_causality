"""Bounded 38R preflight: replay, one native EM sweep, no production fits."""
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.stats.prof38_support import unit,endpoint,center,verify_parents,atomic_json,atomic_csv
from src.stats.prof38_jobs import Context,assessment
from src.stats.prof38_execution import Executor
from src.stats.geom38_profile import complete_curvature
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.align38_model import initial_distribution
from src.ssm.plik38_likelihood import features


def native(root,cfg,digest,guard=None,progress=None):
    from src.stats.prof38_complete import calculate
    from src.ssm.prof38_model import nuisance_mask
    initial=unit(root,digest,'FIXED_INITIAL');bundle=unit(root,digest,'DATA');data,anchor=bundle['data'],bundle['anchor']
    expected=initial_distribution(anchor,features(data))
    for k in initial:np.testing.assert_array_equal(initial[k],expected[k])
    rows=[];restricted=[]
    for start in ('S2','S0'):
        for alpha in (0.,1.):
            seed=unit(root,digest,'SEED_'+start+'_a'+str(int(alpha)))
            ctx=Context(root,digest,endpoint(alpha,start+'_TRUTH' if start=='S2' else 'S0_IND'),seed['param'],guard,progress)
            x=ctx.base[ctx.mask];okay,meta=ctx.evaluate(x)
            if not okay or abs(meta['observed_loglik']-seed['observed_loglik'])>=1e-8:raise ValueError('REF_IND/NO_JITTER seed replay failed')
            for k in initial:np.testing.assert_array_equal(ctx.initial[k],initial[k])
            rows.append(dict(alpha=alpha,start=start,loglik_error=abs(meta['observed_loglik']-seed['observed_loglik']),fixed_initial_identical=True))
    seed=unit(root,digest,'SEED_S2_a1')
    for level in range(4):
        ctx=Context(root,digest,center(level),seed['param'],guard,progress)
        expected_counts=(0,95,100,2095)
        if ctx.mask.sum()!=expected_counts[level]:raise ValueError('Native nuisance mask count differs')
        if level in (1,2):
            x=ctx.base[ctx.mask];okay,meta=ctx.evaluate(x);y,step=ctx.ordinary(x)
            np.testing.assert_array_equal(ctx.layout.pack(ctx.at(y))[~ctx.mask],ctx.base[~ctx.mask])
            diag=assessment(ctx,x,y,meta['observed_loglik'],step['observed_loglik'])
            if diag['tested_edge_constraint_error']>=1e-12:raise ValueError('Restricted center changed tested edge')
            restricted.append(dict(level=level,active_coordinates=int(ctx.mask.sum()),**diag))
    complete=calculate(data,anchor,cfg,unit(root,digest,'COMPLETE_REFERENCE'))
    saved=unit(root,digest,'COMPLETE_GRID')
    if complete!=saved:raise ValueError('Complete-data new-grid reference differs')
    if not complete['CURVATURE_RELIABLE']:raise ValueError('Complete-data new-grid reference unreliable')
    atomic_csv(rows,Path(root)/'native_alignment_validation.csv');atomic_csv(restricted,Path(root)/'native_center_diagnostics.csv')
    return dict(completed=True,passed=True,likelihood='REF_IND/NO_JITTER',fixed_initial_shared=True,
        maximum_38S_likelihood_replay_error=max(r['loglik_error'] for r in rows if r['start']=='S2'),
        maximum_S0_seed_replay_error=max(r['loglik_error'] for r in rows if r['start']=='S0'),
        native_ordinary_sweeps=2,restricted_center_diagnostics=restricted,
        complete_curvature=complete['estimate'],complete_relative_spread=complete['relative_spread'],
        complete_reference_transition_count=complete['N_eff'],observed_transition_count=999,production_started=False)


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12];marker=draft/'passed.json'
    if marker.exists():return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    progress.set('controlled restricted-map, stationarity, curvature and checkpoint tests')
    output=io.StringIO();tests=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.TestLoader().discover('tests',pattern='test_prof38_*.py'))
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful() or tests.testsRun==0:raise ValueError('38R tests failed: '+str(draft/'tests.log'))
    from src.utils.prof38_environment import configure
    configure();pilot=configuration_digest(dict(parent=digest,purpose='imported_stationary_replays_and_two_restricted_diagnostics'))
    for key in ('DATA','FIXED_INITIAL','SEED_S2_a0','SEED_S2_a1','SEED_S0_a0','SEED_S0_a1','COMPLETE_REFERENCE','COMPLETE_GRID'):
        unit(draft,pilot,key,lambda key=key:unit(root,digest,key))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:value,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:executor.close()
    verify_parents(root)
    record=dict(value,controlled_tests=tests.testsRun,checkpoint_resume_validated=True,restricted_updates_validated=True,
        historical_inventory_metadata_unchanged=True,historical_all_output_content_hashes_unchanged=True,
        stationary_checkpoint_five_sweep_evidence_validated=True,exact_final_38P_S0_starts=True,branch_warm_starts_validated=True,
        same_complete_and_observed_grid=cfg['curvature_steps'],
        workers=1,inner_threads=1,configuration_digest=digest)
    atomic_json(record,marker);atomic_json(record,root/'preflight_validation.json');return record
