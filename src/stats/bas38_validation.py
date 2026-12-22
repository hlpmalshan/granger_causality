"""Bounded 38T preflight: immutable replays, one ordinary sweep, no basin fits."""
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.stats.bas38_support import GRID,unit,reference_key,direct_job,job,atomic_json,atomic_csv,verify_parents
from src.stats.bas38_imports import EXPECTED_GAP
from src.stats.bas38_jobs import Context,assessment
from src.stats.bas38_execution import Executor
from src.ssm.prof38_model import likelihood
from src.ssm.align38_model import initial_distribution
from src.ssm.plik38_likelihood import features
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.bas38_environment import configure,ROOT
configure()


def native(root,cfg,digest,guard=None,progress=None):
    bundle=unit(root,digest,'DATA');data,anchor=bundle['data'],bundle['anchor']
    initial=unit(root,digest,'FIXED_INITIAL');expected=initial_distribution(anchor,features(data))
    for k in initial:np.testing.assert_array_equal(initial[k],expected[k])
    rows=[]
    for branch,alpha in (('HIGH',0.),('HIGH',1.),('LOW',0.)):
        value=unit(root,digest,reference_key(branch,alpha));ll=likelihood(data,value['param'],initial,guard)
        error=abs(ll-value['summary']['observed_loglik'])
        if not np.isfinite(ll) or error>=1e-8:raise ValueError('Reference replay failed')
        rows.append(dict(branch=branch,alpha=alpha,observed_loglik=ll,replay_error=error))
    gap=rows[0]['observed_loglik']-rows[2]['observed_loglik']
    if abs(gap-EXPECTED_GAP)>=1e-8:raise ValueError('Alpha0 gap changed')
    seed=unit(root,digest,'SEED_DIRECT_A1');ll=likelihood(data,seed['param'],initial,guard)
    if not np.isfinite(ll) or abs(ll-seed['observed_loglik'])>=1e-8:raise ValueError('Direct S0 seed replay failed')
    replacement=[]
    for branch in ('HIGH','LOW'):
        reference=unit(root,digest,reference_key(branch,0.))
        for alpha in GRID:
            item=job('PREFLIGHT',branch,alpha,reference_key(branch,0.),0.,400)
            ctx=Context(root,digest,item,reference['param'],guard,progress);x=ctx.base[ctx.mask];param=ctx.at(x)
            fixed=anchor['A'][:,15,0]+alpha*(data['A'][:,15,0]-anchor['A'][:,15,0])
            np.testing.assert_array_equal(param['A'][:,15,0],fixed)
            np.testing.assert_array_equal(ctx.layout.pack(param),ctx.base)
            for k in initial:np.testing.assert_array_equal(ctx.initial[k],initial[k])
            replacement.append(dict(branch=branch,alpha=alpha,tested_edge_error=0.,free_coordinates_preserved=True))
    ctx=Context(root,digest,direct_job(),seed['param'],guard,progress);x=ctx.base[ctx.mask]
    y,step=ctx.ordinary(x);diag=assessment(ctx,x,y,ll,step['observed_loglik'])
    if diag['tested_edge_constraint_error']>=1e-12 or step['observed_loglik']<ll-1e-8*max(1,abs(ll)):
        raise ValueError('Native aligned ordinary sweep failed constraints/ascent')
    import threadpoolctl
    helper=Path(threadpoolctl.__file__).resolve()
    if helper.parent!= (ROOT/'_dependencies').resolve():raise ValueError('Threadpool helper loaded outside isolated 38T dependencies')
    atomic_csv(rows,Path(root)/'native_reference_replay.csv');atomic_csv(replacement,Path(root)/'native_edge_replacement.csv')
    return dict(completed=True,passed=True,maximum_reference_replay_error=max(r['replay_error'] for r in rows),
        alpha0_basin_gap=gap,alpha0_gap_error=abs(gap-EXPECTED_GAP),direct_seed_replay_error=abs(ll-seed['observed_loglik']),
        initial_state_reference='REF_IND',likelihood_jitter='NO_JITTER',all_fixed_initials_identical=True,
        edge_replacements_validated=len(replacement),native_ordinary_sweeps=1,ordinary_sweep_diagnostics=diag,
        aligned_sweep_gain=step['observed_loglik']-ll,production_started=False,threadpool_helper=str(helper))


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12];marker=draft/'passed.json'
    if marker.exists():return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    progress.set('controlled checkpoint, branch isolation, midpoint and geometry tests')
    output=io.StringIO();tests=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.TestLoader().discover('tests',pattern='test_bas38_*.py'))
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful() or tests.testsRun==0:raise ValueError('38T tests failed: '+str(draft/'tests.log'))
    configure();pilot=configuration_digest(dict(parent=digest,purpose='three_stationary_replays_one_native_sweep'))
    keys=['DATA','FIXED_INITIAL','SEED_DIRECT_A1']+[reference_key(b,a) for b,a in (('HIGH',0.),('HIGH',1.),('LOW',0.))]
    for key in keys:unit(draft,pilot,key,lambda key=key:unit(root,digest,key))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:value,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:executor.close()
    progress.set('verifying historical P-S file hashes after preflight');verify_parents(root)
    record=dict(value,controlled_tests=tests.testsRun,checkpoint_resume_validated=True,
        five_sweep_stationary_export_gate_validated=True,branch_warm_start_isolation_validated=True,
        single_midpoint_level_validated=True,branch_distance_and_closure_validated=True,
        historical_output_content_and_metadata_unchanged=True,workers=1,inner_threads=1,configuration_digest=digest)
    atomic_json(record,marker);atomic_json(record,root/'preflight_validation.json');return record
