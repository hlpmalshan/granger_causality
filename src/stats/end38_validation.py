"""38S preflight replays both exact checkpoints and tests one ordinary sweep."""
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.stats.end38_support import unit,endpoint,key,verify_parents,atomic_json,atomic_csv
from src.stats.prof38_jobs import Context
from src.stats.end38_execution import Executor
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.align38_model import initial_distribution
from src.ssm.plik38_likelihood import features
from src.utils.end38_environment import SROOT,ROOT
from src.stats.gp_moment_meg_support import file_hash


def native(root,cfg,digest,guard=None,progress=None):
    import threadpoolctl
    source_helper=SROOT/'_dependencies/threadpoolctl.py'
    active_helper=ROOT/'_dependencies/threadpoolctl.py'
    if threadpoolctl.__version__!='3.6.0' or Path(threadpoolctl.__file__).resolve()!=active_helper.resolve():
        raise ValueError('Pinned 38S rerun threadpoolctl path/version mismatch')
    if file_hash(source_helper)!=file_hash(active_helper):raise ValueError('Thread helper differs from successful prior38S dependency')
    bundle=unit(root,digest,'DATA');initial=unit(root,digest,'FIXED_INITIAL')
    expected=initial_distribution(bundle['anchor'],features(bundle['data']))
    for k in initial:np.testing.assert_array_equal(initial[k],expected[k])
    rows=[]
    for alpha in (0.,1.):
        seed=unit(root,digest,'SEED_'+key(alpha));ctx=Context(root,digest,endpoint(alpha),seed['param'],guard,progress)
        x=ctx.base[ctx.mask];okay,record=ctx.evaluate(x)
        if not okay or abs(record['observed_loglik']-seed['observed_loglik'])>=1e-8:raise ValueError('Native aligned checkpoint replay failed')
        for k in initial:np.testing.assert_array_equal(ctx.initial[k],initial[k])
        row=dict(alpha=alpha,replay_error=abs(record['observed_loglik']-seed['observed_loglik']),shared_fixed_initial=True)
        y,meta=ctx.ordinary(x);check=ctx.assess(x,y,record['observed_loglik'],meta['observed_loglik'])
        gain=meta['observed_loglik']-record['observed_loglik']
        if gain < -1e-8*max(1,abs(record['observed_loglik'])) or check['tested_edge_constraint_error']>=1e-12:
            raise ValueError('Native ordinary sweep safeguard failed')
        row.update(ordinary_sweep_gain=gain,tested_edge_constraint_error=check['tested_edge_constraint_error'])
        rows.append(row)
    atomic_csv(rows,Path(root)/'native_checkpoint_replay.csv')
    return dict(completed=True,passed=True,maximum_checkpoint_likelihood_error=max(r['replay_error'] for r in rows),
        shared_fixed_initial=True,likelihood='REF_IND/NO_JITTER',native_ordinary_sweeps=2,
        ordinary_sweep_gains={str(r['alpha']):r['ordinary_sweep_gain'] for r in rows},
        tested_edge_constraint_error=max(r['tested_edge_constraint_error'] for r in rows),
        threadpoolctl_version=threadpoolctl.__version__,threadpoolctl_source_path=str(source_helper),
        threadpoolctl_active_path=str(active_helper),threadpoolctl_source_SHA256=file_hash(source_helper),production_started=False)


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12];marker=draft/'passed.json'
    if marker.exists():return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    progress.set('controlled Anderson, fallback, hard-budget, rate, verification and resume tests')
    output=io.StringIO();tests=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.TestLoader().discover('tests',pattern='test_end38_*.py'))
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful() or tests.testsRun==0:raise ValueError('38S controlled tests failed: '+str(draft/'tests.log'))
    from src.utils.end38_environment import configure
    configure();pilot=configuration_digest(dict(parent=digest,purpose='one_native_ordinary_sweep_per_endpoint'))
    for name in ('DATA','FIXED_INITIAL','SEED_ALPHA0','SEED_ALPHA1'):
        unit(draft,pilot,name,lambda name=name:unit(root,digest,name))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:value,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:executor.close()
    verify_parents(root)
    record=dict(value,controlled_tests=tests.testsRun,checkpoint_resume_validated=True,stationary_export_gate_validated=True,
        anderson_generation_and_fallback_validated=True,local_rate_diagnostic_validated=True,
        every_previous_38S_file_content_hash_unchanged=True,
        historical_inventory_metadata_unchanged=True,historical_input_content_hashes_unchanged=True,
        workers=1,inner_threads=1,configuration_digest=digest)
    atomic_json(record,marker);atomic_json(record,root/'preflight_validation.json');return record
