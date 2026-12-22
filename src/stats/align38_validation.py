"""38Q preflight: exact state replay and one native Fisher-score direction."""
import io
import json
import unittest
from pathlib import Path
from src.stats.align38_support import cases,key,unit,verify_parents,atomic_json,atomic_csv
from src.stats.align38_jobs import audit_scores
from src.ssm.align38_model import evaluate
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.align38_execution import Executor


def native(root,cfg,digest,guard=None,progress=None):
    item=cases()[0];result=audit_scores(root,digest,cfg,item,guard,progress,preflight=True)
    atomic_csv(result['rows'],Path(root)/'native_score_decomposition.csv')
    atomic_csv(result['validation'],Path(root)/'native_score_validation.csv')
    if not result['passed']:raise ValueError('PREFLIGHT_SCORE_DECOMPOSITION_INVALID')
    state=unit(root,digest,'STATE_'+key(item));data=unit(root,digest,'DATA')['data']
    ll=evaluate(data,state['param'],guard=guard);error=abs(ll-state['observed_loglik'])
    if error>1e-8:raise ValueError('38Q audit filter differs from historical likelihood')
    atomic_csv(result['rows'],Path(root)/'native_score_decomposition.csv')
    return dict(completed=True,passed=True,native_directions=1,native_epsilon_values=cfg['score_steps'],
        maximum_native_score_error=max(r['relative_score_error'] for r in result['rows']),
        maximum_native_analytic_auxiliary_error=max(r['analytic_auxiliary_error'] for r in result['rows']),
        native_audit_filter_likelihood_error=error,production_started=False)


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12];marker=draft/'passed.json'
    if marker.exists():return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    progress.set('controlled objective, Fisher-score, fixed-initial and resume tests')
    output=io.StringIO();tests=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.TestLoader().discover('tests',pattern='test_align38_*.py'))
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful() or tests.testsRun==0:raise ValueError('38Q tests failed: '+str(draft/'tests.log'))
    from src.utils.align38_environment import configure
    configure();pilot=configuration_digest(dict(parent=digest,purpose='one_native_score_direction'))
    for name in ('DATA','FIXED_REFERENCES'):
        unit(draft,pilot,name,lambda name=name:unit(root,digest,name))
    for item in cases():unit(draft,pilot,'STATE_'+key(item),lambda item=item:unit(root,digest,'STATE_'+key(item)))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:value,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:executor.close()
    verify_parents(root)
    record=dict(value,controlled_tests=tests.testsRun,historical_states_validated=4,primary_38P_states_validated=2,
        initial_formulas_verified=True,transition_indexing='1..999',historical_inventory_metadata_unchanged=True,
        historical_input_content_hashes_unchanged=True,workers=1,inner_threads=1,resume_tests_passed=True,
        configuration_digest=digest)
    atomic_json(record,marker);atomic_json(record,root/'preflight_validation.json');return record
