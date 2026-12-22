"""39A reference/model preflight and one native predicted-start ordinary sweep."""
import copy
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.stats.topo39_support import unit,job,atomic_json,atomic_csv,verify_parents
from src.stats.topo39_imports import REFERENCES,model_identity
from src.stats.topo39_jobs import Context,assessment
from src.stats.topo39_execution import Executor
from src.ssm.topo39_predictor import predict
from src.ssm.prof38_model import likelihood
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.topo39_environment import configure,TROOT,ROOT
configure()


def native(root,cfg,digest,guard=None,progress=None):
    bundle=unit(root,digest,'DATA');initial=unit(root,digest,'FIXED_INITIAL');model=unit(root,digest,'MODEL_IDENTITY')
    parent=json.loads((TROOT/'experiment_config.json').read_text());record,basis,phi=model_identity(bundle,initial,parent)
    if record!=model['record']:raise ValueError('Frozen model identity replay failed')
    np.testing.assert_array_equal(basis,model['basis']);np.testing.assert_array_equal(phi,model['input_features'])
    source_record,_,_=model_identity(unit(TROOT,cfg['T_digest'],'DATA'),unit(TROOT,cfg['T_digest'],'FIXED_INITIAL'),parent)
    if record!=source_record:raise ValueError('39A differs from exact 38T dataset/model')
    rows=[]
    for label,_,_,_,expected in REFERENCES:
        value=unit(root,digest,'REF_'+label);ll=likelihood(bundle['data'],value['param'],initial,guard)
        error=max(abs(ll-expected),abs(ll-value['summary']['observed_loglik']))
        if error>=1e-8 or not np.isfinite(ll):raise ValueError('Reference likelihood replay failed: '+label)
        rows.append(dict(reference=label,observed_loglik=ll,replay_error=error))
    last=copy.deepcopy(unit(root,digest,'REF_H025'));older=copy.deepcopy(unit(root,digest,'REF_H0'))
    for value in (last,older):value['summary']['branch']='HIGH_FORWARD'
    data,anchor=bundle['data'],bundle['anchor'];edge=anchor['A'][:,15,0];direction=data['A'][:,15,0]-edge
    for alpha in (0.,.25,.5,1.,1.08):
        item=job('LOCAL_TRUTH_UPPER' if alpha>1 else 'HIGH_FORWARD','PREFLIGHT',alpha,'REF_H025',None,0,500,'PREFLIGHT')
        ctx=Context(root,digest,item,last['param'],guard,progress);param=ctx.at(ctx.base[ctx.mask])
        np.testing.assert_array_equal(param['A'][:,15,0],edge+alpha*direction)
        np.testing.assert_array_equal(ctx.layout.pack(param),ctx.base)
        for k in initial:np.testing.assert_array_equal(initial[k],ctx.initial[k])
    template,prediction=predict(last,older,.3125,edge,direction)
    item=job('HIGH_FORWARD','PREFLIGHT',.3125,'REF_H025','REF_H0',1,500,'PREFLIGHT')
    ctx=Context(root,digest,item,template,guard,progress);x=ctx.base[ctx.mask];okay,before=ctx.evaluate(x)
    if not okay:raise ValueError('Native predicted initial state invalid')
    y,step=ctx.ordinary(x);diag=assessment(ctx,x,y,before['observed_loglik'],step['observed_loglik'])
    if diag['tested_edge_constraint_error']>=1e-12 or step['observed_loglik']<before['observed_loglik']-1e-8*max(1,abs(before['observed_loglik'])):
        raise ValueError('Native aligned corrector failed constraints/ascent')
    import threadpoolctl
    if Path(threadpoolctl.__file__).resolve().parent!=(ROOT/'_dependencies').resolve():raise ValueError('Dependency cache is not isolated')
    atomic_csv(rows,Path(root)/'native_reference_replay.csv')
    return dict(completed=True,passed=True,maximum_reference_replay_error=max(r['replay_error'] for r in rows),references_replayed=len(rows),
        model_configuration_matches_38T=True,data_C_R_basis_features_initial_hashes_identical=True,
        initial_reference='REF_IND',likelihood_jitter='NO_JITTER',tested_edge_replacements=5,native_ordinary_sweeps=1,
        native_predictor=prediction,native_corrector_diagnostics=diag,aligned_sweep_gain=step['observed_loglik']-before['observed_loglik'],production_started=False)


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12];marker=draft/'passed.json'
    if marker.exists():return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    progress.set('testing predictor, adaptive bounds, clustering and local closure')
    output=io.StringIO();tests=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.TestLoader().discover('tests',pattern='test_topo39_*.py'))
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful() or tests.testsRun==0:raise ValueError('39A tests failed: '+str(draft/'tests.log'))
    configure();pilot=configuration_digest(dict(parent=digest,purpose='nine_stationary_replays_one_secant_start_sweep'))
    for key in ['DATA','FIXED_INITIAL','MODEL_IDENTITY']+['REF_'+r[0] for r in REFERENCES]:unit(draft,pilot,key,lambda key=key:unit(root,digest,key))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:value,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:executor.close()
    progress.set('verifying read-only historical P-T hashes');verify_parents(root)
    record=dict(value,controlled_tests=tests.testsRun,secant_fallback_validated=True,adaptive_minimum_step_validated=True,
        local_helper_validated=True,branch_isolation_validated=True,complete_link_clustering_validated=True,
        five_sweep_stationary_export_validated=True,checkpoint_resume_validated=True,historical_outputs_unchanged=True,
        workers=1,inner_threads=1,configuration_digest=digest)
    atomic_json(record,marker);atomic_json(record,root/'preflight_validation.json');return record
