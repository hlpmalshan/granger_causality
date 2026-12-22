"""Read-only historical replay and bounded real-data restricted-map tests."""
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.stats.hb39_support import unit,name,job,GRID,atomic_json,verify_parents
from src.stats.hb39_jobs import context,assessment
from src.stats.hb39_complete import calculate
from src.stats.hb39_execution import Executor
from src.stats.topo39_imports import model_identity
from src.ssm.prof38_model import likelihood,nuisance_mask
from src.ssm.geom38_map import Layout
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.hb39_environment import configure,AROOT,TROOT,ROOT
configure()


def native(root,cfg,digest,guard=None,progress=None):
    bundle=unit(root,digest,'DATA');initial=unit(root,digest,'FIXED_INITIAL');model=unit(root,digest,'MODEL_IDENTITY')
    parent=json.loads((TROOT/'experiment_config.json').read_text());identity,basis,phi=model_identity(bundle,initial,parent)
    if identity!=model['record']:raise ValueError('39B model identity mismatch')
    np.testing.assert_array_equal(basis,model['basis']);np.testing.assert_array_equal(phi,model['input_features'])
    source_identity,_,_=model_identity(unit(AROOT,cfg['A_digest'],'DATA'),unit(AROOT,cfg['A_digest'],'FIXED_INITIAL'),parent)
    if identity!=source_identity:raise ValueError('39B dataset differs from 39A')
    errors=[]
    for alpha in GRID:
        value=unit(root,digest,name(3,alpha));ll=likelihood(bundle['data'],value['param'],initial,guard)
        error=abs(ll-value['summary']['observed_loglik'])
        if not np.isfinite(ll) or error>=1e-8:raise ValueError('N3 replay failed')
        errors.append(error)
    center=unit(root,digest,'H1');layout=Layout(center['param'],15,0);masks=[nuisance_mask(layout,j) for j in range(4)]
    if [int(m.sum()) for m in masks]!=[0,95,100,2095]:raise ValueError('Nuisance dimensions mismatch')
    for a,b in zip(masks,masks[1:]):
        if np.any(a & ~b):raise ValueError('Nuisance sets not nested')
    diagnostics={};sweep_checks=[]
    for level in (1,2):
        for alpha in (1.,.98):
            item=job(level,alpha,'PREFLIGHT','H1');ctx,x=context(root,digest,item,guard,progress)
            okay,before=ctx.evaluate(x)
            if not okay:raise ValueError('Invalid restricted start')
            param=ctx.at(x);edge=bundle['anchor']['A'][:,15,0]+alpha*(bundle['data']['A'][:,15,0]-bundle['anchor']['A'][:,15,0])
            np.testing.assert_array_equal(param['A'][:,15,0],edge)
            y,step=ctx.ordinary(x);after=ctx.at(y)
            np.testing.assert_array_equal(layout.pack(after)[~ctx.mask],layout.pack(center['param'])[~ctx.mask])
            diag=assessment(ctx,x,y,before['observed_loglik'],step['observed_loglik'])
            if step['observed_loglik']<before['observed_loglik']-1e-8*max(1,abs(before['observed_loglik'])):raise ValueError('Restricted map lost ascent')
            if alpha==1.:
                if not diag['passed']:raise ValueError('Exact H1 failed restricted-center stationarity; center choice needs review')
                diagnostics[str(level)]=diag
            sweep_checks.append(dict(level=level,alpha=alpha,diagnostic=diag))
    complete=calculate(bundle,cfg)
    import threadpoolctl
    if Path(threadpoolctl.__file__).resolve().parent!=(ROOT/'_dependencies').resolve():raise ValueError('39B dependency cache is not isolated')
    return dict(completed=True,passed=True,all_N3_replays_passed=True,maximum_reference_replay_error=max(errors),references_replayed=7,
        same_dataset_as_39A=True,same_C_R_TRF_initial_hashes=True,REF_IND=True,NO_JITTER=True,N3_refitted=False,
        center_diagnostics=dict(passed=True,diagnostics=diagnostics),native_restricted_sweeps=sweep_checks,
        nuisance_dimensions=[int(m.sum()) for m in masks],complete_profile=complete,production_started=False)


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12];marker=draft/'passed.json'
    if marker.exists():return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    progress.set('testing masks, curvature signs, five-sweep gate and exact resume')
    output=io.StringIO();tests=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.TestLoader().discover('tests',pattern='test_hb39_*.py'))
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful() or tests.testsRun==0:raise ValueError('39B controlled tests failed: '+str(draft/'tests.log'))
    configure();pilot=configuration_digest(dict(parent=digest,purpose='seven_N3_replays_four_restricted_sweeps'))
    for key in ['DATA','FIXED_INITIAL','MODEL_IDENTITY','H1']+[name(3,a) for a in GRID]:unit(draft,pilot,key,lambda key=key:unit(root,digest,key))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:value,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:executor.close()
    unit(root,digest,'CENTER_DIAGNOSTICS',lambda:value['center_diagnostics'])
    unit(root,digest,'COMPLETE_PROFILE',lambda:value['complete_profile'])
    progress.set('verifying historical output hashes');verify_parents(root)
    record={k:v for k,v in value.items() if k!='complete_profile'}
    record.update(controlled_tests=tests.testsRun,curvature_quadratic_verified=True,five_sweep_gate_verified=True,
        resume_verified=True,historical_outputs_unchanged=True,workers=1,inner_threads=1,configuration_digest=digest,
        complete_curvature=value['complete_profile']['summary'],complete_analytic=value['complete_profile']['analytic'])
    atomic_json(record,root/'preflight_validation.json');atomic_json(record,marker);return record
