"""38P controlled tests and a bounded native-data smoke run, never production."""
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.utils.qshrink38_io import atomic_json,atomic_csv,unit
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.geom38_support import panel,name,verify_parents
from src.stats.geom38_jobs import Context,acquire,geometry
from src.ssm.plik38_profile import optimize
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.geom38_numerics import eigenmodes,implicit_response
from src.stats.geom38_execution import Executor


def native_smoke(root,digest,cfg,guard=None,progress=None):
    item=panel()[0];seed=unit(root,digest,'SEED_'+name(item))['state']
    context=Context(root,digest,item,seed.param,guard,progress);x=context.layout.pack(seed.param)
    actual,meta=context.map(x)
    path=Path(root)/'reference'/'model.pkl';path.parent.mkdir(parents=True,exist_ok=True)
    optimize(context.data,seed.param,15,0,seed.param['A'][:,15,0],3,dict(profile_max_iterations=1),
             path,digest,dict(smoke='historical_one_sweep'),guard,progress)
    expected=load_model(path,digest);difference=float(np.max(abs(actual-context.layout.pack(expected.param))))
    llerror=abs(meta['observed_loglik']-expected.observed_loglik)
    if difference>1e-12 or llerror>1e-8:raise ValueError('38P does not reproduce the exact historical L3 map')
    atomic_csv([dict(passed=True,max_parameter_error=difference,likelihood_error=llerror,**item)],Path(root)/'l3_map_validation.csv')
    # Native smoke: one deterministic random direction plus all five blocks.
    # Production validates ten random directions plus all five at EVERY reference.
    geo=geometry(root,digest,cfg,item,seed.param,'NATIVE_SMOKE_1600',False,guard,progress,random_count=1,eigen=False)
    if not geo['jvp_validated']:raise ValueError('Native current L3 JVP smoke validation failed')
    atomic_csv(geo['validation'],Path(root)/'jvp_validation.csv')
    from src.stats.geom38_profile import complete_curvature
    from src.ssm.plik38_profile import complete_profile
    exact=complete_curvature(context.data,15,0,context.anchor['A'],1.)
    h=.01;lls=[complete_profile(context.data,15,0,context.edge0+(1+s*h)*context.direction)['observed_loglik'] for s in (-1,0,1)]
    finite_curvature=-(lls[0]-2*lls[1]+lls[2])/h**2
    if abs(finite_curvature-exact['curvature'])>1e-3*max(1,abs(exact['curvature'])):
        raise ValueError('Analytic complete-data curvature failed independent profile check')
    acceleration=acquire(root,digest,cfg,item,guard,progress,budget=5,checkpoint_name='SMOKE_ANDERSON')
    state=acceleration['state']
    if state.used>5 or state.used!=state.map_evaluations+state.proposals:raise ValueError('Anderson smoke budget accounting failed')
    if not all(r['observed_loglik']>=r['ordinary_loglik']-1e-8*max(1,abs(r['ordinary_loglik'])) for r in state.history_):raise ValueError('Anderson safeguard failed')
    diagonal=np.linspace(.1,.999,20)
    eigen=eigenmodes(lambda v:diagonal*v,20,cfg);solve=implicit_response(lambda v:diagonal*v,np.ones(20),cfg)
    if not eigen['complete'] or not solve['passed']:raise ValueError('Matrix-free geometry smoke failed')
    return dict(completed=True,passed=True,native_map_parameter_error=difference,native_map_loglik_error=llerror,
        native_JVP_directions=6,native_JVP_epsilon_values=cfg['jvp_steps'],native_JVP_max_fine_error=max(r['relative_error'] for r in geo['validation'] if r['epsilon']<=1e-4),
        native_Anderson_charged_evaluations=state.used,native_Anderson_accepted=state.accepted,
        native_Anderson_rejected=state.rejected,native_reference_stationarity_claimed=False,
        complete_analytic_curvature_at_truth=exact['curvature'],complete_profile_FD_curvature=finite_curvature,
        current_L3_JVP_validated=True,matrix_free_geometry_passed=True,production_started=False)


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12];marker=draft/'passed.json'
    if marker.exists():return json.loads(marker.read_text())
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    progress.set('controlled map, tangent, Anderson, geometry and output/resume tests')
    output=io.StringIO();suite=unittest.TestLoader().discover('tests',pattern='test_geom38_*.py')
    result=unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not result.wasSuccessful() or result.testsRun==0:raise ValueError('38P controlled tests failed: '+str(draft/'tests.log'))
    from src.utils.geom38_environment import configure
    configure()
    pilot=configuration_digest(dict(parent=digest,test='native_smoke'))
    unit(draft,pilot,'DATA',lambda:unit(root,digest,'DATA'))
    for item in panel():unit(draft,pilot,'SEED_'+name(item),lambda item=item:unit(root,digest,'SEED_'+name(item)))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'SMOKE',1,progress)
    try:value,_=executor.run('NATIVE_SMOKE',dict(kind='SMOKE',meta={}))
    finally:executor.close()
    verify_parents(root)
    record=dict(value,controlled_tests=result.testsRun,controlled_JVP_directions=15,historical_state_loading=True,
        historical_files_unchanged=True,checkpoint_resume_test_passed=True,configuration_digest=digest,
        workers=1,inner_threads=1,output_isolation=True)
    for file in ('l3_map_validation.csv','jvp_validation.csv'):
        import pandas as pd
        atomic_csv(pd.read_csv(draft/file),root/('preflight_'+file))
    atomic_csv(__import__('pandas').read_csv(draft/'l3_map_validation.csv'),root/'l3_map_validation.csv')
    atomic_json(record,marker);atomic_json(record,root/'preflight_validation.json');return record
