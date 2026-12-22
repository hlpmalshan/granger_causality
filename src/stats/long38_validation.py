"""38O preflight: four exact checkpoints, controlled tests, native iteration301."""
import copy
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.stats.long38_support import unit,panel,name,verify_parents
from src.utils.long38_environment import configure
from src.utils.qshrink38_io import atomic_json
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model
from src.ssm.plik38_profile import optimize
from src.stats.long38_execution import Executor


def validate(root,cfg,digest,progress):
    root=Path(root);draft=root/'_checks'/digest[:12]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(draft/folder).mkdir(parents=True,exist_ok=True)
    marker=draft/'passed.json'
    if marker.exists():return
    if not json.loads((root/'checkpoint_manifest.json').read_text())['all_four_passed']:
        raise ValueError('All four checkpoints must pass before native testing')
    progress.set('38O strict gates, exact kernel reuse, checkpoint cadence and interruption tests')
    output=io.StringIO();suite=unittest.TestLoader().discover('tests',pattern='test_long38_*.py')
    tests=unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful() or tests.testsRun==0:raise ValueError('38O tests failed; inspect '+str(draft/'tests.log'))
    configure()
    pilot=configuration_digest(dict(production=digest,test='iteration301_only'))
    item=panel()[0];bundle=unit(root,digest,'DATA');seed=unit(root,digest,'SEED_'+name(item))
    unit(draft,pilot,'DATA',lambda:bundle);unit(draft,pilot,'SEED_'+name(item),lambda:seed)
    executor=Executor(draft,draft/'_cache',cfg,pilot,'ITER301_QUALIFICATION',1,progress);progress.executor=executor
    try:
        progress.set('isolated native iteration300→301 test; no long production continuation')
        value,cost=executor.run('CHECK_NATIVE',dict(kind='QUALIFY',item=item,meta=item))
        actual=value['qualification']['state']
        if len(actual.history_)!=301:raise ValueError('Native qualification did not resume at iteration300')
    finally:executor.close();progress.executor=None
    path=draft/'reference'/'model.pkl';path.parent.mkdir(exist_ok=True)
    expected=load_model(path,pilot)
    if expected is None:
        expected=copy.deepcopy(seed['state']);expected.finished=False;expected.status=None
        save_model(expected,path,pilot)
    optimize(bundle['data'],expected.param,item['target'],item['source'],seed['state'].param['A'][:,15,0],3,
             dict(profile_max_iterations=301),path,pilot,expected.identity)
    expected=load_model(path,pilot)
    errors={k:float(np.max(abs(actual.param[k]-expected.param[k]))) for k in ('A','Theta','Q')}
    if max(errors.values())>1e-12 or actual.history_!=expected.history_ or actual.consecutive!=expected.consecutive:
        raise ValueError('38O iteration301 differs from the historical numerical map')
    verify_parents(root)
    record=dict(passed=True,configuration_digest=digest,unit_tests=tests.testsRun,
        all_four_iteration300_checkpoints_passed=True,native_start_iteration=300,native_end_iteration=301,
        native_maximum_block_errors=errors,native_loglik_error=abs(actual.observed_loglik-expected.observed_loglik),
        exact_historical_kernel_reused=True,checkpoint_resume_test_passed=True,
        four_work_unit_manifest_verified=True,historical_38M_38N_files_unchanged=True,
        production_trajectories_promoted=0,workers=1,inner_threads=1)
    atomic_json(record,marker);atomic_json(record,root/'preflight_validation.json')
