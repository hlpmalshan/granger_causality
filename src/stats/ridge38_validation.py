"""Unit checks and isolated two-step replay from a real saved iteration 100."""
import copy
import io
import unittest
from pathlib import Path
import numpy as np
from src.stats.ridge38_support import panel,name,unit,verify_parent
from src.utils.qshrink38_io import atomic_json
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.ridge38_environment import configure
from src.ssm.plik38_profile import optimize
from src.stats.ridge38_execution import Executor


def validate(root,cfg,digest,progress):
    draft=Path(root)/'_checks'/digest[:12]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    marker=draft/'passed.json'
    if marker.exists():
        return
    progress.set('38N controlled exact-step, resume, plateau, curvature and reporting tests')
    suite=unittest.TestLoader().discover('tests',pattern='test_ridge38_*.py')
    output=io.StringIO(); tests=unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    (draft/'tests.log').write_text(output.getvalue(),encoding='utf8')
    if not tests.wasSuccessful():
        raise ValueError('38N validation tests failed; inspect '+str(draft/'tests.log'))
    configure()
    pilot_digest=configuration_digest(dict(production_digest=digest,qualification_steps=2))
    item=panel()[0]
    data=unit(root,digest,'DATA'); seed=unit(root,digest,'SEED_'+name(item))
    unit(draft,pilot_digest,'DATA',lambda:data)
    unit(draft,pilot_digest,'SEED_'+name(item),lambda:seed)
    executor=Executor(draft,draft/'_cache',cfg,pilot_digest,'38N_QUALIFICATION',1,progress)
    progress.executor=executor
    try:
        progress.set('isolated native iteration100→102 continuation; no production trajectory')
        value,cost=executor.run('CHECK_NATIVE',dict(kind='QUALIFY',item=item,meta=item,step_limit=2))
        result=value['qualification']
        if result['n_iterations']!=102 or result['new_iterations']!=2:
            raise ValueError('Native pilot failed to begin exactly at iteration100')
    finally:
        executor.close();progress.executor=None
    reference_path=draft/'reference'/'model.pkl';reference_path.parent.mkdir(exist_ok=True)
    reference=load_model(reference_path,pilot_digest)
    if reference is None:
        reference=copy.deepcopy(seed['state']);reference.finished=False;reference.status=None
        save_model(reference,reference_path,pilot_digest)
    identity=reference.identity
    optimize(data['data'],reference.param,item['target'],item['source'],
             seed['state'].param['A'][:,item['target'],item['source']],3,
             dict(profile_max_iterations=102),reference_path,pilot_digest,identity)
    reference=load_model(reference_path,pilot_digest)
    errors={k:float(np.max(abs(reference.param[k]-result['state'].param[k]))) for k in ('A','Theta','Q')}
    if max(errors.values())>1e-12 or reference.history_!=result['state'].history_:
        raise ValueError('Instrumented 38N differs from exact original 38M continuation')
    verify_parent(root)
    passed=dict(passed=True,configuration_digest=digest,tests=tests.testsRun,
                native_start_iteration=100,native_end_iteration=102,maximum_block_errors=errors,
                native_likelihood_replay_error=result['replay_absolute_error'],
                original_convergence_unchanged=True,production_trajectories_promoted=0,
                historical_38M_files_unchanged=True,StageA_optimizer_calls=0)
    atomic_json(passed,marker);atomic_json(passed,Path(root)/'implementation_validation.json')
