"""Phase-0 tests and realistic canonical innovations/HFD qualification."""
from src.utils.hfdg38_environment import configure
configure()
import io
import json
import unittest
import numpy as np
from src.stats.hfdg38_support import *
from src.stats.hfdg38_execution import Executor
from src.ssm.spgp38_model import staged_model,kernel
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.qshrink38_io import unit,atomic_json


class ScoreImplementationFailure(RuntimeError):
    category='HFD_SCORE_IMPLEMENTATION_FAILURE'


def validate(root,cfg,digest,progress):
    draft=root/'_checks'/digest[:10]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if (draft/'passed.json').exists():
        promote(root,draft,digest); return
    progress.set('phase 0: observed-score, signed-SVD, same-cardinality and resume tests')
    stream=io.StringIO(); suite=unittest.TestLoader().discover('tests',pattern='test_hfdg38_*.py')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    configure(); (draft/'unittest.log').write_text(stream.getvalue(),encoding='utf8')
    atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures)),draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise ScoreImplementationFailure('38G implementation tests failed; see '+str(draft/'unittest.log'))
    n,r,rho=370100,0,0.; k=prepare_case(draft,digest,n,r,rho)
    atomic_json(json.loads((PARENT/'frozen_screen_rule.json').read_text()),draft/'frozen_screen_rule.json')
    # Static native initialization check: no new production latent fit is run
    # before the incremental-value and full-development support gates pass.
    anchor=load_model(PARENT/'checkpoints'/('B_'+k+'.pkl'),cfg['parent_configuration_digest'])
    support=unit(draft,digest,'S_'+k)['support']; monitor=OptimizationMonitor(draft/'disabled',enabled=False)
    model=staged_model(anchor,support,.25,cfg,monitor)
    for field in ('Theta_','Q'):
        np.testing.assert_array_equal(getattr(model,field),getattr(anchor,field))
    np.testing.assert_array_equal(np.asarray(model.A_mean_matrices_),support['initial_A'])
    np.testing.assert_array_equal(model.alpha_mean_,support['initial_alpha'])
    np.testing.assert_array_equal(model.kernel,kernel(.25))
    if model.stage_caps_!=[300,300] or model.qshrink_max_iterations_!=1600 or model.diagonal_prior_precision!=1e-4:
        raise ScoreImplementationFailure('38F estimator initialization/caps/prior changed')
    atomic_json(dict(passed=True,eta=.25,baseline_Theta_Q_bitwise=True,support_A_alpha_bitwise=True,
        no_new_latent_fits=True,maximum_iterations=1600),draft/'estimator_identity.json')
    del model,anchor
    executor=Executor(draft,draft/'_cache',cfg,digest,cfg['solver'],1,progress)
    if hasattr(progress,'executor'):
        progress.executor=executor
    try:
        progress.set('native edge (0,1): canonical innovations bridge and both HFD epsilons')
        value,cost=executor.run('CHECK_HFD',dict(kind='VALIDATE',case_key=k,edge_pairs=[[0,1]],meta=metadata(n,r,rho,THREE)))
        validation=value['validation']
        validation.update(configuration_digest=digest,unit_tests_passed=True,estimator_frozen=True,
            score_label='OBSERVED_SCORE_HFD_SUPPORT_DIAGNOSTIC_ONLY',HAC='uncentered Bartlett, bandwidth10; SUM/T',
            no_new_latent_fits=True)
        atomic_json(validation,draft/'implementation_validation.json')
        if not validation['passed'] or not validation['HAC_symmetric'] or not validation['sandwich_symmetric']:
            raise ScoreImplementationFailure('Canonical innovations/HFD numerical gate failed; no score fusion or fitting is allowed')
        edge_value=unit(draft,digest,value['edge_names'][0])
        seconds=edge_value['row']['runtime_seconds']
        atomic_json(dict(measured_primary_edge_seconds=seconds,measured_validation_wall_seconds=cost['wall_seconds'],
            estimated_six_anchor_hours=seconds*2280/3600,estimated_all_36_case_hours=seconds*13680/3600,
            assumptions='one worker, identical mean edge cost; excludes audits, checkpoint overhead and new refits; extrapolation only',
            no_automatic_compute_reduction=True),draft/'runtime_pilot.json')
    finally:
        executor.close()
        if hasattr(progress,'executor'):
            progress.executor=None
    verify_history(root)
    atomic_json(dict(passed=True,configuration_digest=digest,promote=value['edge_names']),draft/'passed.json')
    promote(root,draft,digest)


def promote(root,draft,digest):
    record=json.loads((draft/'passed.json').read_text())
    for name in record['promote']:
        for suffix in ('','_audit'):
            value=unit(draft,digest,name+suffix)
            if value is not None:
                unit(root,digest,name+suffix,lambda value=value:value)
    for name in ('unit_test_summary.json','implementation_validation.json','estimator_identity.json','runtime_pilot.json'):
        value=json.loads((draft/name).read_text()); atomic_json(value,root/'stage_1_validation'/name)
        if name=='implementation_validation.json':
            atomic_json(value,root/name)
