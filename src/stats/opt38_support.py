"""Frozen 38A inputs and independently versioned optimization-pilot provenance."""
import json
import platform
from pathlib import Path
import numpy as np
import scipy
import pandas as pd
import psutil
from src.utils.opt38_environment import RESULTS_ROOT,CACHE_ROOT,PARENT_ROOT
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.stats.gp_moment_meg_support import file_hash,unit
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.scale84_support import SCREEN_SHA,KERNEL_SHA
from src.utils.opt38_resume_repair import compatible_configuration

STAGES=('stage_0_reconstruct_failure','stage_1_reference_continuation','stage_2_stopping_rule_audit',
    'stage_3_inner_cm','stage_4_warm_start_io','stage_5_squarem','stage_6_validation')
DIRECTORIES=STAGES+('resources','checkpoints','plots','logs','artifacts')
ALPHA_THRESHOLDS=(2e-4,1.5e-4,1.25e-4,1e-4)


def own_path(path):
    return Path(path).name.startswith(('opt38_','test_opt38_','experiment_38a_opt_'))


def parent_configuration():
    config=json.loads((PARENT_ROOT/'experiment_config.json').read_text())
    operational=json.loads((PARENT_ROOT/'operational_resume.json').read_text())
    if configuration_digest(config)!=operational['configuration_digest'] or not operational['completed']:
        raise ValueError('38A operational provenance is incomplete')
    actual=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__)
    if actual!=config['software'] or psutil.__version__!=config['monitor']['psutil_version']:
        raise ValueError('38A-OPT requires the recorded 38A numerical and monitoring software versions')
    # Check the exact recorded files. Adding this separate experiment must not
    # redefine 38A's historical implementation manifest.
    for path,expected in operational['current_implementation_hashes'].items():
        if file_hash(path)!=expected:
            raise ValueError('Frozen 38A source changed: '+path)
    if config['kernel_SHA256']!=KERNEL_SHA or config['screen_SHA256']!=SCREEN_SHA:
        raise ValueError('Frozen kernel/screen identity mismatch')
    if array_hash(np.asarray(config['kernel_matrix']))!=KERNEL_SHA or file_hash(PARENT_ROOT/'frozen_screen_rule.json')!=SCREEN_SHA:
        raise ValueError('Frozen kernel matrix or screen artifact changed')
    return config


def configuration(root=RESULTS_ROOT):
    return compatible_configuration(_current_configuration(),root)


def _current_configuration():
    parent=parent_configuration()
    paths=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*')
        if p.suffix in ('.py','.md') and own_path(p)]
    return dict(experiment='38A-OPT',parent_configuration_digest=configuration_digest(parent),
        parent_input_manifest_SHA256=file_hash(PARENT_ROOT/'historical_input_hashes.json'),
        parent_operational_manifest_SHA256=file_hash(PARENT_ROOT/'operational_resume.json'),
        scientific_configuration=parent,implementation_hashes={p.as_posix():file_hash(p) for p in sorted(paths)},
        alpha_thresholds=list(ALPHA_THRESHOLDS),parameter_tolerance=1e-4,likelihood_tolerance=1e-6,
        inner_tolerance=1e-5,inner_candidates=[1,5,10],objective_relative_allowance=1e-10,
        candidate_outer_budget=1200,reference_additional_budget=500,common_start_iteration=200,
        common_start_reconstruction_user_approved=True,checkpoint_every_iterations=10,
        resource_sample_interval=5.,heartbeat_interval=60.,workers=1,inner_threads=1,
        limits=parent['limits'],equivalence=dict(parameters=1e-3,latent_correlation=1e-4,metrics_relative=.01),
        squarem_source='https://arxiv.org/html/1810.11163',
        squarem_step='negative norm-r/norm-second-difference; minimum magnitude one; safeguarded log-alpha extrapolation',
        validation_cases=['HARD_CASE G2 C01 370106-r0','completed G2 C10 370106-r0','completed IND-DENSE C01 370106-r0'],
        final_status_order=['38A_RELAXED_ALPHA_STOPPING_VALIDATED','38A_INNER_CM_ACCELERATION_VALIDATED',
            '38A_CONVERGENCE_OPTIMIZATION_VALIDATED','38A_SQUAREM_ACCELERATION_VALIDATED',
            '38A_NO_SAFE_CONVERGENCE_ACCELERATION_FOUND'])


def initialize(root=RESULTS_ROOT,cache=CACHE_ROOT):
    root,cache=Path(root),Path(cache)
    if (cache.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(PARENT_ROOT.resolve()) or
        cache.resolve().is_relative_to(PARENT_ROOT.resolve())):
        raise ValueError('Pilot, historical results and local working directory must be separate')
    config=configuration(root)
    digest=configuration_digest(config)
    for directory in DIRECTORIES:
        (root/directory).mkdir(parents=True,exist_ok=True)
        (cache/digest[:16]/directory).mkdir(parents=True,exist_ok=True)
    target=root/'experiment_config.json'
    if target.exists() and json.loads(target.read_text())!=config:
        raise ValueError('38A-OPT configuration/source mismatch; saved work preserved')
    historical=json.loads((PARENT_ROOT/'historical_input_hashes.json').read_text())
    for path,expected in historical.items():
        if file_hash(path)!=expected:
            raise ValueError('Frozen historical source/input changed: '+path)
    atomic_json(config,target)
    atomic_json(historical,root/'historical_input_hashes.json')
    atomic_csv([dict(path=p,SHA256=s) for p,s in config['implementation_hashes'].items()],root/'source_manifest.csv')
    snapshot=root/'historical_noninterference_inventory.json'
    if not snapshot.exists():
        atomic_json({p.relative_to(PARENT_ROOT).as_posix():file_hash(p) for p in PARENT_ROOT.rglob('*')
            if p.is_file() and not p.name.endswith('.lock')},snapshot)
    return config,digest,cache/digest[:16]


def noninterference(root):
    record=json.loads((Path(root)/'historical_noninterference_inventory.json').read_text())
    for relative,expected in record.items():
        if file_hash(PARENT_ROOT/relative)!=expected:
            raise ValueError('38A historical output changed: '+relative)
    return True


def parent_unit(name):
    return unit(PARENT_ROOT,configuration_digest(parent_configuration()),name)


def parent_fit(name):
    """Attach a verified model to either supported historical fit schema.

    38A point-fit artifacts store parameter/state arrays, while model restart
    checkpoints are separate. Read that checkpoint and require exact agreement
    with the committed point artifact before using it as a warm start/reference.
    No fitting, reinitialization, or historical writes occur here.
    """
    fit=parent_unit(name)
    if fit is None:
        raise ValueError('Missing committed 38A fit artifact: '+name)
    model=fit.get('model')
    if model is None:
        model=load_model(PARENT_ROOT/'checkpoints'/(name+'.pkl'),configuration_digest(parent_configuration()))
        if model is None:
            raise ValueError('38A point-fit artifact requires its saved model checkpoint: '+name)
    fields={'A':'A_mean_matrices_','B':'B_matrices','Q':'Q','alpha_mean':'alpha_mean_',
        'state_mean':'smoothed_state_mean_','filtered_state_mean':'filtered_state_mean_'}
    for field,attribute in fields.items():
        if field in fit and not np.array_equal(np.asarray(fit[field]),np.asarray(getattr(model,attribute)),equal_nan=True):
            raise ValueError(f'38A model checkpoint disagrees with committed {field}: {name}')
    if ('n_iter' in fit and model.n_iter_!=fit['n_iter']) or (
        'converged' in fit and bool(model.converged_)!=bool(fit['converged'])):
        raise ValueError('38A model checkpoint iteration/convergence mismatch: '+name)
    if fit.get('last_iteration'):
        for field in ('ELBO','observed_log_likelihood'):
            if model.history_[-1][field]!=fit['last_iteration'][field]:
                raise ValueError('38A model checkpoint objective/likelihood mismatch: '+name)
    return {**fit,'model':model}


def identify_hard_case():
    status=json.loads((PARENT_ROOT/'terminal_status.json').read_text())
    if status['reason']!='1200-iteration hard cap reached without convergence':
        raise ValueError('38A no longer records the specified hard-cap failure')
    matches=[]
    parent=parent_configuration()
    for failure in (PARENT_ROOT/'logs').glob('*_failure.json'):
        problem=json.loads(failure.read_text())
        if problem.get('reason')!=status['reason']:
            continue
        name=failure.name.removesuffix('_failure.json')
        job=json.loads((PARENT_ROOT/'checkpoints'/(name+'_job.json')).read_text())
        model=load_model(PARENT_ROOT/'checkpoints'/(name+'.pkl'),configuration_digest(parent))
        row=model.history_[-1]
        actual=[row[k] for k in ('A_relative_change','alpha_relative_change','Q_relative_change',
            'observed_log_likelihood_relative_change')]
        if model.n_iter_==1200 and np.allclose(actual,[8.08e-5,1.285e-4,6.49e-5,1.79e-7],rtol=.005,atol=0):
            pointer=PARENT_ROOT/'checkpoints'/(name+'.pkl.model.json')
            record=json.loads(pointer.read_text())
            matches.append(dict(name=name,meta=job['meta'],data_name=job['data_name'],support_name=job.get('support_name'),
                checkpoint=str(pointer),state_file=record['state_file'],state_SHA256=record['state_SHA256'],
                verified_by_saved_numerical_history=True,iteration=model.n_iter_,final_diagnostics=row,
                deterministic_state_fields=[k for k in ('A_mean_matrices_','alpha_mean_','B_matrices','Q',
                    'smoothed_state_mean_','filtered_state_mean_','history_','active_sources','n_iter_') if hasattr(model,k)],
                alpha_gate_statistic='relative L2 norm across finite ARD precisions; groupwise maximum is diagnostic only'))
    if len(matches)!=1:
        raise ValueError('Expected exactly one numerically verified HARD_CASE')
    return matches[0]


def hard_model(case):
    parent=parent_configuration()
    return load_model(PARENT_ROOT/'checkpoints'/(case['name']+'.pkl'),configuration_digest(parent))


def same_scientific_state(a,b):
    keys=('A_mean_matrices_','alpha_mean_','B_matrices','Q','A_row_covariances_',
        'smoothed_state_mean_','filtered_state_mean_','alpha_shape_','alpha_rate_')
    result={k:bool(np.array_equal(np.asarray(getattr(a,k)),np.asarray(getattr(b,k)),equal_nan=True)) for k in keys}
    result['iteration']=a.n_iter_==b.n_iter_
    return result
