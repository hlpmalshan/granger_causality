"""38O read-only lineage, exact iteration-300 imports and frozen configuration."""
from src.utils.long38_environment import configure,ROOT,NROOT,MROOT,CACHE
configure()
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.ssm.plik38_likelihood import B,innovations
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius

MAJOR=(500,800,1000,1200,1400,1600)


class CheckpointFailure(RuntimeError):
    category='ITER300_CHECKPOINT_VALIDATION_FAILURE'


def panel():
    return [dict(network_seed=370102,replicate=1,rho_u=0.,target=15,source=0,edge_kind='MISSED',
                 alpha=alpha,start_label=start,T=1000)
            for start in ('S2_TRUTH','S0_IND') for alpha in (0.,1.)]


def name(item):
    return f"MISSED_a{round(item['alpha']*1000):04d}_{item['start_label']}"


def snapshot(root=ROOT):
    root=Path(root)
    for folder in ('artifacts','checkpoints','logs','plots','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    file=root/'historical_hashes.json'
    if not file.exists():
        from src.stats.oracle_boundary_support import exclusive_run
        with exclusive_run(MROOT/'_RUNNING.lock'),exclusive_run(NROOT/'_RUNNING.lock'):
            if not (NROOT/'_COMPLETED.json').exists():
                raise CheckpointFailure('Completed 38N required before 38O')
            hashes={}
            for label,parent in (('38M',MROOT),('38N',NROOT)):
                hashes[label]={str(p.relative_to(parent)):file_hash(p) for p in parent.rglob('*')
                               if p.is_file() and p.name!='_RUNNING.lock'}
            atomic_json(hashes,file)
    verify_parents(root)


def verify_parents(root=ROOT):
    hashes=json.loads((Path(root)/'historical_hashes.json').read_text())
    for label,parent in (('38M',MROOT),('38N',NROOT)):
        actual={str(p.relative_to(parent)) for p in parent.rglob('*') if p.is_file() and p.name!='_RUNNING.lock'}
        if actual!=set(hashes[label]):
            raise CheckpointFailure(label+' file inventory changed')
        for relative,sha in hashes[label].items():
            if file_hash(parent/relative)!=sha:
                raise CheckpointFailure(label+' historical file changed: '+relative)


def inherited_rule(parent):
    expected=dict(original_likelihood_tolerance=1e-7,original_parameter_tolerance=1e-6,original_consecutive=3,
                  stability_limit=.995,edge_tolerance=1e-12,monotonicity_allowance=1e-8,Q_floor=1e-8)
    if any(parent.get(k)!=v for k,v in expected.items()):
        raise ValueError('38M/38N strict convergence configuration differs from inspected implementation')
    return dict(name='ORIGINAL_STRICT_CONVERGENCE',**expected,
        likelihood_change='abs(newLL-oldLL)/(1+abs(oldLL)); likelihood alone advances the consecutive counter',
        parameter_change='max(norm(delta free A/Theta)/(1+norm(old free A/Theta)), norm(delta diagQ)/(1+norm(old diagQ)))',
        requirement='three consecutive relative likelihood changes <1e-7 AND current parameter change <1e-6',
        optimizer='src.ssm.plik38_profile.optimize',optimizer_source_SHA256=file_hash('src/ssm/plik38_profile.py'),
        diagnostic_plateau='unchanged 38N R20<1e-6 and maximum final20 per-step relative change <1e-7; NEVER stops 38O')


def configuration(root=ROOT):
    parent=json.loads((NROOT/'experiment_config.json').read_text())
    own=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*')
         if p.is_file() and p.suffix in ('.py','.md') and
         (p.name.startswith(('long38_','test_long38_')) or p.name=='experiment_38o_median_missed_edge_l3_continuation.py')]
    return dict(experiment='38O_median_missed_edge_L3_continuation',panel=panel(),start_iteration=300,
        absolute_maximum_iteration=1600,major_checkpoints=list(MAJOR),checkpoint_interval=10,
        strict_convergence=inherited_rule(parent),checkpoint_likelihood_tolerance=1e-8,
        workers=1,inner_threads=1,aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],limits=parent['limits'],
        contraction_window=50,minimum_positive_increments=10,minimum_adjacent_positive_ratios=5,
        contraction_diagnostics='OLS log positive increments against actual iteration; median adjacent positive ratios; no cap adaptation',
        endpoint_tolerance=2.,reliable_requires_both_strict_starts=True,
        diagnosis_precedence='numerical/checkpoint failure; reliable distinct basins; reliable endpoint contrast; exhausted1600; inconclusive',
        distinct_basin_policy='report frozen best-start contrast and its prescribed next experiment; primary mechanism remains multibasin',
        stabilization_definition='unconstrained Mstep radius >=0.995; damping recorded separately; no projection',
        parent_digest=configuration_digest(parent),historical_hashes_SHA256=file_hash(Path(root)/'historical_hashes.json'),
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own}},
        dependency_hashes=parent['dependency_hashes'])


def initialize(cfg,root=ROOT):
    path=Path(root)/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError('38O frozen numerical/source configuration changed; saved work preserved')
    digest=configuration_digest(cfg)
    atomic_json(cfg,path)
    atomic_json(dict(configuration_digest=digest,ORIGINAL_STRICT_CONVERGENCE=cfg['strict_convergence'],
                     files=cfg['implementation_hashes']),Path(root)/'implementation_manifest.json')
    return digest


def validate_state(item,state,committed,data,anchor,parent_digest,tolerance=1e-8):
    if any(not np.all(np.isfinite(state.param[k])) for k in ('A','Theta','Q')):
        raise CheckpointFailure('Nonfinite iteration300 parameters')
    identity=state.identity
    expected={k:v for k,v in item.items() if k!='T'}
    if identity.get('trajectory')!=expected or identity.get('numerical_config')!=parent_digest:
        raise CheckpointFailure('Iteration300 trajectory identity mismatch')
    if len(state.history_)!=300 or len(state.diagnostic_history)!=300 or state.history_[-1]['iteration']!=300:
        raise CheckpointFailure('Required iteration300 checkpoint is unavailable')
    if state.history_!=committed.history_ or any(not np.array_equal(state.param[k],committed.param[k]) for k in ('A','Theta','Q')):
        raise CheckpointFailure('Checkpoint differs from committed 38N trajectory')
    for key in ('observed_loglik','consecutive','converged','finished','status','best_ll'):
        if getattr(state,key)!=getattr(committed,key):
            raise CheckpointFailure('Optimizer state mismatch: '+key)
    if any(not np.array_equal(state.best_param[k],committed.best_param[k]) for k in ('A','Theta','Q')):
        raise CheckpointFailure('Best accepted optimizer state differs')
    if not np.array_equal(B(state.param),B(committed.param)):
        raise CheckpointFailure('Physical B reconstruction differs')
    ll=state.observed_loglik
    if ll!=state.history_[-1]['observed_loglik'] or ll!=state.diagnostic_history[-1]['observed_loglik']:
        raise CheckpointFailure('Saved iteration300 likelihood/history mismatch')
    target,source=item['target'],item['source']
    fixed=anchor['A'][:,target,source]+item['alpha']*(data['A'][:,target,source]-anchor['A'][:,target,source])
    error=float(np.max(abs(state.param['A'][:,target,source]-fixed)))
    radius=float(var_companion_spectral_radius(state.param['A']))
    if error>=1e-12 or radius>=.995 or not np.all(np.diag(state.param['Q'])>0):
        raise CheckpointFailure('Invalid edge constraint, Q positivity or stability at iteration300')
    if not np.array_equal(state.param['Q'],np.diag(np.diag(state.param['Q']))):
        raise CheckpointFailure('Iteration300 Q is not diagonal')
    recalculated=innovations(data,state.param)
    if not np.isfinite(ll) or not np.isfinite(recalculated) or abs(recalculated-ll)>tolerance:
        raise CheckpointFailure('Recomputed iteration300 likelihood disagrees')
    return dict(item,iteration=300,passed=True,observed_loglik=ll,recomputed_loglik=recalculated,
                likelihood_absolute_error=abs(recalculated-ll),tested_edge_constraint_error=error,
                spectral_radius=radius,optimizer_state_verified=True,A_verified=True,B_verified=True,Q_verified=True)


def import_checkpoints(root,cfg,digest):
    root=Path(root);manifest=root/'checkpoint_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()).get('all_four_passed'):
        old=json.loads(manifest.read_text())
        if old['configuration_digest']!=digest:
            raise CheckpointFailure('Imported checkpoint configuration changed')
        for record in old['checkpoints']:
            if unit(root,digest,'SEED_'+name(record['item'])) is None:
                raise CheckpointFailure('An imported iteration300 state is missing')
        return old
    rows=[];records=[]
    try:
        parent_digest=cfg['parent_digest'];bundle=unit(NROOT,parent_digest,'DATA')
        data,anchor=bundle['data'],bundle['anchor']
        if len(data['y'])!=1000 or data['A'].shape!=(5,20,20):
            raise CheckpointFailure('Dataset dimensions differ from frozen 38O')
        unit(root,digest,'DATA',lambda:bundle)
        for item in panel():
            source=NROOT/'checkpoints'/('CONT_'+name(item))/'model.pkl'
            pointer=source.with_suffix('.pkl.model.json')
            state=load_model(source,parent_digest)
            if state is None:
                raise CheckpointFailure('Missing iteration300: '+name(item))
            complete=unit(NROOT,parent_digest,'CONT_'+name(item))
            if complete is None:
                raise CheckpointFailure('Missing committed 38N result: '+name(item))
            rows.append(validate_state(item,state,complete['state'],data,anchor,parent_digest,cfg['checkpoint_likelihood_tolerance']))
            record=json.loads(pointer.read_text())
            records.append(dict(item=item,source_pointer=str(pointer),source_pointer_SHA256=file_hash(pointer),
                source_state=str(source.parent/record['state_file']),source_state_SHA256=record['state_SHA256'],
                iteration=300,source_digest=parent_digest))
            unit(root,digest,'SEED_'+name(item),lambda:dict(state=copy.deepcopy(state),item=item))
        # Reuse the saved complete-data summary, without recomputation.
        from src.stats.plik38_resume import unit as historical_unit
        mdigest=configuration_digest(json.loads((MROOT/'experiment_config.json').read_text()))
        complete=historical_unit(MROOT,mdigest,'PROFILE_370102r1_r000_MISSED_15_00_T1000_PRIMARY_L4')
        atomic_json(complete['summary'],root/'historical_complete_data_evidence.json')
    except Exception as error:
        atomic_csv(rows,root/'checkpoint_validation.csv')
        atomic_json(dict(all_four_passed=False,configuration_digest=digest,checkpoints=records,error=str(error)),manifest)
        if isinstance(error,CheckpointFailure):raise
        raise CheckpointFailure(str(error)) from error
    atomic_csv(rows,root/'checkpoint_validation.csv')
    result=dict(all_four_passed=len(rows)==4,configuration_digest=digest,checkpoints=records)
    atomic_json(result,manifest)
    atomic_json([dict(name='CONT_'+name(item),item=item,kind='CONTINUE',meta=item) for item in panel()],root/'work_manifest.json')
    return result
