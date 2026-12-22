"""38P frozen configuration and read-only 38M/N/O lineage."""
from src.utils.geom38_environment import configure,ROOT,OROOT,PARENTS
configure()
import copy
import json
from pathlib import Path
import numpy as np
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.long38_support import panel,name
from src.ssm.plik38_likelihood import innovations,B
from src.ssm.geom38_map import Layout,valid


def verify_parents(root):
    hashes=json.loads((Path(root)/'historical_hashes.json').read_text())
    for label,parent in PARENTS.items():
        actual={str(p.relative_to(parent)) for p in parent.rglob('*') if p.is_file() and p.name!='_RUNNING.lock'}
        if actual!=set(hashes[label]):raise ValueError(label+' historical inventory changed')
        for rel,sha in hashes[label].items():
            if file_hash(parent/rel)!=sha:raise ValueError(label+' historical file changed: '+rel)


def snapshot(root):
    root=Path(root)
    for folder in ('artifacts','checkpoints','plots','logs','resources','_cache/logs','_cache/resources'):(root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_hashes.json'
    if not path.exists():
        if not (OROOT/'_COMPLETED.json').exists():raise ValueError('38O must be complete')
        atomic_json({label:{str(p.relative_to(parent)):file_hash(p) for p in parent.rglob('*')
            if p.is_file() and p.name!='_RUNNING.lock'} for label,parent in PARENTS.items()},path)
    verify_parents(root)


def configuration(root):
    old=json.loads((OROOT/'experiment_config.json').read_text())
    own=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
         if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('geom38_','test_geom38_')) or p.name=='experiment_38p_em_missing_information_geometry.py')]
    return dict(experiment='38P_EM_missing_information_geometry',panel=panel(),parent_digest=configuration_digest(old),
        acceleration_budget=250,anderson_memory=3,numerical_failure_retry_memory=5,verification_sweeps=5,
        reference_residual=1e-5,reference_block_change=1e-5,reference_loglik=1e-8,
        direction_seed=3801600,jvp_steps=[1e-3,3e-4,1e-4,3e-5],jvp_error=1e-4,fd_agreement=1e-3,
        eigen_residual=1e-5,krylov_products=500,gmres_error=1e-6,alpha_steps=[1e-3,3e-3,1e-2],
        curvature_steps=[.005,.01,.02],curvature_agreement=.10,spot_gain_fraction=.05,spot_sweeps=20,
        endpoint_tolerance=2.,strong_information_loss=.1,moderate_information_loss=.3,near_unit=.99,extreme_near_unit=.999,overlap=.5,
        strong_complete_curvature_min=1.,workers=1,inner_threads=1,limits=old['limits'],aggregate_RAM_limit_bytes=old['aggregate_RAM_limit_bytes'],
        identity_applicability='EM_MISSING_INFORMATION_IDENTITY_NOT_EXACTLY_APPLICABLE',
        identity_reason='Observed t0 distribution depends on Theta/Q but M-step uses t=1..T-1 only; historical innovation jitter also precludes an exact identity claim.',
        scaling='Physical A/Theta/diagQ canonical coordinates; Theta is the nonredundant historical TRF coordinate. Block scales use physical A/B/diagQ norms divided by sqrt(free block dimension).',
        basin_gate='S2 nonstationarity OR abs(endpoint difference)<=2 OR either gain>2 OR at least two validated abs(lambda)>=.99 modes',
        precedence='invalid reference; invalid JVP; stationary multiple basins; full mechanism only with applicable identity; optimization primary; weak profile without alignment; slow mode without major loss; mixed; inconclusive',
        historical_hashes_SHA256=file_hash(Path(root)/'historical_hashes.json'),
        implementation_hashes={**old['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own}},dependency_hashes=old['dependency_hashes'])


def initialize(root,cfg):
    root=Path(root);path=root/'experiment_config.json';digest=configuration_digest(cfg)
    if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('38P frozen configuration/source changed; saved results preserved')
    atomic_json(cfg,path);atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes'],
        map='src.ssm.geom38_map.sweep: historical expectation/propose, unchanged safeguard',
        tangent='Analytic current block Kalman/RTS, q20 moments, conditional joint regression, diagonal Q',
        missing_information_identity=cfg['identity_applicability'],reason=cfg['identity_reason']),root/'implementation_manifest.json')
    return digest


def import_states(root,cfg,digest):
    root=Path(root);manifest=root/'historical_state_manifest.json'
    if manifest.exists():
        record=json.loads(manifest.read_text())
        if record.get('all_passed') and record['configuration_digest']==digest:
            for item in panel():
                if unit(root,digest,'SEED_'+name(item)) is None:raise ValueError('38P imported historical state is missing')
            if unit(root,digest,'COMPLETE_LOCAL') is None:raise ValueError('38P complete-data curvature validation artifact is missing')
            return record
    old=cfg['parent_digest'];bundle=unit(OROOT,old,'DATA');data=bundle['data'];anchor=bundle['anchor'];rows=[];records=[]
    unit(root,digest,'DATA',lambda:bundle)
    for item in panel():
        path=OROOT/'checkpoints'/('CONT_'+name(item))/'model.pkl';state=load_model(path,old)
        saved=unit(OROOT,old,'CONT_'+name(item))
        if state is None or saved is None or len(state.history_)!=1600:raise ValueError('ITER1600_CHECKPOINT_VALIDATION_FAILURE: '+name(item))
        identity=state.identity
        if identity.get('item')!=item or identity.get('numerical_digest')!=old:raise ValueError('Historical state identity mismatch')
        committed=saved['state']
        for field in ('observed_loglik','best_ll','consecutive','converged','finished','status'):
            if getattr(state,field)!=getattr(committed,field):raise ValueError('Historical optimizer state disagreement: '+field)
        for k in ('A','Theta','Q'):
            if not np.array_equal(state.param[k],committed.param[k]):raise ValueError('Historical parameter disagreement')
        if state.history_!=committed.history_ or state.observed_loglik!=state.history_[-1]['observed_loglik']:raise ValueError('Historical likelihood history mismatch')
        if not np.array_equal(B(state.param),B(committed.param)):raise ValueError('Historical physical B disagreement')
        fixed=anchor['A'][:,15,0]+item['alpha']*(data['A'][:,15,0]-anchor['A'][:,15,0])
        layout=Layout(state.param,15,0);okay,record=valid(state.param,layout,fixed);ll=innovations(data,state.param)
        if not okay or abs(ll-state.observed_loglik)>1e-8:raise ValueError('Historical stability/constraint/likelihood validation failed')
        rows.append(dict(item,iteration=1600,passed=True,observed_loglik=state.observed_loglik,recomputed_loglik=ll,
                         likelihood_error=abs(ll-state.observed_loglik),**record))
        pointer=path.with_suffix('.pkl.model.json');records.append(dict(item=item,pointer=str(pointer),pointer_SHA256=file_hash(pointer),record=json.loads(pointer.read_text())))
        unit(root,digest,'SEED_'+name(item),lambda:dict(item=item,state=copy.deepcopy(state)))
    if len(data['y'])!=1000 or data['A'].shape!=(5,20,20):raise ValueError('Historical data dimensions changed')
    atomic_json(layout.record(),root/'coordinate_layout.json');atomic_csv(rows,root/'historical_state_validation.csv')
    atomic_json(json.loads((OROOT/'historical_complete_data_evidence.json').read_text()),root/'historical_complete_data_evidence.json')
    from src.stats.geom38_profile import complete_curvature
    unit(root,digest,'COMPLETE_LOCAL',lambda:[complete_curvature(data,15,0,anchor['A'],alpha) for alpha in (0.,1.)])
    result=dict(all_passed=True,configuration_digest=digest,states=records);atomic_json(result,manifest)
    return result
