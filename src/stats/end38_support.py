"""38S exact checkpoint imports and frozen endpoint-only design."""
from src.utils.end38_environment import configure,ROOT,PROOT,QROOT,RROOT,SROOT,PARENTS
configure()
import copy
import json
from pathlib import Path
import numpy as np
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.prof38_support import endpoint,name
from src.ssm.prof38_model import likelihood
from src.ssm.geom38_map import Layout,valid
from src.ssm.end38_continuation import CheckpointValidationFailure


def key(alpha):return 'ALPHA'+str(int(alpha))


def inventory(parent,content=False):
    result={}
    for p in parent.rglob('*'):
        if not p.is_file() or p.name=='_RUNNING.lock':continue
        stat=p.stat();record=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)
        if content:record['SHA256']=file_hash(p)
        result[str(p.relative_to(parent))]=record
    # The old 38S lock is also immutable; no process is launched there.
    if content and (parent/'_RUNNING.lock').exists():
        p=parent/'_RUNNING.lock';stat=p.stat()
        result[p.name]=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,SHA256=file_hash(p))
    return result


def snapshot(root):
    root=Path(root)
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_file_inventory.json'
    if not path.exists():
        atomic_json({label:inventory(parent,label=='38S_PREVIOUS') for label,parent in PARENTS.items()},path)
    verify_parents(root)


def verify_parents(root):
    saved=json.loads((Path(root)/'historical_file_inventory.json').read_text())
    for label,parent in PARENTS.items():
        actual=inventory(parent,label=='38S_PREVIOUS')
        if actual!=saved[label]:raise CheckpointValidationFailure(label+' historical inventory/metadata changed')
    manifest=Path(root)/'historical_state_manifest.json'
    if manifest.exists():
        for r in json.loads(manifest.read_text())['source_files']:
            if file_hash(r['path'])!=r['SHA256']:raise CheckpointValidationFailure('Historical input content changed')


def configuration(root):
    configure()
    import threadpoolctl
    if threadpoolctl.__version__!='3.6.0':raise ValueError('38S requires the historical threadpoolctl 3.6.0')
    parent=json.loads((SROOT/'experiment_config.json').read_text())
    own=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('end38_','test_end38_')) or p.name=='experiment_38s_aligned_endpoint_stationarity.py')]
    return dict(experiment='38S_aligned_endpoint_stationarity_rerun',case=endpoint(0.),alpha_values=[0.,1.],p=5,
        initial_reference='REF_IND',jitter='NO_JITTER',alpha0_budget=300,alpha1_budget=650,
        alpha0_policy='SAFEGUARDED_FULL_MAP_ANDERSON',alpha1_policy='SAFEGUARDED_FULL_MAP_ANDERSON',anderson_memory=3,numerical_failure_retry_memory=5,
        anderson_svd_rcond=1e-12,local_rate_window=20,extreme_slowdown_threshold=.9999,
        rate_seed='Alpha0 last 20 validated ordinary diagnostics from prior38S; alpha1 starts with no rate window',
        projected_sweeps='ceil(log(1e-8/r)/log(rho)); raw formula saved, reported additional sweeps bounded below at zero; diagnostic only',
        verification_sweeps=5,verification_rule='Qualifying ordinary step triggers five subsequent dedicated ordinary sweeps; failure resets streak and mode',
        reference_residual=1e-5,reference_block_change=1e-5,reference_loglik=1e-8,edge_tolerance=1e-12,spectral_radius_limit=.995,
        endpoint_tolerance=2.,replay_likelihood_tolerance=1e-8,diagnostic_replay_rtol=1e-8,diagnostic_replay_atol=1e-12,
        expected_alpha0=dict(observed_loglik=-50519.00515986718,fixed_point_residual=8.5138072955e-6,
            A_change=8.5726717164e-6,B_change=6.1638445083e-6,Q_change=2.5820851751e-6,relative_loglik_change=1.0782680788e-8,
            spectral_radius=.96380697398,Q_min=7.3395073940e-5,tested_edge_constraint_error=0.),
        expected_alpha1_aligned_loglik=-50525.6149163225,workers=1,inner_threads=1,
        limits=parent['limits'],aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        previous_S_digest=configuration_digest(parent),R_digest=parent['R_digest'],Q_digest=parent['Q_digest'],P_digest=parent['P_digest'],
        threadpoolctl_version='3.6.0',implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own}},
        dependency_hashes={**parent['dependency_hashes'],str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})


def initialize(root,cfg):
    root=Path(root);path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise CheckpointValidationFailure('38S frozen numerical/source configuration changed')
    atomic_json(cfg,path);digest=configuration_digest(cfg)
    atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes'],
        revision_notes='docs/end38_rerun_implementation.md',
        likelihood='Unchanged 38Q/38R REF_IND / NO_JITTER',map='Unchanged prof38_model.sweep via prof38_jobs.Context',
        continuation='end38_continuation: bounded Anderson for both endpoints, five dedicated ordinary verification sweeps',
        budget_accounting='New rerun counters only; ordinary attempts plus Anderson likelihood evaluations; pre-model rejections/LS failures recorded but uncharged',
        forbidden_analyses='No S0, other alpha, profiles, curvature, retention, compensation or eigenmode calculations'),root/'implementation_manifest.json')
    return digest


def source_checkpoint(root,relative,digest,paths):
    pointer=Path(root)/relative;state=load_model(pointer,digest)
    if state is None:raise CheckpointValidationFailure('Missing exact source checkpoint: '+str(pointer))
    manifest=pointer.with_suffix('.pkl.model.json');record=json.loads(manifest.read_text())
    paths.extend([manifest,pointer.parent/record['state_file']]);return state


def import_states(root,cfg,digest):
    root=Path(root);manifest=root/'historical_state_manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['configuration_digest']!=digest:raise CheckpointValidationFailure('Imported 38S digest changed')
        for item in ('DATA','FIXED_INITIAL','SEED_ALPHA0','SEED_ALPHA1'):
            if unit(root,digest,item) is None:raise CheckpointValidationFailure('Missing imported input '+item)
        return
    paths=[SROOT/'experiment_config.json',PROOT/'experiment_config.json',QROOT/'experiment_config.json']
    rows=[];active_alpha=0.
    try:
        bundle=unit(SROOT,cfg['previous_S_digest'],'DATA');initial=unit(SROOT,cfg['previous_S_digest'],'FIXED_INITIAL')
        data,anchor=bundle['data'],bundle['anchor']
        if data['A'].shape!=(5,20,20) or data['y'].shape!=(1000,40):raise ValueError('Frozen data dimensions changed')
        unit(root,digest,'DATA',lambda:bundle);unit(root,digest,'FIXED_INITIAL',lambda:initial)
        paths.extend([SROOT/'artifacts/DATA.pkl',SROOT/'artifacts/FIXED_INITIAL.pkl'])
        for alpha in (0.,1.):
            active_alpha=alpha;item=endpoint(alpha)
            if alpha==0.:
                source='38S';source_name='ALPHA0'
                state=source_checkpoint(SROOT,'checkpoints/ALPHA0/state.pkl',cfg['previous_S_digest'],paths)
                saved=unit(SROOT,cfg['previous_S_digest'],source_name)
                template=unit(SROOT,cfg['previous_S_digest'],'SEED_ALPHA0')['param']
                if state.identity['item']!=item or state.used!=100 or state.map_evaluations!=100 or state.proposals!=0 or not state.finished or state.stationary:
                    raise ValueError('Unexpected final 38S checkpoint identity/counter/status')
                paths.extend([SROOT/'artifacts/ALPHA0.pkl',SROOT/'artifacts/SEED_ALPHA0.pkl'])
                expected=cfg['expected_alpha0'];last=state.history_[-1]
                for k,value in expected.items():
                    actual=state.ll if k=='observed_loglik' else last[k]
                    if k=='observed_loglik':okay=abs(actual-value)<cfg['replay_likelihood_tolerance']
                    else:okay=np.isclose(actual,value,rtol=cfg['diagnostic_replay_rtol'],atol=cfg['diagnostic_replay_atol'])
                    if not okay:raise ValueError('Final 38S diagnostic differs from specification: '+k)
                expected_ll=state.ll
            else:
                source='38P';source_name='ACC_MISSED_a1000_S2_TRUTH'
                state=source_checkpoint(PROOT,'checkpoints/'+source_name+'/state.pkl',cfg['P_digest'],paths)
                saved=unit(PROOT,cfg['P_digest'],source_name);template=saved['param']
                expected_item={k:v for k,v in item.items() if k not in ('kind','level')};expected_item['edge_kind']='MISSED'
                if state.identity['item']!=expected_item or not state.finished or state.used!=250:raise ValueError('Final 38P alpha1 checkpoint identity/counter mismatch')
                convention=unit(QROOT,cfg['Q_digest'],'CONVENTIONS_38P_FINAL_a1')
                expected_ll=next(r['observed_loglik'] for r in convention['rows'] if r['initial_reference']=='REF_IND' and r['jitter']=='NO_JITTER' and r['available'])
                if abs(expected_ll-cfg['expected_alpha1_aligned_loglik'])>=1e-8:raise ValueError('38Q alpha1 reference differs from specification')
                paths.extend([PROOT/'artifacts'/(source_name+'.pkl'),QROOT/'artifacts/CONVENTIONS_38P_FINAL_a1.pkl'])
            layout=Layout(template,15,0);param=layout.unpack(state.x,template)
            fixed=anchor['A'][:,15,0]+alpha*(data['A'][:,15,0]-anchor['A'][:,15,0]);param['A'][:,15,0]=fixed
            if any(not np.array_equal(param[k],saved['param'][k]) for k in param):raise ValueError('Source checkpoint and committed parameters disagree')
            okay,metadata=valid(param,layout,fixed);ll=likelihood(data,param,initial)
            if not okay or abs(ll-expected_ll)>=1e-8:raise ValueError('Aligned source checkpoint replay failed')
            row=dict(alpha=alpha,start_label='S2_TRUTH',source_experiment=source,source_iteration_or_counter=state.used,
                source_history_length=len(state.history_),reference_loglik=expected_ll,replayed_loglik=ll,
                absolute_likelihood_error=abs(ll-expected_ll),status='VALIDATED',passed=True,**metadata)
            if alpha==0.:row.update({k:state.history_[-1][k] for k in cfg['expected_alpha0'] if k!='observed_loglik'})
            rows.append(row)
            rate_seed=[{k:r[k] for k in ('relative_loglik_change','fixed_point_residual')} for r in state.history_[-20:]] if alpha==0. else []
            unit(root,digest,'SEED_'+key(alpha),lambda:dict(item=item,param=param,observed_loglik=ll,provenance=row,
                source_state=copy.deepcopy(state),rate_seed=rate_seed))
        atomic_csv(rows,root/'checkpoint_validation.csv')
        atomic_json(dict(configuration_digest=digest,all_passed=True,source_files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),manifest)
    except (ValueError,KeyError,TypeError,OSError,StopIteration) as error:
        rows.append(dict(alpha=active_alpha,passed=False,status='CHECKPOINT_VALIDATION_FAILURE',reason=str(error)))
        atomic_csv(rows,root/'checkpoint_validation.csv')
        raise CheckpointValidationFailure(str(error)) from error
