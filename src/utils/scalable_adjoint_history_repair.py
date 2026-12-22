"""Audited legacy 36C history proof and 36EC-C repair checkpoint import."""
import gc
import json
from pathlib import Path
import numpy as np
from src.ssm.meg_leadfield_assets import file_hash
from src.utils.edge_uq_experiment_support import (
    atomic_json,checkpoint_load,checkpoint_save,configuration_digest,initialize_directory)


def runtime_continuity(runtime, final_iteration, legacy_prefix_verified=False):
    """Infer omitted extension bounds ONLY after an exact archived-prefix proof.

    The protected 36C continuation loop uses min(previous+50, total_cap).
    Legacy extension records omit both bounds. Explicit bounds, when present,
    must agree, and a terminal partial chunk cannot be followed by another.
    """
    if not runtime or runtime[0].get('operation')!='synthetic_meg_initial_fit': return False
    cursor=min(50,final_iteration)
    for index,entry in enumerate(runtime[1:],1):
        operation=entry.get('operation')
        if cursor>=final_iteration: return False
        if operation=='synthetic_meg_fit_continuation':
            if entry.get('starting_iteration')!=cursor: return False
            end=entry.get('iteration_cap')
            if end is None or end!=min(cursor+50,600): return False
        elif operation=='single_budget_extension':
            if not legacy_prefix_verified: return False
            if entry.get('original_limit')!=600 or entry.get('continuation_limit')!=1200 or cursor<600:
                return False
            if 'starting_iteration' in entry and entry['starting_iteration']!=cursor: return False
            end=min(cursor+50,1200)
            if 'iteration_cap' in entry and entry['iteration_cap']!=end: return False
        else: return False
        cursor=min(end,final_iteration)
        if cursor==final_iteration and index!=len(runtime)-1: return False
    return cursor==final_iteration


def legacy_prefix_proof(n,source,continued):
    """Exact first-600 history equality plus hash-pinned 36C import lineage."""
    if not any(r.get('operation')=='single_budget_extension' for r in continued['runtime']):
        return dict(required=False,verified=False,reason='No legacy extension records')
    config_path=Path(source['base_path']).parents[2]/'experiment_config.json'
    config=json.loads(config_path.read_text())
    if configuration_digest(config)!=source['base_digest']:
        raise ValueError('Historical continuation configuration digest mismatch')
    lineage=config['continuation_lineage']
    if (n not in lineage['resumed_network_ids'] or lineage['resume_after_iteration']!=600 or
        lineage['total_cap']!=1200 or not lineage['scientific_tolerances_unchanged']):
        raise ValueError('Unexpected 36C continuation lineage')
    relative=Path(f'checkpoints/synthetic_meg_R0_{n}/base.pkl')
    original_path=Path(lineage['source_directory'])/relative
    expected=next(r['sha256'] for r in lineage['imported_checkpoints'] if Path(r['path'])==relative)
    if file_hash(original_path)!=expected: raise ValueError('Original iteration-600 checkpoint hash mismatch')
    original=checkpoint_load(original_path,lineage['source_configuration_digest'])
    old,new=original['model'],continued['model']
    names=('A_mean_history_','B_matrices_history_','Q_history_','alpha_mean_history_',
           'rescaling_history_','Q_candidate_history_','spectral_radius_before_rescaling_history_')
    matches={name:len(getattr(old,name))==600 and len(getattr(new,name))>=600 and
        np.array_equal(np.asarray(getattr(old,name)),np.asarray(getattr(new,name)[:600]),equal_nan=True) for name in names}
    controls=('na','nb','n_states','a0','b0','diagonal_prior_precision','posterior_jitter',
        'Q_shrinkage_rho','Q_update_damping','Q_floor_mode','Q_floor_value','estimate_B','estimate_Q',
        'effective_B_ridge','Q_update_mode','include_A_posterior_uncertainty_in_Q')
    same_controls=all(getattr(old,k)==getattr(new,k) for k in controls)
    same_matrices=np.array_equal(old.C,new.C) and np.array_equal(old.R,new.R)
    old_runtime=original['runtime']
    same_log=continued['runtime'][:len(old_runtime)]==old_runtime
    qualified=bool(old.n_iter_==600 and not old.converged_ and all(matches.values()) and
        same_controls and same_matrices and same_log)
    result=dict(required=True,verified=qualified,original_checkpoint=str(original_path),
        original_checkpoint_sha256=expected,prefix_iterations=600,prefix_histories=matches,
        controls_unchanged=same_controls,C_R_unchanged=same_matrices,original_runtime_prefix_equal=same_log,
        continuation_chunk_size=50,inference_basis='hash-pinned original prefix and protected in-place 50-iteration continuation loop')
    del original,old;gc.collect()
    return result


def validate_repair_configuration(old,new):
    allowed={'results_directory','implementation_hashes','history_audit_repair','protected_inputs'}
    changed=[k for k in set(old)|set(new) if k not in allowed and old.get(k)!=new.get(k)]
    if changed: raise ValueError('Scientific configuration changed during repair: '+str(changed))
    if 'history_audit_repair' not in new: raise ValueError('Missing explicit repair provenance')
    if any(new['protected_inputs'].get(k)!=v for k,v in old['protected_inputs'].items()):
        raise ValueError('Original protected inputs changed')
    source_root=Path(old['results_directory']).resolve()
    for path in new['protected_inputs'].keys()-old['protected_inputs'].keys():
        if not Path(path).resolve().is_relative_to(source_root):
            raise ValueError('Repair protection added a file outside the stopped experiment')


def operator_digest(config,digest,n,strategy,scales,eta_hash,m=0,k=0):
    return configuration_digest(dict(configuration_digest=digest,network=n,strategy=strategy,
        eta_hash=eta_hash,scales=np.asarray(scales).tolist(),m=m,k=k))


def migrate(source,target,implementation_hashes):
    """Copy/rebind only independently valid EQ_POLY work; never edit source."""
    from src.stats import adjoint_workflow as historical
    from src.stats import scalable_adjoint_workflow as workflow
    source,target=Path(source),Path(target)
    for path in [source/'RUNNING.lock',*source.glob('worker_*.lock')]:
        if path.exists() and historical.process_alive(json.loads(path.read_text())['pid']):
            raise RuntimeError('Cannot import an active source run')
    old=json.loads((source/'experiment_config.json').read_text());old_digest=configuration_digest(old)
    stop=json.loads((source/'_STOPPED_FOR_HISTORY_REPAIR.json').read_text())
    if stop['configuration_digest']!=old_digest: raise ValueError('Stopped source digest mismatch')
    # The original implementation snapshot proves exactly which code produced the saved work.
    snapshot=source/'history_repair_source_snapshot'
    for path,expected in old['implementation_hashes'].items():
        if file_hash(snapshot/path)!=expected: raise ValueError('Original implementation snapshot mismatch: '+path)
    for name,expected in stop['checkpoints'].items():
        if file_hash(source/'checkpoints'/name)!=expected: raise ValueError('Stopped checkpoint changed: '+name)
    science_exceptions={'src/stats/scalable_adjoint_workflow.py','experiments/experiment_36ec_c_scalable_adjoint_solver.py'}
    for path,expected in old['implementation_hashes'].items():
        if Path(path).as_posix() not in science_exceptions and file_hash(path)!=expected:
            raise ValueError('Numerical solver/preconditioner/report implementation changed: '+path)
    config={**old,'results_directory':str(target),'implementation_hashes':implementation_hashes,
        'history_audit_repair':dict(source_directory=str(source),source_configuration_digest=old_digest,
            stopped_manifest_sha256=file_hash(source/'_STOPPED_FOR_HISTORY_REPAIR.json'),
            repair='hash-pinned legacy continuation prefix proof; parent-owned terminal progress',
            numerical_solver_changed=False,invalidated_history_networks=[360101,360102])}
    protected=[source/'experiment_config.json',source/'_STOPPED_FOR_HISTORY_REPAIR.json',
        *list((source/'checkpoints').glob('*.pkl')),*[p for p in snapshot.rglob('*') if p.is_file()]]
    config['protected_inputs']={**old['protected_inputs'],**historical.fingerprints(protected)}
    validate_repair_configuration(old,config)
    root,digest=initialize_directory(config)
    records=[]; repaired_histories={}
    old_prepared={n:checkpoint_load(source/f'checkpoints/prepared_{n}.pkl',old_digest) for n in (360100,360101,360102)}
    for path in sorted((source/'checkpoints').glob('*.pkl')):
        name=path.name; value=checkpoint_load(path,old_digest);destination=root/'checkpoints'/name
        action='copy_valid_completed_work'
        if name in ('history_360101.pkl','history_360102.pkl'):
            n=int(path.stem.split('_')[1])
            value=checkpoint_load(destination,digest)
            if value is None:
                value=workflow.history_audit(n,workflow.bundle(n,old))
                if not value['audit']['qualified']:
                    raise ValueError(f'Network {n}: archive did not establish qualified legacy continuation')
                checkpoint_save(value,destination,digest)
            repaired_histories[n]=value
            records.append(dict(checkpoint=name,action='reaudited_legacy_history_from_hash_pinned_original_prefix',
                source_sha256=file_hash(path),target_sha256=file_hash(destination)));continue
        if name in ('prepared_360101.pkl','prepared_360102.pkl'):
            n=int(path.stem.split('_')[1]);a=repaired_histories[n]['audit']
            value={**value,'diagnostic_seconds':value['diagnostic_seconds']+a['history_loading_seconds']+a['secant_construction_seconds']}
            destination=root/'checkpoints'/name.replace('prepared_','preparation_prior_')
            action='reuse_valid_operator_scaling_and_dual_checks_add_missing_secants'
        elif name.startswith('screen_') or name.startswith('sensitiv') or name=='solve_method.pkl':
            records.append(dict(checkpoint=name,action='invalidate_history_dependent_selection',source_sha256=file_hash(path)));continue
        elif name.startswith('rhs_'):
            if not name.startswith('rhs_EQ_POLY_'): raise ValueError('Repair import only permits unchanged EQ_POLY RHS')
            _,_,_,n,i,j,lag=path.stem.split('_');n=int(n)
            eta_hash=file_hash(historical.SOURCE/f'artifacts/input_{n}.pkl')
            scales=old_prepared[n]['D']
            expected=operator_digest(old,old_digest,n,'EQ_POLY',scales,eta_hash)
            if value['operator_digest']!=expected: raise ValueError('Saved RHS operator identity mismatch')
            value={**value,'operator_digest':operator_digest(config,digest,n,'EQ_POLY',scales,eta_hash)}
            action='rebind_configuration_provenance_only_preserve_iterate_and_counters'
        elif name.startswith(('recycle_','preconditioner_')):
            raise ValueError('This repair must precede multisecant/recycling work')
        if not destination.exists(): checkpoint_save(value,destination,digest)
        else: checkpoint_load(destination,digest)
        records.append(dict(checkpoint=name,target=str(destination.relative_to(root)),action=action,
            source_sha256=file_hash(path),target_sha256=file_hash(destination)))
    atomic_json(dict(status='ready',source_configuration_digest=old_digest,configuration_digest=digest,
        scientific_configuration_unchanged=True,completed_RHS_reused=True,records=records),root/'history_repair_import_manifest.json')
    (root/'history_audit_repair.md').write_text(
        '# 36EC-C audited history repair\n\n'
        'The source run was stopped at a GMRES restart boundary. Its checkpoint files and implementation '
        'snapshot are immutable inputs. Saved EQ_POLY solutions, partial iterates, counters, cache-build '
        'records and the 360100 secant validation are imported without numerical changes. '
        'Only the configuration-provenance hash on RHS states changes, after validating the original '
        'operator/state/scaling/preconditioner identity.\n\n'
        'Legacy 36C continuation log entries lack start/end iteration fields. Acceptance now requires '
        'hash-pinned original iteration-600 checkpoints, exact first-600 history equality, identical '
        'controls/C/R/runtime prefix and the protected in-place 50-step continuation loop. '
        'The late 40 secants for 360101 and 360102 still require exact-JVP validation. '
        'Already validated operator/scaling/dual probes are reused. All new audit and validation cost is charged.\n\n'
        'Seeds, states, operators, solver algorithms, tolerances, candidate sets and decision thresholds '
        'are unchanged. Foreground progress now polls atomic progress files while hidden workers compute. '
        'Resume with --resume-history-repair; use that same flag with --status or --request-stop.\n',encoding='utf8')
    return config
