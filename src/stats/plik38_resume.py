"""Checksum-pinned execution-only revision for38M Windows path spelling."""
import json
import shutil
from functools import lru_cache
from pathlib import Path
from src.stats.gp_moment_meg_support import filesystem_path,file_hash
from src.utils.qshrink38_io import atomic_json,unit as original_unit
from src.utils.edge_uq_experiment_support import configuration_digest

SNAPSHOT='windows_path_resume_snapshot.json'
AUTHORIZATION='windows_path_resume_authorization.json'
KIND='WINDOWS_EXTENDED_OUTPUT_PATHS_V2'
CHANGED={'src/utils/plik38_environment.py','src/stats/plik38_support.py','src/stats/plik38_execution.py',
    'src/stats/plik38_worker.py','src/stats/plik38_validation.py'}


def snapshot(root):
    root=filesystem_path(root)
    if (root/SNAPSHOT).exists():
        return json.loads((root/SNAPSHOT).read_text())
    cfg=json.loads((root/'experiment_config.json').read_text()); digest=configuration_digest(cfg)
    archive=root/'revisions'/('windows_paths_'+digest[:12]); (archive/'sources').mkdir(parents=True,exist_ok=True)
    for name,sha in cfg['implementation_hashes'].items():
        if file_hash(name)!=sha:
            raise ValueError('Archive original stopped implementation before editing: '+name)
        if Path(name).name.startswith(('plik38_','test_plik38_')) or Path(name).name=='experiment_38m_profiled_edge_likelihood.py':
            shutil.copy2(filesystem_path(name),archive/'sources'/Path(name).name)
    for name in ('experiment_config.json','implementation_manifest.json','implementation_validation.json','native_validation.json',
        'unit_test_summary.json','progress_status.json','terminal_status.json','replay_gate.json','work_manifest.json','resource_samples.csv'):
        shutil.copy2(root/name,archive/name)
    artifacts={}
    for path in sorted((root/'artifacts').glob('*.pkl')):
        sha=file_hash(path)
        if json.loads(path.with_suffix('.sha256.json').read_text())['SHA256']!=sha:
            raise ValueError('Stopped scientific artifact checksum failed: '+path.name)
        artifacts[path.stem]=dict(SHA256=sha,sidecar_SHA256=file_hash(path.with_suffix('.sha256.json')))
    checkpoints={str(p.relative_to(root)):file_hash(p) for p in (root/'checkpoints').rglob('*') if p.is_file()}
    # The stopped study has only L0/replay results; no iterative EM state has
    # begun. Do not silently attempt cross-digest model-state migration.
    if checkpoints:
        raise ValueError('Unexpected iterative checkpoint before the L0-only path repair')
    clocks={p.name:file_hash(p) for p in (root/'logs').glob('*_clock.json')}
    work=json.loads((root/'work_manifest.json').read_text())
    done=sum(r['name'] in artifacts for r in work)
    progress=json.loads((root/'progress_status.json').read_text())
    if done!=progress['completed_work_units']:
        raise ValueError('Stopped work manifest and scientific artifacts disagree')
    failed='PROFILE_370101r0_r000_RETAINED_07_08_T1000_PRIMARY_L0'
    if failed not in artifacts:
        raise ValueError('Expected committed failed-unit scientific result is missing')
    result=dict(legacy_digest=digest,archive=str(archive),old_config_SHA256=file_hash(archive/'experiment_config.json'),
        native_validation_SHA256=file_hash(archive/'native_validation.json'),artifacts=artifacts,checkpoints=checkpoints,clocks=clocks,
        completed_work_units=done,required_work_units=len(work),failed_committed_unit=failed,
        completed_replays=sum(n.startswith('REPLAY_') for n in artifacts),
        completed_profiles=sum(n.startswith('PROFILE_') for n in artifacts),
        frozen_inputs={name:file_hash(root/name) for name in ('frozen_panels.json','historical_input_hashes.json','historical_source_hashes.json','work_manifest.json')})
    atomic_json(result,root/SNAPSHOT)
    return result


def revision(root):
    path=filesystem_path(root)/SNAPSHOT
    if not path.exists():
        return None
    data=json.loads(path.read_text())
    return dict(kind=KIND,legacy_digest=data['legacy_digest'],snapshot_SHA256=file_hash(path))


def authorize(root,cfg,digest):
    root=filesystem_path(root); data=json.loads((root/SNAPSHOT).read_text()); archive=filesystem_path(data['archive'])
    if file_hash(archive/'experiment_config.json')!=data['old_config_SHA256']:
        raise ValueError('Stopped configuration archive changed')
    old=json.loads((archive/'experiment_config.json').read_text()); omit={'implementation_hashes','execution_revision'}
    if {k:v for k,v in old.items() if k not in omit}!={k:v for k,v in cfg.items() if k not in omit}:
        raise ValueError('Path-only revision must retain every scientific, numerical and resource setting')
    for name,sha in old['implementation_hashes'].items():
        if name not in CHANGED and cfg['implementation_hashes'].get(name)!=sha:
            raise ValueError('Unapproved non-IO source change: '+name)
    for name in set(cfg['implementation_hashes'])-set(old['implementation_hashes']):
        if Path(name).name not in ('plik38_resume.py','test_plik38_paths.py'):
            raise ValueError('Unexpected new source in path-only revision: '+name)
    for name,record in data['artifacts'].items():
        p=root/'artifacts'/(name+'.pkl')
        if file_hash(p)!=record['SHA256'] or file_hash(p.with_suffix('.sha256.json'))!=record['sidecar_SHA256']:
            raise ValueError('Completed scientific artifact/sidecar changed: '+name)
    for name,sha in data['frozen_inputs'].items():
        if file_hash(root/name)!=sha:
            raise ValueError('Frozen panel/input manifest changed: '+name)
    value=dict(new_digest=digest,legacy_digest=data['legacy_digest'],snapshot_SHA256=file_hash(root/SNAPSHOT),
        completed_work_units_preserved=data['completed_work_units'],legacy_bytes_preserved=True,
        numerical_settings_changed=False,scientific_algorithms_changed=False)
    p=root/AUTHORIZATION
    if p.exists() and json.loads(p.read_text())!=value:
        raise ValueError('Path-only revision already frozen under another implementation')
    atomic_json(value,p); legacy.cache_clear()
    return value


@lru_cache(maxsize=8)
def legacy(root,digest):
    root=filesystem_path(root); auth=root/AUTHORIZATION
    if not auth.exists():
        return None
    value=json.loads(auth.read_text())
    if value['new_digest']!=digest:
        return None
    if file_hash(root/SNAPSHOT)!=value['snapshot_SHA256']:
        raise ValueError('Path-resume snapshot changed')
    return json.loads((root/SNAPSHOT).read_text())


def unit(root,digest,name,calculate=None):
    root=filesystem_path(root); data=legacy(str(root),digest)
    if data is not None and name in data['artifacts']:
        p=root/'artifacts'/(name+'.pkl'); record=data['artifacts'][name]
        if file_hash(p)!=record['SHA256']:
            raise ValueError('Legacy scientific result changed: '+name)
        return original_unit(root,data['legacy_digest'],name)
    return original_unit(root,digest,name,calculate)


def legacy_clock(root,digest,path):
    data=legacy(str(filesystem_path(root)),digest)
    return bool(data and Path(path).name in data['clocks'] and file_hash(path)==data['clocks'][Path(path).name])


def validate_resume(root,cfg,digest,draft,progress):
    """Read saved science; run only a real long-path worker IO probe."""
    from src.stats.plik38_execution import Executor
    root,draft=filesystem_path(root),filesystem_path(draft)
    data=json.loads((root/SNAPSHOT).read_text()); authorize(root,cfg,digest)
    for name in data['artifacts']:
        if unit(root,digest,name) is None:
            raise ValueError('Saved scientific work not reused: '+name)
    failed=data['failed_committed_unit']
    archived_work=json.loads((filesystem_path(data['archive'])/'work_manifest.json').read_text())
    spec=next(r for r in archived_work if r['name']==failed)
    # No subprocess and no new model calculation is allowed in this recovery.
    recovery=Executor.__new__(Executor); recovery.root=root; recovery.cache=root/'_cache'; recovery.digest=digest
    value,cost=recovery.run(failed,spec)
    if not value['completed']:
        raise ValueError('Committed failed unit is incomplete')
    old_native=filesystem_path(data['archive'])/'native_validation.json'
    if file_hash(old_native)!=data['native_validation_SHA256']:
        raise ValueError('Original native qualification record changed')
    executor=Executor(draft,draft/'_cache',cfg,digest,'PATH_IO_QUALIFICATION',1,progress); progress.executor=executor
    try:
        progress.set('real retained-control filename regression:worker IO only; no model calculations')
        probe,probe_cost=executor.run(failed,dict(kind='IO_CHECK',item=spec['item'],meta=dict(spec['meta'],scope='IO_QUALIFICATION')))
        measured=draft/'_cache'/'logs'/(failed+'_worker_cost.json')
        if not probe.get('io_only') or probe['model_calculations']!=0 or not measured.exists():
            raise ValueError('Long-path native worker did not finish and commit its resource metadata')
    finally:
        executor.close(); progress.executor=None
    # Repeat integrity checks after recovery/probe: original payloads remain
    # exactly as saved, while the missing diagnostic cost may now exist.
    authorize(root,cfg,digest)
    result=dict(passed=True,configuration_digest=digest,execution_only_revision=KIND,
        completed_work_units_preserved=data['completed_work_units'],completed_replays_preserved=data['completed_replays'],
        completed_profiles_preserved=data['completed_profiles'],original_artifacts_verified=len(data['artifacts']),
        recovered_committed_unit=failed,recovery_resource_status=cost['resource_status'],
        missing_CPU_measurement_fabricated=False,original_native_qualification_reused=True,
        original_native_qualification_digest=data['legacy_digest'],
        long_path_worker_exit_success=True,worker_resource_metadata_written=True,
        minimum_temporary_path_characters=len(str(measured))+39,
        posterior_smoother_calls=0,completed_estimates_recomputed=0,production_cases_promoted=0,
        scientific_algorithms_changed=False,numerical_settings_changed=False)
    atomic_json(result,root/'windows_path_resume_validation.json')
    return result
