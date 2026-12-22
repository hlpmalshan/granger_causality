"""Execution revision layered over the unchanged 38M numerical identity."""
import json
import shutil
from pathlib import Path

from src.stats.gp_moment_meg_support import file_hash, filesystem_path
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json

SNAPSHOT = 'priority_preservation_snapshot.json'
ALLOWED = {'experiments/experiment_38m_profiled_edge_likelihood.py',
           'src/stats/plik38_worker.py'}


def snapshot(root):
    """Called once, after shutdown and before changing the two dispatchers."""
    from src.stats.oracle_boundary_support import exclusive_run
    root = filesystem_path(root)
    with exclusive_run(root / '_RUNNING.lock'):
        return _snapshot(root)


def _snapshot(root):
    root = filesystem_path(root)
    if (root / SNAPSHOT).exists():
        return json.loads((root / SNAPSHOT).read_text())
    cfg = json.loads((root / 'experiment_config.json').read_text())
    for name, sha in cfg['implementation_hashes'].items():
        if file_hash(name) != sha:
            raise ValueError('Snapshot requires the original stopped sources: ' + name)
    archive = root / 'revisions' / 'decision_first_v1'
    archive.mkdir(parents=True, exist_ok=True)
    for name in cfg['implementation_hashes']:
        if Path(name).name.startswith(('plik38_', 'test_plik38_')) or name in ALLOWED:
            target = archive / 'sources' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(filesystem_path(name), target)
    for source in root.iterdir():
        if source.is_file() and source.name != '_RUNNING.lock':
            shutil.copy2(source, archive / source.name)
    for folder in ('checkpoints', 'logs', '_cache/logs'):
        shutil.copytree(root / folder, archive / folder, dirs_exist_ok=True)
    artifacts = {}
    for p in (root / 'artifacts').glob('*.pkl'):
        sha = file_hash(p)
        sidecar = p.with_suffix('.sha256.json')
        if json.loads(sidecar.read_text())['SHA256'] != sha:
            raise ValueError('Saved artifact checksum mismatch: ' + p.name)
        artifacts[p.stem] = dict(SHA256=sha, sidecar_SHA256=file_hash(sidecar))
    checkpoints = {str(p.relative_to(root)): file_hash(p)
                   for p in (root / 'checkpoints').rglob('*') if p.is_file()}
    work = json.loads((root / 'work_manifest.json').read_text())
    result = dict(archive=str(archive), numerical_digest=configuration_digest(cfg),
                  original_config_SHA256=file_hash(root / 'experiment_config.json'),
                  artifacts=artifacts, checkpoints=checkpoints,
                  completed_work_units=sum(j['name'] in artifacts for j in work),
                  original_work_manifest_SHA256=file_hash(root / 'work_manifest.json'),
                  shutdown=json.loads((root / 'terminal_status.json').read_text()))
    atomic_json(result, root / SNAPSHOT)
    return result


def preserved(root, check_live_checkpoints=True):
    root = filesystem_path(root)
    record = json.loads((root / SNAPSHOT).read_text())
    if file_hash(root / 'experiment_config.json') != record['original_config_SHA256']:
        raise ValueError('Original numerical configuration changed')
    for name, hashes in record['artifacts'].items():
        path = root / 'artifacts' / (name + '.pkl')
        if file_hash(path) != hashes['SHA256'] or file_hash(path.with_suffix('.sha256.json')) != hashes['sidecar_SHA256']:
            raise ValueError('Preserved completed output changed: ' + name)
    archive = filesystem_path(record['archive'])
    for name, sha in record['checkpoints'].items():
        if file_hash(archive / name) != sha:
            raise ValueError('Archived checkpoint changed: ' + name)
        if check_live_checkpoints and file_hash(root / name) != sha:
            raise ValueError('Priority mode modified deferred L1 checkpoint: ' + name)
    return record


def execution_config(root):
    """Keep old result/checkpoint digest; independently pin new scheduler code.

    This is deliberately not a numerical-configuration migration. Only the
    driver and worker dispatch may change; the optimizer, moments, likelihood,
    original profiles, historical dependencies and every tolerance stay pinned.
    """
    root = filesystem_path(root)
    record = preserved(root, check_live_checkpoints=False)
    cfg = json.loads((root / 'experiment_config.json').read_text())
    if configuration_digest(cfg) != record['numerical_digest']:
        raise ValueError('Numerical identity mismatch')
    for name, key in (('frozen_panels.json', 'frozen_panels_SHA256'),
                      ('historical_input_hashes.json', 'historical_manifest_SHA256')):
        if key in cfg and file_hash(root / name) != cfg[key]:
            raise ValueError('Frozen scientific input/panel changed: ' + name)
    if 'original_work_manifest_SHA256' in record and file_hash(root/'work_manifest.json') != record['original_work_manifest_SHA256']:
        raise ValueError('Original work manifest changed')
    hashes = dict(cfg['implementation_hashes'])
    for name, sha in hashes.items():
        if name not in ALLOWED and file_hash(name) != sha:
            raise ValueError('Unapproved scientific source change: ' + name)
    files = [Path(n) for n in ALLOWED]
    files += list(Path('src/stats').glob('priority38m_*.py'))
    files += list(Path('tests').glob('test_priority38m_*.py'))
    for p in files:
        hashes[p.as_posix()] = file_hash(p)
    execution = dict(strategy='DECISION_FIRST_GATED_PROFILE',
                     numerical_digest=record['numerical_digest'],
                     preservation_snapshot_SHA256=file_hash(root / SNAPSHOT),
                     implementation_hashes=hashes)
    digest = configuration_digest(execution)
    path = root / 'priority_implementation_manifest.json'
    value = dict(execution, execution_digest=digest)
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('Priority implementation changed after freezing; review a new execution revision')
    atomic_json(value, path)
    return dict(cfg, implementation_hashes=hashes), record['numerical_digest'], digest


def verify_execution(cfg):
    for name, sha in {**cfg['implementation_hashes'], **cfg['dependency_hashes']}.items():
        if file_hash(name) != sha:
            raise ValueError('Frozen execution implementation changed: ' + name)
