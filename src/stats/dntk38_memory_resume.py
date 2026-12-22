"""Execution-only memory revision with immutable, multi-generation reuse."""
import json
import pickle
import shutil
from pathlib import Path

from src.stats.gp_moment_meg_support import file_hash, filesystem_path
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json

SNAPSHOT = 'memory_resume_snapshot.json'
KIND = 'BOUNDED_COORDINATOR_MEMORY_V4'
CHANGED = {
    'src/stats/dntk38_workflow.py', 'src/stats/dntk38_resume.py',
    'src/stats/dntk38_validation.py',
}


def snapshot(root):
    root = Path(root)
    if (root / SNAPSHOT).exists():
        return json.loads((root / SNAPSHOT).read_text())
    config = json.loads((root / 'experiment_config.json').read_text())
    digest = configuration_digest(config)
    archive = root / 'revisions' / ('memory_' + digest[:12])
    (archive / 'sources').mkdir(parents=True, exist_ok=True)
    for name, sha in config['implementation_hashes'].items():
        if file_hash(name) != sha:
            raise ValueError('Archive stopped implementation before editing: ' + name)
        if Path(name).name.startswith(('dntk38_', 'test_dntk38_')) or Path(name).name == 'experiment_38k_frozen_posterior_dantzig.py':
            shutil.copy2(name, archive / 'sources' / Path(name).name)
    for name in ('experiment_config.json', 'implementation_validation.json',
                 'implementation_manifest.json', 'kkt_resume_authorization.json',
                 'terminal_status.json', 'progress_status.json', 'resource_samples.csv'):
        shutil.copy2(root / name, archive / name)
    artifacts = {}
    for path in sorted((root / 'artifacts').glob('*.pkl')):
        sha = file_hash(path)
        if json.loads(path.with_suffix('.sha256.json').read_text())['SHA256'] != sha:
            raise ValueError('Saved artifact checksum failed: ' + path.name)
        with filesystem_path(path).open('rb') as stream:
            payload = pickle.load(stream)
        artifacts[path.stem] = dict(SHA256=sha, digest=payload['configuration_digest'])
        del payload
    checkpoints = {}
    prior_auth = json.loads((archive / 'kkt_resume_authorization.json').read_text())
    prior_snapshot = json.loads((root / prior_auth['snapshot_file']).read_text())
    for folder in sorted((root / 'checkpoints').glob('RW_*')):
        pointers = list(folder.glob('*.model.json'))
        if not pointers:
            continue
        # The stopped current revision takes precedence over older pointers.
        current = folder / ('resume_' + digest[:12] + '.pkl.model.json')
        previous = prior_snapshot['checkpoints'].get(folder.name, {})
        fallback = folder / (previous.get('logical_name', 'path.pkl') + '.model.json')
        pointer = current if current.exists() else fallback
        if not pointer.exists():
            raise ValueError('Missing current/original path pointer: ' + str(folder))
        record = json.loads(pointer.read_text())
        if file_hash(folder / record['state_file']) != record['state_SHA256']:
            raise ValueError('Saved path checksum failed: ' + folder.name)
        checkpoints[folder.name] = dict(pointer_SHA256=file_hash(pointer),
            state_file=record['state_file'], state_SHA256=record['state_SHA256'],
            logical_name=pointer.name.removesuffix('.model.json'), digest=record['configuration_digest'])
    compressed = {}
    for path in (root / 'artifacts').glob('*.npz.json'):
        record = json.loads(path.read_text())
        if file_hash(path.parent / record['file']) != record['SHA256']:
            raise ValueError('Saved posterior checksum failed: ' + path.name)
        compressed[path.name] = dict(pointer_SHA256=file_hash(path), **record)
    clocks = {p.name: file_hash(p) for p in (root / 'logs').glob('*_clock.json')}
    count = lambda prefix: sum(name.startswith(prefix) for name in artifacts)
    result = dict(legacy_digest=digest, archive=str(archive), artifacts=artifacts,
        checkpoints=checkpoints, compressed=compressed, clocks=clocks,
        completed_posteriors=count('POST_'), completed_comparisons=count('FIT_'),
        completed_estimates=5 * count('FIT_'), old_config_SHA256=file_hash(archive / 'experiment_config.json'))
    if result['completed_posteriors'] != 54 or result['completed_comparisons'] != 25:
        raise ValueError('Expected the stopped 54 posterior / 25 comparison state')
    atomic_json(result, root / SNAPSHOT)
    return result


def revision(root):
    path = Path(root) / SNAPSHOT
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return dict(kind=KIND, legacy_digest=data['legacy_digest'], snapshot_SHA256=file_hash(path))


def authorize(root, config, digest):
    from src.stats.dntk38_resume import AUTHORIZATION, _legacy
    root = Path(root)
    data = json.loads((root / SNAPSHOT).read_text())
    archive = Path(data['archive'])
    if file_hash(archive / 'experiment_config.json') != data['old_config_SHA256']:
        raise ValueError('Stopped memory-revision configuration archive changed')
    old = json.loads((archive / 'experiment_config.json').read_text())
    ignored = {'implementation_hashes', 'execution_revision'}
    if {k: v for k, v in old.items() if k not in ignored} != {k: v for k, v in config.items() if k not in ignored}:
        raise ValueError('Memory revision must preserve all numerical/scientific/resource settings')
    for name, sha in old['implementation_hashes'].items():
        if name not in CHANGED and config['implementation_hashes'].get(name) != sha:
            raise ValueError('Non-execution source changed: ' + name)
    for name in set(config['implementation_hashes']) - set(old['implementation_hashes']):
        if Path(name).name not in ('dntk38_memory_resume.py', 'test_dntk38_memory.py'):
            raise ValueError('Unexpected new source in memory revision: ' + name)
    for name, record in data['artifacts'].items():
        if file_hash(root / 'artifacts' / (name + '.pkl')) != record['SHA256']:
            raise ValueError('Completed artifact changed: ' + name)
    for name, record in data['checkpoints'].items():
        folder = root / 'checkpoints' / name
        if file_hash(folder / (record['logical_name'] + '.model.json')) != record['pointer_SHA256'] or file_hash(folder / record['state_file']) != record['state_SHA256']:
            raise ValueError('Original path checkpoint changed: ' + name)
    result = dict(new_digest=digest, legacy_digest=data['legacy_digest'], snapshot_file=SNAPSHOT,
        snapshot_SHA256=file_hash(root / SNAPSHOT), completed_posteriors_preserved=data['completed_posteriors'],
        completed_comparisons_preserved=data['completed_comparisons'], completed_estimates_preserved=data['completed_estimates'],
        legacy_bytes_preserved=True, authorized_change='Bounded pending jobs; discard committed payloads before reporting; no scientific/resource-rule changes')
    path = root / AUTHORIZATION
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get('snapshot_file') == SNAPSHOT and previous != result:
            raise ValueError('Memory revision already frozen under a different implementation')
    atomic_json(result, path)
    _legacy.cache_clear()
    return result


def validate_saved(root, config, digest):
    """Validate legacy reuse without any posterior, estimate or path solve."""
    from src.utils.dntk38_io import unit, path_cache
    from src.utils.gp_nonvar_model_checkpoint import load_model
    root = Path(root)
    data = json.loads((root / SNAPSHOT).read_text())
    authorize(root, config, digest)
    for name in data['artifacts']:
        value = unit(root, digest, name)
        if value is None:
            raise ValueError('Saved artifact not reused: ' + name)
        del value
    for name, record in data['checkpoints'].items():
        folder = filesystem_path(root) / 'checkpoints' / name
        saved = load_model(folder / record['logical_name'], record['digest'])
        if saved is None:
            raise ValueError('Saved path state not reused: ' + name)
        cache = path_cache(root, digest, name, saved.identity)
        for token in saved.values:
            cache(float.fromhex(token), lambda: (_ for _ in ()).throw(AssertionError('Accepted path point recomputed')))
        del cache, saved
    result = dict(passed=True, configuration_digest=digest,
        completed_posteriors_preserved=data['completed_posteriors'],
        completed_comparisons_preserved=data['completed_comparisons'],
        completed_estimates_preserved=data['completed_estimates'],
        saved_artifacts_checked=len(data['artifacts']), saved_path_states_checked=len(data['checkpoints']),
        posterior_smoother_calls=0, completed_estimates_recomputed=0,
        solver_or_scientific_changes=False, memory_safety_gates_changed=False)
    atomic_json(result, root / 'memory_resume_validation.json')
    return result
