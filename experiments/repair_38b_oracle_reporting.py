"""One narrowly checked metadata migration for the unfinished oracle-row fix.

No estimator module/settings may differ. Archive every original before changing
only checkpoint-envelope digests/checksums. Serialized scientific values must be
bitwise identical after migration. Historical input files are never rewritten.
"""
from src.utils.trfb38_environment import configure
configure()
import hashlib
import json
import pickle
from pathlib import Path
import shutil
from src.stats.trfb38_support import configuration
from src.stats.trfb38_inventory import verify_history
from src.utils.trfb38_environment import ROOT
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.gp_nonvar_io import checkpoint_save
from src.stats.gp_moment_meg_support import file_hash
from src.stats.oracle_boundary_support import exclusive_run


def payload_hash(value):
    return hashlib.sha256(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()


def main():
    with exclusive_run(ROOT/'_RUNNING.lock'):
        old = json.loads((ROOT/'experiment_config.json').read_text())
        new = configuration(ROOT)
        original, replacement = configuration_digest(old), configuration_digest(new)
        if original == replacement:
            print('No migration needed'); return
        if (ROOT/'_COMPLETED.json').exists():
            raise ValueError('Refusing to change a completed experiment')
        if {k:v for k,v in old.items() if k != 'implementation_hashes'} != {k:v for k,v in new.items() if k != 'implementation_hashes'}:
            raise ValueError('Numerical/scientific configuration changed; reporting-only migration forbidden')
        changes = {p for p in set(old['implementation_hashes']) | set(new['implementation_hashes'])
                   if old['implementation_hashes'].get(p) != new['implementation_hashes'].get(p)}
        allowed = {'src/stats/trfb38_metrics.py', 'src/stats/trfb38_worker.py', 'tests/test_trfb38_pipeline.py'}
        if not changes <= allowed:
            raise ValueError('Unexpected code changes: '+str(changes-allowed))
        archive = ROOT/'_repairs'/('oracle_'+original[:8])
        archive.mkdir(parents=True, exist_ok=True)
        saved, values = [], []
        def backup(path):
            record = dict(path=str(path.relative_to(ROOT)), SHA256=file_hash(path), file=f'{len(saved):04d}.bin')
            shutil.copyfile(path, archive/record['file']); saved.append(record)
            atomic_json(saved, archive/'original_files.json')
        pkl_paths = sorted(ROOT.rglob('*.pkl'))
        for path in pkl_paths:
            with path.open('rb') as stream:
                envelope = pickle.load(stream)
            if not isinstance(envelope, dict) or envelope.get('configuration_digest') != original:
                continue
            expected = payload_hash(envelope['value'])
            backup(path)
            checkpoint_save(envelope['value'], path, replacement)
            with path.open('rb') as stream:
                migrated = pickle.load(stream)
            if payload_hash(migrated['value']) != expected:
                raise AssertionError('Scientific checkpoint value changed: '+str(path))
            values.append(dict(path=str(path.relative_to(ROOT)), unchanged_payload_SHA256=expected))
        # Refresh sidecars/pointers only after all scientific payloads have been verified.
        for path in sorted(ROOT.rglob('*.json')):
            if archive in path.parents or 'draft_configs' in path.parts:
                continue
            value = json.loads(path.read_text())
            if not isinstance(value, dict):
                continue
            changed = False
            if value.get('configuration_digest') == original:
                value['configuration_digest'] = replacement; changed = True
            if path.name.endswith('.model.json') and value.get('configuration_digest') == replacement:
                value['state_SHA256'] = file_hash(path.parent/value['state_file']); changed = True
            if path.name.endswith('.sha256.json'):
                scientific = path.with_name(path.name.removesuffix('.sha256.json')+'.pkl')
                if scientific.exists() and value.get('SHA256') != file_hash(scientific):
                    value['SHA256'] = file_hash(scientific); changed = True
            if changed:
                backup(path); atomic_json(value, path)
        for path, value in ((ROOT/'experiment_config.json', new),
                (ROOT/'implementation_manifest.json', dict(configuration_digest=replacement, files=new['implementation_hashes']))):
            backup(path); atomic_json(value, path)
        atomic_json(dict(reason='Oracle duplicate-iteration metric assembly fix; oracle screening stats centered at final Theta',
            old_digest=original, new_digest=replacement, changed_sources=sorted(changes),
            numerical_settings_unchanged=True, estimator_sources_unchanged=True,
            payloads=values, original_files=saved), archive/'migration.json')
        verify_history(ROOT)
        print(f'Reporting-only migration complete: {len(values)} unchanged payloads; originals retained in {archive}')


if __name__ == '__main__':
    main()
