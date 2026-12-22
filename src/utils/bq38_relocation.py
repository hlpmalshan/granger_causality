"""Audited 38A output relocation with unchanged scientific checkpoint bytes.

Keep the original experiment identity so artifacts need no reserialization or
digest rewriting. A separate, strict source manifest admits only this reviewed
operational patch. Numerical configuration and all other source hashes must
still match exactly on every resumed worker.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

FROZEN_DIGEST='c3c2ed4ea9b1ab140696b99cf5b7f6cd78b6458d94135ea779ec57bac27232e8'
LEGACY_ROOT=Path('results/experiment_38a_gpA_estimated_BQ')
DESTINATION_ROOT=Path(r'G:\Learning Materials\results\experiment_38a_gpA_estimated_BQ')
ALLOWED_CHANGES={
    'src/stats/bq38_support.py','src/utils/bq38_environment.py','src/utils/bq38_monitor.py',
    'src/utils/bq38_relocation.py','tests/test_bq38_relocation.py','docs/bq38_relocation.md'}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def config_digest(config):
    ignored={'workers','bootstrap_workers','lrvb_workers','results_directory'}
    protected={k:v for k,v in config.items() if k not in ignored}
    return hashlib.sha256(json.dumps(protected,sort_keys=True).encode()).hexdigest()


def source_changes(original,current):
    old,new=dict(original),dict(current)
    before,after=old.pop('implementation_hashes'),new.pop('implementation_hashes')
    if config_digest(original)!=FROZEN_DIGEST or old!=new:
        raise ValueError('38A relocation cannot change the frozen numerical configuration')
    changed={p for p in set(before)|set(after) if before.get(p)!=after.get(p)}
    if not changed or not changed.issubset(ALLOWED_CHANGES):
        raise ValueError('38A relocation includes unreviewed source changes: '+str(sorted(changed)))
    return {p:dict(before_SHA256=before.get(p),after_SHA256=after.get(p)) for p in sorted(changed)}


def compatible_configuration(current,root):
    root=Path(root)
    path=root/'operational_resume.json'
    if not path.exists():
        return current
    record=json.loads(path.read_text())
    original_path=root/'experiment_config.json'
    original=json.loads(original_path.read_text())
    changes=source_changes(original,current)
    if (record.get('schema')!=1 or not record.get('completed') or
        record.get('configuration_digest')!=FROZEN_DIGEST or
        record.get('frozen_config_SHA256')!=sha(original_path) or
        record.get('current_implementation_hashes')!=current['implementation_hashes'] or
        record.get('source_changes')!=changes):
        raise ValueError('38A operational source manifest mismatch; saved work preserved')
    return original


def inventory(root,locked_files=None):
    root=Path(root)
    locked_files=locked_files or {}
    rows=[]
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or path.is_junction():
            raise ValueError('Refusing relocation through a filesystem link: '+str(path))
        if path.is_file():
            relative=path.relative_to(root).as_posix()
            if relative in locked_files:
                rows.append(locked_files[relative])
            else:
                rows.append(dict(path=relative,size=path.stat().st_size,SHA256=sha(path)))
    return rows


def prepare(plan_path):
    from src.stats.bq38_support import _current_configuration,verify_noninterference
    from src.stats.oracle_boundary_support import exclusive_run
    from src.utils.gp_nonvar_io import atomic_json
    source,destination=LEGACY_ROOT.resolve(),DESTINATION_ROOT.resolve()
    if not source.is_dir() or source.is_symlink() or source.is_junction() or destination.exists():
        raise ValueError('Expected one existing source folder and an absent destination subfolder')
    if not destination.parent.is_dir() or destination.parent.is_symlink() or destination.parent.is_junction():
        raise ValueError('Destination parent must be the existing named results directory')
    if (source/'_COMPLETED.json').exists():
        raise ValueError('This resume adapter is only for the interrupted 38A run')
    current=_current_configuration()
    original=json.loads((source/'experiment_config.json').read_text())
    changes=source_changes(original,current)
    locks=[source/'_RUNNING.lock',*sorted((source/'checkpoints').glob('*_RUNNING.lock'))]
    # Windows byte-range locks also deny reads through a second handle in this
    # process. Read these unchanged one-byte coordination files before locking.
    locked_files={p.relative_to(source).as_posix():dict(path=p.relative_to(source).as_posix(),
        size=p.stat().st_size,SHA256=sha(p)) for p in locks}
    with ExitStack() as stack:
        for lock in locks:
            stack.enter_context(exclusive_run(lock))
        verify_noninterference(source)
        rows=inventory(source,locked_files)
    record=dict(schema=1,completed=False,configuration_digest=FROZEN_DIGEST,
        frozen_config_SHA256=sha(source/'experiment_config.json'),
        source_root=str(source),destination_root=str(destination),
        source_changes=changes,current_implementation_hashes=current['implementation_hashes'],
        numerical_configuration_unchanged=True,original_files=rows)
    atomic_json(record,plan_path)
    print(f'Prepared relocation of {len(rows)} files; all scientific settings remain frozen.')


def finalize(plan_path):
    from src.stats.bq38_support import _current_configuration,verify_noninterference
    from src.utils.gp_nonvar_io import atomic_json
    plan=json.loads(Path(plan_path).read_text())
    source,destination=Path(plan['source_root']),Path(plan['destination_root'])
    if (source!=LEGACY_ROOT.resolve() or destination!=DESTINATION_ROOT.resolve() or
        source.exists() or not destination.is_dir() or destination.is_symlink() or destination.is_junction()):
        raise ValueError('Folder move has not completed at the expected absolute paths')
    original=json.loads((destination/'experiment_config.json').read_text())
    current=_current_configuration()
    if source_changes(original,current)!=plan['source_changes'] or current['implementation_hashes']!=plan['current_implementation_hashes']:
        raise ValueError('Operational sources changed after relocation was prepared')
    if sha(destination/'experiment_config.json')!=plan['frozen_config_SHA256']:
        raise ValueError('Frozen experiment configuration changed during relocation')
    archive=destination/'relocation'
    backup=archive/'original_output_integrity.json'
    for row in plan['original_files']:
        path=destination/row['path']
        # Finalization is restartable if it stopped after rebasing this one
        # metadata file. Its original bytes are archived before replacement.
        if row['path']=='output_integrity.json' and backup.exists():
            path=backup
        if not path.resolve().is_relative_to(destination) or path.stat().st_size!=row['size'] or sha(path)!=row['SHA256']:
            raise ValueError('Moved file failed byte-for-byte verification: '+str(path))
    verify_noninterference(destination)
    record={**plan,'completed':True,'moved_files_verified':len(plan['original_files']),
        'scientific_artifact_and_checkpoint_bytes_unchanged':True}
    atomic_json(record,destination/'operational_resume.json')
    # Existing file hashes remain valid; change only the directory references.
    integrity_path=destination/'output_integrity.json'
    integrity=json.loads(integrity_path.read_text())
    archive.mkdir(exist_ok=True)
    if not backup.exists():
        backup.write_bytes(integrity_path.read_bytes())
    for row in integrity['files']:
        path=Path(row['path']).resolve()
        relative=path.relative_to(source) if path.is_relative_to(source) else path.relative_to(destination)
        row['path']=str(destination/relative)
        if sha(row['path'])!=row['SHA256']:
            raise ValueError('Relocated output hash mismatch: '+row['path'])
    atomic_json(integrity,integrity_path)
    if compatible_configuration(current,destination)!=original:
        raise ValueError('Relocated configuration did not validate')
    print(f'Relocation verified: {len(plan["original_files"])} files are byte-identical; original digest retained.')


def main():
    from src.utils.bq38_environment import configure
    configure()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','finalize'))
    parser.add_argument('--plan',type=Path,default=Path('.tmp_38a_relocation/move_plan.json'))
    args=parser.parse_args()
    (prepare if args.action=='prepare' else finalize)(args.plan)


if __name__=='__main__':
    main()
