"""Audited loader-only 38A-OPT repair retaining immutable numerical files."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

ORIGINAL_DIGEST='e3065e7cee8a4a6cb8f4a2168018da30bff9c3b3c65514b7bed3b5dc02a0caa7'
ALLOWED_CHANGES={'src/stats/opt38_support.py','src/stats/opt38_jobs.py','src/stats/opt38_workflow.py',
    'src/utils/opt38_resume_repair.py','tests/test_opt38_workflow.py','tests/test_opt38_parent_fits.py',
    'docs/opt38_resume_repair.md'}


def source_changes(original,current):
    from src.utils.edge_uq_experiment_support import configuration_digest
    before,after=dict(original),dict(current)
    old_hashes,new_hashes=before.pop('implementation_hashes'),after.pop('implementation_hashes')
    if configuration_digest(original)!=ORIGINAL_DIGEST or before!=after:
        raise ValueError('38A-OPT repair cannot change scientific, optimization, or execution settings')
    changed={p for p in set(old_hashes)|set(new_hashes) if old_hashes.get(p)!=new_hashes.get(p)}
    if not changed or not changed.issubset(ALLOWED_CHANGES):
        raise ValueError('38A-OPT repair includes unreviewed source changes: '+str(sorted(changed)))
    return {p:dict(before_SHA256=old_hashes.get(p),after_SHA256=new_hashes.get(p)) for p in sorted(changed)}


def verify_loader_only_patch(original):
    """Reversing just the loader replacements must recover the old sources."""
    jobs=Path('src/stats/opt38_jobs.py').read_bytes()
    jobs=jobs.replace(b'ALPHA_THRESHOLDS,parent_fit',b'ALPHA_THRESHOLDS')
    jobs=jobs.replace(b"parent_fit(spec['warm_parent'])",b"parent_unit(spec['warm_parent'])")
    workflow=Path('src/stats/opt38_workflow.py').read_bytes()
    workflow=workflow.replace(b'hard_model,parent_unit,parent_fit,',b'hard_model,parent_unit,')
    workflow=workflow.replace(b'parent_fit(',b'parent_unit(')
    for path,raw in (('src/stats/opt38_jobs.py',jobs),('src/stats/opt38_workflow.py',workflow)):
        if hashlib.sha256(raw).hexdigest()!=original['implementation_hashes'][path]:
            raise ValueError('Repair changed more than the reviewed historical-fit loading calls: '+path)
    return True


def compatible_configuration(current,root):
    from src.stats.gp_moment_meg_support import file_hash
    root=Path(root)
    path=root/'operational_resume.json'
    if not path.exists():
        return current
    record=json.loads(path.read_text())
    original_path=root/'experiment_config.json'
    original=json.loads(original_path.read_text())
    changes=source_changes(original,current)
    if (record.get('schema')!=1 or not record.get('completed') or
        record.get('configuration_digest')!=ORIGINAL_DIGEST or
        record.get('frozen_config_SHA256')!=file_hash(original_path) or
        record.get('current_implementation_hashes')!=current['implementation_hashes'] or
        record.get('source_changes')!=changes):
        raise ValueError('38A-OPT loader repair manifest mismatch; saved work preserved')
    verify_loader_only_patch(original)
    return original


def protected_inventory(root):
    from src.stats.gp_moment_meg_support import file_hash
    root=Path(root)
    paths=[p for folder in ('artifacts','checkpoints') for p in (root/folder).glob('*')
        if p.is_file() and p.suffix in ('.pkl','.json')]
    return {p.relative_to(root).as_posix():dict(SHA256=file_hash(p),size=p.stat().st_size) for p in sorted(paths)}


def install(root):
    from src.stats.opt38_support import _current_configuration,parent_fit,noninterference
    from src.utils.opt38_environment import CACHE_ROOT
    from src.utils.gp_nonvar_io import atomic_json
    from src.stats.gp_moment_meg_support import file_hash
    from src.stats.oracle_boundary_support import exclusive_run
    root=Path(root)
    if (root/'_COMPLETED.json').exists():
        raise ValueError('The interrupted-run repair cannot modify a completed pilot')
    original=json.loads((root/'experiment_config.json').read_text())
    current=_current_configuration()
    changes=source_changes(original,current)
    verify_loader_only_patch(original)
    with ExitStack() as stack:
        stack.enter_context(exclusive_run(root/'_RUNNING.lock'))
        local=CACHE_ROOT/ORIGINAL_DIGEST[:16]/'checkpoints'
        for lock in sorted(local.glob('*_RUNNING.lock')):
            stack.enter_context(exclusive_run(lock))
        before=protected_inventory(root)
        if not before:
            raise ValueError('Expected preserved 38A-OPT artifacts/checkpoints')
        checked=[]
        for code,methods in (('C10',('IND-DENSE','IND-HARD-REFIT','G2_TDC_025')),
            ('C01',('IND-DENSE','IND-HARD-REFIT'))):
            for method in methods:
                name=f'primary_{code}_370106_0_{method}_fit'
                fit=parent_fit(name)
                checked.append(dict(name=name,iteration=fit['model'].n_iter_,all_saved_fields_exact=True))
        noninterference(root)
        after=protected_inventory(root)
        if before!=after:
            raise ValueError('A numerical artifact changed while preparing the loader repair')
        status=json.loads((root/'terminal_status.json').read_text())
        record=dict(schema=1,completed=True,configuration_digest=ORIGINAL_DIGEST,
            frozen_config_SHA256=file_hash(root/'experiment_config.json'),
            reason='38A point-fit arrays are joined to verified saved model checkpoints for warm starts and reference evaluation',
            source_changes=changes,current_implementation_hashes=current['implementation_hashes'],
            numerical_and_execution_configuration_unchanged=True,numerical_file_bytes_unchanged=True,
            protected_numerical_files=before,completed_jobs_preserved=status['completed_jobs'],
            verified_parent_fits=checked,job_and_workflow_changes_verified_loader_only=True)
        atomic_json(record,root/'operational_resume.json')
        if compatible_configuration(current,root)!=original:
            raise ValueError('Repaired source/configuration did not validate')
    print(f'38A-OPT loader repair installed; {len(before)} numerical files unchanged; '
        f'{len(status["completed_jobs"])} completed jobs preserved.')


def main():
    from src.utils.opt38_environment import configure,RESULTS_ROOT
    configure()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=RESULTS_ROOT)
    args=parser.parse_args()
    install(args.root)


if __name__=='__main__':
    main()
