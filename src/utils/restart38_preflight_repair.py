"""Audited pre-production metadata migration after the resource-retry bug fix.

No production checkpoints or scientific fits may exist. Only unchanged solver
validation/benchmark control payloads can be retained under the new source manifest.
"""
from src.utils.restart38_environment import configure
configure()
import json
from pathlib import Path
from src.utils.restart38_environment import ROOT
from src.stats.restart38_support import configuration,verify_parents
from src.stats.gp_moment_meg_support import file_hash
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_io import atomic_json
from src.utils.opt38_io import atomic_copy
from src.utils.restart38_io import unit
from src.stats.oracle_boundary_support import exclusive_run

ALLOWED_CHANGES={'src/stats/restart38_parallel.py','src/stats/restart38_reporting.py',
    'experiments/experiment_38a_r_optimized_restart.py','tests/test_restart38_execution.py',
    'src/utils/restart38_preflight_repair.py','src/utils/restart38_paging.py',
    'src/stats/restart38_execution.py','src/stats/restart38_support.py','docs/restart38_execution.md'}
CONTROL_ARTIFACTS={'solver_validation','solver_benchmark','parallelism_benchmark'}


def migrate(root=ROOT):
    root=Path(root)
    with exclusive_run(root/'_RUNNING.lock'):
        old=json.loads((root/'experiment_config.json').read_text())
        new=configuration()
        if old==new:
            return dict(status='ALREADY_CURRENT')
        if (root/'_COMPLETED.json').exists() or any((root/'checkpoints').iterdir()):
            raise ValueError('Preflight repair refuses completed runs or production checkpoints')
        names={p.stem for p in (root/'artifacts').glob('*.pkl')}
        if not names.issubset(CONTROL_ARTIFACTS):
            raise ValueError('Preflight repair refuses scientific production artifacts')
        operational={'implementation_hashes','resource_safety'}
        if {k:v for k,v in old.items() if k not in operational}!={k:v for k,v in new.items() if k not in operational}:
            raise ValueError('Preflight repair refuses numerical/configuration changes')
        changed={p for p in set(old['implementation_hashes'])|set(new['implementation_hashes'])
            if old['implementation_hashes'].get(p)!=new['implementation_hashes'].get(p)}
        if not changed.issubset(ALLOWED_CHANGES):
            raise ValueError('Unexpected source changes: '+str(sorted(changed)))
        old_digest,new_digest=configuration_digest(old),configuration_digest(new)
        revision=root/'setup_revisions'/old_digest[:16]
        values={name:unit(root,old_digest,name) for name in names}
        verify_parents(root)
        # Copy the complete top-level evidence and control payloads before
        # replacing any metadata. Parent directories are never written.
        evidence=[p for p in root.iterdir() if p.is_file() and p.suffix in ('.json','.csv','.md')]
        evidence.extend(p for p in (root/'artifacts').iterdir() if p.is_file())
        for path in evidence:
            atomic_copy(path,revision/path.relative_to(root))
        ledger=dict(reason='Pre-production execution repair; scientific configuration and solver arithmetic remain frozen',
            old_configuration_digest=old_digest,new_configuration_digest=new_digest,
            changed_sources=sorted(changed),numerical_sources_unchanged=True,production_started=False,
            resource_safety_before=old.get('resource_safety'),resource_safety_after=new.get('resource_safety'),
            preserved_validation_controls=['solver_validation','solver_benchmark'],
            old_evidence=[dict(path=str(revision/p.relative_to(root)),SHA256=file_hash(p)) for p in evidence])
        atomic_json(ledger,revision/'migration.json')
        # Every deletion is a named control payload inside this experiment's
        # artifact directory; its verified archive has already been committed.
        for name in names:
            path=root/'artifacts'/(name+'.pkl')
            for item in (path,path.with_suffix('.sha256.json')):
                if item.resolve().parent!=(root/'artifacts').resolve():
                    raise ValueError('Refusing control cleanup outside the artifact directory')
                item.unlink()
        for name in ('solver_validation','solver_benchmark'):
            if values.get(name) is not None:
                unit(root,new_digest,name,lambda name=name:values[name])
        atomic_json(ledger,root/'setup_migration.json')
        atomic_json(new,root/'experiment_config.json')
        return ledger


if __name__=='__main__':
    result=migrate()
    print('38A-R pre-production repair: '+result.get('status','VALIDATION_PRESERVED_RESOURCE_BENCHMARK_RETRY_ENABLED'))
