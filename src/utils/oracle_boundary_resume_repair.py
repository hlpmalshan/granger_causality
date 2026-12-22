"""Audited metadata-only rekey for 37I's Windows live-status sharing-lock fix.

Scientific objects are compared by independent pickle serialization with only
the observation-container provenance hash removed. Original byte streams can
be reconstructed by reversing the recorded fixed-width header/hash patches;
full numerical arrays are never rewritten through numerical serialization.
"""
from src.utils.oracle_boundary_environment import configure
configure()
import hashlib
import json
import os
from pathlib import Path
import pickle
from src.stats.oracle_boundary_support import ROOT,configuration,configuration_digest,atomic_json,atomic_csv,file_hash,exclusive_run
from src.utils.gp_nonvar_io import _commit

OLD_DIGEST='d76324da4620747177d656aeb1750d0db60a929dcf8b6d5c41861ae615f61568'
ALLOWED_CHANGES={'src/stats/oracle_boundary_jobs.py','experiments/experiment_37i_oracle_dynamic_observability_boundary.py',
    'src/utils/oracle_boundary_monitor.py','src/utils/oracle_boundary_resume_repair.py','tests/test_oracle_boundary.py',
    'docs/experiment_37i_execution.md'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def replace_header(raw,old,new):
    at=raw.find(old.encode('ascii'))
    if len(old)!=64 or len(new)!=64 or not 0<=at<200:
        raise ValueError('Unexpected checkpoint header; migration refused')
    return raw[:at]+new.encode('ascii')+raw[at+64:],at


def migrate_bytes(raw,old,new,observation_hash_map):
    before=pickle.loads(raw)
    if set(before)!={'configuration_digest','value'} or before['configuration_digest']!=old:
        raise ValueError('Unexpected checkpoint envelope')
    changed,position=replace_header(raw,old,new)
    expected=before['value']
    patches=[{'offset':position,'before':old,'after':new,'field':'configuration_digest'}]
    if isinstance(expected,dict) and 'observation_data_SHA256' in expected:
        original=expected['observation_data_SHA256']
        replacement=observation_hash_map[original]
        if changed.count(original.encode('ascii'))!=1:
            raise ValueError('Ambiguous observation provenance hash')
        at=changed.find(original.encode('ascii'))
        changed=changed[:at]+replacement.encode('ascii')+changed[at+64:]
        expected={**expected,'observation_data_SHA256':replacement}
        patches.append({'offset':at,'before':original,'after':replacement,'field':'observation_data_SHA256'})
    after=pickle.loads(changed)
    if after['configuration_digest']!=new or pickle.dumps(after['value'],protocol=5)!=pickle.dumps(expected,protocol=5):
        raise ValueError('Migration changed a scientific object')
    original_value=before['value']
    after_value=after['value']
    if isinstance(original_value,dict) and 'observation_data_SHA256' in original_value:
        original_value={k:v for k,v in original_value.items() if k!='observation_data_SHA256'}
        after_value={k:v for k,v in after_value.items() if k!='observation_data_SHA256'}
    numeric_before=pickle.dumps(original_value,protocol=5)
    if numeric_before!=pickle.dumps(after_value,protocol=5):
        raise ValueError('Scientific payload bytes changed')
    reconstructed=changed
    for patch in reversed(patches):
        at=patch['offset']
        reconstructed=reconstructed[:at]+patch['before'].encode('ascii')+reconstructed[at+64:]
    if reconstructed!=raw:
        raise ValueError('Original checkpoint is not exactly reconstructable')
    return changed,patches,sha(numeric_before)


def repair(root):
    root=Path(root).resolve()
    if (root/'_COMPLETED.json').exists():
        raise ValueError('Completed experiments cannot use this repair')
    cfg_path=root/'experiment_config.json'
    new=configuration()
    new_digest=configuration_digest(new)
    directory=root/'repairs'/(OLD_DIGEST[:12]+'_to_'+new_digest[:12])
    directory.mkdir(parents=True,exist_ok=True)
    original=directory/'original_experiment_config.json'
    if not original.exists():
        original.write_bytes(cfg_path.read_bytes())
    old=json.loads(original.read_text())
    a,b=dict(old),dict(new)
    ah,bh=a.pop('implementation_hashes'),b.pop('implementation_hashes')
    changed={p for p in set(ah)|set(bh) if ah.get(p)!=bh.get(p)}
    if configuration_digest(old)!=OLD_DIGEST or a!=b or not changed.issubset(ALLOWED_CHANGES):
        raise ValueError('Repair would alter numerical settings or unrelated source files')
    import_only={
        'src/stats/oracle_boundary_jobs.py':(
            b'from src.utils.pipeline_resource_monitor import process_final_snapshot\nfrom src.utils.oracle_boundary_monitor import OracleResourceMonitor as PipelineResourceMonitor',
            b'from src.utils.pipeline_resource_monitor import PipelineResourceMonitor,process_final_snapshot'),
        'experiments/experiment_37i_oracle_dynamic_observability_boundary.py':(
            b'from src.utils.oracle_boundary_monitor import OracleResourceMonitor as PipelineResourceMonitor',
            b'from src.utils.pipeline_resource_monitor import PipelineResourceMonitor')}
    for path,(replacement,original_import) in import_only.items():
        raw=Path(path).read_bytes()
        if raw.count(replacement)!=1 or sha(raw.replace(replacement,original_import))!=ah[path]:
            raise ValueError('The reviewed solver/coordinator change is not import-only')
    if json.loads(cfg_path.read_text()) not in (old,new):
        raise ValueError('Current experiment configuration is unrecognized')
    audit_path=directory/'repair_audit.json'
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else None
    paths=sorted((root/'artifacts').glob('*.pkl'))
    if audit is None:
        mapping={}
        for path in paths:
            raw=path.read_bytes()
            if sha(raw)!=json.loads(path.with_suffix('.sha256.json').read_text())['SHA256']:
                raise ValueError('Artifact checksum failed before migration')
            if path.stem.endswith('_observations'):
                mapping[sha(raw)]=sha(replace_header(raw,OLD_DIGEST,new_digest)[0])
        plan=[]
        for path in paths:
            raw=path.read_bytes()
            migrated,patches,payload_sha=migrate_bytes(raw,OLD_DIGEST,new_digest,mapping)
            plan.append({'path':str(path.relative_to(root)),'before_SHA256':sha(raw),'after_SHA256':sha(migrated),
                'scientific_payload_SHA256':payload_sha,'fixed_width_patches':patches,'size_bytes':len(raw)})
        audit={'completed':False,'reason':'Windows live-status reader briefly denied atomic replacement; retry adapter only',
            'old_configuration_digest':OLD_DIGEST,'new_configuration_digest':new_digest,
            'changed_source_paths':sorted(changed),'numerical_configuration_unchanged':True,
            'scientific_objects_byte_identical':True,'original_checkpoints_exactly_reconstructable':True,'artifacts':plan}
        atomic_json(audit,audit_path)
    for record in audit['artifacts']:
        path=root/record['path']
        if not path.resolve().is_relative_to(root/'artifacts') or path.is_symlink():
            raise ValueError('Repair target escaped the artifact directory')
        raw=path.read_bytes()
        current=sha(raw)
        if current==record['before_SHA256']:
            for patch in record['fixed_width_patches']:
                at=patch['offset']
                if raw[at:at+64]!=patch['before'].encode('ascii'):
                    raise ValueError('Planned metadata patch no longer matches')
                raw=raw[:at]+patch['after'].encode('ascii')+raw[at+64:]
            if sha(raw)!=record['after_SHA256']:
                raise ValueError('Migrated artifact does not match the audited plan')
            temporary=path.with_suffix('.repair.tmp')
            with temporary.open('wb') as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            _commit(temporary,path)
        elif current!=record['after_SHA256']:
            raise ValueError('Artifact changed beyond the audited metadata patches')
        atomic_json({'SHA256':record['after_SHA256']},path.with_suffix('.sha256.json'))
    backups=directory/'original_metadata'
    for path in sorted((root/'logs').glob('*.json')):
        value=json.loads(path.read_text())
        if value.get('configuration_digest')==OLD_DIGEST:
            backup=backups/path.name
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
            value['configuration_digest']=new_digest
            atomic_json(value,path)
    manifest=root/'source_manifest.csv'
    if manifest.exists() and not (directory/'original_source_manifest.csv').exists():
        (directory/'original_source_manifest.csv').write_bytes(manifest.read_bytes())
    atomic_json(new,cfg_path)
    atomic_csv([{'path':p,'SHA256':h} for p,h in new['implementation_hashes'].items()],manifest)
    audit['completed']=True
    atomic_json(audit,audit_path)
    atomic_json({'primary_status':'READY_TO_RESUME_AFTER_LOGGING_REPAIR','repair_audit':str(audit_path),
        'completed_scientific_units_preserved':len(audit['artifacts'])},root/'progress_status.json')
    return audit


if __name__=='__main__':
    with exclusive_run(ROOT/'_RUNNING.lock'):
        audit=repair(ROOT)
    print(f"37I logging-only repair complete; {len(audit['artifacts'])} immutable scientific payloads preserved.")
