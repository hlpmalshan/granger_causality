"""Strict immutable artifacts and local/durable complete-iteration checkpoints."""
import json
from pathlib import Path
import shutil
from src.utils.gp_nonvar_io import atomic_json,checkpoint_save,checkpoint_load
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model
from src.stats.gp_moment_meg_support import file_hash


def artifact(root,digest,name,calculate=None):
    path=Path(root)/'artifacts'/(name+'.pkl')
    check=path.with_suffix('.sha256.json')
    if path.exists():
        if not check.exists() or file_hash(path)!=json.loads(check.read_text())['SHA256']:
            raise ValueError('38A-OPT artifact integrity failed: '+str(path))
        return checkpoint_load(path,digest)
    if calculate is None:
        return None
    value=calculate()
    checkpoint_save(value,path,digest)
    atomic_json({'SHA256':file_hash(path)},check)
    return value


def atomic_copy(source,destination):
    source,destination=Path(source),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.name+'.copy.tmp')
    shutil.copyfile(source,temporary)
    if file_hash(source)!=file_hash(temporary):
        raise ValueError('Durable checkpoint copy integrity failed')
    from src.utils.gp_nonvar_io import _commit
    _commit(temporary,destination)


def save_checkpoint(model,cache,root,digest,name):
    local=Path(cache)/'checkpoints'/(name+'.pkl')
    local.parent.mkdir(parents=True,exist_ok=True)
    save_model(model,local,digest)
    return local


def flush_checkpoint(cache,root,digest,name):
    local=Path(cache)/'checkpoints'/(name+'.pkl')
    pointer=local.with_suffix('.pkl.model.json')
    record=json.loads(pointer.read_text())
    if record['configuration_digest']!=digest:
        raise ValueError('Local checkpoint digest mismatch')
    durable=Path(root)/'checkpoints'
    durable.mkdir(parents=True,exist_ok=True)
    for field in ('state_file','previous_state_file'):
        if record.get(field):
            source=local.parent/record[field]
            if source.exists():
                atomic_copy(source,durable/source.name)
    # Publish the pointer after the referenced state is durable and verified.
    atomic_json(record,durable/pointer.name)


def resumed_model(cache,root,digest,name):
    # Durable state is authoritative. A local-only checkpoint from a failed
    # flush is never preferred over the last successfully published pointer.
    path=Path(root)/'checkpoints'/(name+'.pkl')
    return load_model(path,digest)


def flush_tree(local,destination):
    local,destination=Path(local),Path(destination)
    if not local.exists():
        return
    for source in local.rglob('*'):
        if source.is_file() and not source.name.endswith('.tmp'):
            atomic_copy(source,destination/source.relative_to(local))
