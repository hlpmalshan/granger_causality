"""Publish immutable scientific payloads only after their checksum is durable."""
from pathlib import Path
from src.stats.gp_moment_meg_support import unit as read_unit,file_hash
from src.utils.gp_nonvar_io import checkpoint_save,atomic_json,_commit


def unit(root,digest,name,calculate=None):
    path=Path(root)/'artifacts'/(name+'.pkl')
    if path.exists():
        return read_unit(root,digest,name)
    if calculate is None:
        return None
    value=calculate()
    pending=path.with_name(path.name+'.pending')
    checkpoint_save(value,pending,digest)
    atomic_json({'SHA256':file_hash(pending)},path.with_suffix('.sha256.json'))
    _commit(pending,path)
    return value
