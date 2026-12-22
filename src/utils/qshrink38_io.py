"""Independent atomic writers: concurrent writers never share a temporary name."""
import json
import os
from pathlib import Path
import uuid
from src.utils.edge_uq_experiment_support import _json_default
from src.utils.gp_nonvar_io import _commit,checkpoint_save
from src.stats.gp_moment_meg_support import file_hash,unit as read_unit


def atomic_json(value,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(f'{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('w',encoding='utf8') as stream:
            json.dump(value,stream,indent=2,default=_json_default,allow_nan=True)
            stream.flush(); os.fsync(stream.fileno())
        _commit(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_csv(rows,path):
    import pandas as pd
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(f'{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
        if not len(frame.columns):
            frame=pd.DataFrame([dict(status='NOT_RUN')])
        frame.to_csv(temporary,index=False)
        _commit(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def unit(root,digest,name,calculate=None):
    path=Path(root)/'artifacts'/(name+'.pkl')
    if path.exists():
        return read_unit(root,digest,name)
    if calculate is None:
        return None
    value=calculate()
    pending=path.with_name(f'{path.name}.{os.getpid()}.{uuid.uuid4().hex}.pending')
    try:
        checkpoint_save(value,pending,digest)
        atomic_json(dict(SHA256=file_hash(pending)),path.with_suffix('.sha256.json'))
        _commit(pending,path)
    finally:
        pending.unlink(missing_ok=True)
    return value
