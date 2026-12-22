"""Atomic versioned compressed posterior arrays; no pickle or precision reduction."""
import json
import os
from pathlib import Path
import uuid
import numpy as np
from src.utils.gp_nonvar_io import _commit
from src.utils.qshrink38_io import atomic_json
from src.stats.gp_moment_meg_support import file_hash


def posterior_unit(root, digest, name, calculate=None):
    folder=Path(root)/'artifacts'; folder.mkdir(parents=True,exist_ok=True)
    pointer=folder/(name+'.npz.json')
    if pointer.exists():
        record=json.loads(pointer.read_text())
        if record['configuration_digest'] != digest:
            raise ValueError('Posterior configuration mismatch')
        path=folder/record['file']
        if path.resolve().parent != folder.resolve() or file_hash(path) != record['SHA256']:
            raise ValueError('Posterior compressed-artifact integrity failed')
        with np.load(path,allow_pickle=False) as saved:
            arrays={key:saved[key].copy() for key in saved.files}
        return dict(arrays=arrays,info=record['info'])
    if calculate is None:
        return None
    value=calculate()
    name_file=name+'_'+uuid.uuid4().hex[:12]+'.npz'
    destination=folder/name_file; temporary=folder/(name_file+'.tmp')
    try:
        with temporary.open('xb') as stream:
            np.savez_compressed(stream,**value['arrays'])
            stream.flush(); os.fsync(stream.fileno())
        _commit(temporary,destination)
        atomic_json(dict(configuration_digest=digest,file=name_file,SHA256=file_hash(destination),info=value['info']),pointer)
    finally:
        temporary.unlink(missing_ok=True)
    return value
