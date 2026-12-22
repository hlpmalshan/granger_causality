"""Content-addressed completed work and atomic resumable optimizer states."""
import hashlib
import json
import numpy as np
from pathlib import Path
from src.utils.qshrink38_io import unit
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model


class Memo:
    def __init__(self,root,digest,context,guard=None):
        self.root=Path(root);self.digest=digest;self.context=context;self.guard=guard
        (self.root/'artifacts').mkdir(parents=True,exist_ok=True)
    def get(self,kind,arrays,calculate):
        if self.guard:self.guard()
        sha=hashlib.sha256((self.context+'|'+kind).encode())
        for a in arrays:
            a=np.ascontiguousarray(a);sha.update(str((a.shape,a.dtype.str)).encode());sha.update(a.tobytes())
        return unit(self.root,self.digest,kind+'_'+sha.hexdigest(),calculate)


def state_path(root,name):
    path=Path(root)/'checkpoints'/name/'state.pkl';path.parent.mkdir(parents=True,exist_ok=True);return path
