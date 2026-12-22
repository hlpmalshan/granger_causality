"""38K isolated outputs, pinned optional conic solver, one numerical thread."""
import os
import sys
from pathlib import Path
from src.utils.restart38_environment import configure as inherited

ROOT=Path('results/experiment_38k_frozen_posterior_dantzig').resolve()
CACHE=ROOT/'_cache'


def configure():
    inherited()
    dependency=str(ROOT/'_dependencies')
    if dependency not in sys.path:
        sys.path.insert(0,dependency)
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
    cache=str(CACHE/'numba')
    # Same extended-path protection already used by the 37B environment.
    os.environ['NUMBA_CACHE_DIR']='\\\\?\\'+cache if os.name=='nt' else cache
