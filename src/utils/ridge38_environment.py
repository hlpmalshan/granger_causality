"""38N isolated cache/results; historical 38M is read-only."""
import os
from pathlib import Path
from src.utils.checkpoint_long_path_compat import windows_checkpoint_path
from src.utils.restart38_environment import configure as inherited


def native(path):
    return Path(windows_checkpoint_path(Path(path).resolve())) if os.name=='nt' else Path(path).resolve()


ROOT=native('results/experiment_38n_l3_convergence_geometry')
PARENT=native('results/experiment_38m_profiled_edge_likelihood')
CACHE=ROOT/'_cache'


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
    os.environ['NUMBA_CACHE_DIR']=str(CACHE/'numba')
