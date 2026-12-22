"""38O isolated outputs and single-thread ordinary-EM execution."""
import os
from pathlib import Path
from src.utils.checkpoint_long_path_compat import windows_checkpoint_path
from src.utils.restart38_environment import configure as inherited


def native(path):
    path=Path(path).resolve()
    return Path(windows_checkpoint_path(path)) if os.name=='nt' else path


ROOT=native('results/experiment_38o_median_missed_edge_l3_continuation')
CACHE=ROOT/'_cache'
MROOT=native('results/experiment_38m_profiled_edge_likelihood')
NROOT=native('results/experiment_38n_l3_convergence_geometry')


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
    os.environ['NUMBA_CACHE_DIR']=str(CACHE/'numba')
