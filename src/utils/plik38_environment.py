"""38M isolated outputs, single numerical thread and private caches."""
import os
from pathlib import Path
from src.utils.pblk38_environment import configure as inherited
from src.utils.checkpoint_long_path_compat import windows_checkpoint_path


def native_path(path):
    """Same file/directory, with an idempotent extended Windows spelling."""
    return Path(windows_checkpoint_path(path)) if os.name=='nt' else Path(path)


ROOT=native_path(Path('results/experiment_38m_profiled_edge_likelihood').resolve())
CACHE=ROOT/'_cache'


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['NUMBA_CACHE_DIR']=str(native_path(CACHE/'numba'))
