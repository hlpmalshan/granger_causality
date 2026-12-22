"""38L isolated output/cache directories and inherited single-thread setup."""
import os
from pathlib import Path
from src.utils.dntk38_environment import configure as inherited

ROOT=Path('results/experiment_38l_posterior_parameter_block_attribution').resolve()
CACHE=ROOT/'_cache'


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
    cache=str(CACHE/'numba')
    os.environ['NUMBA_CACHE_DIR']='\\\\?\\'+cache if os.name=='nt' else cache
