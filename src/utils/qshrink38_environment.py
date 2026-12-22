"""Separate shrinkage experiment, local cache and unchanged one-thread BLAS."""
import os
from pathlib import Path
from src.utils.restart38_environment import configure as parent_configure,CACHE as RESTART_CACHE

ROOT=Path(os.environ.get('GC_QSHRINK38_RESULTS_DIR',r'G:\Learning Materials\results\experiment_38a_qshrink'))
CACHE=Path(os.environ.get('GC_QSHRINK38_CACHE_DIR',str(RESTART_CACHE.parent/'38a_qshrink')))
RESTART=Path(r'G:\Learning Materials\results\experiment_38a_r_optimized_restart')


def configure():
    parent_configure()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
