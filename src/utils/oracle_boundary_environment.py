"""Isolated 37I output paths and the inherited single-inner-thread policy."""
import os
from pathlib import Path
import sys


def configure():
    root=Path('results/experiment_37i_oracle_dynamic_observability_boundary')
    os.environ['MPLCONFIGDIR']=str((root/'_matplotlib').resolve())
    os.environ['MPLBACKEND']='Agg'
    for candidate in (root/'_dependencies',Path('results/experiment_37h_nlgc_scale_84x155/_dependencies')):
        if candidate.exists() and str(candidate.resolve()) not in sys.path:
            sys.path.insert(0,str(candidate.resolve()))
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
