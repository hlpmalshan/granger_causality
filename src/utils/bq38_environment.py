"""38A output isolation and the frozen one-inner-thread numerical environment."""
import os
from pathlib import Path
import sys

RESULTS_ROOT = Path(os.environ.get('GC_38A_RESULTS_DIR',
    r'G:\Learning Materials\results\experiment_38a_gpA_estimated_BQ'))


def configure():
    root = RESULTS_ROOT
    os.environ['MPLCONFIGDIR'] = str((root/'_matplotlib').resolve())
    os.environ['MPLBACKEND'] = 'Agg'
    dependency = Path('results/experiment_37h_nlgc_scale_84x155/_dependencies').resolve()
    if dependency.exists() and str(dependency) not in sys.path:
        sys.path.insert(0, str(dependency))
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
