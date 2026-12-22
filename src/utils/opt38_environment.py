"""38A-OPT keeps frequent writes in the OS-local cache and results separately."""
import os
from pathlib import Path
import tempfile
import sys

RESULTS_ROOT=Path(os.environ.get('GC_38A_OPT_RESULTS_DIR',
    r'G:\Learning Materials\results\experiment_38a_opt_convergence'))
CACHE_ROOT=Path(os.environ.get('GC_38A_OPT_CACHE_DIR',
    str(Path(tempfile.gettempdir())/'granger_causality'/'38a_opt')))
PARENT_ROOT=Path(r'G:\Learning Materials\results\experiment_38a_gpA_estimated_BQ')


def configure():
    dependency=Path('results/experiment_37h_nlgc_scale_84x155/_dependencies').resolve()
    if dependency.exists() and str(dependency) not in sys.path:
        sys.path.insert(0,str(dependency))
    os.environ['MPLCONFIGDIR']=str((CACHE_ROOT/'matplotlib').resolve())
    os.environ['MPLBACKEND']='Agg'
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
