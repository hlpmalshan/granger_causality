"""38A-R local working files, remote durable outputs and one BLAS thread."""
import os
from pathlib import Path
import tempfile
import sys

ROOT=Path(os.environ.get('GC_38A_R_RESULTS_DIR',r'G:\Learning Materials\results\experiment_38a_r_optimized_restart'))
CACHE=Path(os.environ.get('GC_38A_R_CACHE_DIR',str(Path(tempfile.gettempdir())/'granger_causality'/'38a_r')))
PARENT=Path(r'G:\Learning Materials\results\experiment_38a_gpA_estimated_BQ')
OPT_PARENT=Path(r'G:\Learning Materials\results\experiment_38a_opt_convergence')


def configure():
    for path in reversed((CACHE/'dependencies',Path('results/experiment_37h_nlgc_scale_84x155/_dependencies').resolve())):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0,str(path))
    os.environ['MPLCONFIGDIR']=str((CACHE/'matplotlib').resolve())
    os.environ['MPLBACKEND']='Agg'
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'


def verify_threads():
    import numpy as np
    from threadpoolctl import threadpool_info
    np.ones((2,2))@np.ones((2,2))
    pools=threadpool_info()
    blas=[p for p in pools if p.get('user_api')=='blas']
    if not blas or any(p['num_threads']!=1 for p in blas):
        raise RuntimeError('Could not verify one numerical BLAS thread per worker: '+str(blas))
    return pools
