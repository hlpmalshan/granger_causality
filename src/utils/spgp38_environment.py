"""38F isolated results, one BLAS thread, inherited native dependencies."""
from pathlib import Path
import os
from src.utils.restart38_environment import configure as inherited
PREVIOUS_ROOT=Path('results/experiment_38f_sparse_tempered_gp_varx').resolve()
ROOT=Path('results/experiment_38f_sparse_tempered_gp_varx_no_lgc').resolve()
CACHE=ROOT/'_cache'


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
