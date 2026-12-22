"""38J isolated outputs and historical one-thread numerical environment."""
import os
from pathlib import Path
from src.utils.restart38_environment import configure as inherited

ROOT=Path('results/experiment_38j_noise_aware_psd_shrinkage').resolve()
CACHE=ROOT/'_cache'


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
