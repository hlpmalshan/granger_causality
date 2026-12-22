"""38I output isolation and one numerical thread per process."""
import os
from pathlib import Path
from src.utils.restart38_environment import configure as inherited

ROOT=Path('results/experiment_38i_noise_corrected_yule_walker').resolve()
CACHE=ROOT/'_cache'


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
