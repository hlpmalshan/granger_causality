"""Isolated 38G outputs and one numerical thread per worker."""
from pathlib import Path
import os
from src.utils.restart38_environment import configure as inherited
ROOT=Path('results/experiment_38g_three_score_hfd_support').resolve()
CACHE=ROOT/'_cache'


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
