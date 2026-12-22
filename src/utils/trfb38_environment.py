"""38B paths and the existing validated one-thread numerical environment."""
import os
from pathlib import Path
from src.utils.restart38_environment import configure as parent_configure

ROOT = Path('results/experiment_38b_trf_b').resolve()
CACHE = ROOT/'_cache'


def configure():
    parent_configure()
    os.environ['MPLCONFIGDIR'] = str(CACHE/'matplotlib')
    os.environ['MPLBACKEND'] = 'Agg'
