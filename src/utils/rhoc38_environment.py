"""38C-only outputs; reuse the validated single-thread numerical environment."""
import os
from pathlib import Path
from src.utils.restart38_environment import configure as parent_configure

ROOT = Path('results/experiment_38c_identifiability_rho_u').resolve()
CACHE = ROOT/'_cache'


def configure():
    parent_configure()
    os.environ['MPLCONFIGDIR'] = str(CACHE/'matplotlib')
    os.environ['MPLBACKEND'] = 'Agg'
