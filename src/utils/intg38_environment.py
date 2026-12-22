"""38E-only artifacts and the previously validated one-thread environment."""
import os
from pathlib import Path
from src.utils.restart38_environment import configure as parent_configure

ROOT=Path('results/experiment_38e_integrated_structured_varx').resolve()
CACHE=ROOT/'_cache'


def configure():
    parent_configure()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
