"""38H output isolation and the inherited single-thread numerical environment."""
import os
from pathlib import Path
from src.utils.restart38_environment import configure as inherited

ROOT=Path('results/experiment_38h_soft_rescue_tempered_gp').resolve()
CACHE=ROOT/'_cache'


def configure():
    inherited()
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['MPLBACKEND']='Agg'
