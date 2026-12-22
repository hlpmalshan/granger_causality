"""Dedicated 38P outputs and the validated one-thread environment."""
import os
from pathlib import Path
from src.utils.long38_environment import native
from src.utils.restart38_environment import configure as inherited
ROOT=native('results/experiment_38p_em_missing_information_geometry')
CACHE=ROOT/'_cache'
OROOT=native('results/experiment_38o_median_missed_edge_l3_continuation')
PARENTS={label:native('results/'+folder) for label,folder in (
    ('38M','experiment_38m_profiled_edge_likelihood'),('38N','experiment_38n_l3_convergence_geometry'),
    ('38O','experiment_38o_median_missed_edge_l3_continuation'))}


def configure():
    inherited();os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib');os.environ['NUMBA_CACHE_DIR']=str(CACHE/'numba')
