"""38S isolated outputs; inherited validated single-thread numerical setup."""
import os
import sys
from src.utils.long38_environment import native
from src.utils.restart38_environment import configure as inherited
ROOT=native('results/experiment_38s_aligned_endpoint_stationarity_rerun')
CACHE=ROOT/'_cache'
PROOT=native('results/experiment_38p_em_missing_information_geometry')
OROOT=native('results/experiment_38o_median_missed_edge_l3_continuation')
PARENTS={label:native('results/'+folder) for label,folder in (
    ('38M','experiment_38m_profiled_edge_likelihood'),('38N','experiment_38n_l3_convergence_geometry'),
    ('38O','experiment_38o_median_missed_edge_l3_continuation'),('38P','experiment_38p_em_missing_information_geometry'))}


def configure():
    inherited()
    dependency=str(ROOT/'_dependencies')
    if dependency in sys.path:sys.path.remove(dependency)
    sys.path.insert(0,dependency)
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib');os.environ['NUMBA_CACHE_DIR']=str(CACHE/'numba')

QROOT=native('results/experiment_38q_em_likelihood_alignment_audit')
PARENTS['38Q']=QROOT

RROOT=native('results/experiment_38r_aligned_profile_information_geometry')
PARENTS['38R']=RROOT
SROOT=native('results/experiment_38s_aligned_endpoint_stationarity')
PARENTS['38S_PREVIOUS']=SROOT
