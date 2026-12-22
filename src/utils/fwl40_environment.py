"""40D single-thread configuration and isolated outputs/caches."""
import os
import sys
from src.utils.long38_environment import native
from src.utils.restart38_environment import configure as inherited

ROOT=native('results/experiment_40d_posterior_moment_fwl_separation')
CACHE=ROOT/'_cache'
PROOT=native('results/experiment_38p_em_missing_information_geometry')
QROOT=native('results/experiment_38q_em_likelihood_alignment_audit')
RROOT=native('results/experiment_38r_aligned_profile_information_geometry_rerun')
SROOT=native('results/experiment_38s_aligned_endpoint_stationarity_rerun')
PARENTS=dict(P=PROOT,Q=QROOT,R_RERUN=RROOT,S_RERUN=SROOT,
    R=native('results/experiment_38r_aligned_profile_information_geometry'),
    S=native('results/experiment_38s_aligned_endpoint_stationarity'))


def configure():
    inherited()
    dependency=str(ROOT/'_dependencies')
    if dependency in sys.path:sys.path.remove(dependency)
    sys.path.insert(0,dependency)
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    os.environ['NUMBA_CACHE_DIR']=str(CACHE/'numba')
    # Numba snapshots this variable at import. Historical imports may already
    # have loaded it before this experiment restores its environment.
    numba_config=sys.modules.get('numba.core.config')
    if numba_config is not None:numba_config.CACHE_DIR=str(CACHE/'numba')

TROOT=native('results/experiment_38t_aligned_stationary_basin_mapping')
PARENTS['T']=TROOT

AROOT=native('results/experiment_39a_high_likelihood_multibasin_structure')
PARENTS['39A']=AROOT

BROOT=native('results/experiment_39b_high_basin_profile_information_geometry')
PARENTS['39B']=BROOT

P40=native('results/experiment_40a_posterior_moment_blockwise_two_timescale')
PARENTS={'40A':P40}

PC= native('results/experiment_40c_observation_validated_structured_recurrent')
