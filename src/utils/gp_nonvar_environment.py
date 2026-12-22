"""37B dependency/bootstrap settings; dependencies stay inside its result tree."""
import os
from pathlib import Path
import sys


def configure():
    root = Path("results/experiment_37b_nonvariational_gp_latent_varx").resolve()
    packages = root/"_packages"
    if packages.exists() and str(packages) not in sys.path:
        sys.path.insert(0, str(packages))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "1"
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1")
    os.environ["MPLCONFIGDIR"] = str(root/"_matplotlib_cache")
    cache = str(root/"_numba_cache")
    os.environ["NUMBA_CACHE_DIR"] = "\\\\?\\"+cache if os.name == "nt" else cache
    return root
