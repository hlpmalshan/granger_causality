"""37H's single-thread numerical setup and isolated monitoring dependency."""
import os
import sys
from pathlib import Path


def configure():
    root=Path("results/experiment_37h_nlgc_scale_84x155")
    os.environ["MPLCONFIGDIR"]=str((root/"_matplotlib").resolve())
    os.environ["MPLBACKEND"]="Agg"
    dependency=(root/"_dependencies").resolve()
    if dependency.exists() and str(dependency) not in sys.path:
        sys.path.insert(0,str(dependency))
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
