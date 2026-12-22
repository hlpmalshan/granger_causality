"""Resume unchanged 36D with Windows extended-length checkpoint filenames."""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
             "EXPERIMENT_36A_INNER_THREADS", "EXPERIMENT_34R_INNER_THREADS"):
    os.environ[_key] = "1"


def main():
    from src.utils.checkpoint_long_path_compat import enable_windows_checkpoint_paths
    enabled = enable_windows_checkpoint_paths()
    if enabled:
        print("36D: Windows long checkpoint paths enabled; frozen experiment and checkpoints preserved.", flush=True)
    from experiments.experiment_36d_observed_information_repair import main as production_main
    production_main()


if __name__ == "__main__":
    main()
