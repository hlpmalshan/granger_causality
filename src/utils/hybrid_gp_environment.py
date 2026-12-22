"""37D's cache stays in its own result tree, including imported 37C utilities."""
import os


def configure():
    os.environ["MPLCONFIGDIR"] = os.path.abspath("results/experiment_37d_hybrid_ind_support_gp_refit/_matplotlib")
    from src.utils.gp_moment_environment import configure as inherited
    inherited()
