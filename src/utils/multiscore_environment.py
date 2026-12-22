"""37F owns its cache; imported historical utilities remain read-only."""
import os


def configure():
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = os.path.abspath("results/experiment_37f_multiscore_sure_screen_hybrid_gp/_matplotlib")
    from src.utils.gp_moment_environment import configure as inherited
    inherited()
