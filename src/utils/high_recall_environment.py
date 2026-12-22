"""37E owns its cache; imported historical utilities remain read-only."""
import os


def configure():
    os.environ["MPLCONFIGDIR"] = os.path.abspath("results/experiment_37e_high_recall_hybrid_screen/_matplotlib")
    from src.utils.gp_moment_environment import configure as inherited
    inherited()
