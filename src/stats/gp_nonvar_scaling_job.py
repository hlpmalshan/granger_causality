"""Isolated 37B scaling jobs, including compact active-set NUTS storage."""
from src.utils.gp_nonvar_environment import configure
configure()
import json
from pathlib import Path
import sys
from src.stats.gp_nonvar_support import checkpoint_load, work_unit, file_hash


def main(location):
    job = json.loads(Path(location).read_text())
    payload = checkpoint_load(job["data_path"], job["data_digest"])
    data = payload["data"]
    def calculate():
        if job["kind"] == "screen":
            from src.stats.gp_nonvar_scaling_evaluation import screen_sources
            if job["screen_anchor"] == "initial_IND":
                return screen_sources(data)
            if job["screen_anchor"] != "converged_IND":
                raise ValueError("Unrecognized screening-anchor choice")
            from src.stats.gp_nonvar_moment import moment_fit
            fitted = moment_fit(data, job["network"], job["digest"], "3C_SCREEN", prior="IND")
            if not fitted["passed"]:
                return {"screening_passed": False, "numerical_qualification_failed": True,
                        "posterior_anchor": "converged IND-MOMENT"}
            return screen_sources(data, fitted["model"])
        if job["kind"] == "moment":
            from src.stats.gp_nonvar_moment import moment_fit
            return moment_fit(data, job["network"], job["digest"], job["stage"])
        if job["kind"] == "active":
            from src.stats.gp_nonvar_active import run_active_nuts
            if file_hash(job["screen_path"]) != job["screen_SHA256"]:
                raise ValueError("Shared active-set artifact changed")
            screen = checkpoint_load(job["screen_path"], job["digest"])["value"]
            return run_active_nuts(data, job["network"], job["prior"], screen["sources"], job["config"], job["digest"], job["stage"])
        if job["method"] == "LAPLACE":
            from src.stats.gp_nonvar_reduced import latent_laplace
            return latent_laplace(data, job["network"], job["prior"], job["digest"], job["stage"])
        import src.stats.gp_nonvar_latent as latent
        from src.utils.gp_nonvar_fixed_metric_checkpoint import fixed_metric_checkpointing
        with fixed_metric_checkpointing(latent):
            return latent.run_latent_sampler(data, job["network"], job["prior"], job["method"], job["config"], job["digest"], job["stage"])
    work_unit(job["name"], job["digest"], calculate)


if __name__ == "__main__":
    main(sys.argv[1])
