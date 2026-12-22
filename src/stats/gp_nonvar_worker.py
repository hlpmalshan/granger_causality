"""Isolated 37B method jobs so method peak-RAM measurements are comparable."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from src.utils.gp_nonvar_environment import configure
configure()

from src.stats.gp_nonvar_support import ROOT, checkpoint_load, atomic_json


def run_job(name, digest, job):
    saved = checkpoint_load(ROOT/"artifacts"/(name+".pkl"), digest)
    if saved is not None:
        return saved
    location = ROOT/"checkpoints"/(name+"_job.json")
    atomic_json({**job, "name": name, "digest": digest}, location)
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    result = subprocess.run([sys.executable, "-u", "-m", "src.stats.gp_nonvar_worker", str(location)], creationflags=flags)
    if result.returncode != 0:
        raise RuntimeError(f"37B isolated job failed (checkpoint retained): {name}")
    return checkpoint_load(ROOT/"artifacts"/(name+".pkl"), digest)


def main(location):
    job = json.loads(Path(location).read_text())
    from src.stats.gp_nonvar_support import work_unit, reduced_data, oracle_data, checkpoint_load
    from src.stats.gp_nonvar_latent import run_latent_sampler
    from src.stats.gp_nonvar_reduced import latent_laplace
    from src.stats.gp_nonvar_oracle_comparison import run_oracle_gibbs
    data = (checkpoint_load(job["data_path"], job["data_digest"])["data"] if "data_path" in job else
            oracle_data(job["network"]) if job["kind"] == "oracle_gibbs" else reduced_data(job["network"]))
    def calculate():
        if job["kind"] == "moment":
            from src.stats.gp_nonvar_moment import moment_fit
            return moment_fit(data, job["network"], job["digest"], job.get("stage", "2"))
        if job["kind"] == "oracle_gibbs":
            return run_oracle_gibbs(data, job["network"], job["prior"], job["config"], job["digest"])
        if job["method"] == "LAPLACE":
            return latent_laplace(data, job["network"], job["prior"], job["digest"], job.get("stage", "1"))
        return run_latent_sampler(data, job["network"], job["prior"], job["method"], job["config"], job["digest"], job.get("stage", "1"))
    work_unit(job["name"], job["digest"], calculate)


if __name__ == "__main__":
    main(sys.argv[1])
