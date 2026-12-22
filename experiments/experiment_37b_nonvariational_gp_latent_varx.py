"""37B: sequential validation of non-variational GP-structured latent VARX.

Closest parent is Experiment 37A. Its frozen priors, data and completed
kernel-integrated Gibbs reference remain read-only. B/Q/C/R remain known.
"""
from src.utils.gp_nonvar_environment import configure
configure()

import argparse
import json
from src.stats.gp_nonvar_support import ROOT, initialize, numerical_configuration, atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through-stage", choices=("0a", "0b", "1", "2", "3"), default="3",
                        help="Optional development boundary; this never marks a partial study completed")
    args = parser.parse_args()
    if (ROOT/"_COMPLETED.json").exists():
        if json.loads((ROOT/"experiment_config.json").read_text()) != numerical_configuration():
            raise ValueError("Completed 37B configuration mismatch; historical outputs preserved")
        print(json.loads((ROOT/"_COMPLETED.json").read_text())["primary_status"], flush=True)
        return
    config = initialize()
    from src.stats.gp_nonvar_oracle import run_stage_0A
    qualified_A, rows_A, digest_A = run_stage_0A(config)
    atomic_json({"stage": "0A", "execution_status": "COMPLETE", "qualified_methods": qualified_A}, ROOT/"progress_status.json")
    if args.through_stage == "0a":
        return
    from src.stats.gp_nonvar_oracle_comparison import run_stage_0B
    qualified_B, rows_B, digest_B = run_stage_0B(config, qualified_A)
    from src.stats.gp_nonvar_oracle_gate import apply_oracle_gate
    qualified_B, rows_B = apply_oracle_gate(config, qualified_A, rows_B, digest_B)
    atomic_json({"stage": "0B", "execution_status": "COMPLETE", "qualified_methods": qualified_B}, ROOT/"progress_status.json")
    if args.through_stage == "0b":
        return
    from src.stats.gp_nonvar_reduced import run_stage_1
    selection, summaries, decomposition, digest_1 = run_stage_1(config, qualified_B)
    atomic_json({"stage": "1", "execution_status": "COMPLETE", "selection": selection}, ROOT/"progress_status.json")
    if selection["primary"] is None:
        from src.stats.gp_nonvar_reporting import finalize
        finalize(config, "NO_NONVAR_APPROXIMATION_MATCHES_GIBBS", qualified_A, qualified_B,
                 selection, summaries, decomposition)
        return
    if args.through_stage == "1":
        return
    from src.stats.gp_nonvar_repeated import run_stage_2
    repeated = run_stage_2(config, selection, digest_1)
    atomic_json({"stage": "2", "execution_status": "COMPLETE", "passed": repeated["passed"]}, ROOT/"progress_status.json")
    if not repeated["passed"]:
        from src.stats.gp_nonvar_reporting import finalize
        finalize(config, "NONVAR_POSTERIOR_NOT_CALIBRATED_REPEATED_SAMPLING", qualified_A, qualified_B,
                 selection, summaries, decomposition, repeated)
        return
    if args.through_stage == "2":
        return
    from src.stats.gp_nonvar_scaling import run_stage_3
    scaling = run_stage_3(config, selection, repeated)
    if scaling["primary_status"] is None:
        atomic_json({"stage": "3C", "execution_status": scaling["execution_status"],
                     "completed_substages": ["3A", "3B"]}, ROOT/"progress_status.json")
        return
    from src.stats.gp_nonvar_reporting import finalize
    finalize(config, scaling["primary_status"], qualified_A, qualified_B,
             selection, summaries, decomposition, repeated, scaling)


if __name__ == "__main__":
    main()
