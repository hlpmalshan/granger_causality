"""Read-only checkpoint monitor for synthetic Experiment 36C.

Large fitted-model checkpoints are opened only when their modification time
changes. Watching never starts a fit or changes scientific outputs/configuration.
"""
import os
for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import contextlib
import gc
import io
import json
from pathlib import Path
import sys
import time
import shutil

from src.utils.edge_uq_experiment_support import checkpoint_load,configuration_digest
from src.utils.research_progress import duration

ROOT = Path("results/experiment_36c_synthetic_meg_geometry")


class Monitor:
    def __init__(self, root):
        self.root = Path(root)
        self.config = json.loads((self.root/"experiment_config.json").read_text())
        self.digest = configuration_digest(self.config)
        self.cache = {}

    def read_summary(self, path, base=False):
        stat = path.stat()
        key = (stat.st_mtime_ns,stat.st_size)
        if path in self.cache and self.cache[path][0] == key:
            return self.cache[path][1]
        value = checkpoint_load(path,self.digest)
        if base:
            model = value["model"]
            summary = {"iterations":int(model.n_iter_),"converged":bool(model.converged_),
                "cap":int(value.get("continuation_limit") or self.config.get("continuation_limit") or value["original_limit"]),
                "fit_seconds":sum(float(row["wall_seconds"]) for row in value.get("runtime",[])),
                "residual_A":float(model.A_change_history_[-1]),
                "residual_alpha":float(model.alpha_change_history_[-1])}
            del model
        else:
            summary = {"failed":bool(value.get("failed_fit",False)),
                       "converged":bool(value["convergence"]["converged"]),
                       "iterations":int(value["convergence"]["n_iter"]),
                       "cap":int(value["convergence"].get("continuation_limit") or
                                 value["convergence"].get("original_limit") or self.config["fit_iteration_budget"]),
                       "fit_seconds":sum(float(row["wall_seconds"]) for row in value.get("runtime",[])
                                         if "fit" in row.get("operation","") or "extension" in row.get("operation",""))}
        self.cache[path] = (key,summary)
        del value
        gc.collect()
        return summary

    def display(self):
        completed = {}
        for path in (self.root/"artifacts").glob("synthetic_meg_R*.pkl"):
            completed[path.stem] = self.read_summary(path)
        def counts(ids,branch):
            results = [completed.get(f"{branch}_{n}") for n in ids]
            return (sum(r is not None for r in results),
                    sum(r is not None and not r["failed"] for r in results),
                    sum(r is not None and r["failed"] for r in results))
        dev = counts(self.config["development_network_ids"],"synthetic_meg_R0")
        confirmation = counts(self.config["confirmation_network_ids"],"synthetic_meg_R0")
        pilot = counts(self.config["R1_network_ids"],"synthetic_meg_R1")
        finished = (self.root/"_COMPLETED.json").exists()
        stopped = (self.root/"_STOPPED.json").exists() and not finished
        print("\nExperiment 36C - read-only checkpoint monitor")
        if finished:
            print("STATUS: COMPLETED")
        elif stopped:
            marker = json.loads((self.root/"_STOPPED.json").read_text())
            print(f"STATUS: STOPPED - {marker.get('reason')}")
            print("No work remains queued automatically. There is no active completion ETA.")
        else:
            print("STATUS: checkpoint tracking (no completion or stop marker)")
        print(f"Development: {dev[0]}/3 attempts finished; {dev[1]} converged/usable, {dev[2]} failed convergence")
        print(f"Confirmation: {confirmation[0]}/3 attempts finished"+
              (" - not started; blocked by development gate" if stopped and not confirmation[0] else ""))
        print(f"R1 pilot: {pilot[0]}/2 attempts finished (conditional)"+
              (" - not started" if not pilot[0] else ""))
        checkpoints = sorted((self.root/"checkpoints").glob("synthetic_meg_R*_[0-9]*/base.pkl"))
        if not checkpoints:
            print("No fit checkpoint yet; qualification or the first 50 iterations may be in progress.")
        for path in checkpoints:
            name = path.parent.name
            final = completed.get(name)
            if final:
                result = "NOT CONVERGED - iteration cap reached" if final["failed"] else "CONVERGED - fit and UQ finished"
                print(f"{name}: {result}; {final['iterations']} iterations, cap {final['cap']}; fit time {duration(final['fit_seconds'])}")
                continue
            saved = self.read_summary(path,base=True)
            n,cap = saved["iterations"],saved["cap"]
            filled = min(24,int(24*n/max(cap,1)))
            bar = "#"*filled+"-"*(24-filled)
            state = "fit converged; UQ/output pending" if saved["converged"] else "fit not yet converged at last save"
            eta = max(0,cap-n)*saved["fit_seconds"]/max(n,1) if not saved["converged"] else 0
            age = max(0,time.time()-path.stat().st_mtime)
            print(f"{name}: iteration budget [{bar}] {n}/{cap} ({n/max(cap,1):.1%}); NOT overall experiment progress")
            print(f"  Saved fit time {duration(saved['fit_seconds'])} | checkpoint age {duration(age)}")
            if not stopped and not finished:
                print(f"  Estimate to iteration cap from checkpoint: {duration(eta)} (may converge earlier)")
            print(f"  {state}; relative A change {saved['residual_A']:.3g}, alpha change {saved['residual_alpha']:.3g}")
        if not stopped and not finished:
            print("Saved iteration counts advance at 50-iteration checkpoints; checkpoint age is not proof a process is running.")
        print(f"Decision/report directory: {self.root}")
        sys.stdout.flush()
        return stopped or finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",action="store_true",help="Refresh every 10 seconds; Ctrl+C exits only this monitor")
    parser.add_argument("--interval",type=float,default=10.,help="Refresh interval in seconds (minimum 2)")
    parser.add_argument("--results-directory",type=Path,default=None)
    args = parser.parse_args()
    directory = args.results_directory or (ROOT/"continuation_1200" if (ROOT/"continuation_1200/experiment_config.json").exists() else ROOT)
    monitor = Monitor(directory)
    previous_width = 0
    try:
        while True:
            if args.watch:
                with contextlib.redirect_stdout(io.StringIO()) as buffer:
                    terminal = monitor.display()
                snapshot = buffer.getvalue()
                if terminal:
                    sys.stdout.write("\r"+" "*previous_width+"\r"+snapshot)
                else:
                    lines = snapshot.splitlines()
                    active = next((line for line in reversed(lines) if "iteration budget" in line),None)
                    counts = next((line for line in lines if line.startswith("Development:")),"")
                    text = (active.split("; NOT overall")[0] if active else counts)
                    text = text.replace("synthetic_meg_R0_","network ").replace("synthetic_meg_R1_","R1 network ")
                    width = max(30,shutil.get_terminal_size(fallback=(120,24)).columns)-1
                    text = text[:width]
                    sys.stdout.write("\r"+text+" "*max(0,min(previous_width,width)-len(text)))
                    previous_width = len(text)
                sys.stdout.flush()
            else:
                terminal = monitor.display()
            if not args.watch or terminal:
                break
            time.sleep(max(2.,args.interval))
    except KeyboardInterrupt:
        print("\nMonitor closed; the experiment was not stopped.")


if __name__ == "__main__":
    main()
