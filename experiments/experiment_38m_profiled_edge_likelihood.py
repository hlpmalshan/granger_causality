"""38M: profiled observed likelihood of frozen missed and retained edges."""
from src.utils.plik38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.stats.plik38_support import *
from src.stats.plik38_execution import Executor
from src.stats.plik38_validation import validate
from src.stats.plik38_workflow import run
from src.stats.plik38_reporting import save_results
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=1,stream=stream)
        self.task='38M historical inventory and implementation qualification'; self.phase_name='PREFLIGHT'; self.executor=None
    def phase(self,label,total):
        with self.lock:
            self.phase_name=label; self.total=total; self.done=0
    def render(self):
        with self.lock:
            columns=max(20,shutil.get_terminal_size(fallback=(155,24)).columns)-1; done=min(self.total,self.done)
            filled=int(14*min(1,done/max(1,self.total)))
            prefix=f'38M [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line))); self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 inventory;1 qualification only;2 all primary and T profiles')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--mode',choices=('priority-screen','priority-refine','l1-triage','t-sensitivity','full'),
        default='priority-screen',help='Decision-first screen by default; full explicitly restores the original schedule')
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38M stop requested; accepted iterations, candidate starts and completed profiles remain resumable.'); return
    from src.stats.priority38m_cli import execute
    return execute(args,Progress)


def console_summary(decision):
    import pandas as pd
    print('EXPERIMENT 38M COMPLETE')
    print('VALIDATION\n'+(ROOT/'implementation_validation.json').read_text())
    print('38L L0 REPLAY\n'+(ROOT/'replay_gate.json').read_text())
    table=pd.read_csv(ROOT/'profile_summary.csv')
    print('MISSED / RETAINED / COMPLETE DATA')
    print(table.groupby(['scope','T','edge_kind','profile_level'])[['alpha_hat_refined','truth_loss','W2','profile_curvature','likelihood_alignment']].median().to_string())
    print('OBSERVED VS COMPLETE\n'+pd.read_csv(ROOT/'complete_vs_observed_summary.csv').to_string(index=False))
    print('NUISANCE COMPENSATION\n'+pd.read_csv(ROOT/'nuisance_compensation_summary.csv').to_string(index=False))
    print('T SENSITIVITY\n'+pd.read_csv(ROOT/'T_sensitivity_summary.csv').to_string(index=False))
    print('PRIMARY DIAGNOSIS: '+decision['primary_diagnosis'])
    print('PRIMARY SCOPE: '+decision['primary_diagnosis_scope'])
    for name in ('FULL_DANTZIG_EM_RECOMMENDED','NEW_SPARSE_OPTIMIZER_SEARCH','SCALE_READY','NEXT_EXPERIMENT'):
        print(name+': '+str(decision[name]))


if __name__=='__main__':
    main()
