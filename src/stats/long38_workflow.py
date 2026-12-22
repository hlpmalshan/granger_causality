"""Exactly four frozen missed-edge trajectories, truth-near starts first."""
from pathlib import Path
from src.stats.long38_support import panel,name,unit
from src.utils.qshrink38_io import atomic_json


def run(root,cfg,digest,executor,progress):
    progress.phase('ORDINARY L3 EM',4)
    for i,item in enumerate(panel()):
        executor.run('CONT_'+name(item),dict(kind='CONTINUE',item=item,meta=item))
        progress.done=i+1
        atomic_json(dict(completed_trajectories=i+1,required_trajectories=4,complete=False),Path(root)/'progress_status.json')
    atomic_json(dict(completed_trajectories=4,required_trajectories=4,complete=True),Path(root)/'progress_status.json')
    return 'COMPLETED'
