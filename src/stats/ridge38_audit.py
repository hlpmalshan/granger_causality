"""Stage A never evaluates a new likelihood or optimizer step."""
import copy
import numpy as np
from pathlib import Path
from src.stats.ridge38_support import panel,name,historical_name,read_parent,parent_state,data_and_anchor,ID,unit
from src.stats.ridge38_metrics import from_history,tail_summary,classify
from src.utils.qshrink38_io import atomic_csv,atomic_json


def run(root,cfg,digest):
    data,anchor=data_and_anchor()
    unit(root,digest,'DATA',lambda:dict(data=data,anchor=anchor))
    rows=[]; summaries=[]; tails=[]; classifications=[]
    for item in panel():
        saved=read_parent(historical_name(item)); seed=parent_state(item)
        fixed=anchor['A'][:,item['target'],item['source']]+item['alpha']*(
            data['A'][:,item['target'],item['source']]-anchor['A'][:,item['target'],item['source']])
        if np.max(abs(seed.param['A'][:,item['target'],item['source']]-fixed))>=1e-12:
            raise ValueError('Saved tested edge differs from frozen IND/truth interpolation')
        if any(h['tested_edge_constraint_error']>=1e-12 for h in seed.history_):
            raise ValueError('Historical fixed-edge constraint failed')
        value=unit(root,digest,'SEED_'+name(item),lambda:dict(state=copy.deepcopy(seed),item=item))
        if any(not np.array_equal(value['state'].param[k],seed.param[k]) for k in seed.param):
            raise ValueError('Imported iteration-100 state is not exact')
        history=from_history(saved['result']['history'])
        if any(a['observed_loglik']!=b['observed_loglik'] or a['delta_loglik']!=b['observed_loglik']-b['previous_observed_loglik']
               for a,b in zip(history,seed.history_)):
            raise ValueError('Offline likelihood history reconstruction is not exact')
        diagnosis=classify(history,cfg)
        record=dict(completed=True,item=item,history=history,classification=diagnosis,
                    exact_saved_history=True,optimizer_calls=0,likelihood_calls=0,
                    blockwise_historical_metrics_available=False)
        unit(root,digest,'AUDIT_'+name(item),lambda:record)
        rows.extend(dict(item,**r) for r in history)
        tails.extend(dict(item,**tail_summary(history,w)) for w in (10,20,30))
        summaries.append(dict(item,iterations=100,observed_loglik_100=seed.observed_loglik,
            best_accepted_loglik_100=seed.best_ll,original_converged=seed.converged,
            blockwise_metrics_available=False,stored_joint_change_is_not_d_theta=True,
            **tail_summary(history,20)))
        classifications.append(dict(item,**diagnosis))
    for filename,table in [('stageA_saved_trajectory_summary',summaries),('stageA_trajectory_history',rows),
                           ('stageA_tail_diagnostics',tails),('stageA_classification',classifications)]:
        atomic_csv(table,Path(root)/(filename+'.csv'))
    gate=dict(stageA_complete=True,trajectories=8,optimizer_calls=0,likelihood_calls=0,
        exact_saved_histories=True,missing_historical_blockwise_metrics=True,
        missing_data_policy='User approved: NaN in Stage A; exact physical A/B/Q metrics from iteration 101; no replay',
        eligible=[name(r) for r in classifications if r['stageB_eligible']],
        eligible_count=sum(r['stageB_eligible'] for r in classifications))
    atomic_json(gate,Path(root)/'stageB_gate.json')
    return classifications,gate
