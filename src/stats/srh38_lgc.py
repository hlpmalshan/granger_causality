"""38H secondary LGC is resumable and cannot change a scientific gate."""
import numpy as np
from src.stats.srh38_support import *
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv


def run(root,cfg,digest,executor,progress):
    p=root/'selected_rescue_strength.json'
    selected=json.loads(p.read_text()) if p.exists() else {}
    rows=[]; missing=[]; failures=[]
    def save():
        atomic_csv(rows if rows else [dict(status='NA_NO_COMPLETED_LGC')],root/'posthoc_lgc_summary.csv')
        atomic_json(dict(completed=len(rows),missing=missing,failures=failures,main_gates_unchanged=True,used_for_selection=False),root/'posthoc_lgc_status.json')
    for scope in ('DEV','CONF'):
        for n,r,rho in cases(scope):
            k=key(n,r,rho)
            if unit(root,digest,'DATA_'+k) is None:
                continue
            references=[('B_'+k,BASE,None),('T_'+k+'_e025',HARD,np.inf)]
            if selected.get('selected'):
                references.append((fit_name(n,r,rho,selected['kappa']),method(selected['kappa']),selected['kappa']))
            for reference_name,label,kappa in references:
                reference=unit(root,digest,reference_name); meta=metadata(n,r,rho,label,kappa)
                if reference is None or not reference['completed']:
                    missing.append(dict(meta,status='NA_NO_COMPLETED_FINAL_FIT')); continue
                name='L_'+reference_name
                try:
                    if np.isfinite(reference['row'].get('LGC_AUPRC',np.nan)):
                        def reuse():
                            row={k:v for k,v in reference['row'].items() if k.startswith('LGC_')}
                            data=unit(root,digest,'DATA_'+k)['data']; support=unit(root,digest,'S_'+k)['support']['retained']
                            missed=[e.get('LGC',np.nan) for e in reference.get('edge_gc',[]) if data['mask'][e['target'],e['source']] and not support[e['target'],e['source']]]
                            row['LGC_missed_active_mean']=float(np.mean(missed)) if missed and np.isfinite(missed).all() else np.nan
                            return dict(row=row,completed=True,reused=True,source='READ_ONLY_HISTORICAL_LGC')
                        value=unit(root,digest,name,reuse)
                    else:
                        value,_=executor.run(name,dict(kind='LGC',case_key=k,reference_name=reference_name,meta=meta))
                    rows.append(dict(meta,**value['row'],used_in_gates=False)); progress.done+=1; save()
                except Exception as error:
                    failures.append(dict(meta,status='NA_SECONDARY_FAILURE',reason=str(error))); save()
                    if executor.reason:
                        return rows
    save(); return rows
