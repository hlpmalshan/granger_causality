"""Isolated post-hoc LGC: no main gate/status can be changed."""
import json
from src.stats.hfdg38_support import cases,key,metadata,BASE,TWO,THREE
from src.utils.qshrink38_io import unit,atomic_csv,atomic_json


def run(root,cfg,digest,executor,progress):
    rows=[]; missing=[]; failures=[]
    stopped=False
    def save():
        atomic_csv(rows if rows else missing or [dict(status='NA_NO_ELIGIBLE_FINAL_FITS')],root/'posthoc_lgc_summary.csv')
        atomic_json(dict(main_gates_unchanged=True,used_in_gates=False,completed=len(rows),missing=missing,failures=failures,
            stopped_for_secondary_failure=stopped),root/'posthoc_lgc_status.json')
    for scope in ('DEV','CONF'):
        for n,r,rho in cases(scope):
            k=key(n,r,rho)
            if unit(root,digest,'DATA_'+k) is None:
                continue
            for code,method,reference in (('B',BASE,'B_'+k),('T',TWO,'T_'+k+'_e025'),('F',THREE,'F_'+k)):
                meta=metadata(n,r,rho,method)
                if unit(root,digest,reference) is None:
                    missing.append(dict(meta,status='NA_NO_FINAL_FIT')); continue
                name='L_'+k+'_'+code
                try:
                    value,cost=executor.run(name,dict(kind='LGC',case_key=k,reference_name=reference,meta=meta))
                    rows.append(dict(meta,**value['row'],label='SECONDARY_DIAGNOSTIC_ONLY',used_in_gates=False))
                    progress.done+=1
                    save()
                except Exception as error:
                    failures.append(dict(meta,status='NA_POSTHOC_FAILURE',reason=str(error)))
                    # A resource/control failure should stop this optional run;
                    # the completed main experiment is never reclassified.
                    if getattr(executor,'reason',None):
                        stopped=True; save(); return rows
    save()
    return rows
