"""Development-only eta selection, frozen full development, gated confirmation."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import numpy as np
import pandas as pd
from src.stats.spgp38_support import *
from src.stats.spgp38_data import dataset
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv


def spec_for(n,rep,rho,method,eta=None):
    k=key(n,rep,rho); meta=metadata(n,rep,rho,method,eta)
    kind='BASELINE' if method==M0 else 'DENSE' if method==M1 else 'STAGED'
    if n in CONF and method!=M2:
        kind='REUSE_BASELINE' if method==M0 else 'REUSE_DENSE'
    name=('B_' if method==M0 else 'D_' if method==M1 else 'T_')+k
    if method==M2:
        name=candidate_name(n,rep,rho,eta)
    return name,dict(kind=kind,case_key=k,data_name='DATA_'+k,meta=meta,eta=eta,baseline_name='B_'+k)


def support_metrics(value,truth):
    mask=value['support']['retained']&~np.eye(len(truth),dtype=bool)
    sizes=mask.sum(axis=1); tp=int((mask&truth).sum()); total=int(truth.sum()); selected=int(mask.sum())
    return dict(support_active_recall=tp/max(total,1),support_recall=tp/max(total,1),support_precision=tp/max(selected,1),
        support_mean_size=float(sizes.mean()),support_median_size=float(np.median(sizes)),support_max_size=int(sizes.max()),
        active_retained=tp,active_total=total,selected_offdiag=selected,truth_used_in_selection=False)


def technically_valid(rows,min_count):
    if len(rows)!=min_count or not rows:
        return False
    return bool(all(r.get('native_covariance_finite',False) and r.get('GC_spectra_finite',False)
        and r['final_radius']<1 and r['Q_min']>0 and 'Q_COLLAPSE' not in r.get('failure_labels','') for r in rows))


def select_kernel(root,cfg,digest):
    summary=[]
    for eta in ETAS:
        candidate=[]; baseline=[]
        for n,rep,rho in cases('DEV',True):
            value=unit(root,digest,candidate_name(n,rep,rho,eta)); anchor=unit(root,digest,'B_'+key(n,rep,rho))
            if value is None or anchor is None or not value['completed']:
                raise ValueError('All 30 complete development triage fits are required before eta selection')
            if value['meta']['network_seed'] not in DEV:
                raise ValueError('Confirmation contaminated triage')
            candidate.append(value['row']); baseline.append(anchor['row'])
        technical=technically_valid(candidate,6) and all(r['converged'] for r in candidate)
        reasons=[]
        if not technical:
            reasons.append('technical/convergence failure')
        for rho in (0.,.95):
            g=pd.DataFrame([r for r in candidate if r['rho_u']==rho]).mean(numeric_only=True)
            b=pd.DataFrame([r for r in baseline if r['rho_u']==rho]).mean(numeric_only=True)
            safe=g.A_zero_RMSE<=1.15*b.A_zero_RMSE and g.B_RMSE<=1.15*b.B_RMSE and g.state_MSE<=1.05*b.state_MSE and g.GC_NRMSE<=b.GC_NRMSE
            benefit=g.A_active_RMSE<=.92*b.A_active_RMSE or g.GC_NRMSE<=.925*b.GC_NRMSE
            if not safe:
                reasons.append(f'rho={rho}: safety')
            if not benefit:
                reasons.append(f'rho={rho}: benefit')
        means=pd.DataFrame(candidate).mean(numeric_only=True).to_dict()
        summary.append(dict(means,eta=eta,technical_valid=technical,converged_count=sum(r['converged'] for r in candidate),
            eligible=not reasons,selected=False,rejection_reason='; '.join(reasons)))
    eligible=[r for r in summary if r['eligible']]
    selected=min(eligible,key=lambda r:(r['FP_GC_MASS_FRACTION'],r['A_zero_RMSE'],-r['GC_AUPRC'],r['GC_NRMSE'],r['A_active_RMSE'],r['B_RMSE'],r['eta'])) if eligible else None
    if selected:
        selected['selected']=True
    record=dict(selected=selected is not None,eta=None if selected is None else selected['eta'],configuration_digest=digest,
        tuning_networks=list(DEV),confirmation_used=False,triage_replicate=0,
        selection_order=cfg['triage_selection'],triage_artifact_SHA256={candidate_name(n,r,rho,e):file_hash(root/'artifacts'/(candidate_name(n,r,rho,e)+'.pkl'))
            for n,r,rho in cases('DEV',True) for e in ETAS})
    existing=root/'selected_kernel.json'
    if existing.exists() and json.loads(existing.read_text())!=record:
        raise ValueError('Frozen kernel selection changed')
    atomic_csv(summary,root/'kernel_triage_summary.csv'); atomic_json(record,existing)
    return record


class Study:
    def __init__(self,root,cfg,digest,executor,progress,report=None):
        self.root,self.cfg,self.digest,self.executor,self.progress=root,cfg,digest,executor,progress
        self.report=report
        prefixes=('B_','D_','T_','O_') if cfg.get('lgc_enabled',False) else ('B_','D_','T_')
        self.counted={p.stem for p in (root/'artifacts').glob('*.pkl') if p.name.startswith(prefixes)}
        self.progress.done=len(self.counted)

    def data(self,scope):
        for n,rep,rho in cases(scope):
            k=key(n,rep,rho)
            unit(self.root,self.digest,'DATA_'+k,lambda n=n,rep=rep,rho=rho:dataset(self.root,self.digest,n,rep,rho,self.cfg))
        records=[]
        for scope in ('DEV','CONF'):
            for n,rep,rho in cases(scope):
                v=unit(self.root,self.digest,'DATA_'+key(n,rep,rho))
                if v:
                    records.append(dict(metadata(n,rep,rho,M0),**{k+'_SHA256':array_hash(np.asarray(v['data'][k])) for k in ('A','B','Theta_true','C','Q','R','u','x','y','input_prehistory')}))
        atomic_csv(records,self.root/'dataset_manifest.csv')

    def batch(self,jobs):
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures={pool.submit(self.executor.run,name,spec):name for name,spec in jobs}
            try:
                for future in as_completed(futures):
                    result,_=future.result()
                    if not result.get('completed',True):
                        raise ValueError('Partial smoke cannot satisfy production fit')
                    self.counted.add(futures[future]); self.progress.done=len(self.counted)
                    if self.report:
                        self.report()
            except BaseException as error:
                self.executor.request_stop(str(error),getattr(error,'category','WORKER_FAILURE'))
                for future in futures:
                    future.cancel()
                raise

    def true_lgc(self,scope):
        if not self.cfg.get('lgc_enabled',False):
            return
        jobs=[]
        for n,rep,rho in cases(scope,True):
            k=key(n,rep,rho)
            jobs.append(('O_'+k,dict(kind='TRUE_LGC',case_key=k,data_name='DATA_'+k,meta=metadata(n,rep,rho,'TRUE_STATE_LGC'))))
        self.batch(jobs)

    def run(self):
        self.data('DEV'); self.true_lgc('DEV')
        anchors=cases('DEV',True)
        self.batch([spec_for(n,r,rho,M0) for n,r,rho in anchors])
        self.batch([spec_for(n,r,rho,M1) for n,r,rho in anchors])
        self.batch([spec_for(n,r,rho,M2,e) for e in ETAS for n,r,rho in anchors])
        selection=select_kernel(self.root,self.cfg,self.digest)
        if not selection['selected']:
            return 'TRIAGE_NO_SURVIVOR'
        eta=selection['eta']; extra=[c for c in cases('DEV') if c[1]!=0]
        self.batch([spec_for(n,r,rho,M0) for n,r,rho in extra])
        self.batch([spec_for(n,r,rho,M1) for n,r,rho in extra])
        self.batch([spec_for(n,r,rho,M2,eta) for n,r,rho in extra])
        valid=True
        for rho in (0.,.95):
            rows=[unit(self.root,self.digest,candidate_name(n,r,rho,eta))['row'] for n,r,v in cases('DEV') if v==rho]
            valid &= technically_valid(rows,9) and sum(r['converged'] for r in rows)>=8
        atomic_json(dict(passed=bool(valid),selected_eta=eta,confirmation_accessed=False),self.root/'development_gate.json')
        if not valid:
            return 'DEVELOPMENT_TECHNICAL_FAILURE'
        self.data('CONF'); self.true_lgc('CONF')
        self.batch([spec_for(n,r,rho,M0) for n,r,rho in cases('CONF')])
        self.batch([spec_for(n,r,rho,M1) for n,r,rho in cases('CONF')])
        self.batch([spec_for(n,r,rho,M2,eta) for n,r,rho in cases('CONF')])
        return 'COMPLETED'
