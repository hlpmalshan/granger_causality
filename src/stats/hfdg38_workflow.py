"""Gated score construction, cardinality-controlled support evaluation, frozen refit."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import pandas as pd
from src.stats.hfdg38_support import *
from src.stats.hfdg38_fusion import fuse,support_comparison
from src.stats.spgp38_workflow import technically_valid
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.ssm.hybrid_gp_refit import array_hash


def quality(root,digest,n,r,rho):
    k=key(n,r,rho); pack=unit(root,digest,'H_'+k)
    if pack is None or not pack['completed']:
        return dict(**metadata(n,r,rho,THREE),technical_pass=False,valid_edge_fraction=np.nan)
    rows=[unit(root,digest,name)['row'] for name in pack['edge_names']]
    valid=float(np.mean([v['HFD_valid'] for v in rows]))
    finite=all(v['score_vectors_finite'] and v['HAC_finite'] for v in rows)
    epsilon=bool(pack['audits'] and all(v['epsilon_stable'] for v in pack['audits']))
    return dict(**metadata(n,r,rho,THREE),valid_edge_fraction=valid,all_scores_and_HAC_finite=finite,
        epsilon_stable=epsilon,technical_pass=bool(valid>=.95 and finite and epsilon),n_edges=len(rows),
        maximum_D_epsilon=max(v['D_epsilon'] for v in pack['audits']))


def make_fusion(root,digest,n,r,rho):
    k=key(n,r,rho); old=unit(root,digest,'S_'+k); baseline=unit(root,digest,'B_'+k)
    previous=unit(root,digest,'T_'+k+'_e025'); data=unit(root,digest,'DATA_'+k)['data']
    values=np.full((len(data['Q']),len(data['Q'])),np.nan)
    pack=unit(root,digest,'H_'+k)
    for name in pack['edge_names']:
        entry=unit(root,digest,name)['row']; values[entry['target'],entry['source']]=entry['HFD_SUPPORT_SCORE']
    value=fuse(baseline['alpha'],baseline['A'],old['support'],old['scores'],values)
    comparison=support_comparison(old['support']['retained'],value['support']['retained'],data['mask'],previous['gc_energy'])
    value.update(comparison=comparison,meta=metadata(n,r,rho,THREE))
    return value


def support_gate(root,digest,case_list,incremental=False,confirmation=False):
    rows=[]; transitions=[]
    for n,r,rho in case_list:
        v=unit(root,digest,'S3_'+key(n,r,rho)); meta=metadata(n,r,rho,THREE)
        rows.extend(dict(meta,**row) for row in v['comparison']['rows'])
        transitions.append(dict(meta,**v['comparison']['transition_summary']))
    frame=pd.DataFrame(rows); table=frame.groupby('support_method')[['active_retained','active_total','selected_offdiag']].sum()
    old,new=[table.loc[s] for s in ('TWO_SCORE_38F_SUPPORT','THREE_SCORE_FUSED_SUPPORT')]
    recall_old=float(old.active_retained/old.active_total); recall_new=float(new.active_retained/new.active_total)
    network=frame.groupby(['support_method','network_seed'])[['active_retained','active_total']].sum()
    network['recall']=network.active_retained/network.active_total
    minimum_old=float(network.loc['TWO_SCORE_38F_SUPPORT','recall'].min()); minimum_new=float(network.loc['THREE_SCORE_FUSED_SUPPORT','recall'].min())
    rescued=sum(v['n_rescued_active'] for v in transitions); demoted=sum(v['n_demoted_active'] for v in transitions)
    missed=sum(v['n_missed_active_38f'] for v in transitions)
    rescue=rescued/missed if missed else np.nan
    cardinality=bool(frame.cardinality_unchanged.all() and old.selected_offdiag==new.selected_offdiag)
    precision_old=float(old.active_retained/old.selected_offdiag); precision_new=float(new.active_retained/new.selected_offdiag)
    benefit=recall_new-recall_old>=.02 or minimum_new-minimum_old>=.03 or np.isfinite(rescue) and rescue>=.30
    passed=bool(cardinality and (benefit and demoted<=rescued if incremental else recall_new>=.95 and
        (confirmation or minimum_new>=.90) and precision_new>=precision_old))
    return dict(passed=passed,incremental=incremental,pooled_recall_38f=recall_old,pooled_recall_38g=recall_new,
        minimum_network_recall_38f=minimum_old,minimum_network_recall_38g=minimum_new,
        precision_38f=precision_old,precision_38g=precision_new,n_rescued_active=rescued,n_demoted_active=demoted,
        n_missed_active_38f=missed,HFD_MISSED_ACTIVE_RESCUE_RATE=rescue,cardinality_unchanged=cardinality,
        network_recall_rows=network.reset_index().to_dict('records'),n_cases=len(case_list))


class Study:
    def __init__(self,root,cfg,digest,executor,progress,report=None):
        self.root,self.cfg,self.digest,self.executor,self.progress=root,cfg,digest,executor,progress
        self.report=report

    def prepare(self,case_list):
        for n,r,rho in case_list:
            prepare_case(self.root,self.digest,n,r,rho)
        rows=[]
        for scope in ('DEV','CONF'):
            for n,r,rho in cases(scope):
                d=unit(self.root,self.digest,'DATA_'+key(n,r,rho))
                if d:
                    rows.append(dict(metadata(n,r,rho,BASE),**{name+'_SHA256':array_hash(d['data'][name]) for name in ('A','B','Theta_true','C','Q','R','u','x','y','input_prehistory')}))
        atomic_csv(rows,self.root/'dataset_manifest.csv')

    def batch(self,case_list,kind):
        self.prepare(case_list)
        if hasattr(self.progress,'phase'):
            self.progress.phase(kind,len(case_list)*380 if kind=='HFD' else len(case_list))
        jobs=[]
        for n,r,rho in case_list:
            k=key(n,r,rho); name=('H_' if kind=='HFD' else 'F_')+k
            jobs.append((name,dict(kind=kind,case_key=k,meta=metadata(n,r,rho,THREE))))
        completed=0
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures={pool.submit(self.executor.run,name,spec):name for name,spec in jobs}
            try:
                for future in as_completed(futures):
                    value,_=future.result()
                    if not value['completed']:
                        raise ValueError('Partial numerical smoke cannot satisfy a production case')
                    completed+=1; self.progress.done=completed*(380 if kind=='HFD' else 1)
                    if self.report:
                        self.report()
            except BaseException as error:
                self.executor.request_stop(str(error),getattr(error,'category','WORKER_FAILURE'))
                for future in futures:
                    future.cancel()
                raise

    def score_and_fuse(self,case_list,gate_name):
        self.batch(case_list,'HFD')
        technical=[quality(self.root,self.digest,*c) for c in case_list]
        passed=all(v['technical_pass'] for v in technical)
        atomic_json(dict(passed=passed,cases=technical),self.root/(gate_name+'_technical.json'))
        if not passed:
            return False
        for n,r,rho in case_list:
            unit(self.root,self.digest,'S3_'+key(n,r,rho),lambda n=n,r=r,rho=rho:make_fusion(self.root,self.digest,n,r,rho))
        return True

    def run(self):
        anchors=cases('DEV',True)
        if not self.score_and_fuse(anchors,'phase_1'):
            return 'HFD_SCORE_NUMERICALLY_UNRELIABLE'
        gate=support_gate(self.root,self.digest,anchors,True)
        atomic_json(gate,self.root/'phase_1_incremental_gate.json')
        if not gate['passed']:
            return 'HFD_SCORE_NO_INCREMENTAL_SUPPORT_VALUE'
        development=cases('DEV')
        if not self.score_and_fuse(development,'development'):
            return 'HFD_SCORE_NUMERICALLY_UNRELIABLE'
        gate=support_gate(self.root,self.digest,development)
        atomic_json(gate,self.root/'development_support_gate.json')
        if not gate['passed']:
            return 'THREE_SCORE_SUPPORT_DOES_NOT_TRANSFER'
        self.batch(development,'FIT')
        rows=[unit(self.root,self.digest,'F_'+key(*c))['row'] for c in development]
        technical=all(technically_valid([r for r in rows if r['rho_u']==rho],9) and
            sum(r['converged'] for r in rows if r['rho_u']==rho)>=8 for rho in (0.,.95))
        atomic_json(dict(passed=technical,confirmation_opened=False),self.root/'development_fit_gate.json')
        if not technical:
            return 'DEVELOPMENT_ESTIMATOR_TECHNICAL_FAILURE'
        confirmation=cases('CONF')
        if not self.score_and_fuse(confirmation,'confirmation'):
            return 'HFD_SCORE_NUMERICALLY_UNRELIABLE'
        atomic_json(support_gate(self.root,self.digest,confirmation,confirmation=True),self.root/'confirmation_support_gate.json')
        self.batch(confirmation,'FIT')
        return 'COMPLETED'
