"""Complete DEV -> immutable selection -> gated profiles and confirmation."""
import json
from concurrent.futures import ThreadPoolExecutor,as_completed
from src.stats.psdj38_support import *
from src.stats.psdj38_gates import development
from src.utils.qshrink38_io import atomic_csv


def candidate_manifest(values,method):
    rows=[]; alias=ALIASES[method]
    for v in values:
        rank=v['rankings'][method]
        for e in v['edges']:
            i,j=e['target'],e['source']
            if rank['escape2'] is not None and rank['escape2'][i,j]:
                rows.append(dict(v['meta'],target=i,source=j,selected_method=method,candidate_role='TRUTH_FREE_TOP2_EXCLUDED',
                    true_active=e['true_active'],selected_group_norm=e[alias+'_group_norm'],truth_used_in_candidates=False))
    return rows


def freeze_json(value,path):
    if path.exists() and json.loads(path.read_text())!=value:
        # JSON NaN does not compare equal to itself. Canonical serialized values
        # also preserve exact frozen numerical evidence when NA fields exist.
        previous=json.loads(path.read_text())
        if json.dumps(previous,sort_keys=True)!=json.dumps(value,sort_keys=True,default=lambda x:x.item()):
            raise ValueError('Frozen scientific decision changed: '+str(path))
    atomic_json(value,path)


class Study:
    def __init__(self,root,cfg,digest,executor,progress,report=None):
        self.root,self.cfg,self.digest,self.executor,self.progress,self.report=root,cfg,digest,executor,progress,report

    def prepare(self,case_list):
        for c in case_list:
            prepare_case(self.root,self.digest,*c)

    def values(self,scope):
        return [unit(self.root,self.digest,'CASE_'+key(*c)) for c in cases(scope)]

    def batch(self,jobs,label,total=None):
        self.progress.phase(label,total if total is not None else len(jobs)); done=0
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures={pool.submit(self.executor.run,name,spec):spec for name,spec in jobs}
            try:
                for future in as_completed(futures):
                    value,_=future.result()
                    if not value['completed']:
                        raise ValueError('Uncommitted partial case')
                    spec=futures[future]; done+=len(spec['edges']) if spec['kind']=='PROFILE' else 1
                    self.progress.done=done
                    if self.report:
                        self.report()
            except BaseException as error:
                self.executor.request_stop(str(error),getattr(error,'category','WORKER_FAILURE'))
                for future in futures:
                    future.cancel()
                raise

    def cases_batch(self,scope,methods):
        self.prepare(cases(scope))
        self.batch([('CASE_'+key(*c),dict(kind='CASE',case_key=key(*c),methods=list(methods),
            meta=metadata(*c,'COVARIANCE_COMPARISON'))) for c in cases(scope)],scope+' COVARIANCE')
        return self.values(scope)

    def run(self):
        dev=self.cases_batch('DEV',METHODS)
        if not all(v['implementation_valid'] for v in dev):
            from src.stats.psdj38_validation import ImplementationFailure
            raise ImplementationFailure('Native projection/Schur/whitening identity failed')
        gate=development(dev,self.cfg); freeze_json(gate,self.root/'development_decision.json')
        selected=gate['selected_method']; diagnostic=gate['diagnostic_reference']
        freeze_json(dict(configuration_digest=self.digest,selected_method=selected,diagnostic_reference=diagnostic,
            development_decision_SHA256=file_hash(self.root/'development_decision.json'),
            complete_covariance_procedure_frozen=True),self.root/'selected_method.json')
        self.batch([('DECOMP_'+key(*c),dict(kind='DECOMPOSITION',case_key=key(*c),method=diagnostic,
            meta=metadata(*c,'DIAGNOSTIC_ONLY'))) for c in cases('DEV')],'DEV DECOMPOSITION')
        if selected is None:
            atomic_json(dict(opened=False,reason='No technically stable candidate passed development edge-value gate'),self.root/'confirmation_opened.json')
            atomic_json(dict(opened=False,reason='Development edge-value gate closed'),self.root/'profile_opening.json')
            return 'DEVELOPMENT_GATE_CLOSED'
        manifest=candidate_manifest(dev,selected)
        path=self.root/'profile_candidate_manifest.csv'
        if path.exists():
            import pandas as pd
            old=pd.read_csv(path)
            if 'target' in old and old[['network_seed','replicate','rho_u','target','source']].to_dict('records')!=[
                {k:r[k] for k in ('network_seed','replicate','rho_u','target','source')} for r in manifest]:
                raise ValueError('Frozen profile membership changed')
        atomic_csv(manifest,path)
        freeze_json(dict(opened=True,scope='DEV_ONLY',selected_method=selected,configuration_digest=self.digest,
            candidate_manifest_SHA256=file_hash(path)),self.root/'profile_opening.json')
        jobs=[]
        for c in cases('DEV'):
            n,r,rho=c; edges=[e for e in manifest if (e['network_seed'],e['replicate'],e['rho_u'])==(n,r,rho)]
            if edges:
                jobs.append(('PROFILE_'+key(*c),dict(kind='PROFILE',case_key=key(*c),edges=edges,method=selected,
                    meta=metadata(*c,'SELECTED_STABILIZED_DIRECTION_PROFILE'))))
        self.batch(jobs,'DEV PROFILES',len(manifest))
        freeze_json(dict(opened=True,configuration_digest=self.digest,selected_method=selected,development_complete=True,
            selected_method_SHA256=file_hash(self.root/'selected_method.json'),all_rules_frozen=True),self.root/'confirmation_opened.json')
        conf=self.cases_batch('CONF',[selected])
        if not all(v['implementation_valid'] for v in conf):
            from src.stats.psdj38_validation import ImplementationFailure
            raise ImplementationFailure('Confirmation algebraic identity failed')
        return 'COMPLETED'
